//! Integration tests for the engine supervisor, driven against
//! `tests/fixtures/fake_engine.py`.
//!
//! These spawn real processes, so they need a Python 3 interpreter: set
//! `CELLQUANT_TEST_PYTHON` to its path before running `cargo test`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::engine::{
    resolve_engine, EngineError, EngineInfo, EngineSpec, EngineState, Supervisor, Timeouts,
};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{
    OpenProcess, WaitForSingleObject, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
};

/// How long a fake engine may take to answer its first health check.
const READY_TIMEOUT: Duration = Duration::from_secs(30);

fn test_python() -> PathBuf {
    match std::env::var_os("CELLQUANT_TEST_PYTHON") {
        Some(python) if !python.is_empty() => PathBuf::from(python),
        _ => panic!(
            "CELLQUANT_TEST_PYTHON is not set: point it at a Python 3 interpreter \
             (python.exe) to run the engine supervisor tests"
        ),
    }
}

fn fake_engine() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("fake_engine.py")
}

/// A spec running `script`, logging to `<test_dir>\User Logs`. That is the
/// per-test equivalent of `CELLQUANT_LOG_DIR` (tests run in parallel, so
/// they cannot share one process environment variable).
fn spec_for(script: &Path, env: &[(&str, &str)], test_dir: &Path) -> EngineSpec {
    EngineSpec {
        python: test_python(),
        args: vec![script.to_string_lossy().into_owned()],
        cwd: None,
        env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        log_dir: test_dir.join("User Logs"),
        models_dir: None,
    }
}

/// A temporary directory whose name contains spaces, removed on drop.
fn spaced_temp_dir(prefix: &str) -> TestDir {
    TestDir(tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir").keep())
}

struct TestDir(PathBuf);

impl TestDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    /// Files a just-killed engine wrote can stay locked for a moment (e.g.
    /// while an antivirus scans them), so retry for a few seconds.
    fn drop(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while std::fs::remove_dir_all(&self.0).is_err() && self.0.exists() {
            if Instant::now() >= deadline {
                eprintln!("could not remove test directory {}", self.0.display());
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Every `EngineInfo` the supervisor reported, in order.
#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<EngineInfo>>,
    changed: Condvar,
}

impl Recorder {
    fn callback(self: &Arc<Self>) -> impl Fn(EngineInfo) + Send + Sync + 'static {
        let recorder = Arc::clone(self);
        move |info| {
            recorder.events.lock().unwrap().push(info);
            recorder.changed.notify_all();
        }
    }

    /// Wait for an event at index `>= from` matching `pred`; returns its index and value.
    fn wait_for(
        &self,
        from: usize,
        what: &str,
        pred: impl Fn(&EngineInfo) -> bool,
    ) -> (usize, EngineInfo) {
        let deadline = Instant::now() + READY_TIMEOUT;
        let mut events = self.events.lock().unwrap();
        loop {
            if let Some(i) = (from..events.len()).find(|&i| pred(&events[i])) {
                return (i, events[i].clone());
            }
            let now = Instant::now();
            if now >= deadline {
                let log = events
                    .last()
                    .and_then(|e| std::fs::read_to_string(&e.log_path).ok())
                    .unwrap_or_default();
                panic!(
                    "timed out waiting for {what}; events so far: {events:#?}\nengine log:\n{log}"
                );
            }
            events = self.changed.wait_timeout(events, deadline - now).unwrap().0;
        }
    }

    fn states(&self) -> Vec<EngineState> {
        self.events.lock().unwrap().iter().map(|e| e.state).collect()
    }
}

fn http() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("http client")
}

fn health_status(base_url: &str) -> u16 {
    http()
        .get(format!("{base_url}/api/health"))
        .send()
        .expect("GET /api/health")
        .status()
        .as_u16()
}

/// The fake engine's `?echo=1` health response.
fn echo(base_url: &str) -> serde_json::Value {
    let text = http()
        .get(format!("{base_url}/api/health?echo=1"))
        .send()
        .expect("GET /api/health?echo=1")
        .text()
        .expect("echo body");
    serde_json::from_str(&text).expect("echo is JSON")
}

/// Pids of the engine processes: the Python that answers HTTP, and (when
/// the interpreter is a venv launcher) the launcher the supervisor spawned.
fn engine_pids(base_url: &str) -> Vec<u32> {
    let body = echo(base_url);
    let pid = body["pid"].as_u64().expect("pid") as u32;
    let ppid = body["ppid"].as_u64().expect("ppid") as u32;
    let mut pids = vec![pid];
    if ppid != std::process::id() {
        pids.push(ppid);
    }
    pids
}

fn pid_alive(pid: u32) -> bool {
    unsafe {
        let Ok(handle) =
            OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE, false, pid)
        else {
            return false;
        };
        let exited = WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
        let _ = CloseHandle(handle);
        !exited
    }
}

fn assert_gone_within(pids: &[u32], limit: Duration) {
    let deadline = Instant::now() + limit;
    while pids.iter().any(|&p| pid_alive(p)) {
        assert!(Instant::now() < deadline, "engine processes {pids:?} still alive after {limit:?}");
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn is_ready(e: &EngineInfo) -> bool {
    e.state == EngineState::Ready
}

fn is_failed(e: &EngineInfo) -> bool {
    e.state == EngineState::Failed
}

#[test]
fn becomes_ready_and_health_answers() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    // A delay makes the supervisor poll while nothing listens yet.
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[("FAKE_DELAY", "1")], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );

    let (_, ready) = recorder.wait_for(0, "Ready", is_ready);
    assert!(ready.base_url.starts_with("http://127.0.0.1:"), "{}", ready.base_url);
    assert_eq!(ready.error, None);
    assert_eq!(health_status(&ready.base_url), 200);
    assert_eq!(recorder.states(), vec![EngineState::Starting, EngineState::Ready]);
    assert_eq!(sup.info().state, EngineState::Ready);
    assert_eq!(sup.info().base_url, ready.base_url);

    sup.shutdown();
}

#[test]
fn failed_start_reports_log_tail() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[("FAKE_EXIT_CODE", "3")], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );

    let (_, failed) = recorder.wait_for(0, "Failed", is_failed);
    let error = failed.error.expect("Failed carries an error");
    assert!(error.contains("boom"), "error should hold the log tail, got: {error}");
    assert!(!recorder.states().contains(&EngineState::Ready));

    sup.shutdown();
}

#[test]
fn missing_python_is_not_found_error() {
    let exe_dir = spaced_temp_dir("cq empty exe dir ");
    std::env::remove_var("CELLQUANT_DEV_PYTHON");

    let err = resolve_engine(exe_dir.path()).expect_err("nothing to resolve");
    assert!(matches!(err, EngineError::NotFound(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("engine\\python.exe"), "{message}");
    assert!(message.contains("CELLQUANT_DEV_PYTHON"), "{message}");
}

#[test]
fn unexpected_exit_restarts_once() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[("FAKE_DIE_AFTER", "1")], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );

    let (first_i, first) = recorder.wait_for(0, "first Ready", is_ready);
    let (second_i, second) =
        recorder.wait_for(first_i + 1, "Ready after the automatic restart", |e| {
            is_ready(e) && e.base_url != first.base_url
        });
    assert_eq!(second.token, first.token, "an automatic restart keeps the token");

    // The restarted engine dies too, within 60 s of the first death: give up.
    let (_, failed) = recorder.wait_for(second_i + 1, "Failed after the second exit", is_failed);
    assert!(failed.error.is_some());
    let readies = recorder.states().iter().filter(|s| **s == EngineState::Ready).count();
    assert_eq!(readies, 2, "exactly one automatic restart");

    sup.shutdown();
}

#[test]
fn shutdown_kills_child() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );
    let (_, ready) = recorder.wait_for(0, "Ready", is_ready);
    let pids = engine_pids(&ready.base_url);
    assert!(pids.iter().all(|&p| pid_alive(p)));

    sup.shutdown();

    assert_gone_within(&pids, Duration::from_secs(2));
}

#[test]
fn dropping_job_handle_kills_child() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );
    let (_, ready) = recorder.wait_for(0, "Ready", is_ready);
    let pids = engine_pids(&ready.base_url);
    assert!(pids.iter().all(|&p| pid_alive(p)));

    // Simulate the app dying: no shutdown(), the job handle just closes.
    drop(sup);

    assert_gone_within(&pids, Duration::from_secs(2));
}

#[test]
fn works_from_path_with_spaces() {
    let root = spaced_temp_dir("cq tmp ");
    let install = root.path().join("Program Files").join("Cell Quant");
    std::fs::create_dir_all(&install).unwrap();
    let script = install.join("fake engine.py");
    std::fs::copy(fake_engine(), &script).unwrap();
    let data = root.path().join("Shared Data");

    let models = install.join("models");
    std::fs::create_dir_all(&models).unwrap();

    let recorder = Arc::new(Recorder::default());
    let mut spec = spec_for(&script, &[], root.path());
    spec.cwd = Some(install.clone());
    spec.models_dir = Some(models.clone());
    let sup = Supervisor::start(spec, data.clone(), recorder.callback());

    let (_, ready) = recorder.wait_for(0, "Ready", is_ready);
    assert_eq!(health_status(&ready.base_url), 200);
    let log_dir = root.path().join("User Logs");
    assert!(Path::new(&ready.log_path).starts_with(&log_dir), "{}", ready.log_path);
    // Installed model weights are used in place of `<data>\models`.
    let env = &echo(&ready.base_url)["env"];
    assert_eq!(env["CELLPOSE_LOCAL_MODELS_PATH"], models.to_string_lossy().as_ref());

    sup.shutdown();
}

#[test]
fn token_is_64_hex_and_passed_to_child() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );
    let (_, ready) = recorder.wait_for(0, "Ready", is_ready);

    assert_eq!(ready.token.len(), 64);
    assert!(ready.token.chars().all(|c| c.is_ascii_hexdigit()), "{}", ready.token);

    let env = &echo(&ready.base_url)["env"];
    let data_dir = data.path().to_string_lossy().into_owned();
    let models = data.path().join("models").to_string_lossy().into_owned();
    assert_eq!(env["CELLQUANT_LAUNCH_TOKEN"], ready.token.as_str());
    assert_eq!(env["CELLQUANT_DATA_DIR"], data_dir.as_str());
    assert_eq!(env["CELLPOSE_LOCAL_MODELS_PATH"], models.as_str());
    assert_eq!(env["PYTHONUNBUFFERED"], "1");
    assert_eq!(env["PYTHONIOENCODING"], "utf-8");
    let log_dir = data.path().join("User Logs");
    assert_eq!(env["CELLQUANT_LOG_DIR"], log_dir.to_string_lossy().as_ref());

    // The engine log is in the user's log dir, named by day, and never holds the token.
    let log_path = PathBuf::from(&ready.log_path);
    let date = chrono::Local::now().format("%Y%m%d").to_string();
    assert_eq!(log_path, log_dir.join(format!("engine-{date}.log")));
    sup.shutdown();
    let log = std::fs::read_to_string(&log_path).expect("engine log exists");
    assert!(log.contains("fake engine listening"), "{log}");
    assert!(!log.contains(&ready.token), "the engine log must not contain the token");
}

#[test]
fn restart_gives_new_port_and_keeps_token() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );
    let (first_i, first) = recorder.wait_for(0, "Ready", is_ready);
    let old_pids = engine_pids(&first.base_url);

    sup.restart();

    let (_, second) = recorder.wait_for(first_i + 1, "Ready after restart()", |e| {
        is_ready(e) && e.base_url != first.base_url
    });
    assert_eq!(second.token, first.token);
    assert_eq!(health_status(&second.base_url), 200);
    assert_gone_within(&old_pids, Duration::from_secs(2));

    sup.shutdown();
}

#[test]
fn slow_start_fails_after_ready_timeout() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let timeouts = Timeouts { ready: Duration::from_secs(1), ..Timeouts::default() };
    let sup = Supervisor::start_with_timeouts(
        spec_for(&fake_engine(), &[("FAKE_DELAY", "30")], data.path()),
        data.path().to_path_buf(),
        timeouts,
        recorder.callback(),
    );

    let (_, failed) = recorder.wait_for(0, "Failed after the ready timeout", is_failed);
    let error = failed.error.expect("Failed carries an error");
    assert!(error.contains("did not answer /api/health within 1 s"), "{error}");
    assert!(!recorder.states().contains(&EngineState::Ready));

    sup.shutdown();
}

/// A listener that answers health but cannot prove it holds our token is never Ready, and is
/// never sent the token.
fn a_listener_without_our_token_is_never_ready(foreign: &str) {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let timeouts = Timeouts { ready: Duration::from_secs(1), ..Timeouts::default() };
    let sup = Supervisor::start_with_timeouts(
        spec_for(&fake_engine(), &[("FAKE_FOREIGN", foreign)], data.path()),
        data.path().to_path_buf(),
        timeouts,
        recorder.callback(),
    );

    let (_, failed) = recorder.wait_for(0, "Failed after the ready timeout", is_failed);
    let error = failed.error.clone().unwrap_or_default();
    assert!(error.contains("did not answer /api/health within 1 s"), "{error}");
    assert!(!recorder.states().contains(&EngineState::Ready));
    let log = std::fs::read_to_string(&failed.log_path).unwrap_or_default();
    assert!(log.contains("/api/launch-check"), "the check was asked: {log}");
    assert!(!log.contains("token leaked"), "{log}");

    sup.shutdown();
}

#[test]
fn an_engine_that_proves_another_token_is_never_ready() {
    // Another session's engine on the port answers health and the check, with its own token.
    a_listener_without_our_token_is_never_ready("1");
}

#[test]
fn a_listener_that_answers_200_without_proof_is_never_ready() {
    a_listener_without_our_token_is_never_ready("any");
}

#[test]
fn an_exit_before_ready_is_retried_once_on_a_new_port() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    let sup = Supervisor::start(
        spec_for(&fake_engine(), &[("FAKE_EXIT_CODE", "3")], data.path()),
        data.path().to_path_buf(),
        recorder.callback(),
    );

    recorder.wait_for(0, "Failed", is_failed);
    // Two launches (Starting twice), then Failed.
    let starts = recorder.states().iter().filter(|s| **s == EngineState::Starting).count();
    assert_eq!(starts, 2, "{:?}", recorder.states());

    sup.shutdown();
}

#[test]
fn crash_after_restart_window_restarts_again() {
    let data = spaced_temp_dir("cq engine data ");
    let recorder = Arc::new(Recorder::default());
    // With an empty window every crash counts as the first one.
    let timeouts = Timeouts { restart_window: Duration::ZERO, ..Timeouts::default() };
    let sup = Supervisor::start_with_timeouts(
        spec_for(&fake_engine(), &[("FAKE_DIE_AFTER", "1")], data.path()),
        data.path().to_path_buf(),
        timeouts,
        recorder.callback(),
    );

    let mut from = 0;
    for n in 1..=3 {
        let (i, _) = recorder.wait_for(from, &format!("Ready #{n}"), is_ready);
        from = i + 1;
    }
    assert!(!recorder.states().contains(&EngineState::Failed));

    sup.shutdown();
}
