//! Supervisor for the Python analysis engine.
//!
//! The engine is the CellQuant FastAPI app, run as a child process that
//! listens on a free loopback port. The [`Supervisor`] owns that process:
//! it starts it inside a Windows Job Object (so it dies with the app, for
//! any reason the app dies), waits until `/api/health` answers, restarts it
//! once if it crashes, and reports every state change through a callback.
//!
//! This module has no Tauri types; `lib.rs` adapts it to commands and events.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectBasicAccountingInformation,
    JobObjectExtendedLimitInformation, QueryInformationJobObject, SetInformationJobObject,
    TerminateJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows::Win32::System::Threading::{
    OpenThread, ResumeThread, CREATE_BREAKAWAY_FROM_JOB, CREATE_NO_WINDOW, CREATE_SUSPENDED,
    THREAD_SUSPEND_RESUME,
};

/// How often readiness and liveness are checked.
const POLL_INTERVAL: Duration = Duration::from_millis(200);
/// Per-request limit for a health check.
const HEALTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
/// How long to wait for the engine's processes to disappear after a kill.
const KILL_WAIT: Duration = Duration::from_secs(5);
/// Log lines reported as the error of a failed engine.
const LOG_TAIL_LINES: usize = 20;
/// The readiness check's challenge: the engine answers a fresh nonce with
/// HMAC-SHA256(token, nonce). Only the engine we started can, so the token itself is never sent
/// to a listener that has not proven it holds it (another session's engine, or any other
/// program, may have won the port race).
const LAUNCH_CHECK_PATH: &str = "/api/launch-check";

/// How to launch the engine; the supervisor appends host, port and
/// `--no-browser` to `args`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSpec {
    pub python: PathBuf,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    /// Where this Windows user's engine logs go (see [`engine_log_dir`]).
    pub log_dir: PathBuf,
    /// Built-in model weights shipped next to the app, which ordinary users
    /// cannot write. `None` (development) means `<data_dir>\models`.
    pub models_dir: Option<PathBuf>,
}

/// Timings the supervisor works to; tests shorten them.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    /// How long a starting engine has to answer `/api/health`.
    pub ready: Duration,
    /// A second crash within this long of the first one is not restarted.
    pub restart_window: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts { ready: Duration::from_secs(60), restart_window: Duration::from_secs(60) }
    }
}

/// This Windows user's engine log directory: `CELLQUANT_LOG_DIR`, else
/// `%LOCALAPPDATA%\CellQuant\logs`. Per user, so other users of the
/// machine cannot read what the engine logs.
pub fn engine_log_dir() -> PathBuf {
    log_dir_from(std::env::var_os("CELLQUANT_LOG_DIR"), std::env::var_os("LOCALAPPDATA"))
}

fn log_dir_from(override_dir: Option<OsString>, local_app_data: Option<OsString>) -> PathBuf {
    if let Some(dir) = override_dir.filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let base = local_app_data.filter(|d| !d.is_empty()).map(PathBuf::from);
    base.unwrap_or_else(std::env::temp_dir).join("CellQuant").join("logs")
}

/// Today's engine log in `log_dir`: `engine-<YYYYMMDD>.log`.
pub fn engine_log_path(log_dir: &Path) -> PathBuf {
    let day = chrono::Local::now().format("%Y%m%d");
    log_dir.join(format!("engine-{day}.log"))
}

/// The installed `<exe_dir>\models`, if there is one.
fn installed_models_dir(exe_dir: &Path) -> Option<PathBuf> {
    let models = exe_dir.join("models");
    models.is_dir().then_some(models)
}

/// The engine's `CELLPOSE_LOCAL_MODELS_PATH`.
fn models_path(spec: &EngineSpec, data_dir: &Path) -> PathBuf {
    spec.models_dir.clone().unwrap_or_else(|| data_dir.join("models"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// No engine interpreter was found; the message names where it looked.
    NotFound(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::NotFound(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}

/// Find the engine for an app installed in (or built into) `exe_dir`:
/// the bundled `engine\python.exe` first, then the development interpreter
/// named by `CELLQUANT_DEV_PYTHON` (with `PYTHONPATH` from `CELLQUANT_DEV_SRC`).
pub fn resolve_engine(exe_dir: &Path) -> Result<EngineSpec, EngineError> {
    let serve_args = || ["-m", "cellquant.cli", "serve"].map(String::from).to_vec();
    let models_dir = installed_models_dir(exe_dir);

    let engine_dir = exe_dir.join("engine");
    let installed = engine_dir.join("python.exe");
    if installed.is_file() {
        return Ok(EngineSpec {
            python: installed,
            args: serve_args(),
            cwd: Some(engine_dir),
            env: Vec::new(),
            log_dir: engine_log_dir(),
            models_dir,
        });
    }

    if let Some(python) = std::env::var_os("CELLQUANT_DEV_PYTHON").filter(|p| !p.is_empty()) {
        let env = std::env::var_os("CELLQUANT_DEV_SRC")
            .filter(|src| !src.is_empty())
            .map(|src| ("PYTHONPATH".to_string(), src.to_string_lossy().into_owned()))
            .into_iter()
            .collect();
        return Ok(EngineSpec {
            python: PathBuf::from(python),
            args: serve_args(),
            cwd: None,
            env,
            log_dir: engine_log_dir(),
            models_dir,
        });
    }

    Err(EngineError::NotFound(format!(
        "CellQuant engine not found: there is no {} (installed layout) and the \
         CELLQUANT_DEV_PYTHON environment variable is not set (development)",
        installed.display()
    )))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum EngineState {
    Starting,
    Ready,
    Failed,
}

/// What the UI needs to know about the engine. Its serialized form is the
/// payload of `engine_info` and the `engine://state` event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EngineInfo {
    pub state: EngineState,
    /// `http://127.0.0.1:<port>`; empty before the first launch.
    pub base_url: String,
    /// Per-launch token the engine requires on every request but health.
    pub token: String,
    /// Why the engine failed: the tail of its log.
    pub error: Option<String>,
    pub log_path: String,
}

/// Owns the engine process for the lifetime of the app.
///
/// Dropping the last `Arc<Supervisor>` closes the Job Object handle, which
/// kills the engine and everything it spawned, exactly as when the app dies.
pub struct Supervisor {
    shared: Arc<Shared>,
    /// The running engine's job. Each launch gets a fresh job: Windows may
    /// refuse to assign a process to a job that has been terminated.
    job: Mutex<Option<Job>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Supervisor {
    /// Start supervising: returns immediately, the engine boots in the
    /// background and `on_change` receives every new [`EngineInfo`].
    pub fn start(
        spec: EngineSpec,
        data_dir: PathBuf,
        on_change: impl Fn(EngineInfo) + Send + Sync + 'static,
    ) -> Arc<Supervisor> {
        Self::start_with_timeouts(spec, data_dir, Timeouts::default(), on_change)
    }

    /// [`Supervisor::start`] with non-default timings, for tests.
    #[doc(hidden)]
    pub fn start_with_timeouts(
        spec: EngineSpec,
        data_dir: PathBuf,
        timeouts: Timeouts,
        on_change: impl Fn(EngineInfo) + Send + Sync + 'static,
    ) -> Arc<Supervisor> {
        let token = new_token();
        let shared = Arc::new(Shared {
            info: Mutex::new(EngineInfo {
                state: EngineState::Starting,
                base_url: String::new(),
                token: token.clone(),
                error: None,
                log_path: engine_log_path(&spec.log_dir).display().to_string(),
            }),
            on_change: Box::new(on_change),
            requests: Mutex::new(Requests::default()),
            wake: Condvar::new(),
        });
        let supervisor = Arc::new(Supervisor {
            shared: Arc::clone(&shared),
            job: Mutex::new(None),
            worker: Mutex::new(None),
        });
        let worker = Worker {
            shared,
            supervisor: Arc::downgrade(&supervisor),
            spec,
            data_dir,
            token,
            timeouts,
        };
        let handle = thread::Builder::new()
            .name("engine-supervisor".into())
            .spawn(move || worker.run())
            .expect("spawn engine supervisor thread");
        *lock(&supervisor.worker) = Some(handle);
        supervisor
    }

    pub fn info(&self) -> EngineInfo {
        lock(&self.shared.info).clone()
    }

    /// Stop the current engine (if any) and launch a new one on a new port.
    pub fn restart(&self) {
        self.shared.request(|r| r.restart = true);
    }

    /// Kill the engine and stop supervising. Idempotent. The first call
    /// blocks until the engine's processes are gone and the worker has
    /// finished; a concurrent second call returns without waiting.
    pub fn shutdown(&self) {
        self.shared.request(|r| r.stop = true);
        self.kill_engine_processes();
        let worker = lock(&self.worker).take();
        if let Some(worker) = worker {
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }

    /// Kill every process in the engine's job (the engine and anything it
    /// spawned), wait for them to exit, and close the job.
    fn kill_engine_processes(&self) {
        if let Some(job) = lock(&self.job).take() {
            job.terminate();
            let deadline = Instant::now() + KILL_WAIT;
            while job.active_processes() > 0 && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        // Stop the worker from relaunching; closing the job (when `job` is
        // dropped right after this) is what kills the engine.
        self.shared.request(|r| r.stop = true);
    }
}

/// State shared between the [`Supervisor`] handle and its worker thread.
struct Shared {
    info: Mutex<EngineInfo>,
    on_change: Box<dyn Fn(EngineInfo) + Send + Sync>,
    requests: Mutex<Requests>,
    wake: Condvar,
}

#[derive(Default)]
struct Requests {
    restart: bool,
    stop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Request {
    Restart,
    Stop,
}

impl Shared {
    fn request(&self, set: impl FnOnce(&mut Requests)) {
        set(&mut lock(&self.requests));
        self.wake.notify_all();
    }

    /// Sleep up to `timeout` (forever if `None`), returning early with a
    /// pending request. A stop wins over a restart; a restart is consumed.
    fn wait(&self, timeout: Option<Duration>) -> Option<Request> {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut requests = lock(&self.requests);
        loop {
            if requests.stop {
                return Some(Request::Stop);
            }
            if std::mem::take(&mut requests.restart) {
                return Some(Request::Restart);
            }
            requests = match deadline {
                None => self.wake.wait(requests).unwrap_or_else(|e| e.into_inner()),
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return None;
                    }
                    self.wake
                        .wait_timeout(requests, deadline - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
            };
        }
    }

    /// Whether a stop is pending (without consuming a pending restart).
    fn stop_requested(&self) -> bool {
        lock(&self.requests).stop
    }

    /// Update the info and report the new value (outside the lock).
    fn publish(&self, update: impl FnOnce(&mut EngineInfo)) {
        let snapshot = {
            let mut info = lock(&self.info);
            update(&mut info);
            info.clone()
        };
        (self.on_change)(snapshot);
    }
}

/// A launched engine process.
struct Engine {
    child: Child,
    port: u16,
    base_url: String,
    log: EngineLog,
}

/// Why an engine stopped being supervised.
enum End {
    /// A ready engine's process exited on its own.
    Exited,
    /// The engine could not be started; the error to report.
    Failed(String),
    /// The process exited before it was ready (for example, it lost the port to another
    /// process); retried once on a new port before it counts as Failed.
    ExitedEarly(String),
    Request(Request),
}

/// The supervisor's background thread: launches, watches and relaunches.
struct Worker {
    shared: Arc<Shared>,
    /// Weak, so that dropping the app's handle drops the job and kills the engine.
    supervisor: Weak<Supervisor>,
    spec: EngineSpec,
    data_dir: PathBuf,
    token: String,
    timeouts: Timeouts,
}

impl Worker {
    fn run(self) {
        let http = match reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(HEALTH_REQUEST_TIMEOUT)
            .build()
        {
            Ok(http) => http,
            Err(e) => {
                self.fail(format!("could not create the health-check client: {e}"));
                return;
            }
        };

        // When the engine last crashed and was restarted automatically.
        let mut auto_restarted_at: Option<Instant> = None;
        // The previous engine's port; a relaunch always gets a different one.
        let mut last_port: Option<u16> = None;
        // An exit before ready is retried once on a new port, then reported.
        let mut retried_early_exit = false;
        loop {
            let end = match self.launch(last_port) {
                Ok(mut engine) => {
                    last_port = Some(engine.port);
                    let end = self.supervise(&mut engine, &http);
                    self.kill(&mut engine);
                    let window = self.timeouts.restart_window;
                    let crashed_recently =
                        auto_restarted_at.is_some_and(|at| at.elapsed() < window);
                    match end {
                        // A shutdown can kill the engine just before `watch`
                        // sees the request: that is not a crash.
                        End::Exited if self.shared.stop_requested() => End::Request(Request::Stop),
                        End::Exited if crashed_recently => End::Failed(engine.log.fail(&format!(
                            "engine exited again within {} s; not restarting",
                            window.as_secs()
                        ))),
                        End::Exited => {
                            engine.log.note("engine exited unexpectedly; restarting it");
                            retried_early_exit = false;
                            auto_restarted_at = Some(Instant::now());
                            continue;
                        }
                        End::ExitedEarly(_) if self.shared.stop_requested() => End::Request(Request::Stop),
                        End::ExitedEarly(_) if !retried_early_exit => {
                            engine.log.note("engine exited before it was ready; trying once more on a new port");
                            retried_early_exit = true;
                            continue;
                        }
                        End::ExitedEarly(error) => End::Failed(error),
                        end => {
                            retried_early_exit = false;
                            end
                        }
                    }
                }
                Err(end) => end,
            };

            match end {
                End::Request(Request::Stop) => return,
                End::Request(Request::Restart) => auto_restarted_at = None,
                End::Failed(error) => {
                    self.fail(error);
                    // Stay failed until the user asks for a restart.
                    match self.shared.wait(None) {
                        Some(Request::Restart) => auto_restarted_at = None,
                        _ => return,
                    }
                }
                End::Exited | End::ExitedEarly(_) => unreachable!("handled above"),
            }
        }
    }

    /// Wait for a launched engine to become ready, then watch it.
    fn supervise(&self, engine: &mut Engine, http: &reqwest::blocking::Client) -> End {
        if let Err(end) = self.await_ready(engine, http) {
            return end;
        }
        self.shared.publish(|info| info.state = EngineState::Ready);
        self.watch(engine)
    }

    fn fail(&self, error: String) {
        self.shared.publish(|info| {
            info.state = EngineState::Failed;
            info.error = Some(error);
        });
    }

    /// Start a new engine process on a free port other than `previous_port`,
    /// inside a fresh job.
    fn launch(&self, previous_port: Option<u16>) -> Result<Engine, End> {
        if self.shared.stop_requested() {
            return Err(End::Request(Request::Stop));
        }
        let log = EngineLog::open(&self.spec.log_dir).map_err(End::Failed)?;
        let port = free_port_except(previous_port)
            .map_err(|e| End::Failed(log.fail(&format!("no free port: {e}"))))?;
        let base_url = format!("http://127.0.0.1:{port}");
        self.shared.publish(|info| {
            info.state = EngineState::Starting;
            info.base_url = base_url.clone();
            info.error = None;
            info.log_path = log.path.display().to_string();
        });

        let mut command = Command::new(&self.spec.python);
        command
            .args(&self.spec.args)
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--no-browser"])
            .envs(self.spec.env.iter().map(|(k, v)| (k, v)))
            .env("CELLQUANT_LAUNCH_TOKEN", &self.token)
            .env("CELLQUANT_DATA_DIR", &self.data_dir)
            .env("CELLQUANT_LOG_DIR", &self.spec.log_dir)
            .env("CELLPOSE_LOCAL_MODELS_PATH", models_path(&self.spec, &self.data_dir))
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null());
        if let Some(cwd) = &self.spec.cwd {
            command.current_dir(cwd);
        }
        let (stdout, stderr) = log.child_stdio().map_err(|e| End::Failed(log.fail(&e)))?;
        command.stdout(stdout).stderr(stderr);

        log.note(&format!("starting engine on 127.0.0.1:{port}: {}", describe(&command)));
        let Some(supervisor) = self.supervisor.upgrade() else {
            return Err(End::Request(Request::Stop));
        };
        let job = Job::create()
            .map_err(|e| End::Failed(log.fail(&format!("could not create a job object: {e}"))))?;
        let child = spawn_in_job(&mut command, &job).map_err(|e| End::Failed(log.fail(&e)))?;
        // The previous engine's job, if any, was emptied and closed by `kill`.
        *lock(&supervisor.job) = Some(job);
        Ok(Engine { child, port, base_url, log })
    }

    /// Poll `/api/health` until it answers 200, the process exits, or time runs out.
    fn await_ready(
        &self,
        engine: &mut Engine,
        http: &reqwest::blocking::Client,
    ) -> Result<(), End> {
        let deadline = Instant::now() + self.timeouts.ready;
        let health = format!("{}/api/health", engine.base_url);
        let check = format!("{}{LAUNCH_CHECK_PATH}", engine.base_url);
        loop {
            if let Some(request) = self.shared.wait(Some(Duration::ZERO)) {
                return Err(End::Request(request));
            }
            if let Ok(Some(status)) = engine.child.try_wait() {
                let message = format!("engine exited ({status}) before it was ready");
                return Err(End::ExitedEarly(engine.log.fail(&message)));
            }
            // Health is not gated, so a 200 alone may come from another session's engine that
            // took the port first; the listener must also prove it holds our token.
            if http.get(&health).send().is_ok_and(|r| r.status() == reqwest::StatusCode::OK)
                && holds_token(http, &check, &self.token)
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let message = format!(
                    "engine did not answer /api/health within {} s",
                    self.timeouts.ready.as_secs()
                );
                return Err(End::Failed(engine.log.fail(&message)));
            }
            if let Some(request) = self.shared.wait(Some(POLL_INTERVAL)) {
                return Err(End::Request(request));
            }
        }
    }

    /// Watch a ready engine until it exits or a request arrives.
    fn watch(&self, engine: &mut Engine) -> End {
        loop {
            if let Ok(Some(status)) = engine.child.try_wait() {
                engine.log.note(&format!("engine exited ({status})"));
                return End::Exited;
            }
            if let Some(request) = self.shared.wait(Some(POLL_INTERVAL)) {
                return End::Request(request);
            }
        }
    }

    /// Kill the engine and everything it spawned, and reap it.
    fn kill(&self, engine: &mut Engine) {
        // Without a supervisor its job is already closed, which kills the tree.
        if let Some(supervisor) = self.supervisor.upgrade() {
            supervisor.kill_engine_processes();
        }
        // Normally dead by now; this makes sure `wait` cannot hang.
        let _ = engine.child.kill();
        let _ = engine.child.wait();
    }
}

/// The engine's log file for one launch: its path and where this launch's
/// output starts, so failures report only this launch's lines.
struct EngineLog {
    path: PathBuf,
    start: u64,
}

impl EngineLog {
    fn open(log_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(log_dir)
            .map_err(|e| format!("could not create {}: {e}", log_dir.display()))?;
        let path = engine_log_path(log_dir);
        let file =
            Self::append(&path).map_err(|e| format!("could not open {}: {e}", path.display()))?;
        let start = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(EngineLog { path, start })
    }

    fn append(path: &Path) -> std::io::Result<File> {
        OpenOptions::new().create(true).append(true).open(path)
    }

    /// Handles the child writes its stdout and stderr to.
    fn child_stdio(&self) -> Result<(File, File), String> {
        let open = || {
            let out = Self::append(&self.path)?;
            let err = out.try_clone()?;
            Ok::<_, std::io::Error>((out, err))
        };
        open().map_err(|e| format!("could not open {}: {e}", self.path.display()))
    }

    /// Append a supervisor line. Never pass the token or the environment.
    fn note(&self, message: &str) {
        if let Ok(mut file) = Self::append(&self.path) {
            let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
            let _ = writeln!(file, "[{now}] [supervisor] {message}");
        }
    }

    /// Note a failure and return the error to report: this launch's last lines.
    fn fail(&self, message: &str) -> String {
        self.note(message);
        self.tail()
    }

    /// The last [`LOG_TAIL_LINES`] lines written since this launch began.
    fn tail(&self) -> String {
        let mut text = Vec::new();
        let read = File::open(&self.path).and_then(|mut file| {
            file.seek(SeekFrom::Start(self.start))?;
            file.read_to_end(&mut text)
        });
        if let Err(e) = read {
            return format!("could not read {}: {e}", self.path.display());
        }
        let text = String::from_utf8_lossy(&text);
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(LOG_TAIL_LINES)..].join("\n")
    }
}

/// True when the listener at `check` answers a fresh nonce with HMAC-SHA256(token, nonce).
/// Fails closed: any error, any status but 200, a missing or wrong proof all mean no.
fn holds_token(http: &reqwest::blocking::Client, check: &str, token: &str) -> bool {
    let nonce = new_token();
    let Ok(response) = http.get(format!("{check}?nonce={nonce}")).send() else {
        return false;
    };
    if response.status() != reqwest::StatusCode::OK {
        return false;
    }
    let Ok(body) = response.text() else {
        return false;
    };
    let proof = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.get("proof").and_then(|p| p.as_str()).map(str::to_owned));
    let expected = hex(&hmac_sha256(token.as_bytes(), nonce.as_bytes()));
    proof.is_some_and(|p| same_bytes(p.as_bytes(), expected.as_bytes()))
}

/// HMAC-SHA256 (RFC 2104).
fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    const BLOCK: usize = 64;
    let mut block = [0u8; BLOCK];
    if key.len() > BLOCK {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(block.map(|b| b ^ 0x36));
    inner.update(message);
    let inner = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(block.map(|b| b ^ 0x5c));
    outer.update(inner);
    let mut out = [0u8; 32];
    out.copy_from_slice(&outer.finalize());
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Comparison whose time does not depend on where the inputs differ.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// 32 random bytes as lowercase hex.
fn new_token() -> String {
    let bytes: [u8; 32] = rand::random();
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A loopback port nothing listens on right now, other than `previous`
/// (the OS could hand back the port a just-killed engine released).
fn free_port_except(previous: Option<u16>) -> std::io::Result<u16> {
    let mut port = free_port()?;
    for _ in 0..16 {
        if Some(port) != previous {
            break;
        }
        port = free_port()?;
    }
    Ok(port)
}

fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(listener.local_addr()?.port())
}

/// Program and arguments, for the log. Deliberately omits the environment.
fn describe(command: &Command) -> String {
    let mut parts: Vec<OsString> = vec![command.get_program().to_owned()];
    parts.extend(command.get_args().map(|a| a.to_owned()));
    parts.iter().map(|p| format!("\"{}\"", p.to_string_lossy())).collect::<Vec<_>>().join(" ")
}

/// Spawn `command` suspended, put it in `job`, then let it run, so that it
/// cannot start a worker process outside the job.
fn spawn_in_job(command: &mut Command, job: &Job) -> Result<Child, String> {
    let flags = CREATE_NO_WINDOW.0 | CREATE_SUSPENDED.0;
    let spawn = |command: &mut Command, flags: u32| {
        command.creation_flags(flags).spawn().map_err(|e| {
            format!("could not start {}: {e}", command.get_program().to_string_lossy())
        })
    };

    let mut child = spawn(command, flags)?;
    if let Err(nested) = job.assign(&child) {
        // Windows 8+ nests jobs, so this only fails when the job the app runs
        // in forbids it; leave that job instead (allowed only if it permits).
        let _ = child.kill();
        let _ = child.wait();
        child = spawn(command, flags | CREATE_BREAKAWAY_FROM_JOB.0)
            .map_err(|e| format!("could not put the engine in a job object ({nested}); {e}"))?;
        if let Err(e) = job.assign(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("could not put the engine in a job object: {e}"));
        }
    }
    if let Err(e) = resume_process(child.id()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("could not resume the engine process: {e}"));
    }
    Ok(child)
}

/// Resume every thread of a process created with `CREATE_SUSPENDED`.
fn resume_process(pid: u32) -> Result<(), String> {
    // SAFETY: plain Win32 calls; every handle opened here is closed here.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0).map_err(|e| e.to_string())?;
        let snapshot = OwnedHandle(snapshot);
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..Default::default()
        };
        let mut resumed = 0;
        let mut next = Thread32First(snapshot.0, &mut entry);
        while next.is_ok() {
            if entry.th32OwnerProcessID == pid {
                let thread = OpenThread(THREAD_SUSPEND_RESUME, false, entry.th32ThreadID)
                    .map_err(|e| e.to_string())?;
                let thread = OwnedHandle(thread);
                if ResumeThread(thread.0) == u32::MAX {
                    return Err(windows::core::Error::from_thread().to_string());
                }
                resumed += 1;
            }
            next = Thread32Next(snapshot.0, &mut entry);
        }
        if resumed == 0 {
            return Err(format!("process {pid} has no threads"));
        }
        Ok(())
    }
}

struct OwnedHandle(HANDLE);

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        // SAFETY: the handle is owned and closed exactly once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// A Job Object that kills its processes when its last handle closes.
struct Job(OwnedHandle);

// SAFETY: job handles may be used from any thread.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn create() -> windows::core::Result<Job> {
        // SAFETY: plain Win32 calls on a handle this function owns. The
        // default security attributes make the handle non-inheritable, so
        // the engine never holds the job open itself.
        unsafe {
            let job = Job(OwnedHandle(CreateJobObjectW(None, PCWSTR::null())?));
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job.handle(),
                JobObjectExtendedLimitInformation,
                &limits as *const _ as *const _,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )?;
            Ok(job)
        }
    }

    fn handle(&self) -> HANDLE {
        self.0 .0
    }

    fn assign(&self, child: &Child) -> windows::core::Result<()> {
        // SAFETY: both handles are valid for the duration of the call.
        unsafe { AssignProcessToJobObject(self.handle(), HANDLE(child.as_raw_handle())) }
    }

    fn terminate(&self) {
        // SAFETY: valid job handle.
        let _ = unsafe { TerminateJobObject(self.handle(), 1) };
    }

    fn active_processes(&self) -> u32 {
        let mut accounting = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
        // SAFETY: the buffer is the size the information class requires.
        let queried = unsafe {
            QueryInformationJobObject(
                Some(self.handle()),
                JobObjectBasicAccountingInformation,
                &mut accounting as *mut _ as *mut _,
                size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                None,
            )
        };
        if queried.is_ok() {
            accounting.ActiveProcesses
        } else {
            0
        }
    }
}

/// Lock a mutex, ignoring poisoning (a panicking callback must not wedge the supervisor).
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake installed layout: `<dir>\engine\python.exe`, plus `<dir>\models` if asked.
    fn installed_layout(name: &str, with_models: bool) -> PathBuf {
        let exe_dir =
            std::env::temp_dir().join(format!("cq resolve {name} {}", std::process::id()));
        let _ = fs::remove_dir_all(&exe_dir);
        fs::create_dir_all(exe_dir.join("engine")).unwrap();
        fs::write(exe_dir.join("engine").join("python.exe"), b"").unwrap();
        if with_models {
            fs::create_dir_all(exe_dir.join("models")).unwrap();
        }
        exe_dir
    }

    #[test]
    fn installed_engine_wins_and_runs_the_cli() {
        let exe_dir = installed_layout("cli", false);
        let spec = resolve_engine(&exe_dir).unwrap();
        fs::remove_dir_all(&exe_dir).unwrap();

        assert_eq!(spec.python, exe_dir.join("engine").join("python.exe"));
        assert_eq!(spec.args, ["-m", "cellquant.cli", "serve"]);
        assert_eq!(spec.cwd, Some(exe_dir.join("engine")));
        assert_eq!(spec.log_dir, engine_log_dir());
    }

    #[test]
    fn models_come_from_the_install_dir_when_it_has_them() {
        let exe_dir = installed_layout("models", true);
        let spec = resolve_engine(&exe_dir).unwrap();
        fs::remove_dir_all(&exe_dir).unwrap();

        let data_dir = Path::new(r"C:\ProgramData\CellQuant");
        assert_eq!(spec.models_dir, Some(exe_dir.join("models")));
        assert_eq!(models_path(&spec, data_dir), exe_dir.join("models"));
    }

    #[test]
    fn models_fall_back_to_the_data_dir_without_an_installed_models_dir() {
        let exe_dir = installed_layout("no models", false);
        let spec = resolve_engine(&exe_dir).unwrap();
        fs::remove_dir_all(&exe_dir).unwrap();

        let data_dir = Path::new(r"C:\ProgramData\CellQuant");
        assert_eq!(spec.models_dir, None);
        assert_eq!(models_path(&spec, data_dir), data_dir.join("models"));
    }

    #[test]
    fn log_dir_is_per_user_unless_overridden() {
        let local = Some(OsString::from(r"C:\Users\Saini Lab\AppData\Local"));
        assert_eq!(
            log_dir_from(None, local.clone()),
            PathBuf::from(r"C:\Users\Saini Lab\AppData\Local\CellQuant\logs")
        );
        assert_eq!(
            log_dir_from(Some(OsString::from(r"D:\cq logs")), local.clone()),
            PathBuf::from(r"D:\cq logs")
        );
        assert_eq!(
            log_dir_from(Some(OsString::new()), local),
            PathBuf::from(r"C:\Users\Saini Lab\AppData\Local\CellQuant\logs")
        );
    }

    #[test]
    fn log_file_is_named_by_day_only() {
        let day = chrono::Local::now().format("%Y%m%d").to_string();
        let path = engine_log_path(Path::new(r"C:\logs"));
        assert_eq!(path, PathBuf::from(format!(r"C:\logs\engine-{day}.log")));
    }

    #[test]
    fn free_port_avoids_the_previous_port() {
        let previous = free_port().unwrap();
        for _ in 0..20 {
            assert_ne!(free_port_except(Some(previous)).unwrap(), previous);
        }
    }

    #[test]
    fn hmac_sha256_matches_rfc_4231() {
        // Test case 2, and test case 6 (a key longer than one block).
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            hex(&hmac_sha256(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        assert!(same_bytes(b"ab", b"ab"));
        assert!(!same_bytes(b"ab", b"ac"));
        assert!(!same_bytes(b"ab", b"abc"));
    }

    #[test]
    fn token_is_fresh_64_hex() {
        let (a, b) = (new_token(), new_token());
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_ne!(a, b);
    }

    #[test]
    fn engine_info_serializes_for_the_frontend() {
        let info = EngineInfo {
            state: EngineState::Ready,
            base_url: "http://127.0.0.1:1".into(),
            token: "t".into(),
            error: None,
            log_path: "l".into(),
        };
        let json = serde_json::to_value(&info).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "state": "Ready", "base_url": "http://127.0.0.1:1", "token": "t",
                "error": null, "log_path": "l"
            })
        );
    }
}
