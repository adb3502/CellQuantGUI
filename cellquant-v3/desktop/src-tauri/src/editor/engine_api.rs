//! The editor's calls to the Python engine.
//!
//! Every mask, journal, RoiSet, pyramid and staged-directory path the editor
//! uses comes from the engine's `prepare` answer, fetched here; the webview
//! never supplies one.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{EditorError, MaskKind, OpenRequest};
use crate::engine::{EngineInfo, EngineState};

/// The engine operations the editor needs. Tests substitute a fake.
pub trait EngineApi: Send + Sync {
    /// `GET /api/v1/editor/{session_id}/prepare`.
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError>;
}

/// The mask file's identity when `prepare` answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    pub size: u64,
    pub mtime_ns: i64,
}

/// One displayed channel: its pyramid in the per-user cache.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedChannel {
    pub name: String,
    pub source_path: PathBuf,
    /// `"u16"` or `"f32"`.
    pub dtype: String,
    pub pyramid_dir: PathBuf,
    pub levels: u8,
    pub display_min: f64,
    pub display_max: f64,
    /// Finite min and max of the level-0 plane (0 and 1 when none is finite).
    pub plane_min: f64,
    pub plane_max: f64,
}

/// Mirror of the engine's `PrepareResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prepared {
    pub width: u32,
    pub height: u32,
    pub kind: MaskKind,
    pub editable: bool,
    pub view_only_reason: Option<String>,
    pub available_kinds: Vec<String>,
    pub login: String,
    pub mask_path: PathBuf,
    pub mask_exists: bool,
    pub mask_fingerprint: Option<Fingerprint>,
    pub journal_path: Option<PathBuf>,
    pub roiset_path: Option<PathBuf>,
    pub fiji_image_path: Option<PathBuf>,
    pub staged_dir: PathBuf,
    pub channels: Vec<PreparedChannel>,
}

/// How long one engine request may take (a first `prepare` builds pyramids).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// The engine over HTTP, at whatever address and token the supervisor
/// currently reports (both change when the engine restarts).
pub struct HttpEngine {
    info: Arc<dyn Fn() -> EngineInfo + Send + Sync>,
    http: reqwest::blocking::Client,
}

impl HttpEngine {
    pub fn new(info: Arc<dyn Fn() -> EngineInfo + Send + Sync>) -> HttpEngine {
        let http = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .expect("build the editor's HTTP client");
        HttpEngine { info, http }
    }

    /// `GET <base>/api/v1/<segments...>?<query>` with the launch token.
    fn get(&self, segments: &[&str], query: &[(&str, &str)]) -> Result<Vec<u8>, EditorError> {
        let info = (self.info)();
        if info.state != EngineState::Ready || info.base_url.is_empty() {
            return Err(EditorError::EngineUnavailable("the engine is not running".into()));
        }
        let mut url = reqwest::Url::parse(&info.base_url)
            .map_err(|e| EditorError::EngineUnavailable(format!("bad engine address: {e}")))?;
        url.path_segments_mut()
            .map_err(|_| EditorError::EngineUnavailable("bad engine address".into()))?
            .pop_if_empty()
            .extend(["api", "v1"])
            .extend(segments);
        url.query_pairs_mut().extend_pairs(query);
        let response = self
            .http
            .get(url)
            .header("X-CellQuant-Launch", &info.token)
            .send()
            .map_err(|e| EditorError::EngineUnavailable(format!("the engine did not answer: {e}")))?;
        let status = response.status().as_u16();
        let body = response
            .bytes()
            .map_err(|e| EditorError::EngineUnavailable(format!("the engine's answer was cut off: {e}")))?;
        if (200..300).contains(&status) {
            return Ok(body.to_vec());
        }
        Err(status_error(status, &body))
    }
}

/// Map an engine error answer to the editor's error kinds.
fn status_error(status: u16, body: &[u8]) -> EditorError {
    let detail = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("detail").and_then(|d| d.as_str()).map(str::to_string))
        .unwrap_or_else(|| format!("the engine answered {status}"));
    match status {
        404 => EditorError::NotFound(detail),
        409 => EditorError::Conflict(detail),
        423 => EditorError::ReadOnly(detail),
        // Unauthorised (a stale token mid-restart) or an engine fault: worth retrying.
        401 | 403 | 500..=599 => EditorError::EngineUnavailable(detail),
        _ => EditorError::Invalid(detail),
    }
}

impl EngineApi for HttpEngine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        let body = self.get(
            &["editor", &req.session_id, "prepare"],
            &[("condition", &req.condition), ("base_name", &req.base_name), ("kind", req.kind.as_str())],
        )?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected prepare answer: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Answer one HTTP request with `status` and `body`; return the request text.
    fn serve_once(status: u16, body: &'static str) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 4096];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buf).unwrap();
                request.extend(&buf[..n]);
            }
            let reply = format!(
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
            String::from_utf8_lossy(&request).into_owned()
        });
        (base, thread)
    }

    fn engine_at(base: String) -> HttpEngine {
        HttpEngine::new(Arc::new(move || EngineInfo {
            state: EngineState::Ready,
            base_url: base.clone(),
            token: "tok 1".into(),
            error: None,
            log_path: String::new(),
        }))
    }

    fn req() -> OpenRequest {
        OpenRequest {
            session_id: "s/1".into(),
            condition: "cond A".into(),
            base_name: "img&1".into(),
            kind: MaskKind::Nuclear,
            preview: false,
        }
    }

    #[test]
    fn prepare_sends_token_and_encoded_query_and_parses_the_answer() {
        let body = r#"{"width":300,"height":200,"kind":"nuclear","editable":true,"view_only_reason":null,
            "available_kinds":["cell","nuclear"],"login":"bob","mask_path":"C:\\p q\\A1_nuclear_masks.npy",
            "mask_exists":true,"mask_fingerprint":{"size":10,"mtime_ns":-5},"journal_path":null,
            "roiset_path":null,"fiji_image_path":null,"staged_dir":"C:\\cache\\editor-staged",
            "channels":[{"name":"DAPI","source_path":"C:\\d.tif","dtype":"u16","pyramid_dir":"C:\\c\\k",
            "levels":2,"display_min":1.0,"display_max":9.5,"plane_min":-0.5,"plane_max":12.0}]}"#;
        let (base, server) = serve_once(200, body);
        let prepared = engine_at(base).prepare(&req()).unwrap();
        let request = server.join().unwrap();
        let first_line = request.lines().next().unwrap();
        assert_eq!(
            first_line,
            "GET /api/v1/editor/s%2F1/prepare?condition=cond+A&base_name=img%261&kind=nuclear HTTP/1.1"
        );
        assert!(request.to_ascii_lowercase().contains("x-cellquant-launch: tok 1"), "{request}");
        assert_eq!(prepared.kind, MaskKind::Nuclear);
        assert_eq!(prepared.mask_fingerprint, Some(Fingerprint { size: 10, mtime_ns: -5 }));
        assert_eq!(prepared.channels[0].levels, 2);
        assert_eq!((prepared.channels[0].plane_min, prepared.channels[0].plane_max), (-0.5, 12.0));
    }

    #[test]
    fn engine_statuses_map_to_editor_errors() {
        for (status, expected) in [
            (404, EditorError::NotFound("gone".into())),
            (409, EditorError::Conflict("gone".into())),
            (423, EditorError::ReadOnly("gone".into())),
            (422, EditorError::Invalid("gone".into())),
            (500, EditorError::EngineUnavailable("gone".into())),
        ] {
            let (base, server) = serve_once(status, r#"{"detail":"gone"}"#);
            assert_eq!(engine_at(base).prepare(&req()).err(), Some(expected), "{status}");
            server.join().unwrap();
        }
    }

    #[test]
    fn unreachable_or_stopped_engine_is_unavailable() {
        // Nothing listens on a port that was just released.
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let err = engine_at(format!("http://127.0.0.1:{port}")).prepare(&req()).err();
        assert!(matches!(err, Some(EditorError::EngineUnavailable(_))), "{err:?}");

        let starting = HttpEngine::new(Arc::new(|| EngineInfo {
            state: EngineState::Starting,
            base_url: String::new(),
            token: String::new(),
            error: None,
            log_path: String::new(),
        }));
        assert!(matches!(starting.prepare(&req()), Err(EditorError::EngineUnavailable(_))));
    }
}
