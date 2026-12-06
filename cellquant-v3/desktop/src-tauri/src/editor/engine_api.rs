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

    /// `POST /api/v1/editor/{session_id}/commit`: replace the mask with the
    /// temp file the editor wrote beside it. `ReadOnly` (423) for a read-only
    /// session, `Conflict` (409) when the mask is not `base_fingerprint` any
    /// more (unless `force`), `Invalid` (400) for a tracked mask or a temp
    /// file that is not the editor's.
    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError>;

    /// `POST /api/v1/editor/{session_id}/op`: run a Mask-menu operation on the
    /// committed mask. The answer names a file in the per-user staged folder
    /// holding the whole mask after the operation; the caller validates it
    /// ([`super::check_staged`]) and deletes it. `Conflict` (409) when the mask
    /// is not `fingerprint` any more, `ReadOnly` (423), `NotFound` (404) when
    /// there is no mask. Slow on a large image; the request may take minutes.
    fn op(&self, _req: &OpRequest) -> Result<Staged, EditorError> {
        Err(EditorError::Invalid("this engine runs no menu operations".into()))
    }

    /// `POST /api/v1/editor/{session_id}/import-rois`: read an ImageJ `.roi`
    /// or RoiSet `.zip`, combine it with the committed mask and stage the
    /// whole result, exactly as [`EngineApi::op`] does. `Invalid` (400) for a
    /// missing, unreadable or empty ROI file, `Conflict` (409), `ReadOnly` (423).
    fn import_rois(&self, _req: &ImportRequest) -> Result<StagedImport, EditorError> {
        Err(EditorError::Invalid("this engine imports no ROIs".into()))
    }

    /// `POST /api/v1/editor/{session_id}/roiset`: write the RoiSet beside the
    /// committed mask (a no-op when the one on disk is current).
    fn roiset(&self, _req: &RoisetRequest) -> Result<RoisetReport, EditorError> {
        Err(EditorError::Invalid("this engine writes no RoiSets".into()))
    }

    /// `GET /api/v1/editor/pyramids/progress?dirs=...`: how far the builds of
    /// these pyramid folders (named by `prepare`) are, one answer per folder.
    fn pyramid_progress(&self, _dirs: &[PathBuf]) -> Result<Vec<PyramidProgress>, EditorError> {
        Err(EditorError::Invalid("this engine reports no pyramid builds".into()))
    }

    /// `POST /api/v1/editor/pyramids/cancel`: stop building these pyramid
    /// folders (their image was closed). Whole levels stay for the next open.
    fn cancel_pyramids(&self, _dirs: &[PathBuf]) -> Result<(), EditorError> {
        Ok(())
    }
}

/// How far the engine's build of one pyramid folder is.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PyramidProgress {
    pub dir: PathBuf,
    /// The finest level written (none yet: `None`).
    pub ready_from: Option<u8>,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub complete: bool,
    /// Not complete and no build running (cancelled, or never started here).
    pub cancelled: bool,
    pub error: Option<String>,
}

/// What an ROI import asks the engine (the body, plus the session in the path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImportRequest {
    #[serde(skip)]
    pub session_id: String,
    pub condition: String,
    pub base_name: String,
    pub kind: MaskKind,
    /// The `.roi` or `.zip` the person chose.
    pub path: PathBuf,
    /// `"replace"` or `"add"`.
    pub mode: String,
    /// The mask file the store is reading (the import is combined with exactly that file);
    /// `None`: there is none yet, and the import starts from an empty mask of this size.
    pub fingerprint: Option<Fingerprint>,
    pub width: u32,
    pub height: u32,
    /// A preview: the engine plans the import and answers its summary; nothing is staged.
    #[serde(default)]
    pub dry_run: bool,
    /// The ROI file's SHA-256 from the preview the person confirmed (the engine
    /// refuses a file that changed since).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expect_sha256: Option<String>,
}

/// The engine's answer to an ROI import (or its preview): what it does to the
/// mask. Counts are exact; the lists hold their first entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct StagedImport {
    /// The whole mask after the import, a `<uuid>.npy` in the staged folder;
    /// `None` for a preview.
    #[serde(skip_serializing)]
    pub staged_path: Option<PathBuf>,
    /// SHA-256 of the ROI file the plan was made from.
    pub source_sha256: String,
    /// ROIs that will be in the mask.
    pub n_rois: u32,
    /// `Cell_<id>` ROIs exactly as CellQuant wrote them: those cells stay as they are.
    pub n_unchanged: u32,
    pub unchanged: Vec<String>,
    /// `Cell_<id>` ROIs of cells in the mask drawn differently: redrawn under their id.
    pub n_changed: u32,
    pub changed: Vec<String>,
    /// Every other ROI: a new cell.
    pub n_new: u32,
    pub new: Vec<String>,
    /// Cells of the mask with no ROI in the file (Replace): taken out.
    pub n_removed: u32,
    pub removed: Vec<u64>,
    /// Cells of the mask that give up pixels (removed ones included).
    pub n_losing: u32,
    pub losing: Vec<u64>,
    /// `"<ROI name>: <why it was left out>"`.
    pub n_skipped: u32,
    pub skipped: Vec<String>,
    /// ROIs left out because they belong to another slice, channel or frame of a stack.
    pub off_plane: u32,
    /// ROIs cut at the image's edge.
    pub clipped: Vec<String>,
    /// New ROIs that cover pixels of existing cells.
    pub overlapped: u32,
    /// Of the changed cells, how many end up different from the current mask.
    pub changed_differ: u32,
    /// Where the ROI file came from, as far as the image's RoiSet sidecar
    /// tells: `"current"` (written from this very mask), `"earlier"`
    /// (CellQuant's own RoiSet of an earlier version of the mask) or
    /// `"unknown"` (empty from an older engine).
    pub sidecar: String,
}

/// What a RoiSet write asks the engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RoisetRequest {
    #[serde(skip)]
    pub session_id: String,
    pub condition: String,
    pub base_name: String,
    pub kind: MaskKind,
    pub auto: bool,
}

/// The engine's answer to a RoiSet write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoisetReport {
    pub n_cells: u32,
    pub lossy_ids: Vec<u64>,
    pub reused: u32,
    pub written: bool,
    pub roiset_path: PathBuf,
}

/// What a menu operation asks the engine (the body, plus the session in the path).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OpRequest {
    #[serde(skip)]
    pub session_id: String,
    pub condition: String,
    pub base_name: String,
    pub kind: MaskKind,
    pub op: super::MenuOpKind,
    /// The cells to act on; empty: every cell.
    pub cell_ids: Vec<u32>,
    pub iterations: u32,
    pub sigma: f64,
    pub max_hole_size: Option<u32>,
    pub min_size: u32,
    /// The mask file the store is reading (the engine runs the op on exactly that file).
    pub fingerprint: Fingerprint,
}

/// The engine's answer to a menu operation.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Staged {
    /// The whole mask after the operation, a `<uuid>.npy` in the staged folder.
    pub staged_path: PathBuf,
}

/// What a commit asks the engine (the body, plus the session in the path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CommitRequest {
    #[serde(skip)]
    pub session_id: String,
    pub condition: String,
    pub base_name: String,
    pub kind: MaskKind,
    /// `.<mask file name>.cq-<pid>-<16 hex>.tmp`, in the mask's own folder.
    pub tmp_name: String,
    /// The mask file the store was reading; `None` when there was none.
    pub base_fingerprint: Option<Fingerprint>,
    /// Replace the mask even if it changed since (the person chose to keep their edits).
    pub force: bool,
}

/// The engine's answer to a successful commit.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Committed {
    /// The mask file now on disk: the store's new base.
    pub fingerprint: Fingerprint,
    pub n_cells: u32,
    /// When it was saved (ISO 8601, UTC).
    pub saved_at: String,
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
    /// The finest pyramid level already written (0: complete). An older
    /// engine does not send it: its pyramids are always complete.
    #[serde(default)]
    pub ready_from: u8,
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
/// How long a menu operation may take: a whole-image operation on a very
/// large mask runs for minutes.
const OP_TIMEOUT: Duration = Duration::from_secs(30 * 60);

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
        self.send(segments, |http, mut url| {
            url.query_pairs_mut().extend_pairs(query);
            http.get(url)
        })
    }

    /// `POST <base>/api/v1/<segments...>` with a JSON body and the launch token.
    fn post(&self, segments: &[&str], body: &impl Serialize) -> Result<Vec<u8>, EditorError> {
        self.post_within(segments, body, REQUEST_TIMEOUT)
    }

    /// [`Self::post`] with its own time limit.
    fn post_within(&self, segments: &[&str], body: &impl Serialize, timeout: Duration) -> Result<Vec<u8>, EditorError> {
        let json = serde_json::to_vec(body).map_err(|e| EditorError::Invalid(format!("cannot encode the request: {e}")))?;
        self.send(segments, |http, url| {
            http.post(url).timeout(timeout).header("content-type", "application/json").body(json)
        })
    }

    fn send(
        &self,
        segments: &[&str],
        build: impl FnOnce(&reqwest::blocking::Client, reqwest::Url) -> reqwest::blocking::RequestBuilder,
    ) -> Result<Vec<u8>, EditorError> {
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
        let response = build(&self.http, url)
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

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        let body = self.post(&["editor", &req.session_id, "commit"], req)?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected commit answer: {e}")))
    }

    fn op(&self, req: &OpRequest) -> Result<Staged, EditorError> {
        let body = self.post_within(&["editor", &req.session_id, "op"], req, OP_TIMEOUT)?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected op answer: {e}")))
    }

    fn import_rois(&self, req: &ImportRequest) -> Result<StagedImport, EditorError> {
        let body = self.post_within(&["editor", &req.session_id, "import-rois"], req, OP_TIMEOUT)?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected import answer: {e}")))
    }

    fn roiset(&self, req: &RoisetRequest) -> Result<RoisetReport, EditorError> {
        let body = self.post_within(&["editor", &req.session_id, "roiset"], req, OP_TIMEOUT)?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected RoiSet answer: {e}")))
    }

    fn pyramid_progress(&self, dirs: &[PathBuf]) -> Result<Vec<PyramidProgress>, EditorError> {
        let names: Vec<String> = dirs.iter().map(|d| d.to_string_lossy().into_owned()).collect();
        let query: Vec<(&str, &str)> = names.iter().map(|d| ("dirs", d.as_str())).collect();
        let body = self.get(&["editor", "pyramids", "progress"], &query)?;
        serde_json::from_slice(&body).map_err(|e| EditorError::Invalid(format!("unexpected progress answer: {e}")))
    }

    fn cancel_pyramids(&self, dirs: &[PathBuf]) -> Result<(), EditorError> {
        self.post(&["editor", "pyramids", "cancel"], &serde_json::json!({ "dirs": dirs })).map(drop)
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
            // Then the body, if the request has one.
            let head_end = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
            let head = String::from_utf8_lossy(&request[..head_end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .map_or(0, |v| v.trim().parse::<usize>().unwrap());
            while request.len() < head_end + length {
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
    fn commit_posts_the_body_with_the_token_and_parses_the_answer() {
        let answer = r#"{"fingerprint":{"size":120,"mtime_ns":1700000000000000001},"n_cells":2,"saved_at":"2026-12-02T10:00:00+00:00"}"#;
        let (base, server) = serve_once(200, answer);
        let committed = engine_at(base)
            .commit(&CommitRequest {
                session_id: "s/1".into(),
                condition: "cond A".into(),
                base_name: "img&1".into(),
                kind: MaskKind::Cell,
                tmp_name: ".img&1_masks.npy.cq-7-0123456789abcdef.tmp".into(),
                base_fingerprint: Some(Fingerprint { size: 10, mtime_ns: -5 }),
                force: false,
            })
            .unwrap();
        let request = server.join().unwrap();
        assert_eq!(request.lines().next().unwrap(), "POST /api/v1/editor/s%2F1/commit HTTP/1.1");
        assert!(request.to_ascii_lowercase().contains("x-cellquant-launch: tok 1"), "{request}");
        assert!(request.to_ascii_lowercase().contains("content-type: application/json"), "{request}");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            serde_json::json!({"condition": "cond A", "base_name": "img&1", "kind": "cell",
                "tmp_name": ".img&1_masks.npy.cq-7-0123456789abcdef.tmp", "base_fingerprint": {"size": 10, "mtime_ns": -5}, "force": false})
        );
        assert_eq!(committed.fingerprint, Fingerprint { size: 120, mtime_ns: 1_700_000_000_000_000_001 });
        assert_eq!((committed.n_cells, committed.saved_at.as_str()), (2, "2026-12-02T10:00:00+00:00"));
    }

    #[test]
    fn op_posts_the_request_with_the_token_and_parses_the_staged_path() {
        let (base, server) = serve_once(200, r#"{"staged_path":"C:\\cache\\editor-staged\\0123456789abcdef0123456789abcdef.npy"}"#);
        let staged = engine_at(base)
            .op(&OpRequest {
                session_id: "s/1".into(),
                condition: "cond A".into(),
                base_name: "img&1".into(),
                kind: MaskKind::Nuclear,
                op: super::super::MenuOpKind::FillHoles,
                cell_ids: vec![2, 5],
                iterations: 1,
                sigma: 1.5,
                max_hole_size: Some(9),
                min_size: 50,
                fingerprint: Fingerprint { size: 10, mtime_ns: -5 },
            })
            .unwrap();
        let request = server.join().unwrap();
        assert_eq!(request.lines().next().unwrap(), "POST /api/v1/editor/s%2F1/op HTTP/1.1");
        assert!(request.to_ascii_lowercase().contains("x-cellquant-launch: tok 1"), "{request}");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            serde_json::json!({"condition": "cond A", "base_name": "img&1", "kind": "nuclear", "op": "fill_holes",
                "cell_ids": [2, 5], "iterations": 1, "sigma": 1.5, "max_hole_size": 9, "min_size": 50,
                "fingerprint": {"size": 10, "mtime_ns": -5}})
        );
        assert_eq!(staged.staged_path, PathBuf::from(r"C:\cache\editor-staged\0123456789abcdef0123456789abcdef.npy"));
    }

    #[test]
    fn import_rois_and_roiset_post_their_bodies_and_parse_the_answers() {
        let (base, server) = serve_once(200, r#"{"staged_path":"C:\\s\\0123456789abcdef0123456789abcdef.npy","n_rois":3,
            "source_sha256":"ab","n_new":3,"new":["a","b","c"],"n_skipped":1,
            "skipped":["l: a straight line, not an area"],"clipped":[],"overlapped":1}"#);
        let staged = engine_at(base)
            .import_rois(&ImportRequest {
                session_id: "s/1".into(),
                condition: "cond A".into(),
                base_name: "img&1".into(),
                kind: MaskKind::Cell,
                path: PathBuf::from(r"C:\Saini Lab\RoiSet.zip"),
                mode: "add".into(),
                fingerprint: Some(Fingerprint { size: 10, mtime_ns: -5 }),
                width: 300,
                height: 200,
                dry_run: false,
                expect_sha256: Some("ab".into()),
            })
            .unwrap();
        let request = server.join().unwrap();
        assert_eq!(request.lines().next().unwrap(), "POST /api/v1/editor/s%2F1/import-rois HTTP/1.1");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            serde_json::json!({"condition": "cond A", "base_name": "img&1", "kind": "cell",
                "path": "C:\\Saini Lab\\RoiSet.zip", "mode": "add", "fingerprint": {"size": 10, "mtime_ns": -5},
                "width": 300, "height": 200, "dry_run": false, "expect_sha256": "ab"})
        );
        assert_eq!((staged.n_rois, staged.overlapped, staged.skipped.len(), staged.n_new), (3, 1, 1, 3));
        assert!(staged.staged_path.is_some());

        let (base, server) = serve_once(200, r#"{"n_cells":4,"lossy_ids":[2],"reused":3,"written":true,"roiset_path":"C:\\o\\A1_RoiSet.zip"}"#);
        let report = engine_at(base)
            .roiset(&RoisetRequest { session_id: "s/1".into(), condition: "c".into(), base_name: "b".into(), kind: MaskKind::Video, auto: true })
            .unwrap();
        let request = server.join().unwrap();
        assert_eq!(request.lines().next().unwrap(), "POST /api/v1/editor/s%2F1/roiset HTTP/1.1");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            serde_json::json!({"condition": "c", "base_name": "b", "kind": "video", "auto": true})
        );
        assert_eq!((report.n_cells, report.lossy_ids.clone(), report.written), (4, vec![2], true));
    }

    #[test]
    fn pyramid_progress_and_cancel_name_every_folder() {
        let (base, server) = serve_once(200, r#"[{"dir":"a","ready_from":2,"done_bytes":5,"total_bytes":9,
            "complete":false,"cancelled":false,"error":null},{"dir":"d","ready_from":null,"done_bytes":0,
            "total_bytes":0,"complete":false,"cancelled":true,"error":null}]"#);
        let dirs = [PathBuf::from(r"C:\c\a b"), PathBuf::from(r"C:\c\d")];
        let got = engine_at(base).pyramid_progress(&dirs).unwrap();
        let request = server.join().unwrap();
        assert_eq!(
            request.lines().next().unwrap(),
            "GET /api/v1/editor/pyramids/progress?dirs=C%3A%5Cc%5Ca+b&dirs=C%3A%5Cc%5Cd HTTP/1.1"
        );
        assert_eq!((got[0].ready_from, got[0].done_bytes, got[1].ready_from, got[1].cancelled), (Some(2), 5, None, true));

        let (base, server) = serve_once(200, r#"{"cancelled":2}"#);
        engine_at(base).cancel_pyramids(&dirs).unwrap();
        let request = server.join().unwrap();
        assert_eq!(request.lines().next().unwrap(), "POST /api/v1/editor/pyramids/cancel HTTP/1.1");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(serde_json::from_str::<serde_json::Value>(body).unwrap(), serde_json::json!({"dirs": [r"C:\c\a b", r"C:\c\d"]}));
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
