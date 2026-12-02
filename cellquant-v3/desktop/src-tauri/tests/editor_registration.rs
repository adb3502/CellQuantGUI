//! Every editor command must be registered in all three places Tauri needs:
//! the `lib.rs` invoke handler, the `build.rs` app manifest and the main
//! window's capability. A name missing from any of them makes the command
//! fail at runtime with "not allowed" or "command not found".

use cellquant_desktop_lib::editor::COMMANDS;

fn source(rel: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The text between `generate_handler![` and the closing `]`.
fn handler_list(lib_rs: &str) -> &str {
    let start = lib_rs.find("generate_handler![").expect("lib.rs has generate_handler![");
    let rest = &lib_rs[start..];
    &rest[..rest.find(']').expect("generate_handler! is closed")]
}

#[test]
fn all_editor_commands_registered() {
    assert!(!COMMANDS.is_empty());
    let lib_rs = source("src/lib.rs");
    let handlers = handler_list(&lib_rs);
    let build_rs = source("build.rs");
    let caps: serde_json::Value =
        serde_json::from_str(&source("capabilities/default.json")).expect("valid capability file");
    let permissions: Vec<&str> = caps["permissions"]
        .as_array()
        .expect("permissions list")
        .iter()
        .filter_map(|p| p.as_str())
        .collect();

    for name in COMMANDS {
        assert!(name.starts_with("editor_"), "{name} is not an editor command");
        let handler = format!("editor::{name}");
        assert!(
            handlers.split(|c: char| c == ',' || c.is_whitespace()).any(|h| h == handler),
            "{handler} missing from the lib.rs invoke handler"
        );
        assert!(build_rs.contains(&format!("\"{name}\"")), "{name} missing from build.rs");
        let permission = format!("allow-{}", name.replace('_', "-"));
        assert!(permissions.contains(&permission.as_str()), "{permission} missing from capabilities/default.json");
    }
}
