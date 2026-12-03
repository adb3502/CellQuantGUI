//! Every shell command (window, status, export) is registered in all three places Tauri
//! needs: the `lib.rs` invoke handler, the `build.rs` app manifest and the main window's
//! capability. A name missing from any of them fails at runtime with "not allowed".

fn source(rel: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn handler_list(lib_rs: &str) -> &str {
    let start = lib_rs.find("generate_handler![").expect("lib.rs has generate_handler![");
    let rest = &lib_rs[start..];
    &rest[..rest.find(']').expect("generate_handler! is closed")]
}

fn check(module: &str, names: &[&str]) {
    assert!(!names.is_empty());
    let lib_rs = source("src/lib.rs");
    let handlers = handler_list(&lib_rs);
    let build_rs = source("build.rs");
    let caps: serde_json::Value = serde_json::from_str(&source("capabilities/default.json")).unwrap();
    let permissions: Vec<&str> = caps["permissions"].as_array().unwrap().iter().filter_map(|p| p.as_str()).collect();
    for name in names {
        let handler = format!("{module}::{name}");
        assert!(
            handlers.split(|c: char| c == ',' || c.is_whitespace()).any(|h| h == handler),
            "{handler} missing from the lib.rs invoke handler"
        );
        assert!(build_rs.contains(&format!("\"{name}\"")), "{name} missing from build.rs");
        let permission = format!("allow-{}", name.replace('_', "-"));
        assert!(permissions.contains(&permission.as_str()), "{permission} missing from capabilities/default.json");
    }
}

#[test]
fn shell_commands_registered() {
    check("window", cellquant_desktop_lib::window::COMMANDS);
    check("status", cellquant_desktop_lib::status::COMMANDS);
    check("export", cellquant_desktop_lib::export::COMMANDS);
}
