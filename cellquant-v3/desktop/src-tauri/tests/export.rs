//! Exports: atomic writes, tokens and the debug-only test directory (Studio Panels Task 26).

use cellquant_desktop_lib::export::{safe_file_name, test_save_dir, write_atomically, ExportTokens, TEST_SAVE_DIR_ENV};
use std::path::PathBuf;

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cq export {name} {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn parts(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".cq-part"))
        .collect()
}

#[test]
fn write_replaces_an_existing_file_only_on_success() {
    let dir = temp("replace");
    let file = dir.join("my data_results.csv");
    std::fs::write(&file, b"old").unwrap();
    write_atomically(&file, b"new,bytes\n1,2\n").unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), b"new,bytes\n1,2\n");
    assert!(parts(&dir).is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn write_failure_leaves_no_part_and_keeps_existing() {
    let dir = temp("fail");
    // The target is a directory: the rename over it fails.
    let target = dir.join("results.csv");
    std::fs::create_dir(&target).unwrap();
    assert!(write_atomically(&target, b"x").is_err());
    assert!(target.is_dir());
    assert!(parts(&dir).is_empty(), "no .cq-part left behind");

    // The target is open without delete sharing (as Excel holds it): it stays as it was.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let file = dir.join("open in excel.csv");
        std::fs::write(&file, b"kept").unwrap();
        let holder = std::fs::OpenOptions::new().read(true).share_mode(1 /* FILE_SHARE_READ */).open(&file).unwrap();
        assert!(write_atomically(&file, b"replaced").is_err());
        drop(holder);
        assert_eq!(std::fs::read(&file).unwrap(), b"kept");
        assert!(parts(&dir).is_empty());
    }
    // A parent that does not exist: nothing is created.
    assert!(write_atomically(&dir.join("missing dir").join("a.csv"), b"x").is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn token_is_unknown_after_restart_and_reveal_refuses_unwritten_tokens() {
    let run = ExportTokens::default();
    let token = run.insert(PathBuf::from(r"C:\Saini Lab\a.csv"));
    assert_eq!(run.written_path(token).unwrap_err(), "Nothing has been saved there yet");
    run.mark_written(token);
    assert_eq!(run.written_path(token).unwrap(), PathBuf::from(r"C:\Saini Lab\a.csv"));
    let restarted = ExportTokens::default();
    assert!(restarted.path(token).is_none());
    assert_eq!(restarted.written_path(token).unwrap_err(), "Unknown export");
    assert_ne!(run.insert(PathBuf::from("b")), token, "tokens are never reused within a run");
}

#[test]
fn test_save_dir_is_ignored_in_release() {
    std::env::set_var(TEST_SAVE_DIR_ENV, r"C:\Temp\saved files");
    assert_eq!(test_save_dir(false), None);
    assert_eq!(test_save_dir(true), Some(PathBuf::from(r"C:\Temp\saved files")));
    std::env::remove_var(TEST_SAVE_DIR_ENV);
    assert_eq!(test_save_dir(true), None);
}

#[test]
fn suggested_names_become_safe_file_names() {
    assert_eq!(safe_file_name("my data_results.csv"), "my data_results.csv");
    assert_eq!(safe_file_name(r"a/b\c:d*?.csv"), "a_b_c_d__.csv");
    assert_eq!(safe_file_name("  . "), "export");
}
