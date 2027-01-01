use std::{fs, path::Path};

#[test]
fn every_indexed_test_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let index = fs::read_to_string(root.join("examples/VERIFICATION.md"))
        .expect("missing or unreadable examples/VERIFICATION.md");
    let mut count = 0;
    for row in index.lines().filter(|line| line.starts_with("| [")) {
        let mut cells = row.split('|').map(str::trim).skip(1);
        let link = cells.next().unwrap();
        let (_, path) = link.trim_end_matches(')').split_once("](").unwrap();
        let source = fs::read_to_string(root.join("examples").join(path))
            .unwrap_or_else(|err| panic!("{path}: {err}"));
        let names = cells.next().unwrap();
        if path.ends_with(".py") {
            assert_eq!(names, "`main`");
            assert!(source.contains("def main("), "{path}: missing main");
            continue;
        }
        let group_cases = source
            .split_once("group_restart_tests! {")
            .and_then(|(_, body)| body.split_once('}'))
            .map_or("", |(cases, _)| cases);
        for name in names.split(", ") {
            let name = name.trim_matches('`');
            let signature = format!("fn {name}(");
            let found = if name == "main" {
                source.lines().any(|line| line.starts_with(&signature))
            } else {
                count += 1;
                group_cases
                    .lines()
                    .any(|line| line.trim().strip_suffix(':') == Some(name))
                    || source.split("#[test]").skip(1).any(|body| {
                        body.lines()
                            .map(str::trim)
                            .find(|line| line.starts_with("fn "))
                            .is_some_and(|line| line.starts_with(&signature))
                    })
            };
            assert!(found, "{path}: missing {name}");
        }
    }
    assert!(count > 0, "no Rust tests indexed");
}
