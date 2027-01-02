//! `cache dir` and `cache clear` (D13).

use std::path::Path;
use std::{fs, io};

use sstem_runtime::Cache;

use crate::contract::{CacheAction, CacheReport, ErrorInfo, ErrorKind, Status};

pub fn dir(cache: &Cache) -> CacheReport {
    CacheReport {
        status: Status::Ok,
        action: CacheAction::Dir,
        root: display(cache.root()),
        bytes_freed: None,
        failed_paths: Vec::new(),
        error: None,
    }
}

/// Deletes what Stem puts under the root and nothing else. A part another run holds is left whole and listed, and so is
/// anything else that could not be deleted.
pub fn clear(cache: &Cache) -> CacheReport {
    // A missing root has nothing to delete. One that cannot be read would pass for that.
    if let Err(e) = fs::read_dir(cache.root())
        && e.kind() != io::ErrorKind::NotFound
    {
        let message = format!("cannot read {}: {e}", cache.root().display());
        let error = ErrorInfo::new(ErrorKind::Internal, message);
        return cleared_report(cache, 0, Vec::new(), Some(error));
    }
    let cleared = cache.clear_parts();
    let failed_paths: Vec<String> = cleared
        .kept
        .iter()
        .map(|part| display(&part.dir(cache)))
        .chain(cleared.failed.iter().map(|path| display(path)))
        .collect();
    let error = (!failed_paths.is_empty()).then(|| {
        ErrorInfo::new(
            ErrorKind::InUse,
            format!(
                "{} path(s) could not be deleted; another run may hold them",
                failed_paths.len()
            ),
        )
    });
    cleared_report(cache, cleared.bytes_freed, failed_paths, error)
}

fn cleared_report(
    cache: &Cache,
    bytes_freed: u64,
    failed_paths: Vec<String>,
    error: Option<ErrorInfo>,
) -> CacheReport {
    CacheReport {
        status: if error.is_some() {
            Status::Failed
        } else {
            Status::Ok
        },
        action: CacheAction::Clear,
        root: display(cache.root()),
        bytes_freed: Some(bytes_freed),
        failed_paths,
        error,
    }
}

fn display(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use sstem_runtime::hidden_command;

    use super::*;

    /// uv links its managed Python with a junction on Windows and a symlink elsewhere.
    fn link_dir(target: &Path, link: &Path) {
        #[cfg(windows)]
        let made = hidden_command("cmd")
            .args(["/c", "mklink", "/J"])
            .args([link, target])
            .output()
            .unwrap()
            .status
            .success();
        #[cfg(unix)]
        let made = std::os::unix::fs::symlink(target, link).is_ok();
        assert!(made, "cannot link {}", link.display());
    }

    #[test]
    fn clear_removes_directory_links_without_following_them() {
        let temp = tempfile::tempdir().unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("kept"), "x").unwrap();
        let root = temp.path().join("cache");
        fs::create_dir_all(root.join("tools")).unwrap();
        link_dir(&outside, &root.join("tools").join("link"));

        let report = clear(&Cache::new(&root));

        assert_eq!(report.failed_paths, Vec::<String>::new());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        assert!(outside.join("kept").is_file());
    }

    #[test]
    fn clear_of_a_root_that_is_a_file_fails() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cache");
        fs::write(&root, "x").unwrap();

        let report = clear(&Cache::new(&root));

        assert!(matches!(report.status, Status::Failed));
        assert!(matches!(
            report.error.map(|e| e.kind),
            Some(ErrorKind::Internal)
        ));
        assert!(root.is_file());
    }

    #[test]
    fn clear_of_a_missing_root_is_ok() {
        let temp = tempfile::tempdir().unwrap();

        let report = clear(&Cache::new(temp.path().join("none")));

        assert!(matches!(report.status, Status::Ok));
        assert_eq!(report.failed_paths, Vec::<String>::new());
    }

    /// A running program under a name the loaded-file check does not look at: its folder is renamed, and then the file
    /// cannot be deleted.
    #[cfg(windows)]
    #[test]
    fn clear_lists_what_it_could_not_delete() {
        use std::path::PathBuf;
        use std::process::Stdio;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cache");
        let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap());
        // In a part, and in what an earlier clear left aside.
        let mut children: Vec<_> = ["models", "ort.deleting-1"]
            .into_iter()
            .map(|folder| {
                let program = root.join(folder).join("held.bin");
                fs::create_dir_all(program.parent().unwrap()).unwrap();
                fs::copy(system.join("System32/cmd.exe"), &program).unwrap();
                // Waits for input until it is killed.
                hidden_command(&program)
                    .current_dir(temp.path())
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();

        let report = clear(&Cache::new(&root));
        for child in &mut children {
            child.kill().unwrap();
            child.wait().unwrap();
        }

        assert!(matches!(report.status, Status::Failed));
        assert!(matches!(
            report.error.map(|e| e.kind),
            Some(ErrorKind::InUse)
        ));
        let mut failed = report.failed_paths;
        failed.sort();
        assert_eq!(failed.len(), 2, "{failed:?}");
        assert!(failed[0].contains("models.deleting-"), "{failed:?}");
        assert!(failed[1].contains("ort.deleting-1"), "{failed:?}");
        assert!(failed.iter().all(|path| path.ends_with("held.bin")));
    }

    #[cfg(windows)]
    #[test]
    fn clear_lists_a_part_in_use() {
        use std::os::windows::fs::OpenOptionsExt;

        let temp = tempfile::tempdir().unwrap();
        let models = temp.path().join("models");
        fs::create_dir(&models).unwrap();
        fs::write(models.join("held"), "x").unwrap();
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(models.join("held"))
            .unwrap();

        let report = clear(&Cache::new(temp.path()));
        drop(held);

        assert_eq!(report.failed_paths, [display(&models)]);
        assert!(matches!(
            report.error.map(|e| e.kind),
            Some(ErrorKind::InUse)
        ));
    }
}
