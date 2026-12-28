//! New files that get their name only once they are complete, so that nobody ever finds a part of one, and a file that
//! they replace stays as it is until then.

use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::BuildHasher;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::{changing, file, files, lock};

/// How many symbolic links may lead from one to another, as in Linux.
const MOST_LINKS: usize = 40;
/// A file that is made so quickly counts as new.
const SOON: Duration = Duration::from_millis(40);
/// So many bytes of a name are a part of the hidden one, because most systems allow no more than 255 in all.
const MOST_OF_NAME: usize = 100;

/// A file that somebody writes for `target`. Without `publish`, it is gone when this is dropped, except in a child process,
/// whose parent goes on with it.
#[derive(Debug)]
pub struct Draft {
    path: PathBuf,
    target: PathBuf,
    replaces: bool,
    begun: Instant,
    is_published: bool,
    /// The process that has made it.
    process: u32,
    /// The file, if others can find it already. Until it is complete, it has a [mark](changing::begin).
    seen: Option<fs::File>,
}

impl Draft {
    /// Create an empty file beside `target`, under a hidden name that ends with `ending`. If `target` is a symbolic
    /// link, the file that it leads to is meant. What is there already may be replaced, or is an error.
    pub fn new(target: &Path, replaces: bool, ending: &str) -> io::Result<(Draft, fs::File)> {
        let target = follow(target)?;
        let old = match fs::symlink_metadata(&target) {
            Ok(_) if !replaces => return Err(exists()),
            Ok(old) => {
                refuse_other_things(&old)?;
                Some(old.permissions())
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let name = target.file_name().ok_or(io::ErrorKind::InvalidInput)?.to_string_lossy();
        let mut length = name.len().min(MOST_OF_NAME);
        while !name.is_char_boundary(length) {
            length -= 1;
        }
        let name = name[..length].to_owned();
        let folder = target.parent().unwrap_or(Path::new(""));
        loop {
            // A child process begins with the same random state, but has another id.
            let number = RandomState::new().hash_one(std::process::id());
            let path = folder.join(format!(".{name}.{number:016x}{ending}"));
            let file = match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                file => file?,
            };
            let draft = Draft::begin(path, target, replaces, None);
            if let Some(old) = old.filter(|old| file.metadata().is_ok_and(|new| new.permissions() != *old)) {
                file.set_permissions(old)?;
            }
            return Ok((draft, file));
        }
    }

    /// Create an empty file that has its name from the beginning. There may be none yet. Whoever finds it before it is
    /// published waits for that, on a system with [such marks](changing::begin).
    pub fn with_its_name(target: &Path) -> io::Result<(Draft, fs::File)> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(target)?;
        let seen = file.try_clone().ok();
        seen.iter().for_each(changing::begin);
        Ok((Draft::begin(target.to_owned(), target.to_owned(), false, seen), file))
    }

    fn begin(path: PathBuf, target: PathBuf, replaces: bool, seen: Option<fs::File>) -> Draft {
        Draft {
            path,
            target,
            replaces,
            begun: Instant::now(),
            is_published: false,
            process: lock::process(),
            seen,
        }
    }

    /// Where the file is until it is published.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Give the file its name, after everything is written. If it `lasts`, it is there after a power failure as well,
    /// which takes a lot longer.
    pub fn publish(mut self, lasts: bool) -> io::Result<()> {
        publish(&self.path, &self.target, self.replaces, lasts)?;
        self.is_published = true;
        // Whoever reads a file soon after its last change has a doubt if it took longer than usual to make it.
        if self.begun.elapsed() > SOON {
            files::changed(&self.target);
        }
        Ok(())
    }
}

impl Drop for Draft {
    fn drop(&mut self) {
        if !self.is_published {
            if self.process != lock::process() {
                return;
            }
            // Somebody may have opened it already. They find nothing in it then, and not a part.
            let _ = self.seen.as_ref().map(|file| file.set_len(0));
            // Others can have put a file of their own there.
            if self.seen.as_ref().is_none_or(|file| file::is_at(file, &self.path)) {
                let _ = fs::remove_file(&self.path);
            }
        }
        self.seen.iter().for_each(changing::end);
    }
}

/// Give the file `path` the name `target` in one step, in place of the file that has it, or only if there is none.
/// Both are in the same folder. Nothing changes for a file that has this name already.
pub fn publish(path: &Path, target: &Path, replaces: bool, lasts: bool) -> io::Result<()> {
    if lasts {
        // Windows only does it for somebody who may write.
        let file = OpenOptions::new().read(true).write(cfg!(windows)).open(path);
        file?.sync_all()?;
    }
    if path != target {
        let done = if replaces {
            replace(path, target)
        } else {
            name(path, target)
        };
        done?;
    }
    // Windows cannot do this with a folder.
    if lasts && cfg!(unix) {
        let folder = target.parent().filter(|folder| !folder.as_os_str().is_empty());
        fs::File::open(folder.unwrap_or(Path::new(".")))?.sync_all()?;
    }
    Ok(())
}

/// Some file systems (ext4, btrfs) write a file to the disk at once when it is renamed to the name of another one, which
/// takes longer than everything else. They do not when the two exchange their names, and the old file goes afterwards.
fn replace(path: &Path, target: &Path) -> io::Result<()> {
    keep_owner(path, target);
    if exchange(path, target).is_err() {
        // There is no file yet, or the file system cannot do it.
        if let Ok(old) = fs::symlink_metadata(target) {
            refuse_other_things(&old)?;
        }
        return fs::rename(path, target);
    }
    // What had the name was a file before. Somebody may have put another thing there since then.
    if let Err(error) = refuse_other_things(&fs::symlink_metadata(path)?) {
        exchange(path, target)?;
        return Err(error);
    }
    fs::remove_file(path)
}

/// Let a file belong to whom the one belongs that it replaces, as far as the system allows that.
#[cfg(unix)]
fn keep_owner(path: &Path, target: &Path) {
    use std::os::unix::fs::{MetadataExt, lchown};
    let (Ok(new), Ok(old)) = (fs::symlink_metadata(path), fs::symlink_metadata(target)) else {
        return;
    };
    if (new.uid(), new.gid()) != (old.uid(), old.gid()) && lchown(path, Some(old.uid()), Some(old.gid())).is_err() {
        // Only root can give a file to somebody else, but everybody can choose among the own groups.
        let _ = lchown(path, None, Some(old.gid()));
    }
}

/// Whoever makes a file has it there.
#[cfg(not(unix))]
fn keep_owner(_path: &Path, _target: &Path) {}

/// Give a file a name that nothing has.
fn name(path: &Path, target: &Path) -> io::Result<()> {
    match rename(path, target, Rename::IfNew) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => {}
        done => return done,
    }
    match fs::hard_link(path, target) {
        Ok(()) => return fs::remove_file(path),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Err(error),
        Err(_) => {}
    }
    // This file system knows no way to do both in one step.
    if fs::symlink_metadata(target).is_ok() {
        return Err(exists());
    }
    fs::rename(path, target)
}

fn exists() -> io::Error {
    error(libc::EEXIST, io::ErrorKind::AlreadyExists)
}

/// An error with the number that the system would give it. Windows has numbers of its own.
fn error(number: i32, kind: io::ErrorKind) -> io::Error {
    if cfg!(unix) {
        io::Error::from_raw_os_error(number)
    } else {
        kind.into()
    }
}

/// The path that a chain of symbolic links leads to, whether something is there or not.
fn follow(path: &Path) -> io::Result<PathBuf> {
    let mut path = path.to_path_buf();
    for _ in 0..MOST_LINKS {
        let Ok(next) = fs::read_link(&path) else {
            return Ok(path);
        };
        path = path.parent().unwrap_or(Path::new("")).join(next);
    }
    Err(error(libc::ELOOP, io::ErrorKind::InvalidInput))
}

/// Only a file is replaced, and never a folder, a pipe or a device.
fn refuse_other_things(about: &fs::Metadata) -> io::Result<()> {
    if about.is_file() {
        return Ok(());
    }
    Err(if about.is_dir() {
        error(libc::EISDIR, io::ErrorKind::IsADirectory)
    } else {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "this is no regular file, and stays as it is",
        )
    })
}

/// Give each of two files the name of the other one, in one step, so that nobody ever finds one of the names without a
/// file. Not every system can do that, and not every file system.
pub fn exchange(a: &Path, b: &Path) -> io::Result<()> {
    rename(a, b, Rename::Both)
}

#[derive(Clone, Copy)]
enum Rename {
    /// Each gets the name of the other.
    Both,
    /// Nothing has the new name yet.
    IfNew,
}

#[cfg(windows)]
fn rename(from: &Path, to: &Path, how: Rename) -> io::Result<()> {
    match how {
        Rename::Both => Err(io::ErrorKind::Unsupported.into()),
        Rename::IfNew => crate::system::rename_if_new(from, to),
    }
}

#[cfg(unix)]
fn rename(from: &Path, to: &Path, how: Rename) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let name = |path: &Path| CString::new(path.as_os_str().as_bytes()).map_err(io::Error::from);
    let (from, to) = (name(from)?, name(to)?);
    #[cfg(target_os = "linux")]
    let failed = {
        let how = match how {
            Rename::Both => libc::RENAME_EXCHANGE,
            Rename::IfNew => libc::RENAME_NOREPLACE,
        };
        // SAFETY: both are strings with an end, and stay until the call returns.
        unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                how,
            ) != 0
        }
    };
    #[cfg(target_os = "macos")]
    let failed = {
        let how = match how {
            Rename::Both => libc::RENAME_SWAP,
            Rename::IfNew => libc::RENAME_EXCL,
        };
        // SAFETY: both are strings with an end, and stay until the call returns.
        unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), how) != 0 }
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    return Err(io::ErrorKind::Unsupported.into());
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if failed {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    /// A folder of its own for each test.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let folder = std::env::temp_dir().join(format!("bolide-publish-{}-{name}", std::process::id()));
            fs::create_dir(&folder).unwrap();
            Folder(folder)
        }

        fn names(&self) -> Vec<String> {
            let names = fs::read_dir(&self.0).unwrap();
            let mut names: Vec<_> = names
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write(target: &Path, replaces: bool, text: &str) -> io::Result<()> {
        let (draft, mut file) = Draft::new(target, replaces, ".tmp")?;
        file.write_all(text.as_bytes())?;
        draft.publish(text == "lasts")
    }

    #[test]
    fn a_new_file_never_replaces_another() {
        let folder = Folder::new("new");
        let path = folder.0.join("a");
        write(&path, false, "one").unwrap();
        assert_eq!(
            write(&path, false, "two").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        // Somebody was faster.
        let (draft, _) = Draft::new(&folder.0.join("b"), false, ".tmp").unwrap();
        fs::write(folder.0.join("b"), "theirs").unwrap();
        assert_eq!(draft.publish(false).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read_to_string(folder.0.join("b")).unwrap(), "theirs");
        assert_eq!(fs::read_to_string(&path).unwrap(), "one");
        assert_eq!(folder.names(), ["a", "b"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_file_keeps_its_permissions_and_its_links() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let folder = Folder::new("replace");
        let (path, link) = (folder.0.join("a"), folder.0.join("link"));
        fs::write(&path, "one").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        symlink("a", &link).unwrap();
        write(&link, true, "lasts").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "lasts");
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o640);
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        // A link may lead to where nothing is yet, but not to itself.
        symlink("c", folder.0.join("dangling")).unwrap();
        write(&folder.0.join("dangling"), true, "three").unwrap();
        assert_eq!(fs::read_to_string(folder.0.join("c")).unwrap(), "three");
        symlink("loop", folder.0.join("loop")).unwrap();
        assert!(write(&folder.0.join("loop"), true, "four").is_err());
        assert_eq!(folder.names(), ["a", "c", "dangling", "link", "loop"]);
    }

    #[test]
    fn nothing_but_a_file_is_replaced() {
        let folder = Folder::new("other");
        let path = folder.0.join("a");
        fs::write(&path, "one").unwrap();
        let (draft, _) = Draft::new(&path, true, ".tmp").unwrap();
        // Somebody puts a folder there before the new file is ready.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert_eq!(draft.publish(false).unwrap_err().kind(), io::ErrorKind::IsADirectory);
        assert_eq!(
            write(&path, true, "two").unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
        assert!(path.is_dir());
        assert_eq!(folder.names(), ["a"]);
    }

    #[test]
    fn nothing_stays_of_a_draft_that_is_given_up() {
        let folder = Folder::new("draft");
        let (draft, _) = Draft::new(&folder.0.join("a"), false, ".tmp").unwrap();
        assert!(draft.path().exists());
        drop(draft);
        assert!(folder.names().is_empty());
        assert!(Draft::new(&folder.0.join("no/such"), false, ".tmp").is_err());

        let path = folder.0.join("b");
        drop(Draft::with_its_name(&path).unwrap());
        assert!(folder.names().is_empty());
        Draft::with_its_name(&path).unwrap().0.publish(true).unwrap();
        assert!(Draft::with_its_name(&path).is_err());
        assert_eq!(folder.names(), ["b"]);
    }

    #[test]
    fn a_draft_that_is_given_up_leaves_the_file_of_somebody_else() {
        let folder = Folder::new("theirs");
        let path = folder.0.join("a");
        let (draft, _) = Draft::with_its_name(&path).unwrap();
        write(&path, true, "theirs").unwrap();
        drop(draft);
        assert_eq!(fs::read_to_string(&path).unwrap(), "theirs");
    }

    /// Whoever sees a new file before it is complete waits for that.
    #[cfg(target_os = "linux")]
    #[test]
    fn nobody_reads_a_part_of_a_new_file() {
        use crate::{File, Source};
        let folder = Folder::new("seen");
        let path = folder.0.join("a");
        let pause = || std::thread::sleep(Duration::from_millis(20));
        let read = || File::open(&path).and_then(|file| file.read_range(0..file.size()));
        for is_good in [true, false] {
            let (draft, mut file) = Draft::with_its_name(&path).unwrap();
            file.write_all(b"one").unwrap();
            std::thread::scope(|scope| {
                let reader = scope.spawn(read);
                pause();
                assert!(!reader.is_finished());
                // Whoever writes it can look at it, and end it in another thread.
                assert_eq!(read().unwrap(), b"one");
                file.write_all(b" two").unwrap();
                scope.spawn(|| {
                    if is_good {
                        draft.publish(false).unwrap()
                    } else {
                        drop(draft)
                    }
                });
                assert_eq!(
                    reader.join().unwrap().unwrap(),
                    if is_good { &b"one two"[..] } else { b"" }
                );
            });
            assert_eq!(path.exists(), is_good);
            assert!(!is_good || fs::remove_file(&path).is_ok());
        }
    }

    /// Its parent goes on with it.
    #[cfg(unix)]
    #[test]
    fn a_child_process_leaves_a_draft_where_it_is() {
        let folder = Folder::new("child");
        let path = folder.0.join("a");
        for is_hidden in [true, false] {
            let made = if is_hidden {
                Draft::new(&path, false, ".tmp")
            } else {
                Draft::with_its_name(&path)
            };
            let mut draft = Some(made.unwrap().0);
            assert!(lock::tests::holds_in_a_child(|| draft.take().map(drop).is_some()));
            assert_eq!(folder.names().len(), 1);
            draft.unwrap().publish(false).unwrap();
            assert_eq!(folder.names(), ["a"]);
            fs::remove_file(&path).unwrap();
        }
    }

    /// Elsewhere, letters count instead of bytes.
    #[cfg(unix)]
    #[test]
    fn every_name_that_the_system_allows_can_be_replaced() {
        let folder = Folder::new("long");
        for name in ["a".repeat(255), "ä".repeat(127) + "b"] {
            write(&folder.0.join(&name), false, "one").unwrap();
            write(&folder.0.join(&name), true, "two").unwrap();
            assert_eq!(folder.names(), [name.as_str()]);
            fs::remove_file(folder.0.join(name)).unwrap();
        }
        let error = write(&folder.0.join("a".repeat(256)), false, "one").unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::ENAMETOOLONG));
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_file_keeps_its_owner() {
        use std::os::unix::fs::{MetadataExt, lchown};
        let folder = Folder::new("owner");
        let path = folder.0.join("a");
        fs::write(&path, "one").unwrap();
        // Only root can do that.
        if lchown(&path, Some(1234), Some(2345)).is_ok() {
            write(&path, true, "two").unwrap();
            let about = fs::metadata(&path).unwrap();
            assert_eq!((about.uid(), about.gid()), (1234, 2345));
        }
    }
}
