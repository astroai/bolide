//! New files that get their name only once they are complete, so that nobody ever finds a part of one, and a file that
//! they replace stays as it is until then.

use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::BuildHasher;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::changing::Changing;
use crate::system::{FileExt, patiently};
use crate::{access, file, files, lock};

/// How many symbolic links may lead from one to another, as in Linux.
const MOST_LINKS: usize = 40;
/// A file that is made so quickly counts as new.
const SOON: Duration = Duration::from_millis(4);
/// So many bytes of a name are a part of the hidden one, because most systems allow no more than 255 in all.
const MOST_OF_NAME: usize = 100;

/// A file that somebody writes for `target`. Without `publish`, it is gone when this is dropped, except in a child
/// process, whose parent goes on with it.
#[derive(Debug)]
pub struct Draft {
    path: PathBuf,
    target: PathBuf,
    replaces: bool,
    /// The file that it replaces, as it was when this one got its permissions.
    old: Option<fs::Metadata>,
    begun: Instant,
    is_published: bool,
    /// The process that has made it.
    process: u32,
    /// The file, if others can find it already. They hear about it that it is not whole.
    seen: Option<Changing>,
}

impl Draft {
    /// Create an empty file beside `target`, under a hidden name that ends with `ending`. If `target` is a symbolic
    /// link, the file that it leads to is meant. What is there already may be replaced, or is an error.
    ///
    /// The new file is for the same people as the one that it replaces, from the beginning: it has the owner, the group
    /// and the permissions of that, and on Linux its access list and the notes of users (`user.*`) as well.
    pub fn new(target: &Path, replaces: bool, ending: &str) -> io::Result<(Draft, fs::File)> {
        let target = follow(target)?;
        let old = match patiently(|| fs::symlink_metadata(&target)) {
            Ok(_) if !replaces => return Err(exists()),
            Ok(old) => {
                refuse_other_things(&old)?;
                Some(old)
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
            let mut options = OpenOptions::new();
            options.read(true).write(true).create_new(true);
            if old.is_some() {
                access::only_mine(&mut options);
            }
            let file = match options.open(&path) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                file => file?,
            };
            let mut draft = Draft::begin(path, target, replaces, None);
            draft.old = old;
            if let Some(old) = &draft.old {
                access::take_over(&file, &draft.target, old)?;
            }
            return Ok((draft, file));
        }
    }

    /// Create an empty file that has its name from the beginning. There may be none yet. Whoever finds it before it is
    /// published waits for that, on a system where [they hear about it](crate::changing).
    pub fn with_its_name(target: &Path) -> io::Result<(Draft, fs::File)> {
        let make = || {
            let mut options = OpenOptions::new();
            options.read(true).write(true).create_new(true).open(target)
        };
        let file = patiently(make)?;
        let seen = file.try_clone().ok().map(Changing::of_new);
        Ok((Draft::begin(target.to_owned(), target.to_owned(), false, seen), file))
    }

    /// Create an empty file for somebody who has all of its bytes already, and hands them to [`Draft::fill`] now.
    ///
    /// If nothing has the name yet, the file has it from the beginning, and gets all of its bytes with one call to the
    /// system. So whoever opens it finds nothing or all of it, and waits for a moment as long as there is nothing.
    /// Where a server has the files, that takes a third of the time that [`Draft::new`] and [`Draft::publish`] take,
    /// and half of what [`Draft::with_its_name`] does.
    pub fn at_once(target: &Path, replaces: bool, ending: &str) -> io::Result<(Draft, fs::File)> {
        let is_new = OpenOptions::new().read(true).write(true).create_new(true).open(target);
        match is_new {
            Ok(file) => Ok((Draft::begin(target.to_owned(), target.to_owned(), false, None), file)),
            // Something has the name, or no file can be here. This finds out what it is.
            Err(_) => Draft::new(target, replaces, ending),
        }
    }

    /// Write all bytes of a file that is [made at once](Draft::at_once).
    pub fn fill(&mut self, file: &fs::File, bytes: &[u8]) -> io::Result<()> {
        let done = loop {
            match file.write_at(bytes, 0) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                done => break done,
            }
        };
        if matches!(done, Ok(done) if done == bytes.len()) {
            return Ok(());
        }
        if self.path == self.target {
            // Others may see a part of it from here on.
            self.seen = file.try_clone().ok().map(Changing::of_new);
        }
        let done = done?;
        file.write_all_at(&bytes[done..], done as u64)
    }

    fn begin(path: PathBuf, target: PathBuf, replaces: bool, seen: Option<Changing>) -> Draft {
        Draft {
            path,
            target,
            replaces,
            old: None,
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

    /// Close the file, after everything is written, and give it its name. If the system had no room for all of that, it
    /// [says so](file::close) now at the latest, and there is no file.
    ///
    /// If it `lasts`, it is there after a power failure as well, which takes a lot longer. Otherwise, the system can
    /// take half a minute to write the bytes to the disk, but only some seconds to note the name. If the machine stops
    /// in between, there can be an empty file, and the one that it has replaced is gone.
    pub fn publish(mut self, file: fs::File, lasts: bool) -> io::Result<()> {
        if self.replaces {
            // A stream can take hours, and somebody can have said meanwhile who may read the old file.
            let old = fs::symlink_metadata(&self.target).ok().filter(fs::Metadata::is_file);
            let then = self.old.as_ref();
            if let Some(old) = old.filter(|old| then.is_none_or(|then| access::has_changed(then, old))) {
                access::take_over(&file, &self.target, &old)?;
            }
        }
        if lasts {
            file.sync_all()?;
        }
        file::close(file)?;
        give_name(&self.path, &self.target, self.replaces, lasts)?;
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
        self.seen.iter().for_each(Changing::rest);
    }
}

/// Give the file `path` the name `target` in one step, in place of the file that has it, or only if there is none.
/// Both are in the same folder. Nothing changes for a file that has this name already. The new file is for the same
/// people as the one that it replaces, as in [`Draft::new`].
pub fn publish(path: &Path, target: &Path, replaces: bool, lasts: bool) -> io::Result<()> {
    // Windows does more with it for somebody who may write.
    let open = || OpenOptions::new().read(true).write(cfg!(windows)).open(path);
    if replaces
        && path != target
        && let Some(old) = fs::symlink_metadata(target).ok().filter(fs::Metadata::is_file)
        && fs::symlink_metadata(path)?.is_file()
        // Whoever has made one that we cannot read does not want to have it read.
        && let Ok(file) = open()
    {
        access::take_over(&file, target, &old)?;
    }
    if lasts {
        open()?.sync_all()?;
    }
    give_name(path, target, replaces, lasts)
}

/// The same for a file that has everything else.
fn give_name(path: &Path, target: &Path, replaces: bool, lasts: bool) -> io::Result<()> {
    // Windows cannot do this with a folder. Not everybody who may make files in one can open it, and after the change,
    // an error would say that nothing has happened.
    let folder = if lasts && cfg!(unix) {
        let folder = target.parent().filter(|folder| !folder.as_os_str().is_empty());
        Some(fs::File::open(folder.unwrap_or(Path::new(".")))?)
    } else {
        None
    };
    if path != target {
        let done = if replaces {
            replace(path, target)
        } else {
            name(path, target)
        };
        done?;
    }
    folder.map_or(Ok(()), |folder| folder.sync_all())
}

/// Some file systems (ext4, btrfs) write a file to the disk at once when it is renamed to the name of another one,
/// which takes longer than everything else. They do not when the two exchange their names, and the old file goes
/// afterwards.
fn replace(path: &Path, target: &Path) -> io::Result<()> {
    if exchange(path, target).is_err() {
        // There is no file yet, or the file system cannot do it.
        if let Ok(old) = fs::symlink_metadata(target) {
            refuse_other_things(&old)?;
        }
        return patiently(|| fs::rename(path, target));
    }
    // What had the name was a file before. Somebody may have put another thing there since then.
    if let Err(error) = refuse_other_things(&fs::symlink_metadata(path)?) {
        exchange(path, target)?;
        return Err(error);
    }
    // The new file has its name. An error would say that nothing has happened.
    let _ = fs::remove_file(path);
    Ok(())
}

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
        Rename::IfNew => patiently(|| crate::system::rename_if_new(from, to)),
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

    type Way = fn(&Path, bool, &str) -> io::Result<()>;

    /// A file under a hidden name, which gets its own one later, and all of it at once.
    const WAYS: [(&str, Way); 2] = [
        ("draft", write),
        ("once", |target, replaces, text| {
            let (mut draft, file) = Draft::at_once(target, replaces, ".tmp")?;
            draft.fill(&file, text.as_bytes())?;
            draft.publish(file, text == "lasts")
        }),
    ];

    fn write(target: &Path, replaces: bool, text: &str) -> io::Result<()> {
        let (draft, mut file) = Draft::new(target, replaces, ".tmp")?;
        file.write_all(text.as_bytes())?;
        draft.publish(file, text == "lasts")
    }

    #[test]
    fn a_new_file_never_replaces_another() {
        for (way, write) in WAYS {
            let folder = Folder::new(&format!("new-{way}"));
            let path = folder.0.join("a");
            write(&path, false, "one").unwrap();
            assert_eq!(
                write(&path, false, "two").unwrap_err().kind(),
                io::ErrorKind::AlreadyExists
            );
            // Somebody was faster.
            let (draft, file) = Draft::new(&folder.0.join("b"), false, ".tmp").unwrap();
            fs::write(folder.0.join("b"), "theirs").unwrap();
            assert_eq!(
                draft.publish(file, false).unwrap_err().kind(),
                io::ErrorKind::AlreadyExists
            );
            assert_eq!(fs::read_to_string(folder.0.join("b")).unwrap(), "theirs");
            assert_eq!(fs::read_to_string(&path).unwrap(), "one");
            assert_eq!(folder.names(), ["a", "b"]);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_file_keeps_its_permissions_and_its_links() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        for (way, write) in WAYS {
            let folder = Folder::new(&format!("replace-{way}"));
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
    }

    #[test]
    fn nothing_but_a_file_is_replaced() {
        for (way, write) in WAYS {
            let folder = Folder::new(&format!("other-{way}"));
            let path = folder.0.join("a");
            fs::write(&path, "one").unwrap();
            let (draft, file) = Draft::new(&path, true, ".tmp").unwrap();
            // Somebody puts a folder there before the new file is ready.
            fs::remove_file(&path).unwrap();
            fs::create_dir(&path).unwrap();
            assert_eq!(
                draft.publish(file, false).unwrap_err().kind(),
                io::ErrorKind::IsADirectory
            );
            assert_eq!(
                write(&path, true, "two").unwrap_err().kind(),
                io::ErrorKind::IsADirectory
            );
            assert!(path.is_dir());
            assert_eq!(folder.names(), ["a"]);
        }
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
        let (draft, file) = Draft::with_its_name(&path).unwrap();
        draft.publish(file, true).unwrap();
        assert!(Draft::with_its_name(&path).is_err());
        assert_eq!(folder.names(), ["b"]);
    }

    /// Some folders let people put files there, but do not show them what is in it. Nobody can make sure there that a
    /// name lasts, and that has to be known before the old file is gone.
    #[cfg(unix)]
    #[test]
    fn an_error_says_that_the_old_file_is_still_there() {
        use std::os::unix::fs::PermissionsExt;
        let folder = Folder::new("hidden");
        fs::set_permissions(&folder.0, fs::Permissions::from_mode(0o333)).unwrap();
        assert!(lock::tests::holds_in_a_child(|| {
            // SAFETY: this only changes who the child is. Root sees every folder.
            if unsafe { libc::geteuid() == 0 && libc::setuid(65534) != 0 } {
                return false;
            }
            let (old, new) = (folder.0.join("old"), folder.0.join("new"));
            fs::write(&old, "one").unwrap();
            for (_, write) in WAYS {
                for lasting in [&old, &new] {
                    let failed = write(lasting, true, "lasts").unwrap_err();
                    assert_eq!(failed.kind(), io::ErrorKind::PermissionDenied);
                }
                assert_eq!(fs::read_to_string(&old).unwrap(), "one");
                assert!(!new.exists());
                write(&old, true, "one").unwrap();
            }
            true
        }));
        fs::set_permissions(&folder.0, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(folder.names(), ["old"]);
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
                scope.spawn(move || {
                    if is_good {
                        draft.publish(file, false).unwrap()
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

    /// All of it comes at once, so nobody hears about it, and whoever is too early looks again.
    #[cfg(unix)]
    #[test]
    fn whoever_finds_a_new_file_empty_waits_for_a_moment() {
        use crate::{File, Source, Version, changing, clock};
        let folder = Folder::new("empty");
        let path = folder.0.join("a");
        let read = || File::open(&path).and_then(|file| file.read_range(0..file.size()));
        let change = || {
            let change = changing::open(&path, Duration::from_secs(60)).unwrap();
            change.metadata().unwrap().len()
        };
        let file = fs::File::create_new(&path).unwrap();
        std::thread::scope(|scope| {
            let (reader, writer) = (scope.spawn(read), scope.spawn(change));
            std::thread::sleep(Duration::from_millis(5));
            assert!(!reader.is_finished() && !writer.is_finished());
            file.write_all_at(b"all", 0).unwrap();
            assert_eq!(reader.join().unwrap().unwrap(), b"all");
            assert_eq!(writer.join().unwrap(), 3);
        });

        // A mark that comes and goes says nothing about the bytes.
        file.set_len(0).unwrap();
        std::thread::scope(|scope| {
            let mark = Changing::of_new(file.try_clone().unwrap());
            let reader = scope.spawn(read);
            for step in 0..2 {
                std::thread::sleep(Duration::from_millis(5));
                assert!(!reader.is_finished(), "{step}");
                mark.rest();
            }
            file.write_all_at(b"all", 0).unwrap();
            assert_eq!(reader.join().unwrap().unwrap(), b"all");
        });

        // One that stays empty is an empty file, and with an old one, nobody waits.
        file.set_len(0).unwrap();
        let start = Instant::now();
        assert!(read().unwrap().is_empty());
        assert_eq!(change(), 0);
        assert!(start.elapsed() > Duration::from_millis(120));
        let version = Version::now(&file).unwrap();
        let old = Version {
            changed_ns: version.changed_ns - 60_000_000_000,
            ..version
        };
        assert!(clock::may_begin(&version, Duration::ZERO));
        assert!(!clock::may_begin(&version, Duration::from_millis(100)));
        assert!(!clock::may_begin(&old, Duration::ZERO));
    }

    /// Thousands of small files appear, and somebody opens each as soon as it has a name.
    #[cfg(unix)]
    #[test]
    fn whoever_opens_a_small_file_finds_all_of_it() {
        use crate::{Error, File, Source};
        let folder = Folder::new("small");
        let path = |i: usize| folder.0.join(i.to_string());
        let bytes = |i: usize| vec![b'a' + (i % 26) as u8; 1 + i * 37 % 50_000];
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for i in 0..3000 {
                    let (mut draft, file) = Draft::at_once(&path(i), i % 2 == 0, ".tmp").unwrap();
                    draft.fill(&file, &bytes(i)).unwrap();
                    draft.publish(file, false).unwrap();
                }
            });
            for i in 0..3000 {
                let file = loop {
                    match File::open(path(i)) {
                        Err(Error::Missing(_)) => std::hint::spin_loop(),
                        file => break file.unwrap(),
                    }
                };
                assert_eq!(file.read_range(0..file.size()).unwrap(), bytes(i));
            }
        });
    }

    /// The same for somebody who wants to change it as soon as it has a name, or to make another file from it.
    #[test]
    fn whoever_changes_a_small_file_finds_all_of_it() {
        use crate::changing::{hold, open};
        let folder = Folder::new("changed");
        let path = |i: usize| folder.0.join(i.to_string());
        let bytes = |i: usize| vec![b'a' + (i % 26) as u8; 1 + i * 37 % 50_000];
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for i in 0..3000 {
                    let (mut draft, file) = Draft::at_once(&path(i), i % 2 == 0, ".tmp").unwrap();
                    draft.fill(&file, &bytes(i)).unwrap();
                    draft.publish(file, false).unwrap();
                }
            });
            for i in 0..3000 {
                let way = [open, hold][i / 2 % 2];
                let file = loop {
                    match way(&path(i), Duration::from_secs(10)) {
                        Err(error) if error.kind() == io::ErrorKind::NotFound => std::hint::spin_loop(),
                        file => break file.unwrap(),
                    }
                };
                let mut all = vec![0; file.metadata().unwrap().len() as usize];
                file.read_exact_at(&mut all, 0).unwrap();
                assert!(
                    all == bytes(i),
                    "file {i} has {} of {} bytes",
                    all.len(),
                    bytes(i).len()
                );
            }
        });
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
            let (draft, file) = made.unwrap();
            let mut draft = Some(draft);
            assert!(lock::tests::holds_in_a_child(|| draft.take().map(drop).is_some()));
            assert_eq!(folder.names().len(), 1);
            draft.unwrap().publish(file, false).unwrap();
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
