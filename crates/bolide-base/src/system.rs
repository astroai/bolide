//! What Windows does in another way than all others, for whoever works with files below the standard library.

#[cfg(unix)]
use std::fs::{File, TryLockError};
use std::io;
#[cfg(unix)]
use std::marker::PhantomData;
#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

#[cfg(windows)]
#[path = "system/windows.rs"]
mod windows;
#[cfg(windows)]
pub use windows::{About, FileExt, about, about_at, is_remote, share_lock, try_lock, unlock};
#[cfg(windows)]
pub(crate) use windows::{MANY_AT_ONCE, Watch, available_memory, busy, rename_if_new, wait_for_write};

/// Do something with a file by its name. While another program removes or replaces the file, Windows refuses all others,
/// as if they were not allowed to use it. So there, this tries again for an eighth of a second before that is an error.
/// A `work` that fails must not have done anything.
pub fn patiently<T>(mut work: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    #[cfg(windows)]
    for pause in (0..7).map(|i| std::time::Duration::from_millis(1 << i)) {
        match work() {
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => std::thread::sleep(pause),
            done => return done,
        }
    }
    work()
}

/// What hears of writes to a file on Windows. Elsewhere, the times of the file are all that there is.
#[cfg(unix)]
pub(crate) struct Watch<F>(PhantomData<F>);

#[cfg(unix)]
impl<F> Watch<F> {
    pub(crate) fn begin(_file: &F) -> Watch<F> {
        Watch(PhantomData)
    }

    /// Whether it hears of all of them.
    pub(crate) fn is_sure(&self) -> bool {
        false
    }

    pub(crate) fn has_seen_a_write(&self) -> bool {
        false
    }
}

/// Lock a file, unless somebody else has. Everybody can still read and write, also on Windows.
#[cfg(unix)]
pub fn try_lock(file: &File, is_shared: bool) -> Result<(), TryLockError> {
    if is_shared {
        file.try_lock_shared()
    } else {
        file.try_lock()
    }
}

/// Let others share a lock that this file alone has. If somebody else has it, that is an error.
#[cfg(unix)]
pub fn share_lock(file: &File) -> Result<(), TryLockError> {
    file.try_lock_shared()
}

/// Let others get the lock.
#[cfg(unix)]
pub fn unlock(file: &File) -> io::Result<()> {
    file.unlock()
}

#[cfg(all(test, windows))]
mod tests {
    use std::fs::{self, File, OpenOptions};
    use std::os::windows::fs::OpenOptionsExt;
    use std::path::Path;
    use std::time::Duration;

    use windows_sys::Win32::Storage::FileSystem::{DELETE, FILE_FLAG_DELETE_ON_CLOSE};

    use super::*;
    use crate::publish::Draft;
    use crate::{Error, Version, changing};

    /// The name stays until the last one who has the file closes it, and nobody else can use it meanwhile.
    fn goes_away(path: &Path, work: impl FnOnce()) {
        fs::write(path, "old").unwrap();
        let reader = File::open(path).unwrap();
        let mut remover = OpenOptions::new();
        let remover = remover
            .access_mode(DELETE)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(path);
        drop(remover.unwrap());
        assert_eq!(File::open(path).unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(10));
                drop(reader);
            });
            work();
        });
    }

    #[test]
    fn a_file_that_goes_away_is_missing_and_not_forbidden() {
        let path = std::env::temp_dir().join(format!("bolide-system-{}", std::process::id()));
        let is_missing = |error: io::Error| error.kind() == io::ErrorKind::NotFound;
        goes_away(&path, || {
            assert!(matches!(crate::File::open(&path), Err(Error::Missing(_))))
        });
        goes_away(&path, || assert!(matches!(Version::at(&path), Err(Error::Missing(_)))));
        for way in [changing::open, changing::hold] {
            goes_away(&path, || assert!(way(&path, Duration::ZERO).is_err_and(is_missing)));
        }
        // The folder still has the name.
        let exists = |error: io::Error| error.kind() == io::ErrorKind::AlreadyExists;
        goes_away(&path, || assert!(Draft::new(&path, false, ".tmp").is_err_and(exists)));
        goes_away(&path, || {
            let (draft, file) = Draft::new(&path, true, ".tmp").unwrap();
            draft.publish(file, false).unwrap();
        });
        goes_away(&path, || _ = Draft::with_its_name(&path).unwrap());
        assert!(!path.exists());
        // Whoever may never use a file hears of it in the end.
        let mut tries = 0;
        let forbidden = patiently(|| {
            tries += 1;
            Err::<(), _>(io::ErrorKind::PermissionDenied.into())
        });
        assert!(forbidden.is_err() && tries == 8);
    }
}
