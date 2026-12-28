//! What Windows does in another way than all others, for whoever works with files below the standard library.

#[cfg(unix)]
use std::fs::{File, TryLockError};
#[cfg(unix)]
use std::io;
#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

#[cfg(windows)]
#[path = "system/windows.rs"]
mod windows;
#[cfg(windows)]
pub use windows::{About, FileExt, about, about_at, is_remote, share_lock, try_lock, unlock};
#[cfg(windows)]
pub(crate) use windows::{MANY_AT_ONCE, available_memory, busy, rename_if_new};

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
