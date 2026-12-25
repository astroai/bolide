//! Opening, creating, flushing and closing files.

use std::ffi::{c_char, c_int};
use std::fs;
use std::os::fd::{AsRawFd, IntoRawFd};
use std::os::unix::fs::MetadataExt;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::messages::{give, take};
use super::{Handle, answer, caught, run, with};
use crate::errors::{Done, Fail, fail, push};
use crate::file::File;
use crate::names::{Existing, New};
use crate::open;
use crate::status;
use crate::storage::Storage;

/// The version of CFITSIO's interface that `fitsio.h` describes.
const SONAME: c_int = 10;

unsafe extern "C" {
    fn close(descriptor: c_int) -> c_int;
}

/// Files on disk that are open for writing. Who opens one of them for writing once more gets a handle on the same
/// [`File`], as in CFITSIO, because two that do not know of each other would undo each other's changes.
static WRITTEN: Mutex<Vec<Written>> = Mutex::new(Vec::new());

struct Written {
    device: u64,
    inode: u64,
    file: *mut File,
}

// SAFETY: from here, the pointer only gets into new handles, and the caller uses all handles on a file from one thread
// at a time. Only `open_count` can change at any time, so that belongs to the lock.
unsafe impl Send for Written {}

fn written() -> MutexGuard<'static, Vec<Written>> {
    WRITTEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Which file on disk it is.
fn identity(storage: &Storage) -> Option<(u64, u64)> {
    let about = storage.file()?.metadata().ok()?;
    Some((about.dev(), about.ino()))
}

impl Handle {
    /// The first handle on a file. If it can be written, others can find it.
    fn new(mut file: File, written: Option<&mut Vec<Written>>) -> Handle {
        let identity = written.and_then(|written| Some((written, identity(file.storage())?)));
        file.publish();
        let position = file.current();
        let file = Box::into_raw(Box::new(file));
        if let Some((written, (device, inode))) = identity {
            written.push(Written { device, inode, file });
        }
        Handle { position, file }
    }

    fn open(name: &Existing, is_writable: bool) -> Done<Handle> {
        // A section is a copy of what is on the disk, so the file is not shared with others who write to it.
        let mut written = (is_writable && name.section.is_none()).then(written);
        let storage = open::find(name, is_writable)?;
        let known = written.as_ref().and_then(|written| {
            let (device, inode) = identity(&storage)?;
            written.iter().find(|file| (file.device, file.inode) == (device, inode))
        });
        let mut handle = if let Some(&Written { file, .. }) = known {
            // SAFETY: a file is in this list until its last handle is closed, and this is the lock for `open_count`.
            unsafe { (*file).open_count += 1 };
            Handle { position: 0, file }
        } else {
            let file = open::begin(name, storage, is_writable)?;
            Handle::new(file, written.as_deref_mut())
        };
        drop(written);
        // SAFETY: a handle always has a file, and the caller says that no other thread uses it now.
        let file = unsafe { &mut *handle.file };
        let done = name.extension.as_ref().map_or(Ok(()), |to| open::go_to(file, to));
        let copy = done.and_then(|()| {
            let section = name.section.as_ref();
            section
                .map(|section| open::copy_section(file, name, section))
                .transpose()
        });
        // Without a name for it, this is the first HDU, wherever others who have the file are.
        if name.extension.is_some() || name.section.is_some() {
            handle.position = file.current();
        }
        file.publish();
        match copy {
            Ok(None) => Ok(handle),
            Ok(Some(copy)) => handle.close(true).map(|()| Handle::new(copy, None)),
            Err(error) => {
                let _ = handle.close(false);
                Err(error)
            }
        }
    }

    fn create(name: &New) -> Done<Handle> {
        Ok(Handle::new(open::create(name)?, Some(&mut written())))
    }

    /// Close the file if this is the last handle on it. After an error, nothing is added to the file anymore, but what
    /// was written before gets into it.
    fn close(self, is_fine: bool) -> Done {
        // SAFETY: a handle always has a file, and the caller says that no other thread uses it now.
        let file = unsafe { &mut *self.file };
        let mut done = Ok(());
        if is_fine {
            done = if file.current() == self.position {
                file.finish()
            } else {
                file.move_to(self.position + 1)
            };
        }
        done = done.and(file.flush());
        file.publish();
        let written = file.is_writable().then(written);
        file.open_count -= 1;
        if file.open_count > 0 {
            return done;
        }
        if let Some(mut written) = written {
            written.retain(|other| other.file != self.file);
        }
        // SAFETY: the pointer comes from `Handle::new`, and this was the last handle that had it.
        let file = *unsafe { Box::from_raw(self.file) };
        let name = file.name.clone();
        done.and(file.end().and_then(close_disk).inspect_err(|_| {
            push("failed to close the following file: (ffclos)");
            push(&name);
        }))
    }
}

/// Storage behind a network can tell only now that there was no room for something.
fn close_disk(file: Option<fs::File>) -> Done {
    // SAFETY: the descriptor is valid, and nobody else has it.
    match file.map(|file| unsafe { close(file.into_raw_fd()) }) {
        None | Some(0) => Ok(()),
        Some(_) => Err(Fail(status::FILE_NOT_CLOSED)),
    }
}

fn hand_over(to: &mut *mut Handle, status: &mut c_int, open: impl FnOnce() -> Done<Handle>) -> c_int {
    *to = std::ptr::null_mut();
    run(status, || {
        *to = Box::into_raw(Box::new(open()?));
        Ok(())
    })
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffdkopn(
    handle: &mut *mut Handle,
    name: *const c_char,
    mode: c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::open(&Existing::literal(name)?, mode != 0))
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffopentest(
    soname: c_int,
    handle: &mut *mut Handle,
    name: *const c_char,
    mode: c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || {
        if soname != SONAME {
            return fail(
                status::FILE_NOT_OPENED,
                "this program was compiled with another fitsio.h",
            );
        }
        Handle::open(&Existing::parse(name)?, mode != 0)
    })
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffdkinit(handle: &mut *mut Handle, name: *const c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::create(&New::literal(name)?))
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffinit(handle: &mut *mut Handle, name: *const c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::create(&New::parse(name)?))
}

/// # Safety
/// `handle` is open, and `name` points to room for 1025 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffflnm(handle: *const Handle, name: *mut c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        match handle.as_ref() {
            Some(handle) => give(&(*handle.file).name, name, 1025),
            None => return answer(status, Err(Fail(status::NULL_INPUT_PTR))),
        }
    }
    *status
}

/// # Safety
/// `handle` is open, and `driver` points to room for 20 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffurlt(handle: *const Handle, driver: *mut c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        match handle.as_ref() {
            Some(handle) => give((*handle.file).storage().driver.as_bytes(), driver, 20),
            None => return answer(status, Err(Fail(status::NULL_INPUT_PTR))),
        }
    }
    *status
}

/// The descriptor of the file, or -1 if it is only in memory. It still belongs to the file.
///
/// # Safety
/// `handle` is NULL or open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_get_diskfile_fd(handle: *const Handle) -> c_int {
    // SAFETY: the caller says so.
    let file = unsafe { handle.as_ref().map(|handle| &*handle.file) };
    let disk = file.and_then(|file| file.storage().file());
    disk.map_or(-1, AsRawFd::as_raw_fd)
}

/// The bytes of a file that is only in memory, and how many there are, or NULL if it is on disk. They stay where they
/// are until somebody writes to the file or closes it.
///
/// # Safety
/// `handle` is NULL or open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_get_memory(handle: *const Handle, size: &mut i64) -> *const u8 {
    // SAFETY: the caller says so.
    let file = unsafe { handle.as_ref().map(|handle| &*handle.file) };
    let bytes = file.and_then(|file| file.storage().bytes());
    *size = bytes.map_or(0, <[u8]>::len) as i64;
    bytes.map_or(std::ptr::null(), <[u8]>::as_ptr)
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffflus(handle: *mut Handle, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::save) }
}

/// This also works after an error, which then stays the answer.
///
/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffflsh(handle: *mut Handle, _clear: c_int, status: &mut c_int) -> c_int {
    let mut here = 0;
    // SAFETY: the caller says so.
    unsafe { with(handle, &mut here, File::flush) };
    if *status <= 0 {
        *status = here;
    }
    *status
}

/// The handle is gone afterwards, whatever the answer is.
///
/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffclos(handle: *mut Handle, status: &mut c_int) -> c_int {
    if handle.is_null() {
        *status = status::NULL_INPUT_PTR;
        return *status;
    }
    // SAFETY: the caller says so. Handles come from `hand_over`, and nobody uses this one afterwards.
    let handle = *unsafe { Box::from_raw(handle) };
    let is_fine = *status <= 0;
    let done = caught(|| handle.close(is_fine));
    if is_fine { answer(status, done) } else { *status }
}

/// There is nothing to prepare.
#[unsafe(no_mangle)]
pub extern "C" fn bolide_fits_init_cfitsio() -> c_int {
    0
}
