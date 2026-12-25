//! The C interface, which `include/fitsio.h` describes.
//!
//! What the caller's pointers point to is up to the caller, as in CFITSIO. Everything else is checked, and no panic
//! crosses this border.

use std::ffi::c_int;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::errors::{self, Done, Fail};
use crate::file::File;
use crate::status::NULL_INPUT_PTR;

mod cards;
mod files;
mod hdus;
mod headers;
mod images;
mod keys;
mod messages;
mod numbers;
mod tables;

/// What CFITSIO's guide calls a "non-CFITSIO program error".
const PROGRAM_ERROR: i32 = 1;

/// What C calls `fitsfile`. Several of them can share a file, and each has a current HDU of its own.
#[repr(C)]
pub struct Handle {
    /// Counted from 0.
    position: c_int,
    /// The file once more, for C to look at.
    members: *const File,
    file: Arc<Mutex<File>>,
}

/// Wait until no other thread uses this. What a panic left behind is still good enough to be closed.
fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Carry out one function. As in CFITSIO, it does nothing when `status` holds an error already, and a new error goes
/// there. The answer is the status.
fn run(status: &mut c_int, work: impl FnOnce() -> Done) -> c_int {
    if *status > 0 {
        *status
    } else {
        answer(status, caught(work))
    }
}

/// The same for a function that works on a file. Before it begins, the file goes to the HDU of the handle.
///
/// # Safety
/// `handle` is NULL, or was opened here and is not closed yet, and no other thread uses it.
unsafe fn with(handle: *mut Handle, status: &mut c_int, work: impl FnOnce(&mut File) -> Done) -> c_int {
    if *status > 0 {
        return *status;
    }
    // SAFETY: the caller says so.
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return answer(status, Err(Fail(NULL_INPUT_PTR)));
    };
    let mut file = lock(&handle.file);
    let done = caught(|| {
        file.move_to(handle.position + 1)?;
        work(&mut file)
    });
    handle.position = file.current();
    file.publish();
    answer(status, done)
}

fn answer(status: &mut c_int, done: Done) -> c_int {
    if let Err(Fail(code)) = done {
        *status = code;
    }
    *status
}

fn caught(work: impl FnOnce() -> Done) -> Done {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| {
        errors::push("this is a bug in bolide, and stderr says where");
        Err(Fail(PROGRAM_ERROR))
    })
}
