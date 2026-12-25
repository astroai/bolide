use std::ffi::{CStr, c_char, c_int};

use crate::errors;
use crate::status;

/// Copy a text to the caller, who has room for `size` bytes with the 0 at the end, or does not want it.
///
/// # Safety
/// `to` is NULL, or points to room for `size` bytes, and `size` is not 0.
pub(super) unsafe fn give(text: &[u8], to: *mut c_char, size: usize) {
    if to.is_null() {
        return;
    }
    let length = text.len().min(size - 1);
    // SAFETY: the caller says that there is room for `length + 1` bytes.
    unsafe {
        to.copy_from_nonoverlapping(text.as_ptr().cast(), length);
        to.add(length).write(0);
    }
}

/// The text of a C string, which is empty when there is none.
///
/// # Safety
/// `text` is NULL or a C string that stays as it is for `'a`.
pub(super) unsafe fn take<'a>(text: *const c_char) -> &'a [u8] {
    // SAFETY: the caller says so.
    if text.is_null() {
        b""
    } else {
        unsafe { CStr::from_ptr(text) }.to_bytes()
    }
}

/// # Safety
/// `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpmsg(text: *const c_char) {
    // SAFETY: the caller says so.
    errors::push(unsafe { take(text) });
}

/// # Safety
/// `text` points to room for 81 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgmsg(text: *mut c_char) -> c_int {
    let message = errors::pop();
    // SAFETY: the caller says so.
    unsafe { give(message.as_deref().unwrap_or_default(), text, 81) };
    message.map_or(0, |message| c_int::from(message[0] as c_char))
}

/// # Safety
/// `text` points to room for 31 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgerr(status: c_int, text: *mut c_char) {
    // SAFETY: the caller says so.
    unsafe { give(status::text(status).as_bytes(), text, 31) }
}

#[unsafe(no_mangle)]
pub extern "C" fn bolide_ffcmsg() {
    errors::clear();
}

#[unsafe(no_mangle)]
pub extern "C" fn bolide_ffpmrk() {
    errors::mark();
}

#[unsafe(no_mangle)]
pub extern "C" fn bolide_ffcmrk() {
    errors::clear_to_mark();
}
