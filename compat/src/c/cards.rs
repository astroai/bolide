//! Cards and formats, without a file.

use std::ffi::{c_char, c_double, c_int, c_long};

use super::messages::{give, take};
use super::run;
use crate::cards;
use crate::errors::Fail;
use crate::formats;
use crate::status::BAD_INDEX_KEY;

/// # Safety
/// `root` is a C string, and `name` points to room for 75 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffkeyn(
    root: *const c_char,
    value: c_int,
    name: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    let (root, give) = unsafe { (take(root), |text: &[u8]| give(text, name, 75)) };
    give(b"");
    if root.is_empty() || value < 0 {
        *status = BAD_INDEX_KEY;
        return *status;
    }
    // The root stays there when the number does not fit.
    give(cards::without_blanks_at_end(root));
    match cards::numbered(root, value) {
        Ok(name) => give(&name),
        Err(Fail(code)) => *status = code,
    }
    *status
}

/// # Safety
/// `name`, `value` and `comment` are C strings, `comment` may be NULL, and `card` points to room for 81 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffmkky(
    name: *const c_char,
    value: *const c_char,
    comment: *const c_char,
    card: *mut c_char,
    status: &mut c_int,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        unsafe {
            give(b"", card, 81);
            give(&cards::make(take(name), take(value), take(comment))?, card, 81);
        }
        Ok(())
    })
}

/// # Safety
/// `card` is a C string, `value` points to room for 71 bytes, and `comment` to room for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpsvc(
    card: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: &mut c_int,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        unsafe {
            give(b"", value, 71);
            give(b"", comment, 73);
            let (text, its_comment) = cards::parse(take(card))?;
            give(&text, value, 71);
            give(its_comment, comment, 73);
        }
        Ok(())
    })
}

/// # Safety
/// `value` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffdtyp(value: *const c_char, kind: &mut c_char, status: &mut c_int) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        *kind = cards::kind(unsafe { take(value) })? as c_char;
        Ok(())
    })
}

/// # Safety
/// `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffc2dd(text: *const c_char, number: &mut c_double, status: &mut c_int) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let (value, done) = cards::number(unsafe { take(text) }, false);
        *number = value;
        done
    })
}

/// # Safety
/// `tform` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffbnfm(
    tform: *const c_char,
    code: Option<&mut c_int>,
    repeat: Option<&mut c_long>,
    width: Option<&mut c_long>,
    status: &mut c_int,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let found = formats::binary(unsafe { take(tform) });
        let format = found.unwrap_or(formats::Binary {
            code: 0,
            repeat: 0,
            width: 0,
        });
        set(code, format.code);
        set(repeat, format.repeat);
        set(width, format.width);
        found.map(|_| ())
    })
}

/// # Safety
/// `tform` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffasfm(
    tform: *const c_char,
    code: Option<&mut c_int>,
    width: Option<&mut c_long>,
    decimals: Option<&mut c_int>,
    status: &mut c_int,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let found = formats::ascii(unsafe { take(tform) });
        let format = found.unwrap_or(formats::Ascii {
            code: 0,
            width: 0,
            decimals: 0,
        });
        set(code, format.code);
        set(width, format.width);
        set(decimals, format.decimals);
        found.map(|_| ())
    })
}

/// Give an answer to a caller who may not want it.
pub(super) fn set<T>(to: Option<&mut T>, value: T) {
    if let Some(to) = to {
        *to = value;
    }
}
