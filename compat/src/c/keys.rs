//! Keywords with values of all types.

use std::ffi::{c_char, c_double, c_int, c_longlong, c_void};

use super::messages::{give, take};
use super::{Handle, with};
use crate::cards;
use crate::errors::{Done, Fail, fail, push_line};
use crate::file::File;
use crate::formats::{
    TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TINT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT, TSTRING, TUINT,
    TULONG, TULONGLONG, TUSHORT,
};
use crate::keys::Value;
use crate::status;

/// The room for a name, a value and a comment (`FLEN_KEYWORD`, `FLEN_VALUE`, `FLEN_COMMENT`).
const NAME: usize = 75;
const VALUE: usize = 71;
const COMMENT: usize = 73;

/// Read a value, and give the comment. Both are empty after an error.
///
/// # Safety
/// `name` is a C string, and `comment` is NULL or points to room for 73 bytes.
unsafe fn read(file: &mut File, name: *const c_char, comment: *mut c_char) -> Done<Vec<u8>> {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", comment, COMMENT);
        let (value, text) = file.header.entry(take(name))?;
        give(&text, comment, COMMENT);
        Ok(value)
    }
}

/// # Safety
/// See [`with`], and that `name` is a C string, `value` points to room for 71 bytes, and `comment` for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgkey(
    handle: *mut Handle,
    name: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", value, VALUE);
        give(b"", comment, COMMENT);
        with(handle, status, |file| {
            give(&read(file, name, comment)?, value, VALUE);
            Ok(())
        })
    }
}

/// # Safety
/// As for [`bolide_ffgkey`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgkys(
    handle: *mut Handle,
    name: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { bolide_ffgky(handle, TSTRING, name, value.cast(), comment, status) }
}

/// # Safety
/// As for [`bolide_ffgkey`], but `value` points to a number of the type that `code` says, or to two of them for the complex
/// types.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *mut c_void,
    comment: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let mut read = || read(file, name, comment);
            match code {
                TSTRING => {
                    give(b"", value.cast(), VALUE);
                    give(&cards::string(&read()?)?, value.cast(), VALUE);
                }
                TLOGICAL => value.cast::<c_int>().write(cards::logical(&read()?)?.into()),
                TBYTE => value.cast::<u8>().write(integer(&read()?)?),
                TSBYTE => value.cast::<i8>().write(integer(&read()?)?),
                TUSHORT => value.cast::<u16>().write(integer(&read()?)?),
                TSHORT => value.cast::<i16>().write(integer(&read()?)?),
                TUINT => value.cast::<u32>().write(integer(&read()?)?),
                TINT => value.cast::<i32>().write(integer(&read()?)?),
                TLONG | TLONGLONG => value.cast::<i64>().write(integer(&read()?)?),
                TULONG | TULONGLONG => value.cast::<u64>().write(cards::unsigned(&read()?)?),
                TFLOAT => value.cast::<f32>().write(cards::real32(&read()?)?),
                TDOUBLE => value.cast::<f64>().write(cards::real(&read()?)?),
                TCOMPLEX => {
                    let (real, imaginary) = parts(read(), take(name), "ffgkyc", status::BAD_C2F)?;
                    value
                        .cast::<[f32; 2]>()
                        .write([cards::real32(&real)?, cards::real32(&imaginary)?]);
                }
                TDBLCOMPLEX => {
                    let (real, imaginary) = parts(read(), take(name), "ffgkym", status::BAD_C2D)?;
                    value
                        .cast::<[f64; 2]>()
                        .write([cards::real(&real)?, cards::real(&imaginary)?]);
                }
                _ => return Err(Fail(status::BAD_DATATYPE)),
            }
            Ok(())
        })
    }
}

fn integer<T: TryFrom<i64>>(value: &[u8]) -> Done<T> {
    T::try_from(cards::integer(value)?).map_err(|_| Fail(status::NUM_OVERFLOW))
}

/// The two numbers in a complex value. When there is no such keyword, that is the same error as for another type.
fn parts(value: Done<Vec<u8>>, name: &[u8], function: &str, code: c_int) -> Done<(Vec<u8>, Vec<u8>)> {
    let value = value.unwrap_or_default();
    let Some(numbers) = value.strip_prefix(b"(") else {
        let problem = format!(" does not have a complex value ({function}):");
        push_line([b"keyword ", name, problem.as_bytes()].concat());
        return fail(code, value);
    };
    let end = numbers.iter().position(|&c| c == b')').unwrap_or(numbers.len());
    let mut numbers = numbers[..end].splitn(2, |&c| c == b',');
    let mut next = |before: &[u8]| [before, numbers.next().unwrap_or_default()].concat();
    // There is a blank in the place of the parenthesis, which shows in messages.
    Ok((next(b" "), next(b"")))
}

/// # Safety
/// See [`with`], and that `name` points to room for 75 bytes, `value` for 71, and `comment` for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgkyn(
    handle: *mut Handle,
    number: c_int,
    name: *mut c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", name, NAME);
        give(b"", value, VALUE);
        give(b"", comment, COMMENT);
        with(handle, status, |file| {
            let card = file.record(usize::try_from(number).unwrap_or(0))?;
            let found = cards::name(&card);
            give(found, name, NAME);
            let (text, its_comment) = cards::parse(&card)?;
            give(&text, value, VALUE);
            give(its_comment, comment, COMMENT);
            cards::check_text(found).inspect_err(|_| {
                let message = format!("Name of keyword no. {number} contains illegal character(s): ");
                push_line([message.as_bytes(), found].concat());
                if number % 36 == 0 {
                    push_line("  (This may indicate a missing END keyword).");
                }
            })
        })
    }
}

/// What C calls a pointer to a value, with its type.
///
/// # Safety
/// `value` points to a number of the type that `code` says, to two of them for the complex types, or it is a C string.
unsafe fn value_at<'a>(value: *const c_void, code: c_int) -> Done<Value<'a>> {
    // SAFETY: the caller says so.
    Ok(unsafe {
        match code {
            TSTRING => Value::Text(take(value.cast())),
            TLOGICAL => Value::Logical(value.cast::<c_int>().read() != 0),
            TBYTE => Value::Integer(value.cast::<u8>().read().into()),
            TSBYTE => Value::Integer(value.cast::<i8>().read().into()),
            TUSHORT => Value::Integer(value.cast::<u16>().read().into()),
            TSHORT => Value::Integer(value.cast::<i16>().read().into()),
            TUINT => Value::Integer(value.cast::<u32>().read().into()),
            TINT => Value::Integer(value.cast::<i32>().read().into()),
            TLONG | TLONGLONG => Value::Integer(value.cast::<i64>().read()),
            TULONG | TULONGLONG => Value::Unsigned(value.cast::<u64>().read()),
            TFLOAT => Value::Real32(value.cast::<f32>().read(), -7),
            TDOUBLE => Value::Real(value.cast::<f64>().read(), -15),
            TCOMPLEX => Value::Complex32(value.cast::<[f32; 2]>().read(), -7),
            TDBLCOMPLEX => Value::Complex(value.cast::<[f64; 2]>().read(), -15),
            _ => return Err(Fail(status::BAD_DATATYPE)),
        }
    })
}

/// # Safety
/// See [`with`] and [`value_at`], and that `name` is a C string, and `comment` too or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *const c_void,
    comment: *const c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let value = value_at(value, code)
                .inspect_err(|_| push_line(format!("Bad keyword datatype code: {code} (ffpky)")))?;
            file.add_key(take(name), value, optional(comment))
        })
    }
}

/// # Safety
/// As for [`bolide_ffpky`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffuky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *const c_void,
    comment: *const c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.set_key(take(name), value_at(value, code)?, optional(comment))
        })
    }
}

/// # Safety
/// `text` is NULL or a C string that stays as it is for `'a`.
unsafe fn optional<'a>(text: *const c_char) -> Option<&'a [u8]> {
    // SAFETY: the caller says so.
    (!text.is_null()).then(|| unsafe { take(text) })
}

/// Functions whose names say which type the value has.
macro_rules! writers {
    ($($cover:ident($($argument:ident: $type:ty),*) = $write:ident($value:expr);)*) => { $(
        /// # Safety
        /// See [`with`], and that every text is a C string, but the comment can be NULL. A complex number has two parts.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $cover(
            handle: *mut Handle,
            name: *const c_char,
            $($argument: $type,)*
            comment: *const c_char,
            status: &mut c_int,
        ) -> c_int {
            // SAFETY: the caller says so.
            unsafe { with(handle, status, |file| file.$write(take(name), $value, optional(comment))) }
        }
    )* };
}

writers! {
    bolide_ffpkyd(value: c_double, decimals: c_int) = add_key(Value::Real(value, decimals));
    bolide_ffukyd(value: c_double, decimals: c_int) = set_key(Value::Real(value, decimals));
    bolide_ffpkym(value: &[c_double; 2], decimals: c_int) = add_key(Value::Complex(*value, decimals));
    bolide_ffukym(value: &[c_double; 2], decimals: c_int) = set_key(Value::Complex(*value, decimals));
    bolide_ffpkyu() = add_key(Value::Undefined);
    bolide_ffukyu() = set_key(Value::Undefined);
    bolide_ffmkyj(value: c_longlong) = change_key(Value::Integer(value));
    bolide_ffikyj(value: c_longlong) = insert_key(Value::Integer(value));
    bolide_ffmkys(value: *const c_char) = change_key(Value::Text(take(value)));
    bolide_ffpkls(value: *const c_char) = add_text(take(value));
    bolide_ffukls(value: *const c_char) = set_text(take(value));
}

/// # Safety
/// See [`with`], and that `name` and `card` are C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffucrd(
    handle: *mut Handle,
    name: *const c_char,
    card: *const c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.set_card(take(name), take(card))) }
}

/// # Safety
/// See [`with`], and that `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpcom(handle: *mut Handle, text: *const c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.add_comment("COMMENT", take(text))) }
}

/// # Safety
/// As for [`bolide_ffpcom`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffphis(handle: *mut Handle, text: *const c_char, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.add_comment("HISTORY", take(text))) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpcks(handle: *mut Handle, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::set_checksums) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffupck(handle: *mut Handle, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::update_checksum) }
}
