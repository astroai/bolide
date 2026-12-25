//! Tables: their columns and rows, and the values in them.

use std::ffi::{c_char, c_double, c_int, c_long, c_uchar, c_void};

use super::cards::set;
use super::messages::{give, take};
use super::numbers::{elements, elements_mut};
use super::{Handle, with};
use crate::cells;
use crate::errors::{Done, Fail, fail_line};
use crate::file::File;
use crate::formats::{
    Binary, TBIT, TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TINT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT,
    TSTRING, TUINT, TULONG, TULONGLONG, TUSHORT,
};
use crate::heap;
use crate::status;
use crate::structure::{self, c_text};
use crate::tables::{self, New};

/// # Safety
/// See [`with`]. `names`, `formats` and `units` point to `count` C strings each, but `units` can be NULL, and so can
/// `name`, which is one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffcrtb(
    handle: *mut Handle,
    kind: c_int,
    rows: i64,
    count: c_int,
    names: *const *const c_char,
    formats: *const *const c_char,
    units: *const *const c_char,
    name: *const c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let count = usize::try_from(count).map_err(|_| Fail(status::BAD_TFIELDS))?;
            let text = |texts: *const *const c_char, index| {
                if texts.is_null() { b"" } else { take(*texts.add(index)) }
            };
            let columns: Vec<_> = (0..count)
                .map(|index| New {
                    name: text(names, index),
                    format: text(formats, index),
                    unit: text(units, index),
                })
                .collect();
            tables::create(file, kind, rows, &columns, take(name))
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgnrw(handle: *mut Handle, rows: Option<&mut c_long>, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            set(rows, tables::rows(file)?);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgncl(handle: *mut Handle, count: Option<&mut c_int>, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            tables::rows(file)?;
            set(count, file.columns.len() as c_int);
            Ok(())
        })
    }
}

/// Type, repeat and width of a column, for somebody who may not want all of them.
fn answer(format: Binary, code: Option<&mut c_int>, repeat: Option<&mut i64>, width: Option<&mut i64>) -> Done {
    set(code, format.code);
    set(repeat, format.repeat);
    set(width, format.width);
    Ok(())
}

macro_rules! formats {
    ($($name:ident, $function:path;)*) => { $(
        /// # Safety
        /// See [`with`].
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            handle: *mut Handle,
            column: c_int,
            code: Option<&mut c_int>,
            repeat: Option<&mut i64>,
            width: Option<&mut i64>,
            status: &mut c_int,
        ) -> c_int {
            // SAFETY: the caller says so.
            unsafe { with(handle, status, |file| answer($function(file, column)?, code, repeat, width)) }
        }
    )* };
}

formats! {
    bolide_ffgtcl, tables::format;
    bolide_ffgtclll, tables::format;
    bolide_ffeqty, tables::scaled_format;
}

/// # Safety
/// See [`with`]. The texts point to room for 70 bytes (`name`), 71 (`unit` and `display`), 10 (`format`) and 20
/// (`missing`), or are NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgacl(
    handle: *mut Handle,
    column: c_int,
    name: *mut c_char,
    start: Option<&mut c_long>,
    unit: *mut c_char,
    format: *mut c_char,
    scale: Option<&mut c_double>,
    zero: Option<&mut c_double>,
    missing: *mut c_char,
    display: *mut c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let found = tables::column(file, column)?;
            give(found.name(), name, 70);
            set(start, found.tbcol.saturating_add(1));
            give(found.format(), format, 10);
            set(scale, found.tscale);
            set(zero, found.tzero);
            give(c_text(&found.strnull), missing, 20);
            for (root, to) in [("TUNIT", unit), ("TDISP", display)] {
                if !to.is_null() {
                    let text = file.header.text(format!("{root}{column}").as_bytes());
                    give(&text.unwrap_or_default(), to, 71);
                }
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgcno(
    handle: *mut Handle,
    sees_case: c_int,
    name: *const c_char,
    column: &mut c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            *column = 0;
            file.define()?;
            let (found, done) = structure::find_column(&file.columns, take(name), sees_case != 0);
            *column = found;
            done
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fftscl(
    handle: *mut Handle,
    column: c_int,
    scale: c_double,
    zero: c_double,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| tables::set_scale(file, column, scale, zero)) }
}

/// # Safety
/// See [`with`], and `bytes` points to room for `count` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgtbb(
    handle: *mut Handle,
    row: i64,
    first: i64,
    count: i64,
    bytes: *mut c_uchar,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            tables::read_bytes(file, row, first, elements_mut(bytes, count))
        })
    }
}

/// # Safety
/// See [`with`], and `bytes` points to `count` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffptbb(
    handle: *mut Handle,
    row: i64,
    first: i64,
    count: i64,
    bytes: *const c_uchar,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            tables::write_bytes(file, row, first, elements(bytes, count))
        })
    }
}

/// # Safety
/// See [`with`]. `lengths` and `offsets` point to room for `count` numbers each, or are NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgdessll(
    handle: *mut Handle,
    column: c_int,
    first: i64,
    count: i64,
    lengths: *mut i64,
    offsets: *mut i64,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so, and there are not more than `count` descriptors.
    unsafe {
        with(handle, status, |file| {
            let mut index = 0;
            heap::descriptors(file, column, first, count, |found| {
                for (to, value) in [(lengths, found.length), (offsets, found.offset)] {
                    if !to.is_null() {
                        *to.add(index) = value;
                    }
                }
                index += 1;
            })
        })
    }
}

// ---- values ----

fn check_count(count: i64) -> Done {
    if count < 0 {
        let message = format!("Tried to read or write less than 0 elements: {count}");
        return fail_line(status::NEG_BYTES, message);
    }
    Ok(())
}

/// Carry out something for the type of numbers that `code` means. Complex numbers are pairs of real ones.
macro_rules! numbers {
    ($code:expr, $number:ident, $parts:ident => $work:expr) => {
        numbers! { @ $code, $number, $parts, $work;
            TBYTE, u8, 1; TSBYTE, i8, 1; TUSHORT, u16, 1; TSHORT, i16, 1; TUINT, u32, 1; TINT, i32, 1;
            TULONG, u64, 1; TLONG, i64, 1; TULONGLONG, u64, 1; TLONGLONG, i64, 1; TFLOAT, f32, 1; TDOUBLE, f64, 1;
            TCOMPLEX, f32, 2; TDBLCOMPLEX, f64, 2;
        }
    };
    (@ $code:expr, $number:ident, $parts:ident, $work:expr; $($name:ident, $type:ty, $count:literal;)*) => {
        match $code {
            $( $name => {
                type $number = $type;
                #[allow(non_upper_case_globals)]
                const $parts: i64 = $count;
                $work
            } )*
            _ => Err(Fail(status::BAD_DATATYPE)),
        }
    };
}

/// The number of a part, counted from 1, that an element begins with.
fn first_part(first: i64, parts: i64) -> i64 {
    first.saturating_sub(1).saturating_mul(parts).saturating_add(1)
}

/// # Safety
/// See [`bolide_ffpcn`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpcl(
    handle: *mut Handle,
    code: c_int,
    column: c_int,
    row: i64,
    first: i64,
    count: i64,
    values: *const c_void,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        bolide_ffpcn(
            handle,
            code,
            column,
            row,
            first,
            count,
            values,
            std::ptr::null(),
            status,
        )
    }
}

/// Write values, of which those that are equal to `missing` are missing, unless that is NULL.
///
/// # Safety
/// See [`with`]. `values` points to `count` elements of the type `code`, and `missing` to one. Texts are C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpcn(
    handle: *mut Handle,
    code: c_int,
    column: c_int,
    row: i64,
    first: i64,
    count: i64,
    values: *const c_void,
    missing: *const c_void,
    status: &mut c_int,
) -> c_int {
    let work = |file: &mut File| {
        check_count(count)?;
        // SAFETY: the caller says so.
        unsafe {
            match code {
                TLOGICAL => {
                    let missing = missing.cast::<u8>().as_ref().copied();
                    cells::write_logicals(file, column, row, first, elements(values.cast(), count), missing)
                }
                TBIT if missing.is_null() => {
                    cells::write_bits(file, column, row, first, elements(values.cast(), count))
                }
                TSTRING if missing.is_null() => {
                    let texts = elements(values.cast::<*const c_char>(), count);
                    let texts: Vec<_> = texts.iter().map(|&text| take(text)).collect();
                    cells::write_texts(file, column, row, first, &texts)
                }
                code => numbers!(code, T, PARTS => {
                    let values = elements(values.cast::<T>(), count.saturating_mul(PARTS));
                    let first = first_part(first, PARTS);
                    match missing.cast::<T>().as_ref() {
                        None => cells::write(file, column, row, first, values),
                        Some(&missing) => cells::write_with_missing(file, column, row, first, values, missing),
                    }
                }),
            }
        }
    };
    // SAFETY: the caller says so.
    unsafe { with(handle, status, work) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpclu(
    handle: *mut Handle,
    column: c_int,
    row: i64,
    first: i64,
    count: i64,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            cells::write_missing(file, column, row, first, count)
        })
    }
}

// ---- changes of shape ----

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffirow(handle: *mut Handle, after: i64, count: i64, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| tables::insert_rows(file, after, count)) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffdrow(handle: *mut Handle, first: i64, count: i64, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| tables::delete_rows(file, first, count)) }
}

/// # Safety
/// See [`with`], and `name` and `format` are C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fficol(
    handle: *mut Handle,
    column: c_int,
    name: *const c_char,
    format: *const c_char,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            tables::insert_column(file, column, take(name), take(format))
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffdcol(handle: *mut Handle, column: c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| tables::delete_column(file, column)) }
}
