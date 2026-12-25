//! Numbers in memory, which torchfits converts on its own.

use std::ffi::{c_char, c_double, c_int, c_long, c_longlong, c_short};
use std::slice::{from_raw_parts, from_raw_parts_mut};

use super::messages::take;
use super::run;
use crate::errors::{Done, Fail};
use crate::numbers::{self, Fields, Found, Meaning};
use crate::status;

/// An array from C, whose address does not matter when it is empty.
///
/// # Safety
/// `values` points to `count` elements, unless `count` is not positive.
pub(super) unsafe fn elements<'a, T>(values: *const T, count: c_long) -> &'a [T] {
    match usize::try_from(count) {
        // SAFETY: the caller says so.
        Ok(count) if count > 0 => unsafe { from_raw_parts(values, count) },
        _ => &[],
    }
}

/// The same for an array to write into.
///
/// # Safety
/// `values` points to `count` elements, unless `count` is not positive, and nothing else uses them.
pub(super) unsafe fn elements_mut<'a, T>(values: *mut T, count: c_long) -> &'a mut [T] {
    match usize::try_from(count) {
        // SAFETY: the caller says so.
        Ok(count) if count > 0 => unsafe { from_raw_parts_mut(values, count) },
        _ => &mut [],
    }
}

/// The status that CFITSIO's converters use among themselves for a number that did not fit.
fn answer(found: Found, any_missing: Option<&mut c_int>) -> Done {
    if let Some(any_missing) = any_missing.filter(|_| found.missing) {
        *any_missing = 1;
    }
    if found.overflow {
        Err(Fail(status::OVERFLOW_ERR))
    } else {
        Ok(())
    }
}

/// What missing values become. CFITSIO can also mark them in an array, which nobody asks for.
fn instead<T>(check: c_int, value: T) -> Done<Option<T>> {
    match check {
        0 => Ok(None),
        1 => Ok(Some(value)),
        _ => Err(Fail(status::BAD_OPTION)),
    }
}

macro_rules! from_text {
    ($($name:ident, $number:ty;)*) => { $(
        /// # Safety
        /// `input` points to `count` fields of `width` bytes, `output` to `count` numbers, and `blank` is a C string.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            input: *const c_char,
            count: c_long,
            scale: c_double,
            zero: c_double,
            width: c_long,
            power: c_double,
            check: c_int,
            blank: *const c_char,
            value: $number,
            _marks: *mut c_char,
            any_missing: Option<&mut c_int>,
            output: *mut $number,
            status: &mut c_int,
        ) -> c_int {
            run(status, || {
                let size = count.max(0).checked_mul(width.max(0)).ok_or(Fail(status::BAD_DIMEN))?;
                // SAFETY: the caller says so.
                let (input, output, blank) =
                    unsafe { (elements(input.cast(), size), elements_mut(output, count), take(blank)) };
                // The text \1 says that no field is missing.
                let blank = Some(blank).filter(|blank| !blank.starts_with(b"\x01"));
                let width = usize::try_from(width).unwrap_or(0);
                let fields = Fields { width, meaning: Meaning { scale, zero }, blank, power };
                answer(numbers::read_text(input, width, &fields, instead(check, value)?, output)?, any_missing)
            })
        }
    )* };
}

from_text! {
    bolide_fffstri2, c_short;
    bolide_fffstrint, c_int;
    bolide_fffstri8, c_longlong;
}
