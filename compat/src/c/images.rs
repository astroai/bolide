//! Creating images, and writing their pixels.

use std::ffi::{c_double, c_float, c_int, c_long, c_void};

use bolide::encode::Codec;

use super::numbers::elements;
use super::{Handle, with};
use crate::compressed::Dithering;
use crate::errors::{Fail, fail};
use crate::formats::{
    TBYTE, TDOUBLE, TFLOAT, TINT, TLONG, TLONGLONG, TSBYTE, TSHORT, TUINT, TULONG, TULONGLONG, TUSHORT,
};
use crate::images;
use crate::status;

/// # Safety
/// See [`with`], and `axes` points to `naxis` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffcrim(
    handle: *mut Handle,
    kind: c_int,
    naxis: c_int,
    axes: *const c_long,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if naxis < 0 {
                return fail(status::BAD_NAXIS, format!("Illegal value for NAXIS keyword: {naxis}"));
            }
            images::create(file, kind, elements(axes, naxis.into()))
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpscl(
    handle: *mut Handle,
    scale: c_double,
    zero: c_double,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| images::set_scale(file, scale, zero)) }
}

type Progress = unsafe extern "C" fn(context: *mut c_void, planned: i64, done: i64);

/// Somebody who wants to know how far the work is.
struct Watcher {
    progress: Option<Progress>,
    context: *mut c_void,
}

// SAFETY: `bolide_fits_write_pixels` demands a function that can run on any thread.
unsafe impl Send for Watcher {}

impl Watcher {
    fn tell(&mut self, planned: i64, done: i64) {
        if let Some(progress) = self.progress {
            // SAFETY: whoever made this says that the function can be called with this context.
            unsafe { progress(self.context, planned, done) }
        }
    }
}

/// # Safety
/// See [`with`], and `pixels` points to `count` numbers of the type `code`. `progress` can be called with `context` on
/// any thread, but never on two at once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_write_pixels(
    handle: *mut Handle,
    code: c_int,
    first: i64,
    count: i64,
    pixels: *const c_void,
    threads: c_int,
    progress: Option<Progress>,
    context: *mut c_void,
    status: &mut c_int,
) -> c_int {
    let mut watcher = Watcher { progress, context };
    let mut tell = |planned, done| watcher.tell(planned, done);
    let threads = threads.max(1) as usize;
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if count < 0 {
                let message = format!("Tried to read or write less than 0 elements: {count}");
                return fail(status::NEG_BYTES, message);
            }
            macro_rules! write {
                ($t:ty) => {
                    images::write::<$t>(
                        file,
                        first,
                        elements(pixels.cast(), count),
                        threads,
                        &mut tell,
                    )
                };
            }
            match code {
                TBYTE => write!(u8),
                TSBYTE => write!(i8),
                TUSHORT => write!(u16),
                TSHORT => write!(i16),
                TUINT => write!(u32),
                TINT => write!(i32),
                TULONG | TULONGLONG => write!(u64),
                TLONG | TLONGLONG => write!(i64),
                TFLOAT => write!(f32),
                TDOUBLE => write!(f64),
                _ => Err(Fail(status::BAD_DATATYPE)),
            }
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_compression_type(
    handle: *mut Handle,
    kind: c_int,
    status: &mut c_int,
) -> c_int {
    let codec = match kind {
        0 => Ok(None),
        11 => Ok(Some(Codec::Rice)),
        21 => Ok(Some(Codec::Gzip { shuffled: false })),
        22 => Ok(Some(Codec::Gzip { shuffled: true })),
        31 => Ok(Some(Codec::Plio)),
        41 => Ok(Some(Codec::Hcompress { scale: 0.0 })),
        51 => Ok(Some(Codec::Bzip2)),
        _ => Err("unknown compression algorithm (fits_set_compression_type)"),
    };
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.request.codec = codec.or_else(|message| fail(status::DATA_COMPRESSION_ERR, message))?;
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `sides` points to `naxis` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_tile_dim(
    handle: *mut Handle,
    naxis: c_int,
    sides: *const c_long,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let Some(tile) = file.request.tile.get_mut(..naxis.max(0) as usize) else {
                let message = "illegal number of tile dimensions (fits_set_tile_dim)";
                return fail(status::BAD_DIMEN, message);
            };
            tile.copy_from_slice(elements(sides, naxis.into()));
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_quantize_level(
    handle: *mut Handle,
    level: c_float,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.request.level = (level != 0.0).then_some(level);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_quantize_method(
    handle: *mut Handle,
    method: c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.request.dithering = match method {
                -1 => Dithering::No,
                0 | 1 => Dithering::Subtractive,
                2 => Dithering::SubtractiveButZero,
                _ => {
                    let message = "illegal dithering value (fits_set_quantize_method)";
                    return fail(status::DATA_COMPRESSION_ERR, message);
                }
            };
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_dither_seed(handle: *mut Handle, seed: c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if !(0..=10_000).contains(&seed) {
                let message = "illegal dithering seed value (fits_set_dither_seed)";
                return fail(status::DATA_COMPRESSION_ERR, message);
            }
            file.request.seed = seed;
            Ok(())
        })
    }
}
