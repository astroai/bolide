//! HDUs and bytes.

use std::ffi::{c_char, c_int, c_long, c_ulong, c_void};
use std::slice;

use super::cards::set;
use super::messages::take;
use super::{Handle, with};
use crate::errors::Fail;
use crate::file::Insert;
use crate::status;

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffthdu(handle: *mut Handle, count: Option<&mut c_int>, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            set(count, file.count()?);
            Ok(())
        })
    }
}

/// # Safety
/// `handle` is open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffghdn(handle: *const Handle, number: Option<&mut c_int>) -> c_int {
    // SAFETY: the caller says so.
    let current = unsafe { handle.as_ref() }.map_or(0, |handle| handle.position + 1);
    set(number, current);
    current
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffghdt(handle: *mut Handle, kind: Option<&mut c_int>, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            set(kind, file.kind()?);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffmahd(
    handle: *mut Handle,
    number: c_int,
    kind: Option<&mut c_int>,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.move_to(number)?;
            if kind.is_some() {
                set(kind, file.kind()?);
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffmnhd(
    handle: *mut Handle,
    kind: c_int,
    name: *const c_char,
    version: c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.move_to_name(kind, take(name), version)) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffghadll(
    handle: *mut Handle,
    header: Option<&mut i64>,
    data: Option<&mut i64>,
    end: Option<&mut i64>,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.define()?;
            set(header, file.start());
            set(data, file.layout.datastart);
            set(end, file.next_start());
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffrdef(handle: *mut Handle, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.redefine()) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffhdef(handle: *mut Handle, cards: c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.reserve(cards.into())) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffiblk(
    handle: *mut Handle,
    blocks: c_long,
    place: c_int,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match place {
            0 => file.insert_blocks(blocks, Insert::Header),
            1 => file.insert_blocks(blocks, Insert::Data),
            // CFITSIO can also insert them before the first HDU, but torchfits never does.
            _ => Err(Fail(status::BAD_OPTION)),
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffshft(
    handle: *mut Handle,
    first: i64,
    length: i64,
    by: i64,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.shift(first, length, by)) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffmbyt(handle: *mut Handle, at: i64, may_grow: c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.seek(at, may_grow != 0)) }
}

/// # Safety
/// See [`with`], and `bytes` points to so many bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgbyt(
    handle: *mut Handle,
    length: i64,
    bytes: *mut c_void,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match usize::try_from(length) {
            Ok(0) => Ok(()),
            Ok(length) => file.read(slice::from_raw_parts_mut(bytes.cast(), length)),
            Err(_) => Err(Fail(status::NEG_BYTES)),
        })
    }
}

/// # Safety
/// See [`with`], and `bytes` points to so many bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffpbyt(
    handle: *mut Handle,
    length: i64,
    bytes: *const c_void,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match usize::try_from(length) {
            Ok(0) => Ok(()),
            Ok(length) => file.write(slice::from_raw_parts(bytes.cast(), length)),
            Err(_) => Err(Fail(status::NEG_BYTES)),
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffcsum(
    handle: *mut Handle,
    blocks: c_long,
    sum: &mut c_ulong,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            *sum = file.checksum(blocks, *sum as u32)?.into();
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_is_compressed_image(handle: *mut Handle, status: &mut c_int) -> c_int {
    let mut is_compressed = false;
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.define()?;
            is_compressed = file.layout.compressimg != 0;
            Ok(())
        });
    }
    is_compressed.into()
}

/// # Safety
/// See [`with`], and `axes` points to room for `most` numbers or to NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgiprll(
    handle: *mut Handle,
    most: c_int,
    bitpix: Option<&mut c_int>,
    naxis: Option<&mut c_int>,
    axes: *mut i64,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so, and the last function writes at most `most` numbers.
    unsafe {
        if let Some(bitpix) = bitpix {
            bolide_ffgidt(handle, bitpix, status);
        }
        if let Some(naxis) = naxis {
            bolide_ffgidm(handle, naxis, status);
        }
        if axes.is_null() {
            *status
        } else {
            bolide_ffgisz(handle, most, axes, status)
        }
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgidt(handle: *mut Handle, bitpix: &mut c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            *bitpix = file.type_of_image()?;
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgidm(handle: *mut Handle, naxis: &mut c_int, status: &mut c_int) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            *naxis = file.size_of_image()?.len() as c_int;
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `axes` points to room for `most` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_ffgisz(
    handle: *mut Handle,
    most: c_int,
    axes: *mut c_long,
    status: &mut c_int,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            for (i, &length) in file.size_of_image()?.iter().take(most.max(0) as usize).enumerate() {
                axes.add(i).write(length);
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `starts` points to `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bolide_fits_set_hdu_starts(
    handle: *mut Handle,
    starts: *const i64,
    count: c_int,
    status: &mut c_int,
) -> c_int {
    let count = if starts.is_null() { 0 } else { count.max(0) as usize };
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if count > 0 {
                file.know(slice::from_raw_parts(starts, count));
            }
            Ok(())
        })
    }
}
