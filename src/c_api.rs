//! The C interface, which `include/bolide_core.h` describes.
//!
//! References in these signatures are pointers in C. What they point to is up to the caller, everything else is
//! checked, and no panic crosses this border.

use std::cell::RefCell;
use std::ffi::{CStr, CString, OsStr, c_char};
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::{ptr, slice};

use crate::disk::Reading;
use crate::image::{Cost, Image, Options};
use crate::kernels::{HcompressBoxes, Kernels, RiceCells, ToFloat32};
use crate::rice::State;
use crate::{Error, Result};

const OK: i32 = 0;
const ARGUMENT: i32 = 1;
const FILE: i32 = 2;
const INTERNAL: i32 = 3;

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
}

/// `rl_layout`
#[repr(C)]
pub struct RawLayout {
    hdu: i64,
    height: i64,
    width: i64,
    tile_height: i64,
    tile_width: i64,
    tiles: i64,
    cell_px: i64,
    bytepix: i32,
    block: i32,
}

/// `rl_tile`
#[repr(C)]
pub struct RawTile {
    pixels: i64,
    bytes: i64,
    cells: i64,
    states: *const State,
}

/// Do some work, and turn a failure into a code and a text.
fn run(work: impl FnOnce() -> Result<()>) -> i32 {
    let (code, text) = match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(())) => return OK,
        Ok(Err(Error::Argument(text))) => (ARGUMENT, text),
        Ok(Err(Error::File(text))) => (FILE, text),
        Err(_) => (INTERNAL, "this is a bug in bolide, and stderr says where".to_string()),
    };
    ERROR.set(CString::new(text.replace('\0', "?")).unwrap_or_default());
    code
}

/// A number that cannot be negative.
fn size(name: &str, value: i64) -> Result<usize> {
    value
        .try_into()
        .map_err(|_| Error::Argument(format!("{name} = {value} is negative")))
}

/// # Safety
/// `text` is null or a C string that lives as long as the result.
unsafe fn path<'a>(text: *const c_char) -> Option<&'a Path> {
    // SAFETY: the caller says so.
    (!text.is_null()).then(|| Path::new(OsStr::from_bytes(unsafe { CStr::from_ptr(text) }.to_bytes())))
}

/// # Safety
/// `corners` points to `n` pairs that live as long as the result.
unsafe fn pairs<'a>(corners: *const [i64; 2], n: i64) -> Result<&'a [[i64; 2]]> {
    match size("n", n)? {
        0 => Ok(&[]),
        _ if corners.is_null() => Err(Error::Argument("the corners are missing".to_string())),
        // SAFETY: the caller says so.
        n => Ok(unsafe { slice::from_raw_parts(corners, n) }),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_error() -> *const c_char {
    ERROR.with_borrow(|text| text.as_ptr())
}

/// # Safety
/// `file` and `index` are null or C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_open(
    file: *const c_char,
    hdu: i64,
    index: *const c_char,
    cell_px: i64,
    keep: i32,
    readers: i32,
    gap: i64,
    image: &mut MaybeUninit<*mut Image>,
) -> i32 {
    image.write(ptr::null_mut());
    run(|| {
        // SAFETY: the caller says so.
        let (file, index) = unsafe { (path(file), path(index)) };
        let file = file.ok_or_else(|| Error::Argument("the path is missing".to_string()))?;
        let hdu = if hdu == -1 { None } else { Some(size("hdu", hdu)?) };
        let (cell_px, readers) = (size("cell_px", cell_px)?, size("readers", readers.into())?);
        let reading = Reading {
            readers: if readers == 0 { None } else { Some(readers) },
            gap: if gap == -1 {
                None
            } else {
                Some(size("gap", gap)? as u64)
            },
        };
        let options = Options {
            hdu,
            index,
            cell_px: if cell_px == 0 { None } else { Some(cell_px) },
            keep: keep != 0,
            reading,
        };
        image.write(Box::into_raw(Box::new(Image::open(file, &options)?)));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_close(image: Option<Box<Image>>) {
    run(|| {
        drop(image);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_build_index(image: &Image, threads: i32) -> i32 {
    run(|| image.build_index(size("threads", threads.into())?))
}

/// # Safety
/// `file` is null or a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_save_index(image: &Image, file: *const c_char) -> i32 {
    // SAFETY: the caller says so.
    let file = unsafe { path(file) };
    run(|| image.save_index(file.ok_or_else(|| Error::Argument("the path is missing".to_string()))?))
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_describe(image: &Image, layout: &mut MaybeUninit<RawLayout>) {
    let (from, index) = (image.layout(), image.index());
    layout.write(RawLayout {
        hdu: from.hdu as i64,
        height: from.grid.height as i64,
        width: from.grid.width as i64,
        tile_height: from.grid.tile_height as i64,
        tile_width: from.grid.tile_width as i64,
        tiles: from.tiles.len() as i64,
        cell_px: index.cell_px as i64,
        bytepix: from.rice.bytepix,
        block: from.rice.block,
    });
}

/// # Safety
/// `corners` points to `n` pairs, and `out` to room for `n * height * width` pixels that nobody else uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_cutouts(
    image: &Image,
    corners: *const [i64; 2],
    n: i64,
    height: i64,
    width: i64,
    threads: i32,
    out: *mut f32,
) -> i32 {
    run(|| {
        let (height, width) = (size("height", height)?, size("width", width)?);
        let threads = size("threads", threads.into())?;
        // SAFETY: the caller says so.
        let corners = unsafe { pairs(corners, n) }?;
        let pixels = height
            .checked_mul(width)
            .and_then(|pixels| pixels.checked_mul(corners.len()));
        let bytes = pixels.and_then(|pixels| pixels.checked_mul(size_of::<f32>()));
        let out: &mut [f32] = match (pixels, bytes) {
            (Some(0), _) => &mut [],
            (Some(pixels), Some(bytes)) if bytes <= isize::MAX as usize && !out.is_null() => {
                // SAFETY: the caller says so, and no array is larger than this.
                unsafe { slice::from_raw_parts_mut(out, pixels) }
            }
            _ => {
                return Err(Error::Argument(
                    "the output is missing, or no memory could hold it".to_string(),
                ));
            }
        };
        image.cutouts(corners, height, width, threads, out)
    })
}

/// # Safety
/// `corners` points to `n` pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_explain(
    image: &Image,
    corners: *const [i64; 2],
    n: i64,
    height: i64,
    width: i64,
    cost: &mut MaybeUninit<Cost>,
) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        let corners = unsafe { pairs(corners, n) }?;
        cost.write(image.explain(corners, size("height", height)?, size("width", width)?)?);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_built_in_kernels() -> *const c_char {
    Kernels::default().name.as_ptr()
}

/// # Safety
/// The kernel keeps every rule of `docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_use_rice_cells(image: &Image, kernel: Option<RiceCells>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        image.set_kernels(|kernels| unsafe { kernels.use_rice_cells(kernel) });
        Ok(())
    })
}

/// # Safety
/// The kernel keeps every rule of `docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_use_to_float32(image: &Image, kernel: Option<ToFloat32>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        image.set_kernels(|kernels| unsafe { kernels.use_to_float32(kernel) });
        Ok(())
    })
}

/// # Safety
/// The kernel keeps every rule of `docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_use_hcompress_boxes(image: &Image, kernel: Option<HcompressBoxes>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        image.set_kernels(|kernels| unsafe { kernels.use_hcompress_boxes(kernel) });
        Ok(())
    })
}

fn tile_number(image: &Image, tile: i64) -> Result<usize> {
    let tiles = image.layout().tiles.len();
    let inside = usize::try_from(tile).ok().filter(|&tile| tile < tiles);
    inside.ok_or_else(|| Error::Argument(format!("there is no tile {tile}, only {tiles} of them, counted from 0")))
}

#[unsafe(no_mangle)]
pub extern "C" fn rl_describe_tile(image: &Image, tile: i64, description: &mut MaybeUninit<RawTile>) -> i32 {
    run(|| {
        let tile = tile_number(image, tile)?;
        let states = image.states(tile)?.unwrap_or_default();
        description.write(RawTile {
            pixels: image.layout().grid.pixels(tile) as i64,
            bytes: image.layout().tiles[tile].len.into(),
            cells: states.len().saturating_sub(1) as i64,
            states: states.as_ptr(),
        });
        Ok(())
    })
}

/// # Safety
/// `stream` has room for all bytes of the tile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_read_tile(image: &Image, tile: i64, stream: *mut u8) -> i32 {
    run(|| {
        let bytes = image.stream(tile_number(image, tile)?)?;
        // SAFETY: the caller says so.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), stream, bytes.len()) };
        Ok(())
    })
}
