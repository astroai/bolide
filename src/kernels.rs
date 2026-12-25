//! The two operations of `include/bolide.h`: how a kernel is called, which of the built-in ones is the best for this
//! processor, and the scalar ones, which run everywhere.
//!
//! Raw pointers leave the core only here. A [`Cell`] can only be made from a slice that includes the padding, and the
//! calls compare the lengths of all slices first, so a kernel that keeps the contract stays inside them.

use std::ffi::{CStr, c_int};
use std::marker::PhantomData;
use std::{ptr, slice};

use crate::rice::{self, Rice, State};

/// Bytes after every stream that a kernel may read (`RL_PADDING`).
pub const PADDING: usize = 8;
/// How the pixels that `rice_cells` writes are aligned, in pixels.
pub const ALIGNMENT: usize = 64 / size_of::<i32>();

const HAS_BLANK: i32 = 1;
const EXACT_ZERO: i32 = 2;
const ZERO_CODE: i32 = -2147483646;

/// `rl_cell`: a run of pixels that can be decoded on its own.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cell<'a> {
    src: *const u8,
    len: u32,
    from: State,
    stream: PhantomData<&'a [u8]>,
}

impl<'a> Cell<'a> {
    /// `padded` is the stream followed by [`PADDING`] more bytes.
    pub fn new(padded: &'a [u8], from: State) -> Self {
        let len = padded.len().checked_sub(PADDING).and_then(|len| len.try_into().ok());
        let len = len.expect("a stream has its padding and is shorter than 4 GB");
        Cell {
            src: padded.as_ptr(),
            len,
            from,
            stream: PhantomData,
        }
    }
}

/// `rl_scaling`
#[repr(C)]
pub struct RawScaling {
    scale: f64,
    zero: f64,
    dither: *const f32,
    blank: i32,
    flags: i32,
}

pub type RiceCells = unsafe extern "C" fn(*const Cell<'_>, i64, c_int, c_int, c_int, *mut i32, *mut State) -> i32;
pub type ToFloat32 = unsafe extern "C" fn(*const i32, i64, *const RawScaling, *mut f32) -> i32;

/// What turns the stored integers of a tile into physical values.
#[derive(Clone, Copy, Debug)]
pub struct Scaling {
    pub scale: f64,
    pub zero: f64,
    /// The stored integer of missing pixels.
    pub blank: Option<i64>,
}

/// Engines that `build.rs` compiles into the library.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! engines {
    ($($rice_cells:ident)*, $($to_float32:ident)*) => {
        unsafe extern "C" {
            $(fn $rice_cells(
                cells: *const Cell<'_>,
                n_cells: i64,
                bytepix: c_int,
                block: c_int,
                n_px: c_int,
                out: *mut i32,
                to: *mut State,
            ) -> i32;)*
            $(fn $to_float32(stored: *const i32, n: i64, how: *const RawScaling, out: *mut f32) -> i32;)*
        }
    };
}
#[cfg(target_arch = "x86_64")]
engines!(rl_rice_cells_avx512 rl_rice_cells_avx2, rl_to_float32_avx512 rl_to_float32_avx2);
#[cfg(target_arch = "aarch64")]
engines!(rl_rice_cells_neon, rl_to_float32_neon);

/// For fewer cells than this in one call, the scalar kernel is faster than those that decode many cells at once.
const FEW_CELLS: usize = 3;

/// The kernels in use.
#[derive(Clone, Copy)]
pub struct Kernels {
    /// What the built-in ones are made for.
    pub name: &'static CStr,
    rice_cells: RiceCells,
    few_cells: RiceCells,
    to_float32: ToFloat32,
}

impl Default for Kernels {
    /// The fastest ones in the library that this processor can run.
    fn default() -> Self {
        let choose = |name, rice_cells, to_float32| Kernels {
            name,
            rice_cells,
            few_cells: rl_rice_cells_scalar,
            to_float32,
        };
        #[cfg(target_arch = "x86_64")]
        {
            // AVX-512 comes with VBMI2 since Ice Lake and Zen 4. Older processors slow down when they use it.
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512cd")
                && is_x86_feature_detected!("avx512vbmi2")
            {
                return choose(c"avx512", rl_rice_cells_avx512, rl_to_float32_avx512);
            }
            if is_x86_feature_detected!("avx2") {
                return choose(c"avx2", rl_rice_cells_avx2, rl_to_float32_avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        return choose(c"neon", rl_rice_cells_neon, rl_to_float32_neon);
        #[allow(unreachable_code)]
        choose(c"scalar", rl_rice_cells_scalar, rl_to_float32_scalar)
    }
}

impl Kernels {
    /// Use another kernel, or the built-in one again.
    ///
    /// # Safety
    /// The kernel keeps every rule of `docs/contract.md`.
    pub unsafe fn use_rice_cells(&mut self, kernel: Option<RiceCells>) {
        let built_in = Kernels::default();
        self.rice_cells = kernel.unwrap_or(built_in.rice_cells);
        self.few_cells = kernel.unwrap_or(built_in.few_cells);
    }

    /// Use another kernel, or the built-in one again.
    ///
    /// # Safety
    /// The kernel keeps every rule of `docs/contract.md`.
    pub unsafe fn use_to_float32(&mut self, kernel: Option<ToFloat32>) {
        self.to_float32 = kernel.unwrap_or(Kernels::default().to_float32);
    }

    /// Decode cells of `n_px` pixels each. Returns whether the kernel reported damage.
    pub fn rice_cells(&self, cells: &[Cell], rice: Rice, n_px: usize, out: &mut [i32], to: &mut [State]) -> bool {
        assert!(n_px > 0 && cells.len().checked_mul(n_px) == Some(out.len()) && cells.len() == to.len());
        assert!(out.as_ptr().align_offset(ALIGNMENT * size_of::<i32>()) == 0);
        let n_px = n_px.try_into().expect("a cell is shorter than 2^31 pixels");
        let kernel = if cells.len() < FEW_CELLS {
            self.few_cells
        } else {
            self.rice_cells
        };
        // SAFETY: every cell borrows its stream and the padding, and `out` and `to` are as long as the contract says.
        let status = unsafe {
            kernel(
                cells.as_ptr(),
                cells.len() as i64,
                rice.bytepix,
                rice.block,
                n_px,
                out.as_mut_ptr(),
                to.as_mut_ptr(),
            )
        };
        status != 0
    }

    /// Convert stored integers. With `dither` there is one random number per pixel, and `exact_zero` says whether the
    /// code for zero is in use.
    pub fn to_float32(&self, stored: &[i32], how: &Scaling, dither: Option<&[f32]>, exact_zero: bool, out: &mut [f32]) {
        assert!(stored.len() == out.len() && dither.is_none_or(|dither| dither.len() == out.len()));
        // A number that does not fit into 32 bits is no pixel's.
        let blank = how.blank.and_then(|blank| i32::try_from(blank).ok());
        let raw = RawScaling {
            scale: how.scale,
            zero: how.zero,
            dither: dither.map_or(ptr::null(), <[f32]>::as_ptr),
            blank: blank.unwrap_or(0),
            flags: if blank.is_some() { HAS_BLANK } else { 0 } | if exact_zero { EXACT_ZERO } else { 0 },
        };
        // SAFETY: the three arrays are equally long, and `raw` lives until the call is over.
        unsafe { (self.to_float32)(stored.as_ptr(), stored.len() as i64, &raw, out.as_mut_ptr()) };
    }
}

/// The first `n` pixels of a buffer that are aligned as `rice_cells` wants them. The buffer grows when it is too small.
pub fn aligned(buffer: &mut Vec<i32>, n: usize) -> &mut [i32] {
    if buffer.len() < n + ALIGNMENT {
        buffer.resize(n + ALIGNMENT, 0);
    }
    let first = buffer.as_ptr().align_offset(ALIGNMENT * size_of::<i32>());
    &mut buffer[first..first + n]
}

/// Ask for these bytes early, so that they are in the cache when a kernel wants them.
pub fn prefetch<T>(items: &[T]) {
    for line in items.chunks((64 / size_of::<T>()).max(1)) {
        // SAFETY: a prefetch changes nothing and cannot fault.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
        }
        // SAFETY: as above.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) line.as_ptr(), options(nostack, preserves_flags, readonly));
        }
    }
}

/// Work for [`with_wide_vectors`].
pub trait Work {
    type Result;
    /// This has to be `#[inline(always)]`, and so do the functions that it calls. The compiler can use other
    /// instructions only in code that it copies into the function that has them.
    fn run(self) -> Self::Result;
}

/// Do some work with AVX2, when the processor has it. There are no fused multiplications, so all results stay the same.
pub fn with_wide_vectors<W: Work>(work: W) -> W::Result {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2<W: Work>(work: W) -> W::Result {
            work.run()
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            return unsafe { with_avx2(work) };
        }
    }
    work.run()
}

/// `rice_cells` for every processor.
///
/// # Safety
/// The arguments follow `include/bolide.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_rice_cells_scalar(
    cells: *const Cell<'_>,
    n_cells: i64,
    bytepix: c_int,
    block: c_int,
    n_px: c_int,
    out: *mut i32,
    to: *mut State,
) -> i32 {
    let how = Rice { bytepix, block };
    for i in 0..n_cells as usize {
        // SAFETY: the caller hands over `n_cells` cells with their streams, and for each `n_px` pixels and a state.
        unsafe {
            let cell = &*cells.add(i);
            let stream = slice::from_raw_parts(cell.src, cell.len as usize);
            let pixels = slice::from_raw_parts_mut(out.add(i * n_px as usize), n_px as usize);
            to.add(i).write(rice::decode(stream, cell.from, how, pixels));
        }
    }
    0
}

/// `to_float32` for every processor.
///
/// # Safety
/// The arguments follow `include/bolide.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rl_to_float32_scalar(
    stored: *const i32,
    n: i64,
    how: *const RawScaling,
    out: *mut f32,
) -> i32 {
    // SAFETY: the caller hands over `n` pixels, room for `n` values, and `n` random numbers unless `dither` is null.
    let (how, stored, out, dither) = unsafe {
        let (how, n) = (&*how, n as usize);
        let dither = (!how.dither.is_null()).then(|| slice::from_raw_parts(how.dither, n));
        (
            how,
            slice::from_raw_parts(stored, n),
            slice::from_raw_parts_mut(out, n),
            dither,
        )
    };
    match dither {
        None => {
            for (value, &pixel) in out.iter_mut().zip(stored) {
                *value = (f64::from(pixel) * how.scale + how.zero) as f32;
            }
        }
        Some(dither) => {
            for ((value, &pixel), &random) in out.iter_mut().zip(stored).zip(dither) {
                *value = ((f64::from(pixel) - f64::from(random) + 0.5) * how.scale + how.zero) as f32;
            }
        }
    }
    let mut replace = |code: i32, by: f32| {
        for (value, &pixel) in out.iter_mut().zip(stored) {
            *value = if pixel == code { by } else { *value };
        }
    };
    if how.flags & EXACT_ZERO != 0 {
        replace(ZERO_CODE, 0.0);
    }
    if how.flags & HAS_BLANK != 0 {
        replace(how.blank, f32::NAN);
    }
    0
}
