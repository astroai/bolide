//! Large results past the processor's caches.
//!
//! An ordinary store reads the memory that it changes first, and what it has changed waits in the caches until there is
//! no more room. For a result that is larger than the caches, both are in vain, and take most of the time. [`fill`]
//! writes whole lines straight to memory instead. A small result should stay in the caches, because somebody needs it
//! soon. And memory that nobody has used yet is in the caches anyway: the system fills each page with zeros when
//! somebody writes to it for the first time, and to throw those out for each line takes longer than all the rest.
//! [`pays`] knows.

use crate::lock::Once;

/// Results with fewer bytes than this stay in the caches of any processor.
const SHORT: usize = 4 << 20;
/// Longer ones do so if they take no more than this part of the last cache. Other threads and programs use it as well.
const PART_OF_CACHE: usize = 5;

/// Results with so many bytes are written like this. It is the size of a whole result, whatever part of it one thread
/// writes. Other processors than those with this instruction see by themselves when a program writes one line after the
/// other, and read nothing then.
fn long() -> usize {
    static LONG: Once<usize> = Once::new();
    match cfg!(target_arch = "x86_64") {
        true => *LONG.get_or_init(|| SHORT.max(last_cache() / PART_OF_CACHE)),
        false => usize::MAX,
    }
}

/// The bytes of the largest cache that a processor has, or 0 if the system does not tell.
fn last_cache() -> usize {
    let size = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size").ok();
    let kilobytes = size.and_then(|size| size.trim().strip_suffix('K')?.parse::<usize>().ok());
    kilobytes.map_or(0, |size| size.saturating_mul(1 << 10))
}

/// Whether [`fill`] is the quickest way to write a whole result here. Ask before anyone writes to it.
pub fn pays(out: &mut [u8]) -> bool {
    pays_for_each(out, 1)
}

/// The same for the first of so many results of about this size, which are written one after the other. They push each
/// other out of the caches.
pub fn pays_for_each(out: &mut [u8], count: usize) -> bool {
    pays_from(long(), out, count)
}

fn pays_from(long: usize, out: &mut [u8], count: usize) -> bool {
    !out.is_empty() && out.len().saturating_mul(count) >= long && has_pages(out)
}

/// Whether the system has given pages to this memory already. The one in the middle speaks for all.
#[cfg(target_os = "linux")]
fn has_pages(out: &[u8]) -> bool {
    // No system has larger pages, apart from those that are made of many.
    const PAGES: usize = 1 << 16;
    let middle = (out.as_ptr().addr() + out.len() / 2) / PAGES * PAGES;
    let mut is_there = 0;
    // SAFETY: it writes one byte for one page, and only looks at the address.
    let done = unsafe { libc::mincore(middle as *mut libc::c_void, 1, &raw mut is_there) };
    done == 0 && is_there & 1 == 1
}

#[cfg(not(target_os = "linux"))]
fn has_pages(_: &[u8]) -> bool {
    true
}

const LINE: usize = 64;
/// So many bytes stay in the first cache until they are complete.
const BLOCK: usize = 1 << 10;

#[repr(align(64))]
struct Block([u8; BLOCK]);

/// Fill these bytes from the first to the last. `next` gets one block after the other for that. Each has a multiple of
/// 64 bytes, apart from the first and the last one, and all of them end where a number ends, if `out` begins where one
/// of its type can.
#[inline(always)]
pub fn fill(out: &mut [u8], mut next: impl FnMut(&mut [u8])) {
    let first = out.as_ptr().align_offset(LINE).min(out.len());
    let (first, rest) = out.split_at_mut(first);
    if !first.is_empty() {
        next(first);
    }
    let (lines, last) = rest.as_chunks_mut::<LINE>();
    let mut block = Block([0; BLOCK]);
    {
        let _fence = Fence;
        for lines in lines.chunks_mut(BLOCK / LINE) {
            let (block, _) = block.0[..lines.len() * LINE].as_chunks_mut();
            next(block.as_flattened_mut());
            stream(block, lines);
        }
    }
    if !last.is_empty() {
        next(last);
    }
}

/// The same with bytes that are ready somewhere else, such as those that a map of a file shows. That is quicker than
/// [`fill`] with a copy in it. Both have the same number of bytes.
pub fn copy(from: &[u8], out: &mut [u8]) {
    assert_eq!(from.len(), out.len());
    let first = out.as_ptr().align_offset(LINE).min(out.len());
    let ((first, rest), (first_out, rest_out)) = (from.split_at(first), out.split_at_mut(first));
    let ((lines, last), (lines_out, last_out)) = (rest.as_chunks::<LINE>(), rest_out.as_chunks_mut::<LINE>());
    first_out.copy_from_slice(first);
    if !lines.is_empty() {
        let _fence = Fence;
        let (pages, rest) = lines.as_chunks::<PAGES>();
        let (pages_out, rest_out) = lines_out.as_chunks_mut::<PAGES>();
        for (from, to) in pages.iter().zip(pages_out) {
            // The processor fetches ahead only up to the end of a page, because the next one can be anywhere. So the
            // first lines of each page take long, and meanwhile those of the others come.
            for line in 0..PAGE {
                for at in (line..PAGES).step_by(PAGE) {
                    if let Some(line) = from.get(at + AHEAD) {
                        prefetch_line(line.as_ptr().cast());
                    }
                    stream(&from[at..=at], &mut to[at..=at]);
                }
            }
        }
        stream(rest, rest_out);
    }
    last_out.copy_from_slice(last);
}

/// Lines of a page, of the pages that [`copy`] goes through at the same time, and how far it asks ahead in each.
const PAGE: usize = 4096 / LINE;
const PAGES: usize = 4 * PAGE;
const AHEAD: usize = 4;

/// Ask for these bytes early, so that they are in the cache when somebody wants them.
#[inline(always)]
pub fn prefetch<T>(items: &[T]) {
    const LINE: usize = 64;
    let bytes = items.as_ptr_range();
    if size_of_val(items) == 1 {
        // The compiler does not see that the loop below runs once then, and who reads a column asks for every row.
        return prefetch_line(bytes.start.cast());
    }
    // Hardly anything starts where a line does, and so it ends in one more.
    for line in (bytes.start.addr() & !(LINE - 1)..bytes.end.addr()).step_by(LINE) {
        prefetch_line(std::ptr::without_provenance(line));
    }
}

#[inline(always)]
fn prefetch_line(line: *const i8) {
    // SAFETY: a prefetch changes nothing and cannot fault.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(line);
    }
    // SAFETY: as above.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{}]", in(reg) line, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = line;
}

/// Nobody may look at the lines before the processor has written all of them. That is also true after a panic.
struct Fence;

impl Drop for Fence {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: all of these processors have it.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
    }
}

/// The caller has a [`Fence`].
fn stream(from: &[[u8; LINE]], to: &mut [[u8; LINE]]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            __m128i, __m256i, _mm_loadu_si128, _mm_stream_si128, _mm256_loadu_si256, _mm256_stream_si256,
        };
        #[target_feature(enable = "avx")]
        fn with_avx(from: &[[u8; LINE]], to: &mut [[u8; LINE]]) {
            for (from, to) in from.iter().zip(to) {
                let (from, to) = (from.as_ptr().cast::<__m256i>(), to.as_mut_ptr().cast::<__m256i>());
                for i in 0..LINE / size_of::<__m256i>() {
                    // SAFETY: both have a whole line, `to` begins where one does, and nobody looks at it before the
                    // fence.
                    unsafe { _mm256_stream_si256(to.add(i), _mm256_loadu_si256(from.add(i))) };
                }
            }
        }
        assert!(to.as_ptr().addr().is_multiple_of(LINE));
        if is_x86_feature_detected!("avx") {
            // SAFETY: the processor has it.
            return unsafe { with_avx(from, to) };
        }
        for (from, to) in from.iter().zip(to) {
            let (from, to) = (from.as_ptr().cast::<__m128i>(), to.as_mut_ptr().cast::<__m128i>());
            for i in 0..LINE / size_of::<__m128i>() {
                // SAFETY: as above.
                unsafe { _mm_stream_si128(to.add(i), _mm_loadu_si128(from.add(i))) };
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    to.copy_from_slice(from);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_all_bytes_and_no_others() {
        let from: Vec<u8> = (0..80_000).map(|i| (i * 7 % 251) as u8).collect();
        for (before, size) in [
            (0, 0),
            (1, 1),
            (3, 60),
            (0, 64),
            (5, 200),
            (64, 1024),
            (33, 4000),
            (7, 70_000),
        ] {
            for shift in [0, 1, 32] {
                let (mut out, from) = (vec![0xaa; 80_000], &from[shift..shift + size]);
                copy(from, &mut out[before..before + size]);
                assert_eq!(&out[before..before + size], from);
                assert!(
                    out[..before]
                        .iter()
                        .chain(&out[before + size..])
                        .all(|&byte| byte == 0xaa)
                );
            }
        }
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn new_memory_is_written_as_usual() {
        const LONG: usize = SHORT;
        let pays = |out: &mut [u8]| pays_from(LONG, out, 1);
        // It comes from the system, because an allocator can have some that was used before.
        let (size, rights) = (3 * LONG, libc::PROT_READ | libc::PROT_WRITE);
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        // SAFETY: this asks for new memory.
        let place = unsafe { libc::mmap(std::ptr::null_mut(), size, rights, flags, -1, 0) };
        assert_ne!(place, libc::MAP_FAILED);
        // SAFETY: nobody else knows this memory, and it is there until the end of the test.
        let new = unsafe { std::slice::from_raw_parts_mut(place.cast::<u8>(), size) };
        assert!(!pays(new));
        assert!(!pays(&mut new[5..LONG + 77]));
        new.fill(1);
        assert!(pays(new));
        assert!(pays(&mut new[5..LONG + 77]));
        assert!(!pays(&mut new[..LONG - 1]) && !pays(&mut []));
        assert!(pays_from(LONG, &mut new[..LONG / 8], 8) && !pays_from(LONG, &mut new[..LONG / 8], 7));
        assert!(!pays_for_each(&mut [], usize::MAX));
        // What fits into the last cache is not long.
        assert!(long() >= LONG && long() >= last_cache() / PART_OF_CACHE);
        assert!(!pays_for_each(&mut new[..LONG], (long() - 1) / LONG));
        // SAFETY: nobody uses it any more.
        unsafe { libc::munmap(place, size) };
    }

    #[test]
    fn every_byte_is_written_once_and_in_order() {
        let mut room = vec![0_u8; 100_000];
        for (start, size) in [
            (0, 0),
            (1, 1),
            (3, 60),
            (0, 64),
            (7, 200),
            (4, 9000),
            (12, 70_000),
            (0, 65_536),
        ] {
            let start = start + room.as_ptr().align_offset(LINE);
            room.fill(255);
            let mut done = 0;
            fill(&mut room[start..start + size], |block| {
                assert!(!block.is_empty());
                for byte in block {
                    (*byte, done) = ((done % 251) as u8, done + 1);
                }
            });
            assert_eq!(done, size);
            let written = room[start..start + size].iter().enumerate();
            assert!(written.into_iter().all(|(i, &byte)| byte == (i % 251) as u8));
            assert!(
                room[..start]
                    .iter()
                    .chain(&room[start + size..])
                    .all(|&byte| byte == 255)
            );
        }
    }
}
