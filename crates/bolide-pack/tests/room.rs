//! What a caller of the DEFLATE module may expect about room and sizes.
#![cfg(unix)]
#![allow(unsafe_code)]

use bolide_pack::deflate::{self, Packer, ROOM_BEHIND, Wrapper};

fn noise(n: usize) -> Vec<u8> {
    let mut state = 1_u64;
    let mut next = || {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (state >> 40) as u8
    };
    (0..n).map(|_| next()).collect()
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut packed = Vec::new();
    Packer::default().pack_into(bytes, Wrapper::Gzip, &mut packed).unwrap();
    packed
}

/// The same row again and again gets small, whatever its length.
#[test]
fn rows_of_any_length_repeat() {
    for width in [799, 800, 801, 1001, 1024, 1025, 2001] {
        let mut row = noise(2 * width);
        row.iter_mut().step_by(2).for_each(|byte| *byte = 3);
        let ours = gzip(&row.repeat(1000)).len();
        assert!(ours < 100 * width, "{width} numbers: {ours} of {} bytes", 2000 * width);
    }
}

/// A few bytes at the start of a file that is larger than a quarter of the memory.
#[test]
fn a_short_stream_can_stand_in_a_large_file() {
    let packed = gzip(b"short");
    // SAFETY: these are questions to the system, and memory of our own that nobody gives back.
    let file = unsafe {
        let memory = libc::sysconf(libc::_SC_PHYS_PAGES) as usize * libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let size = memory / 4 + (256 << 20);
        let access = libc::PROT_READ | libc::PROT_WRITE;
        let kind = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let start = libc::mmap(std::ptr::null_mut(), size, access, kind, -1, 0);
        assert!(start != libc::MAP_FAILED);
        std::slice::from_raw_parts_mut(start.cast::<u8>(), size)
    };
    file[..packed.len()].copy_from_slice(&packed);
    let mut out = Vec::new();
    let read = deflate::unpack_more(file, Wrapper::Gzip, usize::MAX, &mut out);
    assert_eq!((read, &out[..]), (Ok(packed.len()), &b"short"[..]));
}

/// "This is fastest if `out` has room for everything from the start."
#[test]
fn room_for_everything_is_enough() {
    let bytes = noise(1 << 20);
    let packed = gzip(&bytes);
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len() + ROOM_BEHIND);
    let capacity = out.capacity();
    deflate::unpack_more(&packed, Wrapper::Gzip, usize::MAX, &mut out).unwrap();
    assert!(out == bytes);
    assert_eq!(out.capacity(), capacity);
}

/// The last word of these files is right.
#[test]
fn the_size_of_small_files_is_known() {
    for n in [0, 1, 20, 100, 1000] {
        let packed = gzip(&noise(n));
        assert_eq!(deflate::size_of_all(&packed), Some(n), "{n} bytes in {}", packed.len());
    }
}
