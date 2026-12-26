//! Large blocks straight from the system.
//!
//! An allocator gets such blocks from the system as well, but only at first. Once some were freed, it takes the next ones
//! from memory that it has, where smaller things have been. That has small pages, which stay small for as long as the
//! block is used, and whoever writes to it needs up to a third longer each time. What is new has large pages.

use std::ptr::{NonNull, null_mut};

use super::PAGE;

/// So many bytes that begin where a large page does. The size is a multiple of the small ones, and not 0. There is nothing
/// if the system has no room.
pub fn new(size: usize) -> Option<NonNull<u8>> {
    // Whatever place the system chooses, a large page begins in the first `PAGE` bytes.
    let more = size.checked_add(PAGE)?;
    let (rights, flags) = (
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
    );
    // SAFETY: the system chooses a place where nothing is.
    let whole = unsafe { libc::mmap(null_mut(), more, rights, flags, -1, 0) };
    if whole == libc::MAP_FAILED {
        return None;
    }
    let whole = NonNull::new(whole.cast::<u8>())?;
    let before = whole.align_offset(PAGE);
    // SAFETY: `before` is at most `PAGE`, so the block and what is around it are in what we just got. Nobody has seen the
    // two parts that go. The last call only says what kind of pages would be best.
    unsafe {
        let start = whole.add(before);
        free(whole, before);
        free(start.add(size), PAGE - before);
        libc::madvise(start.as_ptr().cast(), size, libc::MADV_HUGEPAGE);
        Some(start)
    }
}

/// Give these bytes back.
///
/// # Safety
///
/// They come from [`new`], and nobody uses them any more.
pub unsafe fn free(start: NonNull<u8>, size: usize) {
    if size > 0 {
        // SAFETY: the caller sees to it. If the system refuses, they only stay.
        unsafe { libc::munmap(start.as_ptr().cast(), size) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_new_and_begin_where_a_large_page_does() {
        const STEP: usize = 4 << 10;
        let sizes = [4 << 20, 5 << 20, 9 << 19, 13 << 20];
        let blocks = sizes.map(|size| (new(size).unwrap(), size));
        for (i, &(start, size)) in blocks.iter().enumerate() {
            assert_eq!(start.align_offset(PAGE), 0);
            // SAFETY: the block has this size, it holds zeros at first, and nobody else has it.
            let bytes = unsafe { std::slice::from_raw_parts_mut(start.as_ptr(), size) };
            assert!(bytes.iter().step_by(STEP).all(|&byte| byte == 0) && bytes[size - 1] == 0);
            bytes.fill(i as u8 + 1);
        }
        for (i, &(start, size)) in blocks.iter().enumerate() {
            // SAFETY: as above. The ones before are gone, and this one has to be whole.
            let bytes = unsafe { std::slice::from_raw_parts(start.as_ptr(), size) };
            assert!(bytes.iter().all(|&byte| byte == i as u8 + 1));
            // SAFETY: `new` got it, and nobody uses it after this.
            unsafe { free(start, size) };
        }
    }

    #[test]
    fn more_than_there_can_be_is_nothing() {
        assert!(new(usize::MAX).is_none());
        assert!(new(usize::MAX / 2).is_none());
    }
}
