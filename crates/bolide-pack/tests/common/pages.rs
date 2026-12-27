//! Memory between two pages that nobody may touch, so that one byte too many ends the test.

use std::ptr::{self, NonNull};
use std::slice;

pub struct Guarded {
    base: NonNull<u8>,
    /// Bytes of a page, and of all pages between the two.
    page: usize,
    size: usize,
}

impl Guarded {
    /// Room for so many bytes.
    pub fn new(size: usize) -> Guarded {
        // SAFETY: this only asks a question.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let size = size.next_multiple_of(page).max(page);
        // SAFETY: these are new pages, and those between the first and the last one become usual ones.
        unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let base = libc::mmap(ptr::null_mut(), size + 2 * page, libc::PROT_NONE, flags, -1, 0);
            assert_ne!(base, libc::MAP_FAILED);
            let base = NonNull::new(base.cast::<u8>()).unwrap().add(page);
            let done = libc::mprotect(base.as_ptr().cast(), size, libc::PROT_READ | libc::PROT_WRITE);
            assert_eq!(done, 0);
            Guarded { base, page, size }
        }
    }

    /// The bytes right before the last page, or right behind the first one.
    pub fn part(&mut self, count: usize, is_at_end: bool) -> &mut [u8] {
        assert!(count <= self.size);
        let start = if is_at_end { self.size - count } else { 0 };
        // SAFETY: all of them are ours, and nobody else has them as long as this lives.
        unsafe { slice::from_raw_parts_mut(self.base.add(start).as_ptr(), count) }
    }

    /// The same with these bytes in it.
    pub fn with(&mut self, bytes: &[u8], is_at_end: bool) -> &mut [u8] {
        let part = self.part(bytes.len(), is_at_end);
        part.copy_from_slice(bytes);
        part
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        // SAFETY: these are all pages that `new` has made.
        unsafe {
            libc::munmap(self.base.sub(self.page).as_ptr().cast(), self.size + 2 * self.page);
        }
    }
}
