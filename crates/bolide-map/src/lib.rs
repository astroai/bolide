//! Files in memory without a copy, which give an error and no crash when another program cuts them off.
//!
//! A [`Map`] shows the bytes of a file where the system has them. For many small parts of a file, or a few columns of a
//! wide table, that takes a fraction of the time of reads. But whoever looks at a page that is not in the file any more, or
//! that a server or a disk fails to give, gets the signal SIGBUS, which ends the process.
//!
//! Here a handler for this signal puts empty pages in the place of the lost ones, marks the map, and lets the program go on
//! with zeros. After its work it asks [`Map::is_whole`], and throws away what it has made if not. Nothing jumps out of the
//! handler, so it is safe for all that happens to be on the stack.
//!
//! A file that ends within a page has zeros up to the end of that page, and nobody gets a signal. So the question is also
//! whether the file is as long as before.
//!
//! All other errors on the bus go to the handler that was there before, and else end the process as they always did.
//! Others can put their handler in front of this one. PyTorch does so in the workers of its `DataLoader`. So
//! [`Map::prepare`] looks whether ours is still the first one, once in some milliseconds. Two modules of a process can each
//! have a copy of this library, and then the two take turns in being the first one. Each gives the other one what is not
//! about its own maps, and what is about none of them still gets to the handler that was there before both.
//!
//! ```
//! use std::{fs::File, sync::Arc};
//!
//! use bolide_map::Map;
//!
//! let path = std::env::temp_dir().join(format!("map-{}", std::process::id()));
//! std::fs::write(&path, [1, 2, 3, 4])?;
//! let file = Arc::new(File::open(&path)?);
//! // SAFETY: nobody else writes to this file.
//! let map = unsafe { Map::new(file, 1..4) }?;
//! let sum: u8 = map.bytes().iter().sum();
//! assert!(map.is_whole()); // so all of these bytes were in the file
//! assert_eq!(sum, 9);
//! # std::fs::remove_file(path)?;
//! # Ok::<_, std::io::Error>(())
//! ```

mod signal;

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::ptr;
use std::sync::Arc;

/// A part of a file in memory.
pub struct Map {
    /// Where the first page is, and the bytes of all pages.
    start: *mut libc::c_void,
    size: usize,
    /// Where the part is among them.
    part: Range<usize>,
    watch: signal::Watch,
    file: Arc<File>,
    /// The bytes that the file has to have.
    least: u64,
}

// SAFETY: nobody writes to the pages, and the marks are atomic.
unsafe impl Send for Map {}
// SAFETY: as above.
unsafe impl Sync for Map {}

impl Map {
    /// Map a range of a file. A page is read when somebody looks at it. It can also show the bytes behind the end of the
    /// file up to the end of its last page, which are 0.
    ///
    /// It is an error if there are a thousand maps already, or if the system has no addresses left. Then read the file.
    ///
    /// # Safety
    ///
    /// Another program can write to the file at any time, and the bytes change while somebody looks at them. So they may
    /// be copied, and be made into numbers. But nothing that needs to be right to be safe, such as an index that is checked
    /// first and used later, may come from them.
    pub unsafe fn new(file: Arc<File>, range: Range<u64>) -> io::Result<Map> {
        let no_place = || io::Error::from(io::ErrorKind::InvalidInput);
        let page = signal::page_size() as u64;
        let first = range.start / page * page;
        let size = range.end.checked_sub(range.start).filter(|&size| size > 0);
        size.ok_or_else(no_place)?;
        let size = usize::try_from(range.end - first).ok();
        let size = size.and_then(|size| size.checked_next_multiple_of(page as usize));
        let (size, first_byte) = (size.ok_or_else(no_place)?, (range.start - first) as usize);
        let offset = libc::off_t::try_from(first).map_err(|_| no_place())?;
        let least = file.metadata()?.len().min(range.end);
        // SAFETY: the system chooses a place that nobody uses.
        let start = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                offset,
            )
        };
        if start == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(watch) = signal::Watch::new(start as usize, size) else {
            // SAFETY: these are the pages from above, and nobody else knows of them.
            unsafe { libc::munmap(start, size) };
            return Err(io::Error::other("there are too many maps of files"));
        };
        let part = first_byte..first_byte + (range.end - range.start) as usize;
        signal::be_first();
        Ok(Map {
            start,
            size,
            part,
            watch,
            file,
            least,
        })
    }

    /// Do this before each request but the first one, because others can have put their handler in front of ours.
    pub fn prepare(&self) {
        signal::stay_first();
    }

    /// The bytes of the range. After each request, ask [`Map::is_whole`] whether they were right.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the pages are there as long as this map is. What the handler puts in their place is as large.
        let pages = unsafe { std::slice::from_raw_parts(self.start.cast::<u8>(), self.size) };
        &pages[self.part.clone()]
    }

    /// Have the system show all pages with these bytes now. That takes less time than to look at one after the other. The
    /// result is false if it cannot do that, and then it shows them when somebody looks.
    pub fn show(&self, bytes: Range<usize>) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let all = &self.bytes()[bytes];
            let before = all.as_ptr().addr() % signal::page_size();
            // SAFETY: these pages belong to this map, and nothing in them changes.
            let shown = unsafe {
                let first = all.as_ptr().cast_mut().byte_sub(before);
                libc::madvise(first.cast(), before + all.len(), libc::MADV_POPULATE_READ)
            };
            shown == 0
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            let _ = bytes;
            false
        }
    }

    /// Whether everything that anybody saw was in the file. If not, some of it was 0 instead, and the map is of no use any
    /// more. This takes less than a microsecond.
    pub fn is_whole(&self) -> bool {
        !self.is_lost() && self.file.metadata().is_ok_and(|about| about.len() >= self.least)
    }

    /// Whether a page was gone when somebody looked at it. This takes no time, but nothing tells here that a file ends
    /// within a page now. So this is for somebody who asks for the size of the file as well.
    pub fn is_lost(&self) -> bool {
        self.watch.is_lost()
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // First of all, so that the handler knows nothing about whoever gets this place next.
        self.watch.end();
        // SAFETY: these are the pages from `new`, and nobody has a look at them any more.
        unsafe { libc::munmap(self.start, self.size) };
    }
}
