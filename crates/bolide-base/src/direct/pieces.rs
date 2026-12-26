//! New parts of files, written piece by piece on several threads.

use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::pace::Disk;
use super::system;
use crate::memory::Buffer;
use crate::{file, pool};

/// Fewer bytes go through the page cache, and take a few milliseconds there.
const LEAST: usize = 8 << 20;

/// Bytes from one place of a file on, of which `make` makes one piece after the other.
pub(super) struct Pieces<'a, F> {
    pub file: &'a File,
    pub at: u64,
    pub length: usize,
    /// Bytes of a piece, except for the last one.
    pub size: usize,
    pub make: F,
    next: AtomicUsize,
}

impl<'a, F: Fn(usize, &mut [u8]) + Sync> Pieces<'a, F> {
    pub fn new(file: &'a File, at: u64, length: usize, size: usize, make: F) -> Self {
        let next = AtomicUsize::new(0);
        Pieces {
            file,
            at,
            length,
            size: size.max(1),
            make,
            next,
        }
    }

    /// The distance of the next piece from the first one, and its bytes. Everyone gets another one.
    pub fn next(&self) -> Option<(usize, usize)> {
        let from = self.next.fetch_add(self.size, Relaxed);
        (from < self.length).then(|| (from, self.size.min(self.length - from)))
    }

    /// Write what is left through the page cache.
    fn write(&self, threads: usize) -> io::Result<()> {
        let threads = threads.clamp(1, self.length.div_ceil(self.size).max(1));
        pool::run_each(vec![(); threads], threads, |()| {
            // To clear new memory would take as long as to write it.
            let mut room = Buffer::new(self.size.min(self.length)).map_err(io::Error::other)?;
            while let Some((from, count)) = self.next() {
                let bytes = &mut room[..count];
                (self.make)(from, bytes);
                self.file.write_all_at(bytes, self.at + from as u64)?;
            }
            Ok(())
        })
    }
}

/// Write so many bytes from `at` on, where the file has nothing yet. `make` gets the distance of each piece from `at`,
/// and memory that it has to fill, because there can be anything in it. It runs on up to `threads` threads. A piece has
/// `piece` bytes, except for the last one.
///
/// Many bytes go past the page cache, if the disk seems to take them quicker than that. After an error, the file can have
/// its new length already.
pub fn write_new(
    file: &File,
    at: u64,
    length: usize,
    piece: usize,
    threads: usize,
    make: impl Fn(usize, &mut [u8]) + Sync,
) -> io::Result<()> {
    let about = file.metadata()?;
    if length < LEAST || file::is_far(&about) {
        let pieces = Pieces::new(file, at, length, piece, make);
        return pieces.write(threads);
    }
    write_to(Disk::on(about.dev()), file, at, length, piece, threads, make)
}

pub(super) fn write_to(
    disk: &Disk,
    file: &File,
    at: u64,
    length: usize,
    piece: usize,
    threads: usize,
    make: impl Fn(usize, &mut [u8]) + Sync,
) -> io::Result<()> {
    let pieces = Pieces::new(file, at, length, piece, make);
    system::write_past(disk, &pieces, threads)?;
    pieces.write(threads)
}
