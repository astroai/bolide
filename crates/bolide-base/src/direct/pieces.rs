//! New parts of files, written piece by piece on several threads.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::pace::Disk;
use super::system;
use crate::memory::Buffer;
use crate::{file, pool};

/// Fewer bytes go through the page cache, and take a few milliseconds there.
const LEAST: usize = 8 << 20;
/// Pieces of bytes that are ready still fit into the cache of a processor with this size.
const PIECE: usize = 1 << 20;

/// Where the bytes of the pieces come from.
pub(super) trait Make: Sync {
    /// Fill all of `out` with the bytes that begin so far behind the first one.
    fn fill(&self, from: usize, out: &mut [u8]) -> io::Result<()>;

    /// So many of these bytes, if they are in memory already.
    fn ready(&self, _from: usize, _count: usize) -> Option<&[u8]> {
        None
    }
}

impl<F: Fn(usize, &mut [u8]) + Sync> Make for F {
    fn fill(&self, from: usize, out: &mut [u8]) -> io::Result<()> {
        self(from, out);
        Ok(())
    }
}

/// Bytes that only have to be written.
pub(super) struct Ready<'a>(pub &'a [u8]);

impl Make for Ready<'_> {
    fn fill(&self, from: usize, out: &mut [u8]) -> io::Result<()> {
        out.copy_from_slice(&self.0[from..from + out.len()]);
        Ok(())
    }

    fn ready(&self, from: usize, count: usize) -> Option<&[u8]> {
        self.0.get(from..from + count)
    }
}

/// Bytes that another file has from this place on.
struct Other<'a>(&'a File, u64);

impl Make for Other<'_> {
    fn fill(&self, from: usize, out: &mut [u8]) -> io::Result<()> {
        self.0.read_exact_at(out, self.1 + from as u64)
    }
}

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

impl<'a, F: Make> Pieces<'a, F> {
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

    /// Whether the bytes are in memory, so that nobody has to make them.
    pub fn are_ready(&self) -> bool {
        self.make.ready(0, 0).is_some()
    }

    /// Memory where [`bytes`](Pieces::bytes) can make a piece.
    pub fn room(&self) -> io::Result<Buffer> {
        let size = if self.are_ready() {
            0
        } else {
            self.size.min(self.length)
        };
        // To clear new memory would take as long as to write it.
        Buffer::new(size).map_err(io::Error::other)
    }

    /// The bytes of a piece, which are made in `room` if they are not ready.
    pub fn bytes<'r>(&'r self, from: usize, count: usize, room: &'r mut Buffer) -> io::Result<&'r [u8]> {
        if let Some(bytes) = self.make.ready(from, count) {
            return Ok(bytes);
        }
        self.make.fill(from, &mut room[..count])?;
        Ok(&room[..count])
    }

    /// Write what is left through the page cache.
    fn write(&self, threads: usize) -> io::Result<()> {
        // Only one thread at a time can write to a file, so others help only if there is something to make.
        let most = if self.are_ready() {
            1
        } else {
            self.length.div_ceil(self.size)
        };
        let threads = threads.min(most).max(1);
        pool::run_each(vec![(); threads], threads, |()| {
            let mut room = self.room()?;
            while let Some((from, count)) = self.next() {
                let bytes = self.bytes(from, count, &mut room)?;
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
    write_pieces(Pieces::new(file, at, length, piece, make), threads)
}

/// The same for bytes that are in memory already. They are copied only where they go past the page cache.
pub fn write_new_bytes(file: &File, at: u64, bytes: &[u8], threads: usize) -> io::Result<()> {
    write_pieces(Pieces::new(file, at, bytes.len(), PIECE, Ready(bytes)), threads)
}

/// The same for bytes of another file.
pub fn write_new_from(file: &File, at: u64, from: &File, range: Range<u64>, threads: usize) -> io::Result<()> {
    let length = usize::try_from(range.end.saturating_sub(range.start)).map_err(io::Error::other)?;
    // Smaller pieces stay closer to the processor, and a disk is quicker with larger ones.
    let size = if length < LEAST { PIECE / 4 } else { PIECE };
    write_pieces(Pieces::new(file, at, length, size, Other(from, range.start)), threads)
}

fn write_pieces(pieces: Pieces<'_, impl Make>, threads: usize) -> io::Result<()> {
    let about = pieces.file.metadata()?;
    if pieces.length < LEAST || file::is_far(&about) {
        return pieces.write(threads);
    }
    write_to(Disk::on(about.dev()), pieces, threads)
}

pub(super) fn write_to(disk: &Disk, pieces: Pieces<'_, impl Make>, threads: usize) -> io::Result<()> {
    system::write_past(disk, &pieces, threads)?;
    pieces.write(threads)
}
