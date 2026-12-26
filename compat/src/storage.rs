//! Bytes of a file, on disk or in memory, that can be read and written at any place.
//!
//! On disk, small reads and writes go through a few windows, so that not every one of them is a call to the system. One
//! is for the header, one for the rows of a table, one for its heap, and one to spare. Arrays go past them.

use std::collections::TryReserveError;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use bolide::disk::in_parallel;
use bolide_base::direct::write_new;

use crate::packed;

/// Windows at the same time.
const MOST_WINDOWS: usize = 4;
/// Reads and writes from this size on go directly between the file and the caller.
const DIRECT: usize = 1 << 15;
/// Windows start at multiples of this. No system has smaller pages.
const PAGE: u64 = 1 << 12;
/// What is read bit by bit from one end to the other gets windows that are up to so many times longer.
const GROWTH: usize = 16;

/// What [`Storage::write_pieces`] writes at once. It fits into the cache of a processor.
const PIECE: usize = 1 << 19;
/// Another thread helps when there are so many bytes to write.
const BYTES_PER_THREAD: usize = 1 << 22;
/// Only one thread at a time can write to a file that others read. More threads than these get into each other's way when
/// they move bytes in it, and do nothing else.
const MOST_MOVERS: usize = 4;

/// How much to read at once from storage that needs up to so many microseconds for any read, and up to so many
/// nanoseconds for each byte: from the page cache, from a disk without moving parts, and through a network, where a
/// read of 256 KB takes hardly longer than one of a byte.
const SOURCES: [(u128, u128, usize); 3] = [(25, 1, 1 << 12), (1000, 10, 1 << 15), (u128::MAX / 1000, 0, 1 << 18)];

/// How [`Storage::write_pieces`] takes bytes to pieces.
#[derive(Clone, Copy, Debug)]
pub struct Pieces {
    pub unit: usize,
    pub keeps: bool,
    pub threads: usize,
}

pub struct Storage {
    /// Whether these bytes are the only ones: a copy of a section, and not a file that is packed.
    pub is_scratch: bool,
    place: Place,
    /// A file into which the bytes in memory are packed in the end.
    target: Option<File>,
    /// Bytes that are in the file itself.
    stored: u64,
    /// Bytes with those that are only in windows. What nobody wrote is zero.
    size: u64,
    /// The one that was used last comes last. They do not overlap.
    windows: Vec<Window>,
    /// Bytes to read at once at a new place.
    least: usize,
    /// How many threads may move bytes to another place in the file.
    pub threads: usize,
}

enum Place {
    Disk(File),
    /// The file can be longer than these bytes. The rest is zero, and takes no memory.
    Memory(Vec<u8>),
}

/// A copy of a part of the file, or what this part will be.
struct Window {
    start: u64,
    bytes: Vec<u8>,
    /// Which of the bytes have to be written.
    changed: Range<usize>,
}

impl Window {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }

    /// Which bytes of the window, and which ones of a range of the file from `at` on, are the same.
    fn shared(&self, at: u64, length: usize) -> Option<(Range<usize>, Range<usize>)> {
        let start = at.max(self.start);
        let end = (at + length as u64).min(self.end());
        let part = |from: u64| (start - from) as usize..(end - from) as usize;
        (start < end).then(|| (part(self.start), part(at)))
    }

    fn change(&mut self, part: Range<usize>) {
        self.changed = if self.changed.is_empty() {
            part
        } else {
            self.changed.start.min(part.start)..self.changed.end.max(part.end)
        };
    }
}

impl Storage {
    /// A file on disk, and when somebody began to open it.
    pub fn disk(file: File, begin: Instant) -> io::Result<Storage> {
        let size = file.metadata()?.len();
        let mut storage = Storage::new(Place::Disk(file), size);
        storage.adapt(begin, 0);
        Ok(storage)
    }

    pub fn memory(bytes: Vec<u8>) -> Storage {
        let size = bytes.len() as u64;
        Storage::new(Place::Memory(bytes), size)
    }

    /// Nothing yet, in memory. In the end, it is packed into this file.
    pub fn packed(target: File) -> Storage {
        Storage {
            target: Some(target),
            ..Storage::memory(Vec::new())
        }
    }

    fn new(place: Place, size: u64) -> Storage {
        Storage {
            is_scratch: false,
            place,
            target: None,
            stored: size,
            size,
            windows: Vec::new(),
            least: SOURCES[0].2,
            threads: 1,
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// The file, unless everything is in memory.
    pub fn file(&self) -> Option<&File> {
        match &self.place {
            Place::Disk(file) => Some(file),
            Place::Memory(_) => None,
        }
    }

    /// What takes memory. Behind it are only zeros. A file on disk has nothing there.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.place {
            Place::Disk(_) => None,
            Place::Memory(bytes) => Some(bytes),
        }
    }

    /// Come to an end. What remains is a file that has to be closed, if there is one.
    pub fn finish(mut self) -> io::Result<Option<File>> {
        if self.target.is_some() {
            self.fill(self.size)?;
        }
        match (self.place, self.target) {
            (Place::Disk(file), _) => Ok(Some(file)),
            (Place::Memory(bytes), Some(target)) => packed::pack(&bytes, &target).map(|()| Some(target)),
            (Place::Memory(_), None) => Ok(None),
        }
    }

    /// Fill `out` from one place on. All of it has to be there.
    pub fn read(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        if at.checked_add(out.len() as u64).is_none_or(|end| end > self.size) {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        if out.len() >= DIRECT || self.file().is_none() {
            return self.read_directly(at, out);
        }
        let mut done = 0;
        while done < out.len() {
            let window = self.window(at + done as u64, out.len() - done)?;
            let Some((from, to)) = window.shared(at, out.len()) else {
                return Err(ErrorKind::UnexpectedEof.into());
            };
            out[to.clone()].copy_from_slice(&window.bytes[from]);
            done = to.end;
        }
        Ok(())
    }

    fn read_directly(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        self.load(at, out)?;
        for window in &self.windows {
            if let Some((from, to)) = window.shared(at, out.len()) {
                out[to].copy_from_slice(&window.bytes[from]);
            }
        }
        Ok(())
    }

    /// Read what the file itself has. Behind its end there are zeros.
    fn load(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        let there = self.stored.saturating_sub(at).min(out.len() as u64) as usize;
        let (old, new) = out.split_at_mut(there);
        new.fill(0);
        if there == 0 {
            return Ok(());
        }
        match &self.place {
            Place::Memory(bytes) => old.copy_from_slice(&bytes[at as usize..][..there]),
            Place::Disk(file) => {
                let begin = Instant::now();
                file.read_exact_at(old, at)?;
                self.adapt(begin, there);
            }
        }
        Ok(())
    }

    /// Tell from the time that a read of so many bytes took how much to read at once from now on.
    fn adapt(&mut self, begin: Instant, bytes: usize) {
        let time = begin.elapsed().as_nanos();
        let is_from = |source: &&(u128, u128, usize)| time <= source.0 * 1000 + source.1 * bytes as u128;
        self.least = SOURCES.iter().find(is_from).unwrap_or(&SOURCES[2]).2;
    }

    /// The window with one byte of the file, which has to exist. If it has to be read, so are the next `wanted` bytes.
    fn window(&mut self, at: u64, wanted: usize) -> io::Result<&mut Window> {
        if let Some(found) = self.window_with(at) {
            return Ok(self.used(found));
        }
        // It ends where the next one starts, and starts where the last one ends. Then it is longer than that one,
        // because somebody goes through the file.
        let (mut start, mut length) = (at - at % PAGE, self.least);
        for window in &self.windows {
            if window.end() <= at && window.end() >= start {
                start = window.end();
                length = (window.bytes.len() * 2).clamp(self.least, self.least * GROWTH);
            }
        }
        let end = (start + length as u64).max(at + wanted as u64);
        let end = end.min(self.size).min(self.next_window(at));
        let mut bytes = self.spare()?;
        bytes.resize((end - start) as usize, 0);
        self.load(start, &mut bytes)?;
        self.windows.push(Window {
            start,
            bytes,
            changed: 0..0,
        });
        Ok(self.used(self.windows.len() - 1))
    }

    fn window_with(&self, at: u64) -> Option<usize> {
        self.windows
            .iter()
            .rposition(|window| window.start <= at && at < window.end())
    }

    /// Where the first window behind this place starts.
    fn next_window(&self, at: u64) -> u64 {
        let starts = self.windows.iter().map(|window| window.start);
        starts.filter(|&start| start > at).min().unwrap_or(u64::MAX)
    }

    /// Make this window the last one.
    fn used(&mut self, index: usize) -> &mut Window {
        self.windows[index..].rotate_left(1);
        let last = self.windows.len() - 1;
        &mut self.windows[last]
    }

    /// Make room for one more window, and give the memory of the one that was not used for the longest time.
    fn spare(&mut self) -> io::Result<Vec<u8>> {
        if self.windows.len() < MOST_WINDOWS {
            return Ok(Vec::new());
        }
        self.save(0)?;
        let mut bytes = self.windows.remove(0).bytes;
        bytes.clear();
        Ok(bytes)
    }

    /// Write what changed in a window. If that is not possible, it still has to be written.
    fn save(&mut self, index: usize) -> io::Result<()> {
        let window = &mut self.windows[index];
        if let Place::Disk(file) = &self.place
            && !window.changed.is_empty()
        {
            let start = window.start + window.changed.start as u64;
            file.write_all_at(&window.bytes[window.changed.clone()], start)?;
            self.stored = self.stored.max(window.start + window.changed.end as u64);
            window.changed = 0..0;
        }
        Ok(())
    }

    /// Write bytes to any place. Between the old end of the file and them, there are zeros.
    pub fn write(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let Some(end) = at.checked_add(bytes.len() as u64) else {
            return Err(ErrorKind::FileTooLarge.into());
        };
        self.fill(end)?;
        match &mut self.place {
            Place::Memory(all) => all[at as usize..end as usize].copy_from_slice(bytes),
            Place::Disk(file) if bytes.len() >= DIRECT => {
                file.write_all_at(bytes, at)?;
                self.stored = self.stored.max(end);
                for window in &mut self.windows {
                    if let Some((to, from)) = window.shared(at, bytes.len()) {
                        window.bytes[to.clone()].copy_from_slice(&bytes[from]);
                        if to.len() == window.bytes.len() {
                            window.changed = 0..0;
                        }
                    }
                }
            }
            Place::Disk(_) => self.write_to_windows(at, bytes)?,
        }
        self.size = self.size.max(end);
        Ok(())
    }

    /// Write many bytes, of which `make` makes one piece after the other. It gets the distance of a piece from `at`, and
    /// runs on up to `threads` threads. A piece is a multiple of `unit` long, except for the last one. When `keeps` is
    /// true, it holds what is there now, and `make` changes only a part of it. After an error, the file does not get
    /// longer.
    pub fn write_pieces(
        &mut self,
        at: u64,
        length: usize,
        Pieces { unit, keeps, threads }: Pieces,
        make: impl Fn(usize, &mut [u8]) + Sync,
    ) -> io::Result<()> {
        if length < DIRECT {
            let mut bytes = vec![0; length];
            if keeps {
                self.read(at, &mut bytes)?;
            }
            make(0, &mut bytes);
            return self.write(at, &bytes);
        }
        let Some(end) = at.checked_add(length as u64) else {
            return Err(ErrorKind::FileTooLarge.into());
        };
        if keeps && end > self.size {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        self.fill(end)?;
        self.leave(at, end)?;
        let threads = threads.clamp(1, length / BYTES_PER_THREAD + 1);
        let piece = (PIECE / unit.max(1)).max(1).saturating_mul(unit.max(1)).min(length);
        match &mut self.place {
            Place::Memory(all) => {
                let pieces = all[at as usize..end as usize].chunks_mut(piece).enumerate().collect();
                let _ = in_parallel(threads, pieces, |(i, bytes)| {
                    make(i * piece, bytes);
                    Ok(())
                });
            }
            Place::Disk(file) if !keeps && at >= self.stored => {
                if let Err(error) = write_new(file, at, length, piece, threads, make) {
                    let _ = file.set_len(self.stored);
                    return Err(error);
                }
                self.stored = end;
            }
            Place::Disk(file) => {
                // What was never written is zero, and the file may end before it.
                let stored = self.stored;
                let next = AtomicUsize::new(0);
                let work = |room: &mut [u8]| -> io::Result<bool> {
                    let from = next.fetch_add(piece, Relaxed);
                    if from >= length {
                        return Ok(false);
                    }
                    let (bytes, start) = (&mut room[..piece.min(length - from)], at + from as u64);
                    if keeps {
                        let there = stored.saturating_sub(start).min(bytes.len() as u64) as usize;
                        file.read_exact_at(&mut bytes[..there], start)?;
                        bytes[there..].fill(0);
                    }
                    make(from, bytes);
                    file.write_all_at(bytes, start)?;
                    Ok(true)
                };
                let done = in_parallel(threads, vec![(); threads], |()| {
                    let mut room = vec![0; piece];
                    while work(&mut room).map_err(|error| bolide::Error::File(error.to_string()))? {}
                    Ok(())
                });
                if let Err(error) = done {
                    if end > self.stored {
                        let _ = file.set_len(self.stored);
                    }
                    return Err(io::Error::other(error));
                }
                self.stored = self.stored.max(end);
            }
        }
        self.size = self.size.max(end);
        Ok(())
    }

    /// Move bytes by so many, forward or back, on several threads. The file has all of them, and the place that they go
    /// to. If threads are of no use for that, nothing happens, and the result is false.
    pub fn shift(&mut self, at: u64, length: u64, by: i64) -> io::Result<bool> {
        let gap = by.unsigned_abs();
        let threads = self
            .threads
            .min(MOST_MOVERS)
            .min((length / BYTES_PER_THREAD as u64) as usize);
        let end = at.saturating_add(length);
        let ends = (at.checked_add_signed(by), end.checked_add_signed(by));
        let (Some(to), Some(new_end)) = ends else {
            return Err(ErrorKind::InvalidInput.into());
        };
        if threads < 2 || gap > BYTES_PER_THREAD as u64 / 2 || end.max(new_end) > self.stored {
            return Ok(false);
        }
        self.leave(at.min(to), end.max(new_end))?;
        let Place::Disk(file) = &self.place else {
            return Ok(false);
        };
        let each = length.div_ceil(threads as u64);
        let mut parts = Vec::new();
        for start in (at..end).step_by(each as usize) {
            // Another thread writes over the edge of this part, maybe before it was read. So that comes first.
            let part = start..(start + each).min(end);
            let is_first = if by > 0 { part.start == at } else { part.end == end };
            let mut edge = vec![0; if is_first { 0 } else { gap as usize }];
            let (edge_at, rest) = if by > 0 {
                (part.start, part.start + edge.len() as u64..part.end)
            } else {
                let begins = part.end - edge.len() as u64;
                (begins, part.start..begins)
            };
            file.read_exact_at(&mut edge, edge_at)?;
            parts.push((rest, edge, edge_at));
        }
        let to = |from: u64| from.wrapping_add_signed(by);
        let done = in_parallel(threads, parts, |(mut rest, edge, edge_at)| {
            let mut room = vec![0; PIECE];
            let mut work = || {
                while !rest.is_empty() {
                    let piece = &mut room[..(rest.end - rest.start).min(PIECE as u64) as usize];
                    // The last bytes first when they move forward, so that none is overwritten before it was read.
                    let from = if by > 0 {
                        rest.end -= piece.len() as u64;
                        rest.end
                    } else {
                        rest.start += piece.len() as u64;
                        rest.start - piece.len() as u64
                    };
                    file.read_exact_at(piece, from)?;
                    file.write_all_at(piece, to(from))?;
                }
                file.write_all_at(&edge, to(edge_at))
            };
            work().map_err(|error: io::Error| bolide::Error::File(error.to_string()))
        });
        done.map(|()| true).map_err(io::Error::other)
    }

    /// Forget the windows that show any of these bytes, and save them before that.
    fn leave(&mut self, at: u64, end: u64) -> io::Result<()> {
        let is_apart = |window: &Window| window.end() <= at || window.start >= end;
        for index in 0..self.windows.len() {
            if !is_apart(&self.windows[index]) {
                self.save(index)?;
            }
        }
        self.windows.retain(is_apart);
        Ok(())
    }

    fn write_to_windows(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let mut done = 0;
        while done < bytes.len() {
            let (at, rest) = (at + done as u64, &bytes[done..]);
            // The room behind a window belongs to it up to the next one.
            let (most, next) = (self.least * GROWTH, self.next_window(at));
            let window = match self.window_with(at).or_else(|| self.window_before(at, most)) {
                Some(found) => self.used(found),
                // Somebody who changes a few bytes goes on to change others near them.
                None if at < self.stored => self.window(at, rest.len())?,
                None => {
                    let bytes = self.spare()?;
                    self.windows.push(Window {
                        start: at,
                        bytes,
                        changed: 0..0,
                    });
                    self.used(self.windows.len() - 1)
                }
            };
            let start = (at - window.start) as usize;
            let end = (next - window.start).min(window.bytes.len().max(most) as u64) as usize;
            let part = rest.len().min(end - start);
            if window.bytes.len() < start + part {
                window.bytes.resize(start + part, 0);
            }
            window.bytes[start..start + part].copy_from_slice(&rest[..part]);
            window.change(start..start + part);
            done += part;
            self.size = self.size.max(at + part as u64);
        }
        Ok(())
    }

    /// The window that ends at this place and can grow, or that ends a little before it when nothing was ever written
    /// in between.
    fn window_before(&self, at: u64, most: usize) -> Option<usize> {
        let ends = self.windows.iter().enumerate().filter(|(_, window)| window.end() <= at);
        let (index, window) = ends.max_by_key(|(_, window)| window.end())?;
        let is_near = window.end() == at || (window.end() >= self.stored && at - window.end() <= PAGE);
        (is_near && at - window.start < most as u64).then_some(index)
    }

    /// Make the file longer, with zeros.
    pub fn grow(&mut self, size: u64) {
        self.size = self.size.max(size);
    }

    /// Make sure that there is memory for the bytes up to `end`, if that is where they are.
    fn take_memory(&mut self, end: u64) -> io::Result<()> {
        if let Place::Memory(bytes) = &mut self.place {
            let more = usize::try_from(end.saturating_sub(self.stored)).unwrap_or(usize::MAX);
            let taken = bytes.try_reserve(more);
            taken.map_err(|_: TryReserveError| ErrorKind::OutOfMemory)?;
        }
        Ok(())
    }

    /// Fill the memory up to `end` with zeros.
    fn fill(&mut self, end: u64) -> io::Result<()> {
        self.take_memory(end)?;
        if let Place::Memory(bytes) = &mut self.place
            && end > self.stored
        {
            bytes.resize(end as usize, 0);
            self.stored = end;
        }
        Ok(())
    }

    /// Cut the file.
    pub fn truncate(&mut self, size: u64) -> io::Result<()> {
        match &mut self.place {
            Place::Memory(bytes) => bytes.truncate(size as usize),
            // After a write that failed, the file can be longer than anybody knows.
            Place::Disk(file) => file.set_len(size.min(self.stored))?,
        }
        self.stored = self.stored.min(size);
        self.size = self.size.min(size);
        for window in &mut self.windows {
            let length = size.saturating_sub(window.start).min(window.bytes.len() as u64) as usize;
            window.bytes.truncate(length);
            window.changed = window.changed.start.min(length)..window.changed.end.min(length);
        }
        self.windows.retain(|window| !window.bytes.is_empty());
        Ok(())
    }

    /// Make the file longer at once, with zeros. If there is no room for that, it shows before anything else changes.
    pub fn reserve(&mut self, size: u64) -> io::Result<()> {
        self.flush()?;
        if let Place::Disk(file) = &self.place {
            let zeros = vec![0; (size.saturating_sub(self.stored)).min(1 << 20) as usize];
            let mut end = self.stored;
            while end < size {
                let part = &zeros[..(size - end).min(1 << 20) as usize];
                if let Err(error) = file.write_all_at(part, end) {
                    let _ = file.set_len(self.stored);
                    return Err(error);
                }
                end += part.len() as u64;
            }
            self.stored = end;
        }
        self.take_memory(size)?;
        self.grow(size);
        Ok(())
    }

    /// Hand everything that is not in the file yet to the system. What makes the file longer comes first, because there
    /// may be no room for it. Then the file still has all that it had, and the rest can be tried again.
    pub fn flush(&mut self) -> io::Result<()> {
        let stored = self.stored;
        self.windows
            .sort_by_key(|window| (window.end() <= stored, window.start));
        for index in 0..self.windows.len() {
            self.save(index)?;
        }
        if let Place::Disk(file) = &self.place
            && self.stored < self.size
        {
            file.set_len(self.size)?;
            self.stored = self.size;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    /// Numbers that look random, below `most`.
    fn next(state: &mut u64, most: u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) % most
    }

    /// Several threads move bytes to the same place as one.
    #[test]
    fn threads_move_bytes() {
        let path = std::env::temp_dir().join(format!("bolide-storage-shift-{}", std::process::id()));
        let size = 5 * BYTES_PER_THREAD as u64 + 12_345;
        let mut state = 7;
        let mut all: Vec<u8> = (0..size).map(|_| next(&mut state, 256) as u8).collect();
        std::fs::write(&path, &all).unwrap();
        let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut storage = Storage::disk(file, Instant::now()).unwrap();
        let half = BYTES_PER_THREAD as i64 / 2;
        let steps = [1, -1, 2880, -2880, 70_001, -70_001, half, -half];
        for (i, by) in steps.into_iter().enumerate() {
            storage.threads = 2 + i % 3;
            // One byte that only a window has goes along.
            all[1_000_000] = i as u8;
            storage.write(1_000_000, &[i as u8]).unwrap();
            let at = by.unsigned_abs() + next(&mut state, 5000);
            let length = size - at - by.unsigned_abs() - next(&mut state, 1 << 20);
            assert!(storage.shift(at, length, by).unwrap());
            let to = at.wrapping_add_signed(by) as usize;
            all.copy_within(at as usize..(at + length) as usize, to);
            storage.flush().unwrap();
            assert!(std::fs::read(&path).unwrap() == all, "by {by}");
        }
        assert!(!storage.shift(100, size - 200, half + 1).unwrap());
        assert!(!storage.shift(100, BYTES_PER_THREAD as u64, 1).unwrap());
        assert!(!storage.shift(0, size, 1).unwrap());
        assert!(storage.shift(100, size - 100, -101).is_err());
        assert!(std::fs::read(&path).unwrap() == all);
        std::fs::remove_file(path).unwrap();
    }

    /// Whatever is read, written, grown and cut, it looks like plain bytes, on disk and in memory.
    #[test]
    fn windows_hide_nothing() {
        let path = std::env::temp_dir().join(format!("bolide-storage-{}", std::process::id()));
        for seed in 0..20 {
            let mut state = seed;
            let mut all: Vec<u8> = (0..next(&mut state, 200_000)).map(|i| i as u8).collect();
            std::fs::write(&path, &all).unwrap();
            let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            let mut disk = Storage::disk(file, Instant::now()).unwrap();
            let mut memory = Storage::memory(all.clone());
            for step in 0..1000 {
                let at = next(&mut state, all.len() as u64 + 10_000) as usize;
                let length = [1, 80, 2880, 5000, 40_000][next(&mut state, 5) as usize];
                let bytes: Vec<u8> = (0..length).map(|i| (i * 7 + step) as u8).collect();
                let what = next(&mut state, 40);
                for storage in [&mut disk, &mut memory] {
                    match what {
                        0 => storage.flush().unwrap(),
                        1 => storage.truncate(at as u64).unwrap(),
                        2 => storage.grow(at as u64),
                        3 => storage.reserve(at as u64).unwrap(),
                        4..20 => storage.write(at as u64, &bytes).unwrap(),
                        _ => {
                            let mut bytes = vec![0; length];
                            let done = storage.read(at as u64, &mut bytes);
                            assert_eq!(done.is_ok(), at + length <= all.len());
                            if done.is_ok() {
                                assert!(bytes == all[at..at + length], "seed {seed}, step {step}");
                            }
                        }
                    }
                }
                match what {
                    0 => assert_eq!(std::fs::read(&path).unwrap(), all, "seed {seed}, step {step}"),
                    1 => all.truncate(at),
                    2 | 3 => all.resize(all.len().max(at), 0),
                    4..20 => {
                        all.resize(all.len().max(at + length), 0);
                        all[at..at + length].copy_from_slice(&bytes);
                    }
                    _ => {}
                }
                assert_eq!([disk.size(), memory.size()], [all.len() as u64; 2]);
            }
        }
        std::fs::remove_file(&path).unwrap();
    }
}
