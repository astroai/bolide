//! Writes that go past the page cache.
//!
//! An ordinary write copies its bytes into the page cache, and the system gives them to the disk later. The copy takes
//! a processor up to half a millisecond for each megabyte, and when several threads write to one file, all but one of
//! them wait. A good disk takes the same bytes in half of the time. So a few pieces go one way, and a few the other,
//! and tell which one is quicker here. While some pieces are on their way to the disk, each thread makes the next one.

use std::array;
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::super::pace::{Disk, Writes};
use super::super::pieces::{Make, Pieces};
use super::{ENOUGH_TO_TELL, PAGE, Queue, Room, WRITE, open_to};
use crate::pool;

/// So many pieces of a thread are on their way at once.
const FLYING: usize = 2;
/// More threads than these are quicker than any disk.
const MOST_THREADS: usize = 4;

/// Write pieces past the page cache as long as that is the quicker way. What is left has to go through it.
pub fn write_past<F: Make>(disk: &Disk, pieces: &Pieces<'_, F>, threads: usize) -> io::Result<()> {
    let known = disk.writes();
    // Two pieces can share a block, and then its two parts go the usual way. Where the system has larger pages than
    // this, it would write back the rest of such a page as well, and maybe over what the disk has got in the meantime.
    // SAFETY: this only looks up a number.
    let has_our_pages = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } == PAGE as libc::c_long;
    let block = usize::try_from(pieces.file.metadata()?.blksize()).map_or(PAGE, |block| block.max(PAGE));
    let has_place = has_our_pages && block.is_multiple_of(PAGE) && block <= pieces.size;
    if known.is_some_and(|writes| !writes.is_quick) || !has_place {
        return Ok(());
    }
    let Some(direct) = open_to(pieces.file, true) else {
        return Ok(());
    };
    // The file gets its length and its place on the disk first. Otherwise each write would change them, and only one
    // at a time can do that. A file system that does not know this call, or a full disk, gets ordinary writes.
    let (at, length) = (pieces.at as libc::off_t, pieces.length as libc::off_t);
    // SAFETY: this only changes the file.
    if unsafe { libc::fallocate(pieces.file.as_raw_fd(), 0, at, length) } != 0 {
        return Ok(());
    }
    let writes = match known {
        Some(writes) => writes,
        None => {
            let Some(writes) = try_both(pieces, &direct, block)? else {
                return Ok(());
            };
            writes
        }
    };
    if !writes.is_quick {
        disk.note_writes(writes);
        return Ok(());
    }
    let threads = threads.clamp(1, MOST_THREADS);
    let (waited, bytes, is_slow) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    pool::run_each(vec![(); threads], threads, |()| {
        let Some(mut way) = Way::new(pieces, &direct, block)? else {
            return Ok(());
        };
        while !is_slow.load(Relaxed) && way.send_next()? {
            let begin = Instant::now();
            way.make_room()?;
            let (time, size) = (begin.elapsed().as_nanos() as u64, pieces.size as u64);
            let (waited, bytes) = (
                waited.fetch_add(time, Relaxed) + time,
                bytes.fetch_add(size, Relaxed) + size,
            );
            // The threads wait at the same time.
            if bytes >= ENOUGH_TO_TELL && waited as f64 / threads as f64 > writes.cost * bytes as f64 {
                is_slow.store(true, Relaxed);
            }
        }
        way.wait_for_all()
    })?;
    let is_quick = !is_slow.into_inner();
    disk.note_writes(Writes { is_quick, ..writes });
    Ok(())
}

/// Write some pieces through the page cache, and as many past it. The disk is quick if it has its pieces in the same
/// time.
fn try_both<F: Make>(pieces: &Pieces<'_, F>, direct: &File, block: usize) -> io::Result<Option<Writes>> {
    let Some(mut way) = Way::new(pieces, direct, block)? else {
        return Ok(None);
    };
    let (mut room, mut took, mut bytes) = (pieces.room()?, Duration::ZERO, 0);
    for _ in 0..FLYING {
        let Some((from, count)) = pieces.next() else {
            return Ok(None);
        };
        let piece = pieces.bytes(from, count, &mut room)?;
        let begin = Instant::now();
        pieces.file.write_all_at(piece, pieces.at + from as u64)?;
        took += begin.elapsed();
        bytes += count;
    }
    while way.has_room() && way.make_next()? {}
    let begin = Instant::now();
    way.send()?;
    let mut is_quick = true;
    while is_quick && way.flying > 0 {
        is_quick = way.wait(Some(took.saturating_sub(begin.elapsed())))?;
    }
    way.wait_for_all()?;
    let cost = took.as_nanos() as f64 / bytes.max(1) as f64;
    Ok(Some(Writes { is_quick, cost }))
}

/// Where a piece is on its way to the disk.
#[derive(Clone, Copy)]
struct Place {
    /// Where its memory begins in the file. That is a whole number of blocks.
    begins: u64,
    /// The bytes of the piece, counted from there.
    start: usize,
    end: usize,
}

impl Place {
    fn new(at: u64, count: usize, block: usize) -> Place {
        let start = (at % block as u64) as usize;
        Place {
            begins: at - start as u64,
            start,
            end: start + count,
        }
    }

    /// The whole blocks of the piece. Others may write to the rest of the first and the last one. A file system takes a
    /// block from memory to the disk as a whole, so what goes there past the page cache must not share one with what
    /// does not.
    fn blocks(&self, block: usize) -> (usize, usize) {
        let end = self.end / block * block;
        (self.start.next_multiple_of(block).min(end), end)
    }
}

enum Slot {
    Free,
    Made(Place),
    Sent(Place),
}

/// The pieces of one thread.
struct Way<'a, 'b, F> {
    pieces: &'a Pieces<'b, F>,
    direct: &'a File,
    /// The bytes in each block of the file system.
    block: usize,
    queue: ManuallyDrop<Queue>,
    rooms: [Room; FLYING],
    slots: [Slot; FLYING],
    flying: usize,
}

impl<'a, 'b, F: Make> Way<'a, 'b, F> {
    fn new(pieces: &'a Pieces<'b, F>, direct: &'a File, block: usize) -> io::Result<Option<Way<'a, 'b, F>>> {
        // A piece can begin and end within a block.
        let size = pieces.size.min(pieces.length) + 2 * block;
        let mut rooms = Vec::with_capacity(FLYING);
        for _ in 0..FLYING {
            rooms.push(Room::new(size).map_err(io::Error::other)?);
        }
        let Ok(rooms) = rooms.try_into() else {
            unreachable!("there are so many")
        };
        Ok(Queue::take().map(|queue| Way {
            pieces,
            direct,
            block,
            queue: ManuallyDrop::new(queue),
            rooms,
            slots: array::from_fn(|_| Slot::Free),
            flying: 0,
        }))
    }

    fn free(&self) -> Option<usize> {
        self.slots.iter().position(|slot| matches!(slot, Slot::Free))
    }

    fn has_room(&self) -> bool {
        self.free().is_some()
    }

    /// Make the next piece where there is room. The result is false when there are no more of them.
    fn make_next(&mut self) -> io::Result<bool> {
        let Some(slot) = self.free() else { return Ok(true) };
        let Some((from, count)) = self.pieces.next() else {
            return Ok(false);
        };
        let place = Place::new(self.pieces.at + from as u64, count, self.block);
        self.pieces
            .make
            .fill(from, &mut self.rooms[slot].bytes_mut()[place.start..place.end])?;
        self.slots[slot] = Slot::Made(place);
        Ok(true)
    }

    /// Send what is made to the disk, and the first and last bytes that are not a whole block through the page cache.
    fn send(&mut self) -> io::Result<()> {
        for i in 0..FLYING {
            let Slot::Made(place) = self.slots[i] else { continue };
            let (bytes, (start, end)) = (self.rooms[i].bytes(), place.blocks(self.block));
            let usual = |part: std::ops::Range<usize>| {
                let at = place.begins + part.start as u64;
                self.pieces.file.write_all_at(&bytes[part], at)
            };
            if start >= end {
                usual(place.start..place.end)?;
                self.slots[i] = Slot::Free;
                continue;
            }
            usual(place.start..start)?;
            usual(end..place.end)?;
            let part = [(self.rooms[i].start_at(start), end - start, place.begins + start as u64)];
            // SAFETY: nobody writes to the room before `wait` has freed its slot, and `drop` waits for the rest.
            match unsafe { self.queue.send_all(WRITE, self.direct, part.into_iter(), i as u64) } {
                Ok(1) => {
                    self.slots[i] = Slot::Sent(place);
                    self.flying += 1;
                }
                // The disk cannot do this.
                _ => {
                    usual(start..end)?;
                    self.slots[i] = Slot::Free;
                }
            }
        }
        Ok(())
    }

    fn send_next(&mut self) -> io::Result<bool> {
        let has_more = self.make_next()?;
        self.send()?;
        Ok(has_more)
    }

    /// Wait until the disk has one of the pieces, but no longer than `most`. The result says whether it has one.
    fn wait(&mut self, most: Option<Duration>) -> io::Result<bool> {
        let Some((i, result)) = self.queue.wait_for(most) else {
            return Ok(false);
        };
        self.flying -= 1;
        let i = i as usize;
        let Slot::Sent(place) = std::mem::replace(&mut self.slots[i], Slot::Free) else {
            unreachable!("nobody has sent it")
        };
        let (start, end) = place.blocks(self.block);
        if result != (end - start) as i64 {
            // The usual way works, or it knows what is wrong.
            let bytes = &self.rooms[i].bytes()[start..end];
            self.pieces.file.write_all_at(bytes, place.begins + start as u64)?;
        }
        Ok(true)
    }

    fn make_room(&mut self) -> io::Result<()> {
        while !self.has_room() {
            self.wait(None)?;
        }
        Ok(())
    }

    fn wait_for_all(&mut self) -> io::Result<()> {
        while self.flying > 0 {
            self.wait(None)?;
        }
        Ok(())
    }
}

impl<F> Drop for Way<'_, '_, F> {
    fn drop(&mut self) {
        // Usually there are none left. After an error, the memory has to stay until the disk is done with it.
        for _ in 0..self.flying {
            self.queue.wait();
        }
        // SAFETY: nobody uses it after this.
        unsafe { ManuallyDrop::take(&mut self.queue) }.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_block_gets_bytes_in_two_ways() {
        const PIECE: usize = 1 << 20;
        for block in [PAGE, 4 * PAGE, 16 * PAGE] {
            for at in [0, 2880, 5760, 65_536, 100_000] {
                // For each block that somebody writes to, whether the bytes go past the page cache.
                let mut ways = std::collections::HashMap::new();
                for (from, count) in [(0, PIECE), (PIECE, PIECE), (2 * PIECE, 5), (2 * PIECE + 5, PIECE / 2)] {
                    let place = Place::new(at + from as u64, count, block);
                    let (start, end) = place.blocks(block);
                    for (range, is_past) in [
                        (place.start..start, false),
                        (start..end, true),
                        (end.max(place.start)..place.end, false),
                    ] {
                        for byte in range.step_by(512) {
                            let number = (place.begins + byte as u64) / block as u64;
                            assert_eq!(*ways.entry(number).or_insert(is_past), is_past, "{at} {block} {from}");
                        }
                    }
                }
                assert!(ways.values().filter(|&&is_past| is_past).count() * block > 2 * PIECE);
            }
        }
    }
}
