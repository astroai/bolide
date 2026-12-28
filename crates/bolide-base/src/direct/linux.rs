//! The way past the page cache on Linux: `O_DIRECT`, and one queue for all reads of a request (`io_submit`). So a
//! single thread can have many reads on their way, and whoever has nothing else to do waits for the next one that
//! arrives.

use std::collections::VecDeque;
use std::fs::File;
use std::marker::PhantomData;
use std::mem::{ManuallyDrop, MaybeUninit, size_of};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use std::{io, slice, thread};

use super::pace::{Counts, ENOUGH_TO_TELL, FIRST, Reading};
use super::{Direct, PAGE, SHOWN_FIRST, Way, shown};
use crate::lock::{Lock, process};
use crate::memory::{self, ALIGNED, Spare};
use crate::{Error, Result, clock, file, pool};

mod writing;
pub use writing::write_past;

/// Bytes of one read, and what is on its way at the same time.
#[derive(Clone, Copy)]
struct Depth {
    read: usize,
    reads: usize,
    bytes: usize,
}

/// A disk in this machine.
const NEAR: Depth = Depth {
    read: 1 << 20,
    reads: 16,
    bytes: 16 << 20,
};
/// Storage at the other end of a network. It answers slowly, but many reads at once, and long ones best.
const FAR: Depth = Depth {
    read: 4 << 20,
    reads: 32,
    bytes: 128 << 20,
};
/// The same without hints: one read after the other. Linux reads as much ahead as it gets asked for at once, if that is
/// no more than a disk takes.
const ALONE: Depth = Depth {
    read: 4 << 20,
    reads: 1,
    bytes: 4 << 20,
};
/// Ranges for several jobs come with one read if that has no more bytes than this.
const SHARED: u64 = 256 << 10;
/// When so many jobs for each thread have their bytes, no new reads begin.
const ENOUGH: usize = 8;
/// A queue has room for so many reads.
const QUEUE: usize = 128;
/// So many queues wait for the next request. To give one back can take the system 50 milliseconds.
const MOST_QUEUES: usize = 64;
/// Nobody gets memory that is so many times larger than what they need, unless it is small.
const TOO_LARGE: usize = 4;
const SMALL: usize = 256 << 10;

/// The number of the call `cachestat`, which is the same for all processors.
const CACHESTAT: libc::c_long = 451;

/// The kind of file system that puts others over each other. In a container, all files are on one, except for those
/// that come from outside.
const OVERLAY: u32 = 0x794C_7630;

/// Whether the page cache has the page with this byte, if the system tells. Nobody waits for the answer.
pub fn is_cached(file: &File, at: u64) -> Option<bool> {
    static CAN_COUNT: AtomicBool = AtomicBool::new(true);
    if CAN_COUNT.load(Relaxed) {
        let (range, mut counts) = ([at, 1], [0_u64; 5]);
        // SAFETY: the system reads the range and writes the five numbers.
        let done = unsafe { libc::syscall(CACHESTAT, file.as_raw_fd(), range.as_ptr(), counts.as_mut_ptr(), 0) };
        if done == 0 {
            // On an overlay, this only counts the pages of the file there, which never has any. The file below has
            // them.
            let is_below = counts[0] == 0 && kind_of(file) == Some(OVERLAY);
            return if is_below {
                is_resident(file, at)
            } else {
                Some(counts[0] > 0)
            };
        }
        // Otherwise it only does not tell about this file, for example because it belongs to somebody else.
        if errno() == libc::ENOSYS {
            CAN_COUNT.store(false, Relaxed);
        }
    }
    read_if_cached(file, &mut [0], at).or_else(|| is_resident(file, at))
}

/// The same for file systems that only say so about files in the address space. If the file belongs to somebody else,
/// the answer is always yes.
pub(super) fn is_resident(file: &File, at: u64) -> Option<bool> {
    let (page, mut is_here) = (at / PAGE as u64 * PAGE as u64, 0);
    // SAFETY: the system chooses a free place, nobody reads from it, and it is free again afterwards. The answer for
    // one page has one byte.
    let is_told = unsafe {
        let (anywhere, number) = (std::ptr::null_mut(), file.as_raw_fd());
        let start = libc::mmap(
            anywhere,
            PAGE,
            libc::PROT_READ,
            libc::MAP_SHARED,
            number,
            page as libc::off_t,
        );
        start != libc::MAP_FAILED && {
            let is_told = libc::mincore(start, PAGE, &raw mut is_here) == 0;
            libc::munmap(start, PAGE);
            is_told
        }
    };
    is_told.then_some(is_here & 1 == 1)
}

/// Read these bytes unless this thread would have to wait for some of them. The result says if it has, and it is None
/// if the system cannot tell.
pub fn read_if_cached(file: &File, out: &mut [u8], at: u64) -> Option<bool> {
    let part = libc::iovec {
        iov_base: out.as_mut_ptr().cast(),
        iov_len: out.len(),
    };
    // SAFETY: there is room for so many bytes.
    let read = unsafe { libc::preadv2(file.as_raw_fd(), &part, 1, at as libc::off_t, libc::RWF_NOWAIT) };
    match usize::try_from(read) {
        Ok(read) => Some(read == out.len()),
        Err(_) => (errno() == libc::EAGAIN).then_some(false),
    }
}

/// The number of the file system of a file, as `statfs` has it.
fn kind_of(file: &File) -> Option<u32> {
    let mut about = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: the system fills all of it when it returns 0.
    let about = unsafe { (libc::fstatfs(file.as_raw_fd(), about.as_mut_ptr()) == 0).then(|| about.assume_init()) };
    about.map(|about| about.f_type as u32)
}

fn errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

pub fn open(file: &File) -> Option<File> {
    open_to(file, false)
}

/// The same file once more, for reads or for writes past the page cache.
fn open_to(file: &File, write: bool) -> Option<File> {
    /// A program answers these (FUSE), or a server that takes one read after the other (9P and three versions of SMB).
    const ONE_BY_ONE: [u32; 5] = [0x6573_5546, 0x0102_1997, 0xFF53_4D42, 0xFE53_4D42, 0x517B];
    if ONE_BY_ONE.contains(&kind_of(file)?) {
        return None;
    }
    let same = format!("/proc/self/fd/{}", file.as_raw_fd());
    let mut options = File::options();
    options.read(!write).write(write).custom_flags(libc::O_DIRECT);
    options.open(same).ok()
}

fn depth(way: &Way) -> Depth {
    if way.is_far { FAR } else { NEAR }
}

/// Whole pages of memory. A child process does not get them: while a disk writes to them, some versions of Linux would
/// give this process a copy of a page when it writes to another one near it, and what comes from the disk would be
/// lost.
struct Room {
    start: NonNull<u8>,
    size: usize,
    process: u32,
}

// SAFETY: a `Room` owns its bytes.
unsafe impl Send for Room {}
// SAFETY: as above. Nobody writes through a shared `Room`.
unsafe impl Sync for Room {}

static ROOMS: Lock<Spare<Room>> = Lock::new(Spare::new());

impl Room {
    fn new(size: usize) -> Result<Room> {
        let most = SMALL.max(size.saturating_mul(TOO_LARGE));
        let mut spare = ROOMS.lock();
        let best = spare.ours().iter().enumerate();
        let best = best.filter(|(_, (room, _))| (size..=most).contains(&room.size));
        // The one that somebody used last is the most likely to be in the processor's cache.
        let best = best
            .rev()
            .min_by_key(|(_, (room, _))| room.size)
            .map(|(place, _)| place);
        if let Some(place) = best {
            return Ok(spare.waiting.remove(place).0);
        }
        drop(spare);
        let no_room = || Error::Memory(format!("there is no room for {size} bytes of the file"));
        let size = size
            .max(1)
            .checked_next_multiple_of(PAGE.max(size.checked_ilog2().map_or(0, |log| 1 << log) / 8));
        let size = size.ok_or_else(no_room)?;
        let (rights, flags) = (
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
        );
        let ask = || {
            // SAFETY: this asks for new memory, and touches nothing else.
            let start = unsafe { libc::mmap(std::ptr::null_mut(), size, rights, flags, -1, 0) };
            NonNull::new(start.cast()).filter(|_| start != libc::MAP_FAILED)
        };
        let start = memory::from_system(ask).ok_or_else(no_room)?;
        let room = Room {
            start,
            size,
            process: process(),
        };
        // SAFETY: the pages are ours.
        let is_ours_alone = unsafe { libc::madvise(start.as_ptr().cast(), size, libc::MADV_DONTFORK) } == 0;
        if !is_ours_alone {
            // It must not wait for somebody else, as every other room does after its use.
            free([room]);
            return Err(no_room());
        }
        Ok(room)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the bytes are ours. All are written, first by the system with zeros.
        unsafe { slice::from_raw_parts(self.start.as_ptr(), self.size) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and nobody else has them.
        unsafe { slice::from_raw_parts_mut(self.start.as_ptr(), self.size) }
    }

    fn start_at(&self, place: usize) -> NonNull<u8> {
        assert!(place <= self.size);
        // SAFETY: that is in the room, or right behind it.
        unsafe { self.start.add(place) }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let (us, most) = (Room { ..*self }, memory::most_in_buffers());
        // A child process can drop a room of its parent, which must not wait there for the next read.
        if self.size > most || self.process != process() {
            return free([us]);
        }
        let old = ROOMS.lock().put(us, |room| room.size, most);
        free(old.into_iter().map(|(room, _)| room));
        pool::see_to_memory();
    }
}

fn free(rooms: impl IntoIterator<Item = Room>) {
    for room in rooms {
        let room = ManuallyDrop::new(room);
        // In a child process, something else can be at this place.
        if room.process == process() {
            // SAFETY: it was mapped with this size, and nobody has it any more.
            unsafe { libc::munmap(room.start.as_ptr().cast(), room.size) };
        }
    }
}

/// Free all rooms that wait, except for the last ones that have not done so for long and take no more bytes than
/// `most`, which becomes less.
pub fn limit_rooms(most: &mut usize, now: Instant) {
    let old = ROOMS.lock().limit(|room| room.size, most, now);
    free(old.into_iter().map(|(room, _)| room));
}

pub fn has_no_rooms() -> bool {
    ROOMS.lock().ours().is_empty()
}

/// Bytes of a range of a file. At least a page of others follows them. A child process does not get their memory, so it
/// may drop what its parent has read, but not look at the bytes.
pub struct Loaded {
    /// Ranges that are close to each other come with one read, and share its memory.
    room: Arc<Room>,
    range: Range<u64>,
    skip: usize,
}

impl Loaded {
    /// The part of the file that was wanted.
    pub fn range(&self) -> &Range<u64> {
        &self.range
    }

    /// The bytes of this part.
    pub fn bytes(&self) -> &[u8] {
        &self.and_more()[..self.size()]
    }

    /// The bytes, and what follows them in memory. Those can be anything.
    pub fn and_more(&self) -> &[u8] {
        &self.room.bytes()[self.skip..]
    }

    /// About how much memory they take.
    pub fn room(&self) -> usize {
        self.size() + PAGE
    }

    fn size(&self) -> usize {
        (self.range.end - self.range.start) as usize
    }
}

/// A read of whole pages. If fewer bytes come than are needed, something is wrong. The last page of a file has fewer.
#[derive(Clone, Copy)]
struct Read {
    at: u64,
    to: NonNull<u8>,
    length: usize,
    needed: usize,
}

// SAFETY: whoever has it may write to the memory, as `Block` says.
unsafe impl Send for Read {}

impl Read {
    /// The same through the page cache.
    fn as_usual(&self, file: &File) -> Result<()> {
        // SAFETY: as `Block` says, the memory is there, and nobody else has it. All of it counts as written.
        let out = unsafe { slice::from_raw_parts_mut(self.to.as_ptr(), self.needed) };
        file::fill(file, out, self.at).map_err(|error| Error::File(error.to_string()))
    }
}

/// Cut a range of whole pages into reads.
fn cut(at: u64, to: NonNull<u8>, needed: usize, most: usize) -> impl Iterator<Item = Read> {
    // Even nothing needs a read, or nobody would ever hear that it is there.
    (0..needed.max(1)).step_by(most).map(move |start| {
        let needed = most.min(needed - start);
        Read {
            at: at + start as u64,
            // SAFETY: the caller has so many bytes there.
            to: unsafe { to.add(start) },
            length: needed.next_multiple_of(PAGE),
            needed,
        }
    })
}

/// Some bytes of the file that come together.
///
/// # Safety
/// The memory of the reads has to stay where it is until the block is dropped, even if the block itself moves, and
/// nobody else may look at it or write to it before.
unsafe trait Block: Send {
    /// What somebody can do once some blocks are there. Jobs have numbers in the order of the file.
    type Job: Send;

    /// Set memory aside, and say which reads fill it. There is at least one.
    fn begin(&mut self, deep: Depth) -> Result<Vec<Read>>;

    /// All reads are done. Add the jobs that have everything now to `ready`.
    fn end(self, ready: &mut VecDeque<(usize, Self::Job)>);

    /// The number of the first job that needs it.
    fn job(&self) -> usize;

    /// Where the bytes are in the file.
    fn range(&self) -> Range<u64>;

    /// Make long blocks of those that lie next to each other, before any of them begins.
    fn join(blocks: Vec<Self>) -> Vec<Self>
    where
        Self: Sized,
    {
        blocks
    }
}

/// A part of the memory of the caller.
struct Part<'a> {
    number: usize,
    at: u64,
    out: NonNull<u8>,
    size: usize,
    /// The first and the last page, if only some bytes of them are wanted, with the place of those in the part.
    edges: Vec<(Room, usize, Range<usize>)>,
    of: PhantomData<&'a mut [u8]>,
}

// SAFETY: it stands for a slice that one can write to.
unsafe impl Send for Part<'_> {}

// SAFETY: the memory belongs to the caller, or to a `Room` of its own.
unsafe impl Block for Part<'_> {
    type Job = Self;

    fn end(self, ready: &mut VecDeque<(usize, Self)>) {
        ready.push_back((self.number, self));
    }

    fn job(&self) -> usize {
        self.number
    }

    fn range(&self) -> Range<u64> {
        self.at..self.at + self.size as u64
    }

    fn join(mut blocks: Vec<Self>) -> Vec<Self> {
        blocks.dedup_by(|next, this| {
            // Where a part is in memory follows from where it is in the file.
            let is_next = next.at == this.range().end && this.size + next.size <= ALONE.read;
            if is_next {
                this.size += next.size;
            }
            is_next
        });
        blocks
    }

    fn begin(&mut self, deep: Depth) -> Result<Vec<Read>> {
        let (end, page) = (self.at + self.size as u64, PAGE as u64);
        // Whole pages go to their place.
        let whole = self.at.next_multiple_of(page)..end / page * page;
        let mut reads = Vec::new();
        if whole.start < whole.end {
            let skip = (whole.start - self.at) as usize;
            // SAFETY: the pages lie within the part.
            let to = unsafe { self.out.add(skip) };
            reads.extend(cut(whole.start, to, (whole.end - whole.start) as usize, deep.read));
        }
        let first = self.at..end.min(whole.start);
        let last = end.min(whole.end.max(whole.start))..end;
        for edge in [first, last] {
            if edge.start < edge.end {
                let room = Room::new(PAGE)?;
                let at = edge.start / page * page;
                let (skip, to) = ((edge.start - at) as usize, room.start);
                reads.extend(cut(at, to, (edge.end - at) as usize, PAGE));
                let place = (edge.start - self.at) as usize;
                self.edges
                    .push((room, skip, place..place + (edge.end - edge.start) as usize));
            }
        }
        Ok(reads)
    }
}

impl Part<'_> {
    /// All bytes, once they are there.
    fn finish(&mut self) -> &mut [u8] {
        // SAFETY: the part stands for this slice, and no read is on its way any more.
        let out = unsafe { slice::from_raw_parts_mut(self.out.as_ptr(), self.size) };
        for (room, skip, place) in self.edges.drain(..) {
            let size = place.len();
            out[place].copy_from_slice(&room.bytes()[skip..skip + size]);
        }
        out
    }
}

/// While a disk writes to these pages, a child process does not get them, for the reason that [`Room`] gives.
struct Unshared<'a> {
    pages: Range<usize>,
    of: PhantomData<&'a mut [u8]>,
}

impl Unshared<'_> {
    fn new(out: &mut [u8]) -> Option<Unshared<'_>> {
        let start = out.as_ptr().addr();
        let pages = start.next_multiple_of(PAGE)..(start + out.len()) / PAGE * PAGE;
        let this = Unshared { pages, of: PhantomData };
        this.advise(libc::MADV_DONTFORK).then_some(this)
    }

    fn advise(&self, advice: libc::c_int) -> bool {
        let Range { start, end } = self.pages;
        // SAFETY: the pages belong to a slice that one can write to, and this leaves them as they are.
        start >= end || unsafe { libc::madvise(start as *mut libc::c_void, end - start, advice) } == 0
    }
}

impl Drop for Unshared<'_> {
    fn drop(&mut self) {
        self.advise(libc::MADV_DOFORK);
    }
}

pub fn read_into(way: &Way, at: u64, out: &mut [u8], threads: usize, work: impl Fn(&mut [u8]) + Sync) -> Result<()> {
    let deep = depth(way);
    if !way.is_usual && !Direct::fits(at, out) {
        let parts = (at..).step_by(deep.read).zip(out.chunks_mut(deep.read));
        let jobs = parts.map(|(at, part)| {
            let end = at + part.len() as u64;
            (part, vec![at..end])
        });
        return read_each(way, jobs.collect(), threads, |part, loaded| {
            part.copy_from_slice(loaded[0].bytes());
            work(part);
            Ok(())
        });
    }
    let (size, all) = (out.len(), NonNull::from(&mut *out).cast::<u8>());
    // Each part ends where one would end if somebody read all of the file. Servers keep long files in pieces of such a
    // size, and need two of them for a part that ends elsewhere. But no part may end within a number, wherever the
    // first one begins in the file.
    let first = (deep.read - (at % deep.read as u64) as usize) / ALIGNED * ALIGNED;
    let ends = (0..).map(|i| size.min(first + i * deep.read));
    let count = 1 + size.saturating_sub(first).div_ceil(deep.read);
    let mut start = 0;
    let parts = ends.take(count).enumerate().map(|(number, end)| {
        let part = Part {
            number,
            at: at + start as u64,
            // SAFETY: the parts lie next to each other in `out`.
            out: unsafe { all.add(start) },
            size: end - start,
            edges: Vec::new(),
            of: PhantomData,
        };
        start = end;
        part
    });
    let parts: Vec<Part> = parts.filter(|part| part.size > 0).collect();
    let (threads, none) = (threads.min(parts.len()).max(1), VecDeque::new());
    let finish = |mut part: Part| {
        work(part.finish());
        Ok(())
    };
    if way.is_usual {
        return run_as_usual(way, parts, none, None, threads, deep, finish);
    }
    match Unshared::new(out) {
        // Through the page cache, the bytes would come to a small room first, and be turned on the way to their place.
        Some(_unshared) => run(way, parts, none, threads, deep, Counts::All, finish),
        None => run_as_usual(way, parts, none, None, threads, deep, finish),
    }
}

/// A job whose ranges are on their way. They can come in any order.
struct Pending<T> {
    what: Option<T>,
    loaded: Vec<Option<Loaded>>,
    missing: usize,
}

/// Ranges that are close to each other in the file, for one job or for several ones.
struct Shared<'a, T> {
    range: Range<u64>,
    /// The jobs, and the places of the ranges among those that each of them needs.
    users: Vec<(usize, usize, Range<u64>)>,
    room: Option<Room>,
    jobs: &'a [Mutex<Pending<T>>],
}

// SAFETY: the `Room` has pages of its own, and jobs get it when nothing is on its way any more.
unsafe impl<T: Send> Block for Shared<'_, T> {
    type Job = (T, Vec<Loaded>);

    fn begin(&mut self, deep: Depth) -> Result<Vec<Read>> {
        let needed = (self.range.end - self.range.start) as usize;
        let room = self.room.insert(Room::new(needed.next_multiple_of(PAGE) + PAGE)?);
        Ok(cut(self.range.start, room.start, needed, deep.read).collect())
    }

    fn end(self, ready: &mut VecDeque<(usize, Self::Job)>) {
        let Some(room) = self.room.map(Arc::new) else {
            return;
        };
        for (number, place, range) in self.users {
            let mut job = self.jobs[number].lock().unwrap_or_else(PoisonError::into_inner);
            let skip = (range.start - self.range.start) as usize;
            let room = room.clone();
            job.loaded[place] = Some(Loaded { room, range, skip });
            job.missing -= 1;
            if job.missing == 0 {
                let loaded = std::mem::take(&mut job.loaded).into_iter().flatten().collect();
                ready.extend(job.what.take().map(|what| (number, (what, loaded))));
            }
        }
    }

    fn job(&self) -> usize {
        self.users.iter().map(|(number, ..)| *number).min().unwrap_or(0)
    }

    fn range(&self) -> Range<u64> {
        self.range.clone()
    }
}

pub fn read_each<T: Send, E: From<Error> + Send>(
    way: &Way,
    jobs: Vec<(T, Vec<Range<u64>>)>,
    threads: usize,
    work: impl Fn(T, Vec<Loaded>) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let (mut users, mut ready, threads) = (Vec::new(), VecDeque::new(), threads.min(jobs.len()).max(1));
    let pending = jobs.into_iter().enumerate().map(|(number, (what, ranges))| {
        let missing = ranges.len();
        users.extend(
            ranges
                .into_iter()
                .enumerate()
                .map(|(place, range)| (number, place, range)),
        );
        let what = if missing > 0 {
            Some(what)
        } else {
            ready.push_back((number, (what, Vec::new())));
            None
        };
        let loaded = (0..missing).map(|_| None).collect();
        Mutex::new(Pending { what, loaded, missing })
    });
    let pending: Vec<_> = pending.collect();
    users.sort_by_key(|(_, _, range)| range.start);
    // What fits into one read, and what is so close to it that another read would take longer.
    let (page, mut blocks) = (PAGE as u64, Vec::<Shared<T>>::new());
    for (number, place, range) in users {
        let start = range.start / page * page;
        let last = blocks.last_mut().filter(|block| {
            let end = range.end.max(block.range.end);
            range.start <= block.range.end + way.gap() && end - block.range.start <= SHARED
        });
        match last {
            Some(block) => {
                block.range.end = block.range.end.max(range.end);
                block.users.push((number, place, range));
            }
            None => blocks.push(Shared {
                range: start..range.end,
                users: vec![(number, place, range)],
                room: None,
                jobs: &pending,
            }),
        }
    }
    run(
        way,
        blocks,
        ready,
        threads,
        depth(way),
        Counts::Waits,
        |(what, loaded)| work(what, loaded),
    )
}

/// A list of reads that the system does, and of those that it has done.
struct Queue {
    id: libc::c_ulong,
    process: u32,
}

static QUEUES: Lock<Vec<Queue>> = Lock::new(Vec::new());

/// What a queue can do (`IOCB_CMD_PREAD` and `IOCB_CMD_PWRITE`).
const READ: u16 = 0;
const WRITE: u16 = 1;

/// `struct iocb`. Two of its fields change places on machines with the other order of bytes, but both are 0.
#[repr(C)]
#[derive(Default)]
struct Request {
    number: u64,
    key_and_flags: [u32; 2],
    operation: u16,
    priority: i16,
    file: u32,
    memory: u64,
    length: u64,
    at: i64,
    reserved: u64,
    more_flags: u32,
    event_file: u32,
}

/// `struct io_event`
#[repr(C)]
#[derive(Default)]
struct Event {
    number: u64,
    request: u64,
    result: i64,
    second: i64,
}

impl Queue {
    fn take() -> Option<Queue> {
        let mut queues = QUEUES.lock();
        // Those of the parent do not work in a child process.
        queues.retain(|queue| queue.process == process());
        if let Some(queue) = queues.pop() {
            return Some(queue);
        }
        drop(queues);
        let mut id: libc::c_ulong = 0;
        // SAFETY: the system writes the number of the queue.
        let done = unsafe { libc::syscall(libc::SYS_io_setup, QUEUE as libc::c_long, &raw mut id) };
        (done == 0).then(|| Queue { id, process: process() })
    }

    /// Ask for these reads, as [`Queue::send_all`] says.
    ///
    /// # Safety
    /// As there.
    unsafe fn send(&self, file: &File, reads: &[Read], first: u64) -> Result<usize, i32> {
        let parts = reads.iter().map(|read| (read.to, read.length, read.at));
        // SAFETY: the caller sees to it.
        unsafe { self.send_all(READ, file, parts, first) }
    }

    /// Ask for the same operation for each of these: some memory, its bytes, and their place in the file. They get
    /// numbers from `first` on. The result says how many of them are on their way, or why the first one is not.
    ///
    /// # Safety
    /// The memory has to stay until `wait` has returned the number. Nobody else may use it before, or write to it, if
    /// the disk only reads it.
    unsafe fn send_all(
        &self,
        operation: u16,
        file: &File,
        parts: impl Iterator<Item = (NonNull<u8>, usize, u64)>,
        first: u64,
    ) -> Result<usize, i32> {
        const { assert!(size_of::<Request>() == 64 && size_of::<Event>() == 32) };
        let request = |(number, (memory, length, at)): (u64, (NonNull<u8>, usize, u64))| Request {
            number,
            operation,
            file: file.as_raw_fd() as u32,
            memory: memory.as_ptr().expose_provenance() as u64,
            length: length as u64,
            at: at as i64,
            ..Request::default()
        };
        let requests: Vec<_> = (first..).zip(parts).take(QUEUE).map(request).collect();
        let list: Vec<*const Request> = requests.iter().map(|request| &raw const *request).collect();
        // SAFETY: the system copies the requests before it returns, and the caller sees to the memory.
        let sent = unsafe { libc::syscall(libc::SYS_io_submit, self.id, list.len() as libc::c_long, list.as_ptr()) };
        usize::try_from(sent).map_err(|_| errno())
    }

    /// Wait for any read or write. The result is its number, and how many bytes came or went, or what went wrong as a
    /// negative number.
    fn wait(&self) -> (u64, i64) {
        loop {
            if let Some(done) = self.wait_for(None) {
                return done;
            }
        }
    }

    /// The same, but no longer than `most`.
    fn wait_for(&self, most: Option<Duration>) -> Option<(u64, i64)> {
        let mut event = Event::default();
        let end = most.map(|most| Instant::now() + most);
        loop {
            let left = end.map(|end| end.saturating_duration_since(Instant::now()));
            let mut left = left.map(|left| libc::timespec {
                tv_sec: left.as_secs() as libc::time_t,
                tv_nsec: left.subsec_nanos().into(),
            });
            let left = left.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut);
            // SAFETY: there is room for one event, and the time stays until the call returns.
            let done = unsafe {
                libc::syscall(
                    libc::SYS_io_getevents,
                    self.id,
                    1 as libc::c_long,
                    1 as libc::c_long,
                    &raw mut event,
                    left,
                )
            };
            match done {
                1 => return Some((event.number, event.result)),
                0 if most.is_some() => return None,
                0 => {}
                _ if errno() == libc::EINTR => {}
                // Nobody can say any more when the disk has written its last byte. This does not happen as long as the
                // queue exists.
                _ => std::process::abort(),
            }
        }
    }

    /// Leave it to the next one. No read may be on its way.
    fn end(self) {
        let mut queues = QUEUES.lock();
        if queues.len() < MOST_QUEUES {
            queues.push(self);
        } else {
            drop(queues);
            // SAFETY: the queue is ours, and nobody waits for it.
            unsafe { libc::syscall(libc::SYS_io_destroy, self.id) };
        }
    }
}

enum Slot<B> {
    Waiting(B),
    /// Some reads are on their way or about to be.
    Begun {
        block: B,
        reads: Vec<Read>,
        left: usize,
    },
    Done,
}

/// What all threads know about a request.
struct State<B: Block, E> {
    slots: Vec<Slot<B>>,
    /// The first block that has not begun, and how many are not there yet.
    next: usize,
    missing: usize,
    /// Reads and bytes that are on their way, and how many threads wait for one of them each.
    flying: usize,
    bytes: isize,
    waiting: usize,
    /// So many bytes have come.
    arrived: u64,
    /// The blocks that nobody has begun when it turned out that this is not the best way.
    left: Vec<B>,
    /// Jobs that have everything, with their numbers.
    ready: VecDeque<(usize, B::Job)>,
    /// What went wrong, in the first job where something did. Those before it are still done, so that this is always
    /// the same error, in whatever order the disk answers.
    error: Option<(usize, E)>,
    /// A thread has panicked, so some things are never done.
    is_broken: bool,
}

impl<B: Block, E> State<B, E> {
    /// Whether nobody needs this job any more, because it went wrong, or one before it.
    fn is_over(&self, job: usize) -> bool {
        self.error.as_ref().is_some_and(|(first, _)| *first <= job)
    }

    fn fail(&mut self, job: usize, error: E) {
        if !self.is_over(job) {
            self.error = Some((job, error));
        }
    }

    /// Begin nothing more.
    fn leave_the_rest(&mut self) {
        let rest = self.slots.split_off(self.next);
        self.missing -= rest.len();
        self.left.extend(rest.into_iter().filter_map(|slot| match slot {
            Slot::Waiting(block) => Some(block),
            _ => None,
        }));
    }
}

/// The reads for some blocks.
struct Reads<'a, B: Block, E> {
    way: &'a Way<'a>,
    queue: ManuallyDrop<Queue>,
    deep: Depth,
    threads: usize,
    start: Instant,
    counts: Counts,
    /// So many nanoseconds each byte may cost the request.
    limit: f64,
    /// Whether this process knows already that it does not cost more.
    is_known: bool,
    /// So many jobs at once, which are ready, are enough for all threads.
    enough: usize,
    state: Mutex<State<B, E>>,
    /// Some jobs are ready, or there will be no more of them.
    come: Condvar,
    /// For how many nanoseconds threads have waited, all of them together.
    waited: AtomicU64,
    /// How long the system took to give them new memory.
    touched: AtomicU64,
}

/// The number of a read has that of its block, and this many bits for its place among those of the block.
const PLACES: u32 = 32;

impl<B: Block, E: From<Error>> Reads<'_, B, E> {
    fn state(&self) -> MutexGuard<'_, State<B, E>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Count for how long somebody waits.
    fn watch<T>(&self, wait: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = wait();
        self.waited.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        result
    }

    /// How many nanoseconds all bytes that have come cost the request.
    fn cost(&self) -> f64 {
        let each = |all: &AtomicU64| all.load(Relaxed) as f64 / self.threads as f64;
        match self.counts {
            Counts::All => self.start.elapsed().as_nanos() as f64 - each(&self.touched),
            Counts::Waits => each(&self.waited),
        }
    }

    /// The next block, as long as there is room for it. It is also time for one when nobody has anything to do.
    fn next(&self) -> Option<(usize, B)> {
        let mut state = self.state();
        while let Some(Slot::Waiting(block)) = state.slots.get(state.next)
            && state.is_over(block.job())
        {
            let i = state.next;
            state.slots[i] = Slot::Done;
            state.next += 1;
            state.missing -= 1;
        }
        if state.next == state.slots.len() {
            return None;
        }
        // Until it is known that this is the best way, no more bytes come on it than are needed to tell.
        let most = match ENOUGH_TO_TELL.saturating_sub(state.arrived) {
            missing @ 1.. if !self.is_known => missing as isize,
            _ => self.deep.bytes as isize,
        };
        // Whoever cannot keep up with the disk does not need more bytes.
        let has_room = state.flying < self.deep.reads && state.bytes < most && state.ready.len() < self.enough;
        if !has_room && (!state.ready.is_empty() || state.flying > state.waiting) {
            return None;
        }
        let i = state.next;
        state.next += 1;
        match std::mem::replace(&mut state.slots[i], Slot::Done) {
            Slot::Waiting(block) => Some((i, block)),
            _ => unreachable!("nobody else has begun it"),
        }
    }

    /// Ask for everything in a block.
    fn begin(&self, i: usize, mut block: B) {
        let reads = match block.begin(self.deep) {
            Ok(reads) => reads,
            Err(error) => {
                let mut state = self.state();
                state.missing -= 1;
                state.fail(block.job(), error.into());
                return self.come.notify_all();
            }
        };
        if let Counts::All = self.counts {
            let took = touch(&reads).as_nanos() as u64;
            self.touched.fetch_add(took, Relaxed);
        }
        let (all, left) = (reads.clone(), reads.len());
        self.state().slots[i] = Slot::Begun { block, reads, left };
        let mut next = 0;
        while next < all.len() {
            let (rest, first) = (&all[next..], (i as u64) << PLACES | next as u64);
            // SAFETY: the block stays in its slot until all of its reads are done. `drop` waits for them if nobody else
            // does.
            match unsafe { self.queue.send(self.way.direct, rest, first) } {
                Ok(sent) => {
                    let mut state = self.state();
                    state.flying += sent;
                    state.bytes += rest[..sent].iter().map(|read| read.length as isize).sum::<isize>();
                    next += sent;
                }
                // The queue is full. One read that is done makes room for another one.
                Err(libc::EAGAIN) if self.state().flying > 0 => {
                    if !self.wait() {
                        thread::yield_now();
                    }
                }
                // The disk cannot do this.
                Err(_) => {
                    self.arrived(i, rest[0].as_usual(self.way.file));
                    next += 1;
                }
            }
        }
    }

    /// Take note that a read of a block is done. With the last one of them, some jobs can be ready.
    fn arrived(&self, i: usize, done: Result<()>) {
        let mut state = self.state();
        let Slot::Begun { block, left, .. } = &mut state.slots[i] else {
            unreachable!("it has begun")
        };
        let job = block.job();
        *left -= 1;
        let is_there = *left == 0;
        if let Err(error) = done {
            state.fail(job, error.into());
        }
        if is_there && let Slot::Begun { block, .. } = std::mem::replace(&mut state.slots[i], Slot::Done) {
            state.missing -= 1;
            let before = state.ready.len();
            block.end(&mut state.ready);
            if state.missing == 0 || state.ready.len() > before + 1 {
                self.come.notify_all();
            } else if state.ready.len() > before {
                self.come.notify_one();
            }
        }
    }

    /// Wait for a read. The result is false, at once, if other threads wait for all of them.
    fn wait(&self) -> bool {
        {
            let mut state = self.state();
            if state.flying <= state.waiting {
                return false;
            }
            state.waiting += 1;
        }
        let (number, result) = self.watch(|| self.queue.wait());
        let (i, place) = ((number >> PLACES) as usize, number as usize % (1 << PLACES));
        let (read, is_over) = {
            let mut state = self.state();
            state.waiting -= 1;
            state.flying -= 1;
            let Slot::Begun { reads, block, .. } = &state.slots[i] else {
                unreachable!("this read was missing")
            };
            let (read, job) = (reads[place], block.job());
            state.bytes -= read.length as isize;
            state.arrived += read.needed as u64;
            // Every disk is slow for a moment at times.
            let limit = if self.is_known { 2.0 * self.limit } else { self.limit };
            if state.arrived >= ENOUGH_TO_TELL && self.cost() > limit * state.arrived as f64 {
                state.leave_the_rest();
            }
            (read, state.is_over(job))
        };
        let done = if is_over || result >= read.needed as i64 && self.is_in_file(&read) {
            Ok(())
        } else {
            // The usual way works, or it knows what is wrong.
            read.as_usual(self.way.file)
        };
        self.arrived(i, done);
        true
    }

    /// Whether the file has all of the bytes that a read has brought. CephFS gives zeros for those behind its end, and
    /// says nothing about that.
    fn is_in_file(&self, read: &Read) -> bool {
        let end = read.at + read.needed as u64;
        !self.way.is_far || self.way.file.metadata().is_ok_and(|about| about.len() >= end)
    }

    /// What each thread does.
    fn work(&self, finish: impl Fn(B::Job) -> Result<(), E>) {
        loop {
            // The disk gets its next reads first.
            while let Some((i, block)) = self.next() {
                self.begin(i, block);
            }
            let mut state = self.state();
            if state.is_broken {
                // Only `drop` waits for the reads that are on their way.
                return;
            }
            if let Some((number, job)) = state.ready.pop_front() {
                let is_over = state.is_over(number);
                drop(state);
                if !is_over && let Err(error) = finish(job) {
                    self.state().fail(number, error);
                }
                continue;
            }
            if state.missing == 0 {
                return;
            }
            if state.flying > state.waiting || state.next < state.slots.len() {
                drop(state);
                self.wait();
                continue;
            }
            // Each read has somebody who waits for it. It can bring something to do for several threads.
            drop(self.watch(|| self.come.wait(state).unwrap_or_else(PoisonError::into_inner)));
        }
    }
}

/// If a thread panics, the others do not wait for what it would have done.
struct Watch<'a, 'b, B: Block, E: From<Error>>(&'a Reads<'b, B, E>);

impl<B: Block, E: From<Error>> Drop for Watch<'_, '_, B, E> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.state().is_broken = true;
            self.0.come.notify_all();
        }
    }
}

impl<B: Block, E> Drop for Reads<'_, B, E> {
    fn drop(&mut self) {
        // Usually there are none left. After an error or a panic, the memory has to stay until the disk is done with
        // it.
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..std::mem::take(&mut state.flying) {
            self.queue.wait();
        }
        // SAFETY: nobody uses it after this.
        unsafe { ManuallyDrop::take(&mut self.queue) }.end();
    }
}

/// Do all reads for these blocks, and finish each job once its bytes are there. Some are `ready` from the start.
fn run<B: Block, E: From<Error> + Send>(
    way: &Way,
    mut blocks: Vec<B>,
    mut ready: VecDeque<(usize, B::Job)>,
    threads: usize,
    deep: Depth,
    counts: Counts,
    finish: impl Fn(B::Job) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let is_often = |times| way.disk.is_often(times, counts, threads);
    if way.is_usual || way.stays.is_some_and(is_often) {
        return run_as_usual(way, blocks, ready, None, threads, deep, finish);
    }
    let mut hinted = None;
    if way.stays() && way.disk.usual().is_none() {
        hinted = read_first(way, &mut blocks, &mut ready, deep)?;
    }
    let limit = match way.is_sure {
        true => f64::INFINITY,
        false => way.disk.limit(way.stays(), counts, threads),
    };
    let known = way.disk.past(counts).map(|past| past <= limit);
    let may_be_best = !blocks.is_empty() && known != Some(false);
    let Some(queue) = may_be_best.then(Queue::take).flatten() else {
        return run_as_usual(way, blocks, ready, hinted, threads, deep, finish);
    };
    let places: Vec<_> = blocks.iter().map(Block::range).collect();
    let reads = Reads {
        way,
        queue: ManuallyDrop::new(queue),
        deep,
        threads,
        start: Instant::now(),
        counts,
        limit,
        is_known: way.is_sure || known == Some(true),
        enough: ENOUGH * threads,
        state: Mutex::new(State {
            next: 0,
            missing: blocks.len(),
            slots: blocks.into_iter().map(Slot::Waiting).collect(),
            flying: 0,
            bytes: 0,
            waiting: 0,
            arrived: 0,
            left: Vec::new(),
            ready,
            error: None,
            is_broken: false,
        }),
        come: Condvar::new(),
        waited: AtomicU64::new(0),
        touched: AtomicU64::new(0),
    };
    pool::run(threads, threads, |_| {
        let _watch = Watch(&reads);
        reads.work(&finish);
    });
    let (arrived, left, error) = {
        let mut state = reads.state();
        way.disk.note_past(counts, state.arrived, reads.cost(), limit);
        (state.arrived, std::mem::take(&mut state.left), state.error.take())
    };
    drop(reads);
    if let Some((_, error)) = error {
        return Err(error);
    }
    if way.stays() && arrived <= 2 * ENOUGH_TO_TELL && way.disk.past(counts).is_none_or(|past| past > limit) {
        // It was only a try, and the next ones take the usual way, or can. If they want the same, all of it should be
        // there.
        let begun = &places[..places.len() - left.len()];
        begun.iter().for_each(|range| hint(way, range.clone()));
    }
    if left.is_empty() {
        return Ok(());
    }
    run_as_usual(way, left, VecDeque::new(), hinted, threads, deep, finish)
}

/// Write to each page of the memory for these reads, and say how long that took. The system gives new memory when
/// somebody writes to it, and that says nothing about a disk.
fn touch(reads: &[Read]) -> Duration {
    let start = Instant::now();
    for read in reads {
        for place in (0..read.length).step_by(PAGE) {
            // SAFETY: as `Block` says, the memory is there, and nobody else has it. The read writes to all of it later.
            unsafe { read.to.add(place).write_volatile(0) };
        }
    }
    start.elapsed()
}

/// Read the first blocks through the page cache, to see how long that takes. Their jobs are `ready` then. The result is
/// where they are, if there are any.
fn read_first<B: Block>(
    way: &Way,
    blocks: &mut Vec<B>,
    ready: &mut VecDeque<(usize, B::Job)>,
    deep: Depth,
) -> Result<Option<Range<u64>>> {
    let mut bytes = 0;
    let is_first = |block: &mut B| {
        let range = block.range();
        // What another process has left in the page cache does not show anything about the disk.
        let is_first = bytes < FIRST && is_cached(way.file, range.start.midpoint(range.end)) != Some(true);
        if is_first {
            bytes += range.end - range.start;
        }
        is_first
    };
    let mut first: Vec<B> = blocks.extract_if(.., is_first).collect();
    if first.is_empty() {
        return Ok(None);
    }
    let reads = first.iter_mut().map(|block| block.begin(deep));
    let reads = reads.collect::<Result<Vec<_>>>()?;
    for reads in &reads {
        touch(reads);
    }
    let (start, busy) = (Instant::now(), clock::busy());
    first.iter().for_each(|block| hint(way, block.range()));
    let mut to_answer = Duration::ZERO;
    for (i, reads) in reads.iter().enumerate() {
        reads.iter().try_for_each(|read| read.as_usual(way.file))?;
        if i == 0 && first.len() > 1 {
            to_answer = start.elapsed().saturating_sub(clock::busy() - busy);
        }
    }
    let busy = clock::busy() - busy;
    way.disk.note_usual(bytes_of(&first), start.elapsed(), busy, to_answer);
    let place = first_and_last(&first);
    first.into_iter().for_each(|block| block.end(ready));
    Ok(Some(place))
}

fn hint(way: &Way, range: Range<u64>) {
    if way.is_far {
        file::will_need_from_afar(way.file, range);
    } else {
        file::will_need(way.file, range);
    }
}

fn bytes_of<B: Block>(blocks: &[B]) -> u64 {
    blocks.iter().map(|block| block.range().end - block.range().start).sum()
}

/// From the start of the first one to the end of the last one.
fn first_and_last<B: Block>(blocks: &[B]) -> Range<u64> {
    let place = |block: Option<&B>| block.map_or(0..0, Block::range);
    place(blocks.first()).start..place(blocks.last()).end
}

/// Reads without hints, one after the other.
struct Alone<B> {
    left: std::vec::IntoIter<B>,
    bytes: u64,
    took: Duration,
}

/// Read one block after the other through the page cache, and finish each job on any thread. If somebody has to find
/// out whether this is a good way, it ends as soon as it takes longer than with hints.
fn run_alone<B: Block, E: From<Error> + Send>(
    way: &Way,
    blocks: Vec<B>,
    ready: VecDeque<(usize, B::Job)>,
    threads: usize,
    is_try: bool,
    finish: &(impl Fn(B::Job) -> Result<(), E> + Sync),
) -> Result<Alone<B>, E> {
    let jobs = ready.into_iter().map(Some);
    let jobs = jobs.chain(blocks.iter().map(|_| None)).collect();
    let alone = Mutex::new(Alone {
        left: blocks.into_iter(),
        bytes: 0,
        took: Duration::ZERO,
    });
    pool::run_each(jobs, threads, |job| {
        let mut ready: VecDeque<_> = job.into_iter().collect();
        if ready.is_empty() {
            // The system only sees one read after the other if nobody else reads meanwhile.
            let mut alone = alone.lock().unwrap_or_else(PoisonError::into_inner);
            if is_try && !way.disk.is_as_quick(alone.bytes, alone.took) {
                return Ok(());
            }
            let Some(mut block) = alone.left.next() else {
                return Ok(());
            };
            let range = block.range();
            let reads = block.begin(ALONE)?;
            touch(&reads);
            let start = Instant::now();
            reads.iter().try_for_each(|read| read.as_usual(way.file))?;
            alone.took += start.elapsed();
            alone.bytes += range.end - range.start;
            block.end(&mut ready);
        }
        ready.into_iter().try_for_each(|(_, job)| finish(job))
    })?;
    Ok(alone.into_inner().unwrap_or_else(PoisonError::into_inner))
}

/// The same through the page cache, after somebody has read the range `hinted` with hints, if there is one.
fn run_as_usual<B: Block, E: From<Error> + Send>(
    way: &Way,
    mut blocks: Vec<B>,
    mut ready: VecDeque<(usize, B::Job)>,
    mut hinted: Option<Range<u64>>,
    threads: usize,
    deep: Depth,
    finish: impl Fn(B::Job) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let bytes = bytes_of(&blocks);
    let mut reading = way.disk.reading(bytes);
    if reading != Reading::WithHints && !way.is_far {
        blocks = B::join(blocks);
        if blocks.len() as u64 > bytes / (ALONE.read / 2) as u64 {
            reading = Reading::WithHints;
        }
        if reading == Reading::Try && hinted.is_none() {
            hinted = read_first(way, &mut blocks, &mut ready, ALONE)?;
        }
        if reading != Reading::WithHints && !blocks.is_empty() {
            let (is_try, alone) = (reading == Reading::Try, first_and_last(&blocks));
            let done = run_alone(way, blocks, ready, threads, is_try, &finish)?;
            if is_try {
                let is_as_quick = done.left.len() == 0 && way.disk.is_as_quick(done.bytes, done.took);
                let shown = |range: &Range<u64>| {
                    let sample = range.start.max(range.end.saturating_sub(SHOWN_FIRST))..range.end;
                    shown(&Arc::new(way.file.try_clone().ok()?), &sample)
                };
                let shown = || Some([shown(hinted.as_ref()?)?, shown(&alone)?]);
                way.disk.note_alone(is_as_quick, shown);
            }
            (blocks, ready) = (done.left.collect(), VecDeque::new());
        }
    }
    let finish_all = |ready: VecDeque<(usize, B::Job)>| ready.into_iter().try_for_each(|(_, job)| finish(job));
    // While somebody works on one block, the system reads the next ones.
    let (places, hinted) = (blocks.iter().map(Block::range).collect::<Vec<_>>(), Lock::new(0));
    let give_hints = |i: usize| {
        let mine = {
            let (mut hinted, mut bytes) = (hinted.lock(), 0);
            let is_soon = |range: &&Range<u64>| {
                let is_soon = bytes < deep.bytes as u64;
                bytes += range.end - range.start;
                is_soon
            };
            let end = i + places[i..].iter().take_while(is_soon).count();
            let start = (*hinted).clamp(i, end);
            *hinted = end.max(*hinted);
            start..end
        };
        places[mine].iter().for_each(|range| hint(way, range.clone()));
    };
    let jobs = ready.into_iter().map(|job| (0, Err(job)));
    let jobs = jobs.chain(blocks.into_iter().enumerate().map(|(i, block)| (i, Ok(block))));
    pool::run_each(jobs.collect(), threads, |(i, job)| match job {
        Ok(mut block) => {
            give_hints(i);
            let reads = block.begin(deep)?;
            reads.iter().try_for_each(|read| read.as_usual(way.file))?;
            let mut ready = VecDeque::new();
            block.end(&mut ready);
            finish_all(ready)
        }
        Err((_, job)) => finish(job),
    })
}
