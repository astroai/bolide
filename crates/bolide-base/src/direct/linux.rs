//! The way past the page cache on Linux: `O_DIRECT`, and one queue for all reads of a request (`io_submit`). So a single
//! thread can have many reads on their way, and whoever has nothing else to do waits for the next one that arrives.

use std::collections::VecDeque;
use std::fs::File;
use std::marker::PhantomData;
use std::mem::{ManuallyDrop, MaybeUninit, size_of};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::{io, slice, thread};

use super::{Direct, PAGE, Way};
use crate::lock::{Lock, process};
use crate::memory::Spare;
use crate::{Error, Result, pool};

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
/// Storage at the other end of a network. It answers slowly, but many reads at once.
const FAR: Depth = Depth {
    read: 2 << 20,
    reads: 64,
    bytes: 64 << 20,
};
/// A queue has room for so many reads.
const QUEUE: usize = 128;
/// So many queues wait for the next request. To give one back can take the system 50 milliseconds.
const MOST_QUEUES: usize = 64;
/// Memory that waits for the next request.
const MOST_WAITING: usize = 64 << 20;
/// Nobody gets memory that is so many times larger than what they need, unless it is small.
const TOO_LARGE: usize = 4;
const SMALL: usize = 256 << 10;

/// The number of the call `cachestat`, which is the same for all processors.
const CACHESTAT: libc::c_long = 451;

/// Whether the page cache has the page with this byte, if the system tells. Nobody waits for the answer.
pub fn is_cached(file: &File, at: u64) -> Option<bool> {
    static CAN_COUNT: AtomicBool = AtomicBool::new(true);
    if CAN_COUNT.load(Relaxed) {
        let (range, mut counts) = ([at, 1], [0_u64; 5]);
        // SAFETY: the system reads the range and writes the five numbers.
        let done = unsafe { libc::syscall(CACHESTAT, file.as_raw_fd(), range.as_ptr(), counts.as_mut_ptr(), 0) };
        if done == 0 {
            return Some(counts[0] > 0);
        }
        // Otherwise it only does not tell about this file, for example because it belongs to somebody else.
        if errno() == libc::ENOSYS {
            CAN_COUNT.store(false, Relaxed);
        }
    }
    // Read the byte, unless this thread would have to wait for it.
    let mut byte = 0_u8;
    let part = libc::iovec {
        iov_base: (&raw mut byte).cast(),
        iov_len: 1,
    };
    // SAFETY: there is room for the byte.
    let read = unsafe { libc::preadv2(file.as_raw_fd(), &part, 1, at as libc::off_t, libc::RWF_NOWAIT) };
    match read {
        0.. => Some(true),
        _ => (errno() == libc::EAGAIN).then_some(false),
    }
}

fn errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

pub fn open(file: &File) -> Option<File> {
    /// A program answers these (FUSE), or a server that takes one read after the other (9P and three versions of SMB).
    const ONE_BY_ONE: [u32; 5] = [0x6573_5546, 0x0102_1997, 0xFF53_4D42, 0xFE53_4D42, 0x517B];
    let mut about = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: the system fills all of it when it returns 0.
    let about = unsafe { (libc::fstatfs(file.as_raw_fd(), about.as_mut_ptr()) == 0).then(|| about.assume_init()) }?;
    if ONE_BY_ONE.contains(&(about.f_type as u32)) {
        return None;
    }
    let same = format!("/proc/self/fd/{}", file.as_raw_fd());
    File::options().read(true).custom_flags(libc::O_DIRECT).open(same).ok()
}

fn depth(way: &Way) -> Depth {
    if way.is_far { FAR } else { NEAR }
}

/// Whole pages of memory. A child process does not get them: while a disk writes to them, some versions of Linux would
/// give this process a copy of a page when it writes to another one near it, and what comes from the disk would be lost.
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
        // SAFETY: this asks for new memory, and touches nothing else.
        let start = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        let start = Some(start).filter(|&start| start != libc::MAP_FAILED);
        let start = start.and_then(|start| NonNull::new(start.cast())).ok_or_else(no_room)?;
        let room = Room {
            start,
            size,
            process: process(),
        };
        // SAFETY: the pages are ours.
        let is_ours_alone = unsafe { libc::madvise(start.as_ptr().cast(), size, libc::MADV_DONTFORK) } == 0;
        is_ours_alone.then_some(room).ok_or_else(no_room)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the bytes are ours. All are written, first by the system with zeros.
        unsafe { slice::from_raw_parts(self.start.as_ptr(), self.size) }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let us = Room { ..*self };
        let old = if self.size <= MOST_WAITING {
            ROOMS.lock().put(us, |room| room.size, MOST_WAITING)
        } else {
            vec![(us, std::time::Instant::now())]
        };
        for (room, _) in old {
            let room = ManuallyDrop::new(room);
            // In a child process, something else can be at this place.
            if room.process == process() {
                // SAFETY: it was mapped with this size, and nobody has it any more.
                unsafe { libc::munmap(room.start.as_ptr().cast(), room.size) };
            }
        }
    }
}

/// Bytes of a range of a file. At least a page of others follows them.
pub struct Loaded {
    room: Room,
    range: Range<u64>,
    skip: usize,
}

impl Loaded {
    pub fn range(&self) -> &Range<u64> {
        &self.range
    }

    pub fn bytes(&self) -> &[u8] {
        &self.and_more()[..(self.range.end - self.range.start) as usize]
    }

    /// The bytes, and what follows them in memory. Those can be anything.
    pub fn and_more(&self) -> &[u8] {
        &self.room.bytes()[self.skip..]
    }

    pub fn room(&self) -> usize {
        self.room.size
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

// SAFETY: whoever has it may write to the memory, as `Job` says.
unsafe impl Send for Read {}

impl Read {
    /// The same through the page cache.
    fn as_usual(&self, file: &File) -> Result<()> {
        // SAFETY: as `Job` says, the memory is there, and nobody else has it. All of it counts as written.
        let out = unsafe { slice::from_raw_parts_mut(self.to.as_ptr(), self.needed) };
        let read = file.read_exact_at(out, self.at);
        read.map_err(|error| Error::File(format!("reading byte {}: {error}", self.at)))
    }
}

/// Cut a range of whole pages into reads.
fn cut(at: u64, to: NonNull<u8>, needed: usize, most: usize) -> impl Iterator<Item = Read> {
    (0..needed).step_by(most).map(move |start| {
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

/// What somebody does with bytes of the file.
///
/// # Safety
/// The memory of the reads has to stay where it is until the job is dropped, even if the job itself moves, and nobody else
/// may look at it or write to it before.
unsafe trait Job: Send {
    /// Set memory aside, and say which reads fill it. There is at least one.
    fn begin(&mut self, deep: Depth) -> Result<Vec<Read>>;
}

/// A part of the memory of the caller.
struct Part<'a> {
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
unsafe impl Job for Part<'_> {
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
    if !Direct::fits(at, out) {
        let parts = (at..).step_by(deep.read).zip(out.chunks_mut(deep.read));
        let jobs = parts.map(|(at, part)| {
            let range = at..at + part.len() as u64;
            (part, vec![range])
        });
        return read_each(way, jobs.collect(), threads, |part, loaded| {
            part.copy_from_slice(loaded[0].bytes());
            work(part);
            Ok(())
        });
    }
    let (size, all) = (out.len(), NonNull::from(&mut *out).cast::<u8>());
    // Each part ends where a read can end.
    let first = deep.read - (at % PAGE as u64) as usize;
    let ends = (0..).map(|i| size.min(first + i * deep.read));
    let count = 1 + size.saturating_sub(first).div_ceil(deep.read);
    let mut start = 0;
    let parts = ends.take(count).map(|end| {
        let part = Part {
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
    let finish = |mut part: Part| {
        work(part.finish());
        Ok(())
    };
    match Unshared::new(out) {
        Some(_unshared) => run(way, parts, threads, deep, finish),
        None => run_as_usual(way.file, parts, threads, deep, finish),
    }
}

/// Ranges that become bytes, for somebody who works with them.
struct Ranges<T> {
    what: T,
    ranges: Vec<Range<u64>>,
    loaded: Vec<Loaded>,
}

// SAFETY: each `Room` has pages of its own.
unsafe impl<T: Send> Job for Ranges<T> {
    fn begin(&mut self, deep: Depth) -> Result<Vec<Read>> {
        let (mut reads, page) = (Vec::new(), PAGE as u64);
        for range in std::mem::take(&mut self.ranges) {
            let first = range.start / page * page;
            let needed = (range.end - first) as usize;
            let room = Room::new(needed.next_multiple_of(PAGE) + PAGE)?;
            reads.extend(cut(first, room.start, needed, deep.read));
            let skip = (range.start - first) as usize;
            self.loaded.push(Loaded { room, range, skip });
        }
        Ok(reads)
    }
}

pub fn read_each<T: Send, E: From<Error> + Send>(
    way: &Way,
    jobs: Vec<(T, Vec<Range<u64>>)>,
    threads: usize,
    work: impl Fn(T, Vec<Loaded>) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let jobs = jobs.into_iter().map(|(what, ranges)| Ranges {
        what,
        ranges,
        loaded: Vec::new(),
    });
    run(way, jobs.collect(), threads, depth(way), |job| {
        work(job.what, job.loaded)
    })
}

/// A list of reads that the system does, and of those that it has done.
struct Queue {
    id: libc::c_ulong,
    process: u32,
}

static QUEUES: Lock<Vec<Queue>> = Lock::new(Vec::new());

/// `struct iocb`. Two of its fields change places on machines with the other order of bytes, but both are 0.
#[repr(C)]
#[derive(Default)]
struct Request {
    number: u64,
    key_and_flags: [u32; 2],
    operation: u16,
    priority: i16,
    file: u32,
    to: u64,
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

    /// Ask for these reads, with numbers from `first` on. The result says how many of them are on their way, or why the
    /// first one is not.
    ///
    /// # Safety
    /// The memory of a read has to stay until `wait` has returned its number, and nobody else may use it before.
    unsafe fn send(&self, file: &File, reads: &[Read], first: u64) -> Result<usize, i32> {
        const { assert!(size_of::<Request>() == 64 && size_of::<Event>() == 32) };
        let request = |(number, read): (u64, &Read)| Request {
            number,
            file: file.as_raw_fd() as u32,
            to: read.to.as_ptr().expose_provenance() as u64,
            length: read.length as u64,
            at: read.at as i64,
            ..Request::default()
        };
        let requests: Vec<_> = (first..).zip(reads).take(QUEUE).map(request).collect();
        let list: Vec<*const Request> = requests.iter().map(|request| &raw const *request).collect();
        // SAFETY: the system copies the requests before it returns, and the caller sees to the memory.
        let sent = unsafe { libc::syscall(libc::SYS_io_submit, self.id, list.len() as libc::c_long, list.as_ptr()) };
        usize::try_from(sent).map_err(|_| errno())
    }

    /// Wait for any read. The result is its number, and how many bytes came or what went wrong as a negative number.
    fn wait(&self) -> (u64, i64) {
        let mut event = Event::default();
        loop {
            // SAFETY: there is room for one event.
            let done = unsafe {
                libc::syscall(
                    libc::SYS_io_getevents,
                    self.id,
                    1 as libc::c_long,
                    1 as libc::c_long,
                    &raw mut event,
                    std::ptr::null::<libc::timespec>(),
                )
            };
            match done {
                1 => return (event.number, event.result),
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

enum Slot<J> {
    Waiting(J),
    /// Some reads are on their way or about to be.
    Begun {
        job: J,
        reads: Vec<Read>,
        left: usize,
    },
    Done,
}

/// What all threads know about a request.
struct State<J, E> {
    slots: Vec<Slot<J>>,
    /// The first job that has not begun.
    next: usize,
    /// Reads and bytes that are on their way, and how many threads wait for one of them each.
    flying: usize,
    bytes: isize,
    waiting: usize,
    /// What went wrong, in the first job where something did. Then nothing new begins.
    error: Option<(usize, E)>,
}

impl<J, E> State<J, E> {
    /// Whether an earlier job than this one went wrong, so that nobody needs it any more. The ones before that are still
    /// done, so that the first error is always the same one, in whatever order the disk answers.
    fn is_over(&self, i: usize) -> bool {
        self.error.as_ref().is_some_and(|(first, _)| *first < i)
    }
}

/// The reads for some jobs.
struct Reads<'a, J: Job, E> {
    way: &'a Way<'a>,
    queue: ManuallyDrop<Queue>,
    deep: Depth,
    state: Mutex<State<J, E>>,
}

/// The number of a read has that of its job, and this many bits for its place among those of the job.
const PLACES: u32 = 32;

/// Jobs whose bytes are there, with their numbers.
type Ready<J> = VecDeque<(usize, J)>;

impl<J: Job, E: From<Error>> Reads<'_, J, E> {
    fn state(&self) -> MutexGuard<'_, State<J, E>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fail(&self, i: usize, error: E) {
        let mut state = self.state();
        if state.error.as_ref().is_none_or(|(first, _)| i < *first) {
            state.error = Some((i, error));
        }
    }

    /// The next job, as long as there is room for what it reads. A thread that has nothing else to do gets it in any case.
    fn next(&self, is_busy: bool) -> Option<(usize, J)> {
        let mut state = self.state();
        if state.error.is_some() || state.next == state.slots.len() {
            return None;
        }
        let has_room = state.flying < self.deep.reads && state.bytes < self.deep.bytes as isize;
        if !has_room && (is_busy || state.flying > state.waiting) {
            return None;
        }
        let i = state.next;
        state.next += 1;
        match std::mem::replace(&mut state.slots[i], Slot::Done) {
            Slot::Waiting(job) => Some((i, job)),
            _ => unreachable!("nobody else has begun it"),
        }
    }

    /// Ask for everything that a job needs. Jobs that are complete meanwhile go to `ready`.
    fn begin(&self, i: usize, mut job: J, ready: &mut Ready<J>) {
        let reads = match job.begin(self.deep) {
            Ok(reads) => reads,
            Err(error) => return self.fail(i, error.into()),
        };
        if reads.is_empty() {
            return ready.push_back((i, job));
        }
        let (all, left) = (reads.clone(), reads.len());
        self.state().slots[i] = Slot::Begun { job, reads, left };
        let mut next = 0;
        while next < all.len() {
            let (rest, first) = (&all[next..], (i as u64) << PLACES | next as u64);
            // SAFETY: the job stays in its slot until all of its reads are done. `drop` waits for them if nobody else does.
            match unsafe { self.queue.send(self.way.direct, rest, first) } {
                Ok(sent) => {
                    let mut state = self.state();
                    state.flying += sent;
                    state.bytes += rest[..sent].iter().map(|read| read.length as isize).sum::<isize>();
                    next += sent;
                }
                // The queue is full. One read that is done makes room for another one.
                Err(libc::EAGAIN) if self.state().flying > 0 => match self.wait() {
                    Some(job) => ready.extend(job),
                    None => thread::yield_now(),
                },
                // The disk cannot do this.
                Err(_) => {
                    let job = self.arrived(i, rest[0].as_usual(self.way.file));
                    ready.extend(job.map(|job| (i, job)));
                    next += 1;
                }
            }
        }
    }

    /// Take note that a read of a job is done. The last one of them gives the job back.
    fn arrived(&self, i: usize, done: Result<()>) -> Option<J> {
        if let Err(error) = done {
            self.fail(i, error.into());
        }
        let mut state = self.state();
        if let Slot::Begun { left, .. } = &mut state.slots[i] {
            *left -= 1;
            if *left > 0 {
                return None;
            }
        }
        match std::mem::replace(&mut state.slots[i], Slot::Done) {
            Slot::Begun { job, .. } => Some(job),
            _ => unreachable!("it has begun"),
        }
    }

    /// Wait for a read, and return its job if that was the last one for it. The first None is for a thread that finds
    /// nothing to wait for.
    fn wait(&self) -> Option<Option<(usize, J)>> {
        {
            let mut state = self.state();
            if state.flying <= state.waiting {
                return None;
            }
            state.waiting += 1;
        }
        let (number, result) = self.queue.wait();
        let (i, place) = ((number >> PLACES) as usize, number as usize % (1 << PLACES));
        let (read, is_over) = {
            let mut state = self.state();
            state.waiting -= 1;
            state.flying -= 1;
            let Slot::Begun { reads, .. } = &state.slots[i] else {
                unreachable!("this read was missing")
            };
            let read = reads[place];
            state.bytes -= read.length as isize;
            (read, state.is_over(i))
        };
        let done = if is_over || result >= read.needed as i64 {
            Ok(())
        } else {
            // The usual way works, or it knows what is wrong.
            read.as_usual(self.way.file)
        };
        Some(self.arrived(i, done).map(|job| (i, job)))
    }

    fn finish(&self, i: usize, job: J, finish: impl Fn(J) -> Result<(), E>) {
        let is_over = self.state().is_over(i);
        if !is_over && let Err(error) = finish(job) {
            self.fail(i, error);
        }
    }

    /// What each thread does.
    fn work(&self, finish: impl Fn(J) -> Result<(), E>) {
        let mut ready = Ready::new();
        loop {
            // The disk gets its next reads first.
            while let Some((i, job)) = self.next(!ready.is_empty()) {
                self.begin(i, job, &mut ready);
            }
            if let Some((i, job)) = ready.pop_front() {
                self.finish(i, job, &finish);
                continue;
            }
            match self.wait() {
                Some(job) => ready.extend(job),
                None => return,
            }
        }
    }
}

impl<J: Job, E> Drop for Reads<'_, J, E> {
    fn drop(&mut self) {
        // Usually there are none left. After a panic, the memory has to stay until the disk is done with it.
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..std::mem::take(&mut state.flying) {
            self.queue.wait();
        }
        // SAFETY: nobody uses it after this.
        unsafe { ManuallyDrop::take(&mut self.queue) }.end();
    }
}

/// Do all reads for these jobs, and finish each of them once its bytes are there.
fn run<J: Job, E: From<Error> + Send>(
    way: &Way,
    jobs: Vec<J>,
    threads: usize,
    deep: Depth,
    finish: impl Fn(J) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let threads = threads.min(jobs.len());
    let Some(queue) = Queue::take() else {
        return run_as_usual(way.file, jobs, threads, deep, finish);
    };
    let reads = Reads {
        way,
        queue: ManuallyDrop::new(queue),
        deep,
        state: Mutex::new(State {
            slots: jobs.into_iter().map(Slot::Waiting).collect(),
            next: 0,
            flying: 0,
            bytes: 0,
            waiting: 0,
            error: None,
        }),
    };
    pool::run(threads, threads, |_| reads.work(&finish));
    let error = reads.state().error.take();
    error.map_or(Ok(()), |(_, error)| Err(error))
}

/// The same through the page cache, for a system that does not let us have a queue.
fn run_as_usual<J: Job, E: From<Error> + Send>(
    file: &File,
    jobs: Vec<J>,
    threads: usize,
    deep: Depth,
    finish: impl Fn(J) -> Result<(), E> + Sync,
) -> Result<(), E> {
    pool::run_each(jobs, threads, |mut job| {
        job.begin(deep)?.iter().try_for_each(|read| read.as_usual(file))?;
        finish(job)
    })
}
