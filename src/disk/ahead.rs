//! Reads for requests that need more than the caches have. Some threads only read, always the parts that come next,
//! while others work on those whose bytes are there. So the storage has something to do while tiles are decoded, and the
//! processors have something to do while bytes are on their way.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread::{Builder, Scope, panicking, scope};

use bolide_base::pool;

use super::{Bytes, Disk, Effort, Memory, Part, Piece, SOURCES};
use crate::kernels::PADDING;
use crate::{Error, Result, file_error};

/// So many bytes keep most disks busy. There are as many readers as that takes, and twice as many when those who work
/// have nothing to do.
const ON_THE_WAY: u64 = 1 << 20;
const FEWEST_READERS: usize = 2;
/// Bytes that are on their way, or wait for somebody who works on them: so many for every reader, or a few parts.
const FOR_EACH_READER: u64 = 2 << 20;
const FOR_ALL_READERS: u64 = 8 << 20;

/// Ranges of the file, and what somebody does with their bytes.
struct Job<T> {
    ranges: Vec<Range<u64>>,
    bytes: Vec<Vec<u8>>,
    /// So many of the ranges are not there yet.
    missing: usize,
    what: Option<T>,
}

impl<T> Job<T> {
    fn size(&self) -> u64 {
        self.ranges.iter().map(|range| range.end - range.start).sum()
    }
}

/// What all threads know about a request.
struct State<T> {
    jobs: Vec<Job<T>>,
    /// The job and the place in its ranges that the next reader takes.
    next: (usize, usize),
    /// Jobs whose bytes are all there. The first one of the file comes first.
    ready: BinaryHeap<Reverse<usize>>,
    /// So many jobs wait for somebody who works on them, with their bytes or without.
    left: usize,
    /// Bytes that are on their way or in memory.
    taken: u64,
    /// Memory for the next reads.
    spare: Vec<Vec<u8>>,
    readers: usize,
    /// What went wrong, in the first job where something did. Then nothing new begins.
    error: Option<(usize, Error)>,
}

impl<T> State<T> {
    /// The next range that nobody has read, and its job.
    fn next(&self) -> Option<(usize, Range<u64>)> {
        let job = self.jobs.get(self.next.0).filter(|_| self.error.is_none())?;
        Some((self.next.0, job.ranges[self.next.1].clone()))
    }

    /// Go to the next range. Jobs without any are ready from the start.
    fn go_on(&mut self) {
        self.next.1 += 1;
        while self
            .jobs
            .get(self.next.0)
            .is_some_and(|job| self.next.1 >= job.ranges.len())
        {
            self.next = (self.next.0 + 1, 0);
        }
    }

    fn fail(&mut self, job: usize, error: Error) {
        if self.error.as_ref().is_none_or(|(first, _)| job < *first) {
            self.error = Some((job, error));
        }
    }
}

struct Ahead<'a, T, W> {
    disk: &'a Disk,
    /// What [`Disk::read`] has read last.
    window: Option<Piece>,
    effort: Mutex<Effort>,
    work: W,
    state: Mutex<State<T>>,
    /// A job is ready, or there will be no more of them.
    come: Condvar,
    /// There is room for more bytes.
    room: Condvar,
}

impl Disk {
    /// Do some work with the bytes of these ranges of the file, for each job, on up to `threads` threads. The jobs are
    /// in the order of the file.
    pub fn read_ahead<T: Send>(
        &self,
        threads: usize,
        jobs: Vec<(T, Vec<Range<u64>>)>,
        work: impl Fn(T, &Bytes) -> Result<()> + Sync,
    ) -> Result<()> {
        for range in jobs.iter().flat_map(|(_, ranges)| ranges) {
            self.check(range)?;
        }
        let threads = threads.clamp(1, jobs.len().max(1));
        let job = |(what, ranges): (T, Vec<Range<u64>>)| Job {
            bytes: vec![Vec::new(); ranges.len()],
            missing: ranges.len(),
            ranges,
            what: Some(what),
        };
        let jobs: Vec<Job<T>> = jobs.into_iter().map(job).collect();
        let (count, wanted) = (jobs.len(), jobs.iter().map(|job| job.ranges.len()).sum::<usize>());
        let size: u64 = jobs.iter().map(Job::size).sum();
        let ready = (0..count).filter(|&i| jobs[i].missing == 0).map(Reverse).collect();
        let first = jobs.iter().position(|job| job.missing > 0).unwrap_or(count);
        let ahead = Ahead {
            disk: self,
            window: self.window.lock().unwrap().take(),
            effort: Mutex::default(),
            work,
            state: Mutex::new(State {
                jobs,
                next: (first, 0),
                ready,
                left: count,
                taken: 0,
                spare: Vec::new(),
                readers: 0,
                error: None,
            }),
            come: Condvar::new(),
            room: Condvar::new(),
        };
        scope(|scope| {
            let most = ahead.most().min(wanted);
            let at_once = if self.is_far() {
                most
            } else {
                (ON_THE_WAY * wanted as u64 / size.max(1)) as usize
            };
            ahead.start(scope, at_once.max(FEWEST_READERS).min(most));
            pool::run(threads, threads, |_| ahead.work(scope));
        });
        let effort = ahead.effort.into_inner().unwrap();
        if effort.reads > 0 {
            self.remember(&effort);
        }
        let error = ahead.state.into_inner().unwrap().error;
        error.map_or(Ok(()), |(_, error)| Err(error))
    }

    /// Fill `bytes` with this range of the file, and put the padding behind it.
    fn fetch(
        &self,
        range: &Range<u64>,
        window: Option<&Piece>,
        effort: &Mutex<Effort>,
        bytes: &mut Vec<u8>,
    ) -> Result<()> {
        let size = (range.end - range.start) as usize;
        if bytes.len() < size + PADDING {
            // A small file can claim to be larger than the memory, when most of it is a hole.
            let no_memory = |_| file_error!("there is no memory for {size} bytes of the file");
            bytes
                .try_reserve_exact(size + PADDING - bytes.len())
                .map_err(no_memory)?;
            bytes.resize(size + PADDING, 0);
        }
        match window.and_then(|window| window.part(range)) {
            Some(piece) => bytes[..size].copy_from_slice(&piece),
            None => self.read_exact(range.start, &mut bytes[..size], effort)?,
        }
        Ok(())
    }
}

/// If a thread panics, the others do not wait for it.
struct Watch<'a, 'b, T, W>(&'a Ahead<'b, T, W>);

impl<T, W> Drop for Watch<'_, '_, T, W> {
    fn drop(&mut self) {
        if panicking() {
            let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.fail(0, file_error!("a thread has failed"));
            self.0.come.notify_all();
            self.0.room.notify_all();
        }
    }
}

impl<T: Send, W: Fn(T, &Bytes) -> Result<()> + Sync> Ahead<'_, T, W> {
    /// The most readers that this storage is good for, as far as anybody knows by now.
    fn most(&self) -> usize {
        let disk = self.disk;
        let so_far = *self.effort.lock().unwrap();
        let source = if so_far.reads > 0 {
            so_far.source().max(1)
        } else {
            disk.source.load(Relaxed).max(1)
        };
        disk.reading.readers.unwrap_or(SOURCES[source].readers).max(1)
    }

    /// Start so many more readers. When the system has no more threads, there are fewer.
    fn start<'s>(&'s self, scope: &'s Scope<'s, '_>, count: usize) {
        let more = (0..count).map_while(|_| Builder::new().spawn_scoped(scope, || self.read()).ok());
        let started = more.count();
        let mut state = self.state.lock().unwrap();
        state.readers += started;
        if state.readers == 0 {
            drop(state);
            // Without any thread, everything is read first.
            self.read();
        }
    }

    /// Read one range after the other, as long as there is room.
    fn read(&self) {
        let _watch = Watch(self);
        loop {
            let (job, place, range, mut bytes) = {
                let mut state = self.state.lock().unwrap();
                let (job, range) = loop {
                    let Some((job, range)) = state.next() else {
                        return;
                    };
                    let most = (state.readers as u64 * FOR_EACH_READER).max(FOR_ALL_READERS);
                    if state.readers == 0 || state.taken == 0 || state.taken + (range.end - range.start) <= most {
                        break (job, range);
                    }
                    state = self.room.wait(state).unwrap();
                };
                let place = state.next.1;
                state.go_on();
                state.taken += range.end - range.start;
                (job, place, range, state.spare.pop().unwrap_or_default())
            };
            let read = self.disk.fetch(&range, self.window.as_ref(), &self.effort, &mut bytes);
            let mut state = self.state.lock().unwrap();
            match read {
                Ok(()) => {
                    state.jobs[job].bytes[place] = bytes;
                    state.jobs[job].missing -= 1;
                    if state.jobs[job].missing == 0 {
                        state.ready.push(Reverse(job));
                        self.come.notify_one();
                    }
                }
                Err(error) => {
                    state.fail(job, error);
                    self.come.notify_all();
                    self.room.notify_all();
                }
            }
        }
    }

    /// Work on one job after the other.
    fn work<'s>(&'s self, scope: &'s Scope<'s, '_>) {
        let _watch = Watch(self);
        let mut is_first = true;
        loop {
            let mut state = self.state.lock().unwrap();
            let job = loop {
                if state.error.is_some() || state.left == 0 {
                    return;
                }
                if let Some(Reverse(job)) = state.ready.pop() {
                    break job;
                }
                // Nobody can avoid to wait for the first bytes. When it happens again, the readers are too few.
                let (readers, wants_more) = (state.readers, !is_first && state.next().is_some());
                if wants_more {
                    let most = self.most();
                    if readers < most {
                        drop(state);
                        self.start(scope, readers.max(1).min(most - readers));
                        state = self.state.lock().unwrap();
                        is_first = true;
                        continue;
                    }
                }
                state = self.come.wait(state).unwrap();
            };
            is_first = false;
            state.left -= 1;
            if state.left == 0 {
                self.come.notify_all();
            }
            let size = state.jobs[job].size();
            let what = state.jobs[job].what.take().expect("nobody has worked on it");
            let parts = state.jobs[job].ranges.iter().enumerate();
            let parts = parts
                .map(|(at, range)| Part {
                    range: range.clone(),
                    at,
                })
                .collect();
            let memory = Memory::Each(std::mem::take(&mut state.jobs[job].bytes));
            drop(state);

            let bytes = Bytes { memory, parts };
            let done = (self.work)(what, &bytes);
            let mut state = self.state.lock().unwrap();
            state.taken -= size;
            if let Memory::Each(memory) = bytes.memory {
                state.spare.extend(memory);
            }
            if let Err(error) = done {
                state.fail(job, error);
                self.come.notify_all();
            }
            self.room.notify_all();
        }
    }
}
