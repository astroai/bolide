//! Reads for requests that need more than the caches have. Some threads only read, always the parts that come next,
//! while others work on those whose bytes are there. So the storage has something to do while tiles are decoded, and the
//! processors have something to do while bytes are on their way.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, Scope, panicking, scope};

use bolide_base::pool;

use super::{Bytes, Disk, Effort, Memory, Part, Piece, SOURCES};
use crate::kernels::PADDING;
use crate::{Error, Result, file_error};

/// Two are enough for most disks, because one of them reads while the other prepares something. There are twice as many
/// when those who work have nothing to do, and at once for a source that answers slowly.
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
    /// Bytes that are on their way or in memory, and those of them that belong to the next job already.
    taken: u64,
    of_next: u64,
    /// Memory for the next reads.
    spare: Vec<Vec<u8>>,
    readers: usize,
    /// What went wrong, in the first job where something did. Then nothing new begins.
    error: Option<(usize, Error)>,
}

impl<T> State<T> {
    /// The next range that nobody has read.
    fn next(&self) -> Option<Range<u64>> {
        let job = self.jobs.get(self.next.0).filter(|_| self.error.is_none())?;
        Some(job.ranges[self.next.1].clone())
    }

    /// Whether the bytes of the next range may be on their way as well. A job that needs more than there is room for gets
    /// them all, once the others are done, because nobody can work on a part of it.
    fn has_room(&self, next: &Range<u64>) -> bool {
        let most = (self.readers as u64 * FOR_EACH_READER).max(FOR_ALL_READERS);
        self.taken == self.of_next || self.taken + next.end - next.start <= most
    }

    /// Take the next range, and go on to the one after it. Jobs without any are ready from the start.
    fn take(&mut self, next: &Range<u64>) {
        self.taken += next.end - next.start;
        self.of_next += next.end - next.start;
        self.next.1 += 1;
        while self
            .jobs
            .get(self.next.0)
            .is_some_and(|job| self.next.1 >= job.ranges.len())
        {
            self.next = (self.next.0 + 1, 0);
            self.of_next = 0;
        }
    }

    fn fail(&mut self, job: usize, error: Error) {
        if self.error.as_ref().is_none_or(|(first, _)| job < *first) {
            self.error = Some((job, error));
        }
    }
}

type Locked<'l, T> = MutexGuard<'l, State<T>>;

struct Ahead<'a, T, P, W> {
    disk: &'a Disk,
    /// What [`Disk::read`] has read last.
    window: Option<Piece>,
    effort: Mutex<Effort>,
    prepare: P,
    work: W,
    state: Mutex<State<T>>,
    /// A job is ready, or there will be no more of them.
    come: Condvar,
    /// There is room for more bytes.
    room: Condvar,
}

impl Disk {
    /// Do some work with the bytes of these ranges of the file, for each job, on up to `threads` threads. The jobs are
    /// in the order of the file. Whoever has read the bytes of a job can `prepare` it, because the others have no time.
    pub fn read_ahead<T: Send>(
        &self,
        threads: usize,
        jobs: Vec<(T, Vec<Range<u64>>)>,
        prepare: impl Fn(&mut T) + Sync,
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
        let ready = (0..count).filter(|&i| jobs[i].missing == 0).map(Reverse).collect();
        let first = jobs.iter().position(|job| job.missing > 0).unwrap_or(count);
        let ahead = Ahead {
            disk: self,
            window: self.window.lock().unwrap().take(),
            effort: Mutex::default(),
            prepare,
            work,
            state: Mutex::new(State {
                jobs,
                next: (first, 0),
                ready,
                left: count,
                taken: 0,
                of_next: 0,
                spare: Vec::new(),
                readers: 0,
                error: None,
            }),
            come: Condvar::new(),
            room: Condvar::new(),
        };
        scope(|scope| {
            let most = ahead.most().min(wanted);
            ahead.start(scope, if self.is_far() { most } else { most.min(FEWEST_READERS) });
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
struct Watch<'a, 'b, T, P, W>(&'a Ahead<'b, T, P, W>);

impl<T, P, W> Drop for Watch<'_, '_, T, P, W> {
    fn drop(&mut self) {
        if panicking() {
            let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.fail(0, file_error!("a thread has failed"));
            self.0.come.notify_all();
            self.0.room.notify_all();
        }
    }
}

impl<T: Send, P: Fn(&mut T) + Sync, W: Fn(T, &Bytes) -> Result<()> + Sync> Ahead<'_, T, P, W> {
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
        self.state.lock().unwrap().readers += started;
    }

    /// Read one range after the other, as long as there is room.
    fn read(&self) {
        let _watch = Watch(self);
        let mut state = self.state.lock().unwrap();
        while let Some(range) = state.next() {
            state = if state.has_room(&range) {
                self.read_next(state)
            } else {
                self.room.wait(state).unwrap()
            }
        }
    }

    /// Read the next range.
    fn read_next<'l>(&'l self, mut state: Locked<'l, T>) -> Locked<'l, T> {
        let (job, place) = state.next;
        let range = state.jobs[job].ranges[place].clone();
        let mut bytes = state.spare.pop().unwrap_or_default();
        state.take(&range);
        drop(state);

        let read = self.disk.fetch(&range, self.window.as_ref(), &self.effort, &mut bytes);
        let mut state = self.state.lock().unwrap();
        match read {
            Ok(()) => {
                state.jobs[job].bytes[place] = bytes;
                state.jobs[job].missing -= 1;
                if state.jobs[job].missing == 0 {
                    if let Some(mut what) = state.jobs[job].what.take() {
                        drop(state);
                        (self.prepare)(&mut what);
                        state = self.state.lock().unwrap();
                        state.jobs[job].what = Some(what);
                    }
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
        state
    }

    /// Work on one job after the other. Whoever finds none reads as well.
    fn work<'s>(&'s self, scope: &'s Scope<'s, '_>) {
        let _watch = Watch(self);
        let mut has_waited = false;
        let mut state = self.state.lock().unwrap();
        while state.error.is_none() && state.left > 0 {
            if let Some(Reverse(job)) = state.ready.pop() {
                state = self.do_job(state, job);
                continue;
            }
            // Nobody can avoid to wait for the first bytes. When it happens again, the readers are too few.
            if has_waited && state.next().is_some() {
                let readers = state.readers;
                drop(state);
                self.start(scope, readers.max(1).min(self.most().saturating_sub(readers)));
                has_waited = false;
                // Meanwhile, the others may have done everything.
                state = self.state.lock().unwrap();
                continue;
            }
            has_waited = true;
            state = match state.next() {
                Some(range) if state.has_room(&range) => self.read_next(state),
                _ => self.come.wait(state).unwrap(),
            };
        }
    }

    fn do_job<'l>(&'l self, mut state: Locked<'l, T>, job: usize) -> Locked<'l, T> {
        state.left -= 1;
        if state.left == 0 {
            self.come.notify_all();
        }
        let size = state.jobs[job].size();
        let Job {
            ranges, bytes, what, ..
        } = &mut state.jobs[job];
        let what = what.take().expect("nobody has worked on it");
        let part = |(at, range): (usize, &Range<u64>)| Part {
            range: range.clone(),
            at,
        };
        let bytes = Bytes {
            memory: Memory::Each(std::mem::take(bytes)),
            parts: ranges.iter().enumerate().map(part).collect(),
        };
        drop(state);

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
        state
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::thread::{sleep, spawn, yield_now};
    use std::time::Duration;

    use super::*;
    use crate::disk::Reading;

    /// End the program when threads wait for each other, because a test that does not end says nothing.
    fn watch(name: &'static str) -> Arc<()> {
        let running = Arc::new(());
        let watched = Arc::downgrade(&running);
        spawn(move || {
            for _ in 0..1200 {
                sleep(Duration::from_millis(100));
                if watched.strong_count() == 0 {
                    return;
                }
            }
            eprintln!("{name} does not end");
            std::process::abort();
        });
        running
    }

    /// The bytes that a file has here.
    fn content(range: &Range<u64>) -> Vec<u8> {
        range.clone().map(|at| (at ^ (at >> 8) ^ (at >> 16)) as u8).collect()
    }

    fn file(name: &str, bytes: u64) -> std::fs::File {
        let path = std::env::temp_dir().join(format!("bolide-ahead-{}-{name}", std::process::id()));
        std::fs::write(&path, content(&(0..bytes))).unwrap();
        let file = std::fs::File::options().read(true).write(true).open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        file
    }

    fn disk(file: &std::fs::File, readers: Option<usize>) -> Disk {
        let reading = Reading {
            readers,
            ..Reading::default()
        };
        Disk::from_file(Arc::new(file.try_clone().unwrap()), reading).unwrap()
    }

    fn random(state: &mut u64, below: u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state % below
    }

    #[test]
    fn every_job_gets_its_bytes() {
        let _watch = watch("every_job_gets_its_bytes");
        let (size, mut state) = (3 << 20, 88172645463325252);
        let file = file("jobs", size);
        for _ in 0..1000 {
            let mut at = random(&mut state, 5000);
            let mut jobs = Vec::new();
            for job in 0..random(&mut state, 30) as usize {
                let mut ranges = Vec::new();
                for _ in 0..[0, 1, 1, 1, 2, 5][random(&mut state, 6) as usize] {
                    let most = [100, 10_000, 100_000][random(&mut state, 3) as usize];
                    let end = at + random(&mut state, most);
                    if end <= size {
                        ranges.push(at..end);
                        at = end + random(&mut state, 3) * random(&mut state, 1000);
                    }
                }
                jobs.push(((job, false), ranges));
            }
            let expected = jobs.clone();
            let readers = [None, None, Some(1), Some(3)][random(&mut state, 4) as usize];
            let (threads, busy) = (1 + random(&mut state, 5) as usize, random(&mut state, 4));
            let done: Vec<AtomicUsize> = jobs.iter().map(|_| AtomicUsize::new(0)).collect();
            let work = |(job, is_prepared): (usize, bool), bytes: &Bytes| {
                (0..busy).for_each(|_| yield_now());
                let ranges = &expected[job].1;
                assert!(is_prepared || ranges.is_empty());
                for range in ranges {
                    if range.start < range.end {
                        assert_eq!(bytes.get(range.clone()), content(range));
                    }
                }
                done[job].fetch_add(1, Relaxed);
                Ok(())
            };
            disk(&file, readers)
                .read_ahead(threads, jobs, |(_, is_prepared)| *is_prepared = true, work)
                .unwrap();
            assert!(done.iter().all(|times| times.load(Relaxed) == 1));
        }
    }

    #[test]
    fn a_job_can_need_more_bytes_than_there_is_room_for() {
        let _watch = watch("a_job_can_need_more_bytes_than_there_is_room_for");
        let file = file("large", 0);
        file.set_len(100 << 20).unwrap();
        for threads in [1, 3] {
            let ranges = |job: u64| {
                (0..30)
                    .map(|i| (30 * job + i) << 20..((30 * job + i) << 20) + 900_000)
                    .collect()
            };
            let jobs = (0..3).map(|job| ((), ranges(job))).collect();
            disk(&file, None)
                .read_ahead(
                    threads,
                    jobs,
                    |()| (),
                    |(), bytes| {
                        assert_eq!(bytes.parts.len(), 30);
                        Ok(())
                    },
                )
                .unwrap();
        }
    }

    #[test]
    fn everything_ends_when_something_goes_wrong() {
        let _watch = watch("everything_ends_when_something_goes_wrong");
        let size = 2 << 20;
        let file = file("wrong", size);
        let range = |job| job * size / 64..(job + 1) * size / 64;
        let jobs = || (0..64).map(|job| (job, Vec::from([range(job)]))).collect::<Vec<_>>();
        for (threads, wrong) in [(1, 0), (1, 63), (2, 5), (4, 0), (4, 31), (4, 63)] {
            let work = |job, _: &Bytes| {
                if job >= wrong {
                    return Err(file_error!("job {job} is wrong"));
                }
                Ok(())
            };
            let error = disk(&file, None).read_ahead(threads, jobs(), |_| (), work).unwrap_err();
            // Later ones may have failed first, but nobody waits for them.
            assert!(error.to_string().contains("is wrong"), "{error}");

            let fails = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                disk(&file, None).read_ahead(
                    threads,
                    jobs(),
                    |_| (),
                    |job, _| {
                        assert!(job != wrong, "this panic is a part of the test");
                        Ok(())
                    },
                )
            }));
            assert!(fails.is_err());
        }
        let ends_early = disk(&file, None);
        file.set_len(size / 2 + 1000).unwrap();
        let error = ends_early.read_ahead(3, jobs(), |_| (), |_, _| Ok(())).unwrap_err();
        assert!(error.to_string().contains("reading byte 1048576"), "{error}");
        let beyond = vec![(0, vec![0..10, size..size + 1])];
        let error = ends_early.read_ahead(1, beyond, |_| (), |_, _| Ok(())).unwrap_err();
        assert!(error.to_string().contains("the file ends at byte"), "{error}");
    }
}
