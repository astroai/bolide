//! Reads for requests that need more than the caches have. Some threads only read, always the parts that come next,
//! while others work on those whose bytes are there. So the storage has something to do while tiles are decoded, and the
//! processors have something to do while bytes are on their way.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, Scope, panicking, scope};

use bolide_base::memory::Buffer;
use bolide_base::pool;

use super::{Bytes, Disk, Effort, FAR_AWAY, KNOWN, NEAR, Piece, SOURCES, group, merge, weight};
use crate::{Error, Result, file_error};

/// Two are enough for most disks, because one of them reads while the other prepares something. There are twice as many
/// when those who work have nothing to do, and at once for a source that answers slowly.
const FEWEST_READERS: usize = 2;
/// Bytes that are on their way, or wait for somebody who works on them: so many for every reader, or a few parts.
const FOR_EACH_READER: u64 = 2 << 20;
const FOR_ALL_READERS: u64 = 8 << 20;

/// Something that somebody does with bytes of the file.
struct Job<T> {
    /// The places of its loads among all of them, with those that are there already, and the number of those that are not.
    loads: Range<usize>,
    buffers: Vec<Buffer>,
    missing: usize,
    what: Option<T>,
}

/// Ranges of the file that a thread reads one after the other.
struct Load {
    job: usize,
    ranges: Vec<Range<u64>>,
    /// All of their bytes.
    size: u64,
}

/// What all threads know about a request.
struct State<T> {
    jobs: Vec<Job<T>>,
    /// The next load.
    next: usize,
    /// When there are no readers, the system knows about the loads before this one, and those that nobody has read yet
    /// have this weight together.
    hinted: usize,
    known: u64,
    /// Jobs whose bytes are all there. The first one of the file comes first.
    ready: BinaryHeap<Reverse<usize>>,
    /// So many jobs wait for somebody who works on them, with their bytes or without.
    left: usize,
    /// Bytes that are on their way or in memory, and the number of jobs that have all of theirs or will have them without
    /// another reader.
    taken: u64,
    complete: usize,
    readers: usize,
    /// What went wrong, in the first job where something did. Then nothing new begins.
    error: Option<(usize, Error)>,
}

impl<T> State<T> {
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
    /// What all jobs need, one after the other.
    loads: Vec<Load>,
    threads: usize,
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
        let (threads, gap, is_far) = (threads.clamp(1, jobs.len().max(1)), self.gap(), self.is_far());
        let (mut loads, mut all) = (Vec::new(), Vec::with_capacity(jobs.len()));
        for (job, (what, ranges)) in jobs.into_iter().enumerate() {
            let (first, ranges) = (loads.len(), merge(ranges, gap));
            ranges.iter().try_for_each(|range| self.check(range).map(drop))?;
            let mut rest = &ranges[..];
            while !rest.is_empty() {
                let sizes = rest.iter().map(|range| range.end - range.start);
                // Reads that are round trips happen at the same time.
                let count = if is_far { 1 } else { group(sizes) };
                let (ranges, later) = rest.split_at(count);
                loads.push(Load {
                    job,
                    ranges: ranges.to_vec(),
                    size: ranges.iter().map(|range| range.end - range.start).sum(),
                });
                rest = later;
            }
            all.push(Job {
                loads: first..loads.len(),
                buffers: Vec::new(),
                missing: loads.len() - first,
                what: Some(what),
            });
        }
        let jobs = all;
        let without = |&job: &usize| jobs[job].missing == 0;
        let (left, ready) = (jobs.len(), (0..jobs.len()).filter(without).map(Reverse).collect());
        let ahead = Ahead {
            disk: self,
            window: self.window.lock().unwrap().take(),
            effort: Mutex::default(),
            loads,
            threads,
            prepare,
            work,
            state: Mutex::new(State {
                jobs,
                next: 0,
                hinted: 0,
                known: 0,
                ready,
                left,
                taken: 0,
                complete: 0,
                readers: 0,
                error: None,
            }),
            come: Condvar::new(),
            room: Condvar::new(),
        };
        scope(|scope| {
            let most = ahead.most().min(ahead.loads.len());
            ahead.start(scope, if is_far { most } else { most.min(FEWEST_READERS) });
            pool::run(threads, threads, |_| ahead.work(scope));
        });
        let effort = ahead.effort.into_inner().unwrap();
        if effort.reads > 0 {
            self.remember(&effort);
        }
        let error = ahead.state.into_inner().unwrap().error;
        error.map_or(Ok(()), |(_, error)| Err(error))
    }

    /// Read these ranges into a buffer, one after the other, or take them from the window.
    fn fetch(&self, ranges: &[Range<u64>], window: Option<&Piece>) -> Result<(Buffer, Effort)> {
        let mut buffer = self.room_for(ranges)?;
        let (mut reads, mut rest) = (Vec::with_capacity(ranges.len()), &mut buffer[..]);
        for range in ranges {
            let (part, after) = rest.split_at_mut((range.end - range.start) as usize);
            rest = after;
            match window.and_then(|window| window.part(range)) {
                Some(piece) => part.copy_from_slice(&piece),
                None => reads.push((range.start, part)),
            }
        }
        let effort = if reads.is_empty() {
            Effort::default()
        } else {
            self.read_exact(&mut reads)?
        };
        Ok((buffer, effort))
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
        let so_far = *self.effort.lock().unwrap();
        let source = if so_far.reads > 0 {
            so_far.source()
        } else {
            self.disk.source.load(Relaxed)
        };
        self.disk.reading.readers.unwrap_or_else(|| match source.max(NEAR + 1) {
            // The system reads what it knows about. Another thread that copies it would take the processor from those who
            // work, if there is no other one.
            source if source != FAR_AWAY && pool::cores() <= self.threads => 0,
            source => SOURCES[source].readers,
        })
    }

    /// Start so many more readers. When the system has no more threads, there are fewer.
    fn start<'s>(&'s self, scope: &'s Scope<'s, '_>, count: usize) {
        let more = (0..count).map_while(|_| Builder::new().spawn_scoped(scope, || self.read()).ok());
        let started = more.count();
        self.state.lock().unwrap().readers += started;
    }

    /// The next load that nobody has read.
    fn next(&self, state: &State<T>) -> Option<&Load> {
        self.loads.get(state.next).filter(|_| state.error.is_none())
    }

    /// Whether the bytes of the next load may be on their way as well. A job that needs more than there is room for gets
    /// them all, once the others are done, because nobody can work on a part of it.
    fn has_room(&self, state: &State<T>, next: &Load) -> bool {
        let most = (state.readers as u64 * FOR_EACH_READER).max(FOR_ALL_READERS);
        state.complete == 0 || state.taken + next.size <= most
    }

    /// Read one load after the other, as long as there is room.
    fn read(&self) {
        let _watch = Watch(self);
        let mut state = self.state.lock().unwrap();
        while let Some(load) = self.next(&state) {
            state = if self.has_room(&state, load) {
                self.read_next(state)
            } else {
                self.room.wait(state).unwrap()
            }
        }
    }

    /// Read the next load.
    fn read_next<'l>(&'l self, mut state: Locked<'l, T>) -> Locked<'l, T> {
        let place = state.next;
        let Load { job, ranges, size } = &self.loads[place];
        state.next += 1;
        state.taken += size;
        state.complete += usize::from(state.jobs[*job].loads.end == state.next);
        let hints = if state.readers == 0 {
            self.learn(&mut state)
        } else if ranges.len() > 1 {
            // The disk works on all of them at once.
            place..state.next
        } else {
            0..0
        };
        drop(state);
        let hinted = hints.contains(&place) || hints.start > place;
        self.disk.hint(self.loads[hints].iter().flat_map(|load| &load.ranges));

        let read = self.disk.fetch(ranges, self.window.as_ref());
        let mut state = self.state.lock().unwrap();
        match read {
            Ok((buffer, effort)) => {
                let effort = if hinted { effort.of_waits() } else { effort };
                self.effort.lock().unwrap().add(effort);
                let job = &mut state.jobs[*job];
                job.buffers.resize_with(job.loads.len(), Buffer::default);
                job.buffers[place - job.loads.start] = buffer;
                job.missing -= 1;
                if job.missing == 0 {
                    state = self.make_ready(state, self.loads[place].job);
                }
            }
            Err(error) => {
                state.fail(*job, error);
                self.come.notify_all();
                self.room.notify_all();
            }
        }
        state
    }

    /// While this thread waits for the bytes of the load before the next one, and works on them, the system reads those
    /// that follow. These are the ones that it does not know about yet.
    fn learn(&self, state: &mut State<T>) -> Range<usize> {
        let weight = |load: &Load| load.ranges.iter().map(weight).sum::<u64>();
        let first = if state.hinted < state.next {
            state.known = 0;
            state.next - 1
        } else {
            state.known -= weight(&self.loads[state.next - 1]);
            state.hinted
        };
        state.hinted = first.max(state.next);
        while state.known < KNOWN
            && let Some(load) = self.loads.get(state.hinted)
        {
            state.known += weight(load);
            state.hinted += 1;
        }
        first..state.hinted
    }

    /// All bytes of this job are there.
    fn make_ready<'l>(&'l self, mut state: Locked<'l, T>, job: usize) -> Locked<'l, T> {
        if let Some(mut what) = state.jobs[job].what.take() {
            drop(state);
            (self.prepare)(&mut what);
            state = self.state.lock().unwrap();
            state.jobs[job].what = Some(what);
        }
        state.ready.push(Reverse(job));
        self.come.notify_one();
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
            if has_waited && self.next(&state).is_some() {
                let readers = state.readers;
                drop(state);
                self.start(scope, readers.max(1).min(self.most().saturating_sub(readers)));
                has_waited = false;
                // Meanwhile, the others may have done everything.
                state = self.state.lock().unwrap();
                continue;
            }
            has_waited = true;
            state = match self.next(&state) {
                Some(load) if self.has_room(&state, load) => self.read_next(state),
                _ => self.come.wait(state).unwrap(),
            };
        }
    }

    fn do_job<'l>(&'l self, mut state: Locked<'l, T>, job: usize) -> Locked<'l, T> {
        state.left -= 1;
        if state.left == 0 {
            self.come.notify_all();
        }
        let Job {
            loads, buffers, what, ..
        } = &mut state.jobs[job];
        let what = what.take().expect("nobody has worked on it");
        let (loads, buffers) = (&self.loads[loads.clone()], std::mem::take(buffers));
        drop(state);
        let mut bytes = Bytes::default();
        for (load, buffer) in loads.iter().zip(buffers) {
            bytes.add(buffer, &load.ranges);
        }

        let done = (self.work)(what, &bytes);
        drop(bytes);
        let mut state = self.state.lock().unwrap();
        state.taken -= loads.iter().map(|load| load.size).sum::<u64>();
        state.complete -= usize::from(!loads.is_empty());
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
            let disk = disk(&file, readers);
            // As if the last reads had come from there.
            disk.source.store(random(&mut state, 4) as usize, Relaxed);
            disk.read_ahead(threads, jobs, |(_, is_prepared)| *is_prepared = true, work)
                .unwrap();
            assert!(done.iter().all(|times| times.load(Relaxed) == 1));

            disk.source.store(random(&mut state, 4) as usize, Relaxed);
            let mut ranges = expected.into_iter().flat_map(|(_, ranges)| ranges).collect::<Vec<_>>();
            ranges.retain(|range| !range.is_empty());
            let bytes = disk.read_many(ranges.clone()).unwrap();
            for range in ranges {
                assert_eq!(bytes.get(range.clone()), content(&range));
            }
        }
    }

    #[test]
    fn a_short_read_takes_what_follows_along() {
        let disk = disk(&file("short", 100_000), None);
        for (range, least) in [
            (5..7, 20_000),
            (19_000..20_005, 0),
            (20_004..20_005, 0),
            (99_990..100_000, 1 << 20),
        ] {
            assert_eq!(*disk.read_at_least(least, range.clone()).unwrap(), content(&range));
            let window = disk.window.lock().unwrap().clone().unwrap();
            assert_eq!(
                (window.start, window.data.len() as u64),
                match least {
                    0 => (5, 20_000),
                    _ => (range.start, least.min(100_000 - range.start)),
                }
            );
        }
        assert!(disk.read_at_least(0, 99_990..100_001).is_err());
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
