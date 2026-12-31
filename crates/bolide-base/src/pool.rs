//! The threads for everything that a process does at the same time.
//!
//! The thread that calls [`run`] works as well, so nobody waits for a thread that has not woken up yet, and a slow core
//! simply takes fewer pieces. Threads that have nothing to do look for the next call for a moment before they sleep,
//! because a table is often one call for each of its columns.
//!
//! In a machine with several processors, each of them has its own pool, and a call gets the threads of the one that its
//! caller runs on. The system would send new threads to any core that has nothing to do. But what the threads of one
//! call write, they often write again in the next one, or the caller reads it. If it has to come from the other
//! processor each time, four threads can take longer than one. Only a call with more threads than one processor has
//! cores gets some that run anywhere.
//!
//! A call gets no more threads than there are cores for them at that moment, unless somebody has asked for a number of
//! threads. A program can take cores from a process that runs already, and give some back.
//!
//! A child process that comes from `fork` has none of these threads. It gets others when it needs some.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::lock::{Once, at_fork, process};
use crate::{at_load, memory, steady};

#[path = "pool/near.rs"]
mod near;
use near::Group;

/// More threads than this do not help any more.
const MOST: usize = 64;
/// A thread without work looks for more before it sleeps, at least for the time that it takes to wake it.
const LOOKS_AT_LEAST: Duration = Duration::from_micros(50);
/// On a shared machine it can take up to a millisecond to wake it, so it looks for this time if calls come that often.
const LOOKS_AT_MOST: Duration = Duration::from_millis(2);
/// How often the caller looks for the end of the last pieces before it sleeps.
const LOOKS: usize = 200;

/// If the system has no more threads for a process, a call asks again after this.
const NEXT_TRY: Duration = Duration::from_millis(if cfg!(test) { 50 } else { 1000 });

/// The size that somebody has asked for, or 0.
static SIZE: AtomicUsize = AtomicUsize::new(0);
/// The most threads of one call, or 0 for all.
static LIMIT: AtomicUsize = AtomicUsize::new(0);
static POOLS: AtomicPtr<Pools> = AtomicPtr::new(std::ptr::null_mut());
/// How many threads of all pools do not sleep.
static AWAKE: AtomicUsize = AtomicUsize::new(0);
/// Whether a thread that sleeps wakes up after a while, to give back the memory that nobody has needed since.
static IS_WATCHED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Whether this thread is one of a pool. All others may be busy as well, so if it waited for them, all of them
    /// could wait for each other.
    static IS_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Calls `work` with every number below `n`, on up to `threads` threads, of which the caller is one. In a thread of the
/// pool it all happens there. The numbers are given out in rising order, so a call can wait for one with a smaller
/// number.
///
/// If a call of `work` panics, this panics too, once no thread works on it any more.
pub fn run(n: usize, threads: usize, work: impl Fn(usize) + Sync) {
    let helpers = threads.min(n).min(available()).saturating_sub(1);
    if helpers > 0 {
        let (pool, helpers) = pools().here(helpers);
        if helpers > 0 {
            return pool.run(n, helpers, &work);
        }
    }
    (0..n).for_each(work);
}

/// The same for `work` that can fail. After an error, nothing new begins. It returns the error of the first one that
/// failed.
pub fn try_run<E: Send>(n: usize, threads: usize, work: impl Fn(usize) -> Result<(), E> + Sync) -> Result<(), E> {
    Threads(threads).try_run(n, work)
}

/// What `work` makes of each of these, in the same order.
pub fn map_each<T: Send, R: Send, E: Send>(
    parts: Vec<T>,
    threads: usize,
    work: impl Fn(T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E> {
    Threads(threads).map_each(parts, work)
}

/// Gives each of these to one call of `work`, for example the parts of a slice that one can write to.
pub fn run_each<T: Send, E: Send>(
    parts: Vec<T>,
    threads: usize,
    work: impl Fn(T) -> Result<(), E> + Sync,
) -> Result<(), E> {
    Threads(threads).run_each(parts, work)
}

/// So many threads of the pool.
struct Threads(usize);

impl Run for Threads {
    fn run(self, n: usize, work: impl Fn(usize) + Sync) {
        run(n, self.0, work);
    }
}

/// Some threads that call `work` with every number below `n` and give out these numbers in rising order.
pub(crate) trait Run: Sized {
    fn run(self, n: usize, work: impl Fn(usize) + Sync);

    fn try_run<E: Send>(self, n: usize, work: impl Fn(usize) -> Result<(), E> + Sync) -> Result<(), E> {
        let first = Mutex::new(None::<(usize, E)>);
        let end = AtomicUsize::new(n);
        self.run(n, |i| {
            if i >= end.load(Ordering::Relaxed) {
                return;
            }
            if let Err(error) = work(i) {
                end.fetch_min(i, Ordering::Relaxed);
                let mut first = first.lock().unwrap_or_else(PoisonError::into_inner);
                if first.as_ref().is_none_or(|(at, _)| i < *at) {
                    *first = Some((i, error));
                }
            }
        });
        let first = first.into_inner().unwrap_or_else(PoisonError::into_inner);
        first.map_or(Ok(()), |(_, error)| Err(error))
    }

    fn map_each<T: Send, R: Send, E: Send>(
        self,
        parts: Vec<T>,
        work: impl Fn(T) -> Result<R, E> + Sync,
    ) -> Result<Vec<R>, E> {
        let mut made: Vec<Option<R>> = parts.iter().map(|_| None).collect();
        self.run_each(parts.into_iter().zip(&mut made).collect(), |(part, made)| {
            *made = Some(work(part)?);
            Ok(())
        })?;
        Ok(made.into_iter().flatten().collect())
    }

    fn run_each<T: Send, E: Send>(self, parts: Vec<T>, work: impl Fn(T) -> Result<(), E> + Sync) -> Result<(), E> {
        struct Part<T>(UnsafeCell<Option<T>>);
        // SAFETY: every part belongs to one thread at a time, because `try_run` calls with every number once.
        unsafe impl<T: Send> Sync for Part<T> {}
        let parts: Vec<_> = parts
            .into_iter()
            .map(|part| Part(UnsafeCell::new(Some(part))))
            .collect();
        self.try_run(parts.len(), |i| {
            let part = &parts[i];
            // SAFETY: as above.
            unsafe { &mut *part.0.get() }.take().map_or(Ok(()), &work)
        })
    }
}

/// The same parts in another order for [`run_each`], so that those which threads work on at the same time are far away
/// from each other. Threads that need new pages close to each other, in a mapped file or in new memory, wait for the
/// same lock of the system.
pub fn far_apart<T>(parts: Vec<T>, threads: usize) -> Vec<T> {
    let each = parts.len().div_ceil(threads.max(1)).max(1);
    let mut parts: Vec<_> = parts.into_iter().enumerate().collect();
    parts.sort_unstable_by_key(|&(i, _)| (i % each, i));
    parts.into_iter().map(|(_, part)| part).collect()
}

/// The processors that this process may use. A container or a job often gets fewer than the machine has.
pub fn processors() -> usize {
    let count = || thread::available_parallelism().map_or(1, |n| n.get());
    match near::allowed() {
        // The count is for the thread that asks. OpenMP has bound this one, so another one has to do it.
        Some(all) if all.len() > cores() => {
            let other = move || {
                near::stay_on(&all);
                count()
            };
            let other = thread::Builder::new().spawn(other).ok();
            other.and_then(|other| other.join().ok()).unwrap_or(1)
        }
        _ => count(),
    }
}

/// The processors that this thread may run on now. Unlike [`processors`], this is quick enough for every call, and it
/// does not know how much of them a container gets.
pub fn cores() -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut cores = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
        // SAFETY: the system fills no more than the size that it gets, and all of it is 0 already.
        let count = unsafe {
            let is_told = libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), cores.as_mut_ptr()) == 0;
            is_told.then(|| libc::CPU_COUNT(&cores.assume_init()))
        };
        if let Some(count) = count.and_then(|count| usize::try_from(count).ok()) {
            return count.max(1);
        }
    }
    // Other systems do not take any away.
    static ALL: Once<usize> = Once::new();
    *ALL.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// The threads that a call can have now.
pub fn available() -> usize {
    if IS_WORKER.get() {
        return 1;
    }
    match limit() {
        0 => size(),
        limit => limit.min(size()),
    }
}

/// The threads of a pool, and the caller.
pub fn size() -> usize {
    static DEFAULT: Once<usize> = Once::new();
    match SIZE.load(Ordering::Relaxed) {
        0 => *DEFAULT.get_or_init(|| processors().min(MOST)),
        size => size,
    }
}

/// Whether threads of a pool look for work, or do some. Before the last one of them sleeps, it sees to the memory that
/// waits.
pub(crate) fn is_awake() -> bool {
    AWAKE.load(Ordering::Relaxed) > 0
}

/// Somebody has let memory wait. If all threads sleep, and none of them would wake up for it, one does so now.
#[inline]
pub(crate) fn see_to_memory() {
    #[cold]
    fn wake_one(pools: &Pools) {
        let mut all = std::iter::once(&pools.anywhere).chain(&pools.near);
        if !IS_WATCHED.swap(true, Ordering::Relaxed) && !all.any(Pool::wake_for_memory) {
            IS_WATCHED.store(false, Ordering::Relaxed);
        }
    }
    // SAFETY: the pools stay for ever.
    let pools = unsafe { POOLS.load(Ordering::Acquire).as_ref() };
    if let Some(pools) = pools
        && !is_awake()
        && !IS_WATCHED.load(Ordering::Relaxed)
    {
        wake_one(pools);
    }
}

thread_local! {
    /// The last answer to [`waits`], and the process that got it.
    static LAST_WAITS: Cell<(u32, Option<u64>)> = const { Cell::new((0, None)) };
}

/// How often this thread has waited for something, such as a disk, or None if the system does not tell. It does not
/// count when another one took its processor. The pool asks before a thread begins to work and after it has slept, so
/// that [`last_waits`] knows about that.
pub fn waits() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: the system fills all of it when it returns 0.
        let usage =
            unsafe { (libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) == 0).then(|| usage.assume_init()) };
        let waits = usage.and_then(|usage| usage.ru_nvcsw.try_into().ok());
        LAST_WAITS.set((process(), waits));
        waits
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    None
}

/// What [`waits`] has told this thread the last time. That takes no time at all. A child process does not know it,
/// because its count begins at 0.
pub fn last_waits() -> Option<u64> {
    let (owner, waits) = LAST_WAITS.get();
    waits.filter(|_| owner == process())
}

/// Ask for another number of threads than there are processors, before the first call that needs them. Later it only
/// has an effect if it is less. There are never more than 64.
pub fn set_size(size: usize) {
    SIZE.store(size.min(MOST), Ordering::Relaxed);
}

/// Let no call have more threads than this, or with 0, as many as there are.
pub fn set_limit(threads: usize) {
    LIMIT.store(threads, Ordering::Relaxed);
}

/// What [`set_limit`] has said, or 0.
pub fn limit() -> usize {
    LIMIT.load(Ordering::Relaxed)
}

/// What one call of [`run`] has to do. A thread that comes too late still sees this, but not the caller's `work`.
struct Batch {
    work: *const (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    left: AtomicUsize,
    /// Whether the caller sleeps until nothing is left. See [`Awaited`](crate::lock::Awaited) for why it does not park.
    sleeps: Mutex<bool>,
    end: Condvar,
    /// Whether a thread has said during a piece that a file has changed. That counts for the caller.
    noted: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `work` is `Sync`, and `take_part` says why it still exists whenever somebody calls it.
unsafe impl Send for Batch {}
// SAFETY: as above.
unsafe impl Sync for Batch {}

impl Batch {
    /// Whether all numbers are given out, so that nobody can take part any more.
    fn is_over(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.n
    }

    fn take_part(&self) {
        waits();
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // SAFETY: `Pool::run` does not return before `left` is 0, and this piece still counts in it.
            let work = unsafe { &*self.work };
            if let Err(panic) = panic::catch_unwind(AssertUnwindSafe(|| work(i))) {
                let mut first = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
                first.get_or_insert(panic);
            }
            if steady::take_note() {
                self.noted.store(true, Ordering::Relaxed);
            }
            // The caller looks at `left` once more before it sleeps, with the same lock.
            if self.left.fetch_sub(1, Ordering::AcqRel) == 1 && *self.sleeps() {
                self.end.notify_one();
            }
        }
    }

    /// Wait until nothing is left. Whether this thread has slept for that.
    fn wait(&self) -> bool {
        let is_done = || self.left.load(Ordering::Acquire) == 0;
        for _ in 0..LOOKS {
            if is_done() {
                return false;
            }
            thread::yield_now();
        }
        let mut sleeps = self.sleeps();
        while !is_done() {
            *sleeps = true;
            sleeps = self.end.wait(sleeps).unwrap_or_else(PoisonError::into_inner);
        }
        *sleeps
    }

    fn sleeps(&self) -> MutexGuard<'_, bool> {
        self.sleeps.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[derive(Default)]
struct Pool {
    waiting: Mutex<Waiting>,
    come: Condvar,
    /// How many batches wait, to look at without the lock.
    batches: AtomicUsize,
    looking: AtomicUsize,
    workers: AtomicUsize,
    /// So many threads somebody has started, or does so now.
    begun: AtomicUsize,
    /// When the system had no more threads the last time.
    failed: Mutex<Option<Instant>>,
    /// How many threads can have a core if one calls that may use so many cores. The upper half is the number of its
    /// cores.
    room: AtomicU32,
}

#[derive(Default)]
struct Waiting {
    /// Each of them once for every thread that may take part.
    batches: VecDeque<Arc<Batch>>,
    asleep: u32,
    /// Whether the next one that wakes up has to see to the memory that waits.
    has_memory: bool,
}

/// So many entries fit into a new list at least.
const FEW: usize = 2000;

impl Waiting {
    /// Take out the batches that are over, so that there is room for so many more, and return how many these were.
    ///
    /// Other threads usually do that when they look for work. But if all of them are busy for long, each small call
    /// would leave something here.
    #[cold]
    fn make_room(&mut self, more: usize) -> usize {
        let count = self.batches.len();
        self.batches.retain(|batch| !batch.is_over());
        let left = self.batches.len();
        // As many as are left can come before somebody has to look at all of them again, and not only a few.
        self.batches.reserve((left + more).max(FEW));
        count - left
    }
}

/// The pools of a process, whose threads start when somebody needs them.
struct Pools {
    /// Its threads run on any core.
    anywhere: Pool,
    /// One for each group of cores, by its number.
    near: [Pool; GROUPS],
}

/// No machine that has more of them needs more than this.
const GROUPS: usize = 16;

impl Pools {
    /// The pool for a call from this thread that wants so many others, and how many of them it can have.
    fn here(&'static self, helpers: usize) -> (&'static Pool, usize) {
        let near = near::here().filter(|(number, group)| *number < GROUPS && helpers < group.threads);
        let (pool, group) = match near {
            Some((number, group)) => (&self.near[number], Some(group)),
            None => (&self.anywhere, None),
        };
        (pool, helpers.min(pool.room(group).saturating_sub(1)))
    }
}

/// From now on, a child process begins without threads.
extern "C" fn see_forks() {
    static IS_KNOWN: AtomicBool = AtomicBool::new(false);
    extern "C" fn forget() {
        // The child has none of the threads. What they have locked, nobody opens again, so all of it is left behind.
        // This may be called twice.
        POOLS.store(std::ptr::null_mut(), Ordering::Release);
        AWAKE.store(0, Ordering::Relaxed);
        IS_WATCHED.store(false, Ordering::Relaxed);
    }
    at_fork(&IS_KNOWN, None, Some(forget));
}
at_load!(see_forks);

/// The pools of this process. They stay until the process ends, because threads of other libraries may run until then.
fn pools() -> &'static Pools {
    let known = POOLS.load(Ordering::Acquire);
    if !known.is_null() {
        // SAFETY: it was leaked below.
        return unsafe { &*known };
    }
    see_forks();
    let new: *mut Pools = Box::leak(Box::new(Pools {
        anywhere: Pool::default(),
        near: Default::default(),
    }));
    match POOLS.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: it was leaked above.
        Ok(_) => unsafe { &*new },
        Err(other) => {
            // SAFETY: nobody else has seen ours, and the other one was leaked.
            unsafe {
                drop(Box::from_raw(new));
                &*other
            }
        }
    }
}

impl Pool {
    /// How many threads can have a core now, together with this one. It starts those that are missing.
    fn room(&'static self, group: Option<&'static Group>) -> usize {
        // More than this many cores make no difference.
        let cores = cores().min(usize::from(u16::MAX)) as u32;
        let known = self.room.load(Ordering::Relaxed);
        if known >> 16 == cores {
            let room = (known & 0xffff) as usize;
            if room <= self.begun.load(Ordering::Relaxed) + 1 || !self.can_try_again() {
                return room;
            }
        }
        let room = self.start(group);
        self.room.store(cores << 16 | room as u32, Ordering::Relaxed);
        room
    }

    /// Whether it is time to ask for the threads that the system did not have the last time.
    #[cold]
    fn can_try_again(&self) -> bool {
        let failed = self.failed.lock().unwrap_or_else(PoisonError::into_inner);
        failed.is_none_or(|failed| failed.elapsed() >= NEXT_TRY)
    }

    /// Starts the threads that are missing, and returns how many there can be. They stay with this group of cores, or
    /// run on any core that they may use.
    fn start(&'static self, group: Option<&'static Group>) -> usize {
        let (cores, room) = match (near::allowed(), group) {
            (Some(all), Some(group)) => {
                let (cores, threads) = group.with(&all);
                (Some(cores), threads)
            }
            (Some(all), None) => {
                let count = all.len();
                // Without OpenMP, they get the same cores as this thread anyway.
                ((count > self::cores()).then_some(all), count)
            }
            (None, _) => (None, MOST),
        };
        let room = match SIZE.load(Ordering::Relaxed) {
            0 => room.min(size()),
            size => group.map_or(size, |group| group.threads.min(size)),
        };
        let count = room.saturating_sub(1);
        for started in self.begun.fetch_max(count, Ordering::Relaxed)..count {
            let cores = cores.clone();
            let work = move || {
                if let Some(cores) = cores {
                    near::stay_on(&cores);
                }
                self.work();
            };
            // Where no more threads are allowed, there are fewer, and the caller does the rest until later.
            AWAKE.fetch_add(1, Ordering::Relaxed);
            if !begin(work) {
                AWAKE.fetch_sub(1, Ordering::Relaxed);
                *self.failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
                self.begun.fetch_sub(count - started, Ordering::Relaxed);
                break;
            }
            self.workers.fetch_add(1, Ordering::Relaxed);
        }
        room
    }

    fn run(&self, n: usize, helpers: usize, work: &(dyn Fn(usize) + Sync)) {
        // SAFETY: this only forgets how long `work` lives. Nobody calls it after this function has returned.
        let work = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(work) };
        let batch = Arc::new(Batch {
            work,
            n,
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            sleeps: Mutex::new(false),
            end: Condvar::new(),
            noted: AtomicBool::new(false),
            panic: Mutex::default(),
        });
        self.offer(&batch, helpers.min(self.workers.load(Ordering::Relaxed)));
        batch.take_part();
        if batch.wait() {
            waits();
        }
        if batch.noted.load(Ordering::Relaxed) {
            steady::note();
        }
        let panic = batch.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(panic) = panic {
            panic::resume_unwind(panic);
        }
    }

    /// Let so many threads take part. Those that look for work find it by themselves, and only the others are woken.
    fn offer(&self, batch: &Arc<Batch>, helpers: usize) {
        if helpers == 0 {
            return;
        }
        let sleepers = {
            let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
            if waiting.batches.capacity() - waiting.batches.len() < helpers {
                self.batches.fetch_sub(waiting.make_room(helpers), Ordering::Relaxed);
            }
            waiting.batches.extend((0..helpers).map(|_| batch.clone()));
            self.batches.fetch_add(helpers, Ordering::Release);
            helpers
                .saturating_sub(self.looking.load(Ordering::Acquire))
                .min(waiting.asleep as usize)
        };
        (0..sleepers).for_each(|_| self.come.notify_one());
    }

    fn work(&self) {
        IS_WORKER.set(true);
        // How long it had no work the last time.
        let mut last = Duration::MAX;
        loop {
            let begin = Instant::now();
            let batch = self.look(begin + patience(last)).unwrap_or_else(|| {
                // Whoever lets memory wait from now on sees to it, and what waits already is for this thread. Both hold
                // the same lock when they look, so one of them knows about the other.
                let is_last = AWAKE.fetch_sub(1, Ordering::Relaxed) == 1;
                let watches = is_last && !IS_WATCHED.swap(true, Ordering::Relaxed);
                if is_last {
                    memory::settle();
                }
                let batch = self.sleep(watches);
                AWAKE.fetch_add(1, Ordering::Relaxed);
                batch
            });
            last = begin.elapsed();
            batch.take_part();
        }
    }

    /// A batch, if one comes before the `end`.
    fn look(&self, end: Instant) -> Option<Arc<Batch>> {
        self.looking.fetch_add(1, Ordering::AcqRel);
        let mut found = None;
        for look in 1u32.. {
            if self.batches.load(Ordering::Acquire) > 0 {
                found = self.next(&mut self.waiting.lock().unwrap_or_else(PoisonError::into_inner));
            }
            if found.is_some() || (look % 64 == 0 && Instant::now() >= end) {
                break;
            }
            thread::yield_now();
        }
        self.looking.fetch_sub(1, Ordering::AcqRel);
        found
    }

    /// Sleep until a batch comes. One thread `watches`: while there is memory that waits, it wakes up from time to time
    /// and gives back what nobody has needed for long.
    fn sleep(&self, mut watches: bool) -> Arc<Batch> {
        let lock = || self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        let mut waiting = lock();
        loop {
            if let Some(batch) = self.next(&mut waiting) {
                if watches {
                    // It has something else to do now. The last one that sleeps after this goes on.
                    IS_WATCHED.store(false, Ordering::Relaxed);
                }
                return batch;
            }
            waiting.asleep += 1;
            let mut is_time = false;
            if watches {
                let (locked, wait) = self
                    .come
                    .wait_timeout(waiting, memory::LONGEST)
                    .unwrap_or_else(PoisonError::into_inner);
                (waiting, is_time) = (locked, wait.timed_out());
            } else {
                waiting = self.come.wait(waiting).unwrap_or_else(PoisonError::into_inner);
            }
            waiting.asleep -= 1;
            watches |= std::mem::take(&mut waiting.has_memory);
            if is_time {
                drop(waiting);
                watches = goes_on();
                waiting = lock();
            }
        }
    }

    /// Whether a thread sleeps here. Then it wakes up, and [watches](Pool::sleep) from now on.
    fn wake_for_memory(&self) -> bool {
        let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.has_memory = waiting.asleep > 0;
        if waiting.has_memory {
            self.come.notify_one();
        }
        waiting.has_memory
    }

    fn next(&self, waiting: &mut Waiting) -> Option<Arc<Batch>> {
        let batch = waiting.batches.pop_front()?;
        self.batches.fetch_sub(1, Ordering::Relaxed);
        Some(batch)
    }
}

/// Start a thread, if the system has one.
fn begin(work: impl FnOnce() + Send + 'static) -> bool {
    #[cfg(test)]
    if tests::HAS_NO_MORE.get() {
        return false;
    }
    thread::Builder::new().name("bolide".into()).spawn(work).is_ok()
}

/// Give back the memory that has waited for long. Whether this thread has to see to the rest of it later.
fn goes_on() -> bool {
    if memory::let_old_go() {
        return true;
    }
    IS_WATCHED.store(false, Ordering::Relaxed);
    // Somebody may have let some wait just now, and seen that this one watches.
    memory::let_old_go() && !IS_WATCHED.swap(true, Ordering::Relaxed)
}

/// How long a thread looks for work if it had none for so long the last time. The next call often comes after a similar
/// time, because a table is one call for each column, and a program reads one image after the other.
fn patience(last: Duration) -> Duration {
    if last > LOOKS_AT_MOST {
        return LOOKS_AT_LEAST;
    }
    (last * 4).clamp(LOOKS_AT_LEAST, LOOKS_AT_MOST)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use crate::lock::tests::holds_in_a_child;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn threads_look_as_long_as_it_pays() {
        for (last, looks) in [
            (1, 50),
            (20, 80),
            (300, 1200),
            (1500, 2000),
            (2000, 2000),
            (2001, 50),
            (1 << 40, 50),
        ] {
            assert_eq!(patience(Duration::from_micros(last)).as_micros(), looks, "after {last}");
        }
        assert_eq!(patience(Duration::MAX), LOOKS_AT_LEAST);
    }

    thread_local! {
        /// Whether the system has no more threads for this one.
        pub static HAS_NO_MORE: Cell<bool> = const { Cell::new(false) };
    }

    /// Many processes that start at the same time can want more threads together than a container may have.
    #[test]
    fn threads_that_could_not_start_come_later() {
        set_size(8);
        let pool: &'static Pool = Box::leak(Box::default());
        let started = || {
            assert!(pool.room(None) > 1);
            pool.workers.load(Ordering::Relaxed)
        };
        HAS_NO_MORE.set(true);
        assert_eq!([started(), started()], [0, 0]);
        HAS_NO_MORE.set(false);
        thread::sleep(NEXT_TRY);
        let all = started();
        assert!(all > 0 && started() == all);
    }

    #[test]
    fn every_piece_happens_once() {
        set_size(8);
        for n in [0, 1, 2, 7, 1000] {
            for threads in [0, 1, 3, 8, 100] {
                let counts: Vec<_> = (0..n).map(|_| AtomicU64::new(0)).collect();
                run(n, threads, |i| {
                    counts[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
            }
        }
    }

    #[test]
    fn calls_leave_nothing_behind_when_all_threads_are_busy() {
        // Nobody ever comes for work here.
        let pool = Pool::default();
        pool.workers.store(3, Ordering::Relaxed);
        pool.run(5, 3, &|i| {
            if i == 2 {
                (0..50_000).for_each(|_| pool.run(2, 3, &|_| ()));
                let waiting = pool.waiting.lock().unwrap();
                assert!(waiting.batches.capacity() < 4 * FEW);
                assert_eq!(waiting.batches.len(), pool.batches.load(Ordering::Relaxed));
                // Somebody can still take part in this one.
                assert_eq!(waiting.batches.iter().filter(|batch| batch.n == 5).count(), 3);
            }
        });
    }

    #[test]
    fn many_threads_share_the_pool() {
        set_size(8);
        let sum = AtomicU64::new(0);
        thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    for _ in 0..500 {
                        // A piece that calls again does its work by itself.
                        run(5, 4, |i| {
                            run(3, 4, |j| _ = sum.fetch_add((i * j) as u64, Ordering::Relaxed))
                        });
                    }
                });
            }
        });
        assert_eq!(sum.into_inner(), 16 * 500 * 10 * 3);
    }

    #[test]
    fn the_first_error_comes_back() {
        set_size(8);
        for _ in 0..200 {
            let done = try_run(100, 8, |i| if i % 10 == 7 { Err(i) } else { Ok(()) });
            assert_eq!(done, Err(7));
        }
        let mut numbers = vec![0; 100];
        run_each(numbers.chunks_mut(9).enumerate().collect(), 8, |(i, part)| {
            part.fill(i);
            Ok::<_, ()>(())
        })
        .unwrap();
        assert!(numbers.iter().enumerate().all(|(i, &number)| number == i / 9));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sleep_before_a_call_is_known() {
        thread_local!(static LAST_CALL: Cell<usize> = const { Cell::new(0) });
        set_size(8);
        // Other tests use the pool as well, so now and then a thread waits for a lock.
        let wrong = AtomicU64::new(0);
        let note = |is_right: bool| {
            wrong.fetch_add(u64::from(!is_right), Ordering::Relaxed);
        };
        for call in 1..=40 {
            // Longer than the threads look for work.
            thread::sleep(LOOKS_AT_MOST * 2);
            run(64, 8, |_| {
                let before = last_waits();
                note(before == waits() || LAST_CALL.get() == call);
                LAST_CALL.set(call);
                thread::yield_now();
            });
            note(last_waits() == waits());
        }
        // Without any of these questions, all 40 calls would be wrong for the caller alone.
        assert!(wrong.into_inner() < 20);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_counts_its_own_waits() {
        thread::sleep(Duration::from_millis(1));
        assert!(waits().is_some_and(|waits| waits > 0));
        assert!(holds_in_a_child(|| {
            let before = last_waits();
            before.is_none() && waits().is_some() && last_waits().is_some()
        }));
    }

    #[test]
    fn neighbours_come_late() {
        assert_eq!(far_apart((0..10).collect(), 3), [0, 4, 8, 1, 5, 9, 2, 6, 3, 7]);
        for (n, threads) in [(5, 1), (3, 8), (4, 0)] {
            assert!(far_apart((0..n).collect(), threads).into_iter().eq(0..n));
        }
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        set_size(8);
        let done = AtomicU64::new(0);
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            run(50, 8, |i| {
                done.fetch_add(1, Ordering::Relaxed);
                assert!(i != 3, "piece 3");
            });
        }));
        assert!(caught.is_err());
        assert_eq!(done.into_inner(), 50);
        run(50, 8, |_| ());
    }
}
