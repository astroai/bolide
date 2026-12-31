//! What a child process can use, whatever the threads of its parent were doing when it was made.
//!
//! `fork` copies only the thread that calls it. A `Mutex`, a `Once` or a `OnceLock` of the standard library that
//! another thread was using at that moment stays in use in the child, which then waits for ever for a thread that it
//! does not have. A training forks for its loaders while other threads read, so this happens. So whatever a child can
//! meet, in a static or in a file that is open, has a [`Lock`] or a [`Once`] of this module. Those of the standard
//! library are for what belongs to a single call.

use std::cell::UnsafeCell;
use std::convert::Infallible;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::at_load;

/// Another number in each process that comes from a fork than in all before it, from 1.
static PROCESS: AtomicU32 = AtomicU32::new(1);

/// Another number in a child process than in its parent.
///
/// What has a lock of the standard library in it cannot be used in the child, because a thread of the parent may have
/// had it. So whoever keeps such things compares this number, and leaves the old ones where they are.
pub fn process() -> u32 {
    PROCESS.load(Ordering::Relaxed)
}

/// The number of this process, now that each child gets another one.
#[inline]
fn counted() -> u32 {
    count_forks();
    process()
}

#[inline]
extern "C" fn count_forks() {
    static IS_KNOWN: AtomicBool = AtomicBool::new(false);
    extern "C" fn count() {
        PROCESS.fetch_add(1, Ordering::Relaxed);
    }
    at_fork(&IS_KNOWN, None, Some(count));
}
at_load!(count_forks);

/// Let `before` be called before each fork from now on, and `child` in the child, if they are not `known` yet. Whoever
/// comes here at the first use of something also does so with [`at_load`](crate::at_load).
///
/// Two threads can come here at the same time, and a child again if its parent was here when it forked. Then both
/// functions are called twice, which must do no harm. They must do nothing that a child may not do before it has
/// started another program.
#[inline]
pub(crate) fn at_fork(known: &AtomicBool, before: Option<extern "C" fn()>, child: Option<extern "C" fn()>) {
    #[cfg(not(unix))]
    fn register(_: &AtomicBool, _: Option<extern "C" fn()>, _: Option<extern "C" fn()>) {}
    #[cfg(unix)]
    #[cold]
    fn register(known: &AtomicBool, before: Option<extern "C" fn()>, child: Option<extern "C" fn()>) {
        let function = |function: extern "C" fn()| function as unsafe extern "C" fn();
        // SAFETY: this only notes the functions, and what they may do is up to those who wrote them.
        unsafe { libc::pthread_atfork(before.map(function), None, child.map(function)) };
        known.store(true, Ordering::Release);
    }
    if !known.load(Ordering::Acquire) {
        register(known, before, child);
    }
}

/// Has a function called as soon as the library is in memory, before any thread can use it. All that it may do is to
/// tell the system what has to happen around each fork, because the standard library does not promise to work that
/// early.
///
/// The first use of the library can be too late for that. What other libraries do before a fork can take a while, and
/// the system does not call a function in the child that another thread has registered since. Then the child would take
/// itself for its parent. But the first use still has to do it as well, because whoever links the library can leave out
/// what is in this section.
#[macro_export]
macro_rules! at_load {
    ($function:ident) => {
        #[cfg(unix)]
        const _: () = {
            // SAFETY: the system calls each function in this section once, and ignores what it returns. It may give it
            // arguments, which a function of C does not have to take.
            #[used]
            #[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__mod_init_func"))]
            #[cfg_attr(not(target_vendor = "apple"), unsafe(link_section = ".init_array"))]
            static AT_LOAD: extern "C" fn() = $function;
        };
    };
}

/// A lock for work that takes less than a microsecond, such as a look at a map. Whoever has to wait for longer sees up
/// to 50 microseconds too late that it is open.
///
/// What another thread has locked at the moment of a fork can be half changed in the child. This lock notices that, and
/// begins again with `T::default()`. So it is for what can be found out again.
#[derive(Default)]
pub struct Lock<T> {
    /// 0, or the process whose thread has it.
    owner: AtomicU32,
    value: UnsafeCell<T>,
}

// SAFETY: only one thread at a time gets to the value.
unsafe impl<T: Send> Send for Lock<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Lock<T> {}

/// The value of a [`Lock`], which opens when this is dropped. It goes to other threads as a `&mut T` would, so several
/// of them can only look at a value that is made for that:
///
/// ```compile_fail,E0277
/// # use bolide_base::lock::Lock;
/// let counter = Lock::new(std::cell::Cell::new(0));
/// let locked = counter.lock();
/// std::thread::scope(|scope| _ = scope.spawn(|| locked.set(1)));
/// ```
pub struct Locked<'a, T>(&'a Lock<T>, PhantomData<&'a mut T>);

impl<T: Default> Lock<T> {
    /// An open lock around this value.
    pub const fn new(value: T) -> Lock<T> {
        Lock {
            owner: AtomicU32::new(0),
            value: UnsafeCell::new(value),
        }
    }

    /// Wait until no other thread has the value, and get it.
    pub fn lock(&self) -> Locked<'_, T> {
        let us = counted();
        for look in 1.. {
            if self.take(us) {
                break;
            }
            self.wait(us, look);
        }
        Locked(self, PhantomData)
    }

    /// The same if no other thread has it now.
    pub fn try_lock(&self) -> Option<Locked<'_, T>> {
        self.take(counted()).then(|| Locked(self, PhantomData))
    }

    /// Whether this thread has it from now on.
    fn take(&self, us: u32) -> bool {
        let take_from = |owner| {
            self.owner
                .compare_exchange(owner, us, Ordering::Acquire, Ordering::Relaxed)
        };
        let Err(other) = take_from(0) else { return true };
        let was_left = other != us && take_from(other).is_ok();
        if was_left {
            // SAFETY: the thread that had it is not in this process, and we have it now. What is there may be half
            // changed, so nobody looks at it any more, not even to drop it.
            unsafe { self.value.get().write(T::default()) };
        }
        was_left
    }

    /// Wait until another thread of this process may have opened it. `look` is how often somebody else was quicker.
    #[cold]
    fn wait(&self, us: u32, look: u32) {
        // Only a look that writes nothing can be done by many at once. If all of them tried to lock it all the time,
        // each would take its cache line away from the one who wants to open it.
        for look in look.. {
            match look {
                _ if look % 128 == 0 => std::thread::sleep(Duration::from_micros(50)),
                _ if look % 16 == 0 => std::thread::yield_now(),
                _ => std::hint::spin_loop(),
            }
            if self.owner.load(Ordering::Relaxed) != us {
                return;
            }
        }
    }
}

impl<T> Deref for Locked<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: this thread has the lock.
        unsafe { &*self.0.value.get() }
    }
}

impl<T> DerefMut for Locked<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as above.
        unsafe { &mut *self.0.value.get() }
    }
}

impl<T> Drop for Locked<'_, T> {
    fn drop(&mut self) {
        self.0.owner.store(0, Ordering::Release);
    }
}

/// Something that is found out once and then stays, for example how many processors there are. It is used like a
/// [`OnceLock`](std::sync::OnceLock), and as quick once it is there.
///
/// A child process finds it out itself if a thread of its parent was about to. As with a [`Lock`], whoever waits for
/// longer sees a little too late that it is there.
pub struct Once<T> {
    is_there: AtomicBool,
    /// Whoever has this writes the value, if it is not there yet.
    turn: Lock<()>,
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: one thread writes the value, and any other one can look at it after that, or drop it.
unsafe impl<T: Send + Sync> Sync for Once<T> {}

impl<T> Once<T> {
    /// One with nothing in it yet.
    pub const fn new() -> Once<T> {
        Once {
            is_there: AtomicBool::new(false),
            turn: Lock::new(()),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    /// The value, if it is there.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        // SAFETY: it is there, and from then on nobody writes to it any more.
        let get = || unsafe { (*self.value.get()).assume_init_ref() };
        self.is_there.load(Ordering::Acquire).then(get)
    }

    /// The value, which `make` finds out if nobody has before. If several threads come at the same time, one of them
    /// does it, and the others wait.
    #[inline]
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        self.get().unwrap_or_else(|| self.fill(make))
    }

    /// The same if to find out can fail. Then there is still nothing here, and the next one tries again.
    #[inline]
    pub fn get_or_try_init<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        match self.get() {
            Some(value) => Ok(value),
            None => self.try_fill(make),
        }
    }

    /// Put a value there, unless there is one. Then this one comes back.
    pub fn set(&self, value: T) -> Result<(), T> {
        let mut value = Some(value);
        self.fill(|| value.take().expect("nobody has taken it yet"));
        value.map_or(Ok(()), Err)
    }

    fn fill(&self, make: impl FnOnce() -> T) -> &T {
        let Ok(value) = self.try_fill(|| Ok::<T, Infallible>(make()));
        value
    }

    #[cold]
    fn try_fill<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        let _turn = self.turn.lock();
        if let Some(value) = self.get() {
            return Ok(value);
        }
        let value = make()?;
        // SAFETY: nobody looks at the place before the value is there, and nobody else has the turn. What a thread of the
        // parent of this process may have left there is not dropped.
        let value = unsafe { (*self.value.get()).write(value) };
        self.is_there.store(true, Ordering::Release);
        Ok(value)
    }
}

impl<T> Default for Once<T> {
    fn default() -> Once<T> {
        Once::new()
    }
}

impl<T> From<T> for Once<T> {
    fn from(value: T) -> Once<T> {
        Once {
            is_there: AtomicBool::new(true),
            turn: Lock::new(()),
            value: UnsafeCell::new(MaybeUninit::new(value)),
        }
    }
}

impl<T> Drop for Once<T> {
    fn drop(&mut self) {
        if *self.is_there.get_mut() {
            // SAFETY: it is there, and nobody uses it after this.
            unsafe { self.value.get_mut().assume_init_drop() };
        }
    }
}

/// Something that one thread finds out while others wait for it, for as long as it takes.
///
/// It is used like a [`OnceLock`](std::sync::OnceLock). That one lets threads wait with [`park`](std::thread::park),
/// and so do a channel and the end of a [`scope`](std::thread::scope). But on macOS, a thread cannot do that in a child
/// process if it has done it in the parent, and a signal ends the child. A `Condvar` and `join` work there.
///
/// Nobody tells a child process what a thread of its parent was about to find out. It can only [`get`](Awaited::get)
/// what was there before.
pub struct Awaited<T> {
    value: Once<T>,
    /// Whoever has this puts the value there, or looks for it once more before it waits.
    turn: Mutex<()>,
    come: Condvar,
}

impl<T> Awaited<T> {
    /// One with nothing in it yet.
    pub const fn new() -> Awaited<T> {
        Awaited {
            value: Once::new(),
            turn: Mutex::new(()),
            come: Condvar::new(),
        }
    }

    /// The value, if it is there.
    pub fn get(&self) -> Option<&T> {
        self.value.get()
    }

    /// Put a value there, unless there is one. Then this one comes back.
    pub fn set(&self, value: T) -> Result<(), T> {
        let turn = self.turn();
        let result = self.value.set(value);
        drop(turn);
        self.come.notify_all();
        result
    }

    /// The value, once somebody has put it there.
    pub fn wait(&self) -> &T {
        if let Some(value) = self.get() {
            return value;
        }
        let mut turn = self.turn();
        loop {
            if let Some(value) = self.get() {
                return value;
            }
            turn = self.come.wait(turn).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The value, which `make` finds out if nobody has before. If several threads come at the same time, one of them
    /// does it, and the others wait.
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        if let Some(value) = self.get() {
            return value;
        }
        let turn = self.turn();
        let value = self.value.get_or_init(make);
        drop(turn);
        self.come.notify_all();
        value
    }

    fn turn(&self) -> MutexGuard<'_, ()> {
        self.turn.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T> Default for Awaited<T> {
    fn default() -> Awaited<T> {
        Awaited::new()
    }
}

impl<T> From<T> for Awaited<T> {
    fn from(value: T) -> Awaited<T> {
        Awaited {
            value: Once::from(value),
            ..Awaited::new()
        }
    }
}

/// An `Arc` that others can take while somebody puts another one in its place.
///
/// It is never half changed. So a child process always finds one that its parent had, and nothing has to begin again.
pub struct Latest<T> {
    turn: Lock<()>,
    /// This comes from an `Arc`, and counts as one.
    now: AtomicPtr<T>,
    of: PhantomData<Arc<T>>,
}

impl<T> Latest<T> {
    /// With this one to begin with.
    pub fn new(first: Arc<T>) -> Latest<T> {
        Latest {
            turn: Lock::new(()),
            now: AtomicPtr::new(Arc::into_raw(first).cast_mut()),
            of: PhantomData,
        }
    }

    /// The one that is there now. It stays as it is for whoever has it, also when another one takes its place.
    pub fn get(&self) -> Arc<T> {
        let _turn = self.turn.lock();
        let now = self.now.load(Ordering::Acquire);
        // SAFETY: it was an `Arc`, and as long as we have the turn, nobody takes it away.
        unsafe {
            Arc::increment_strong_count(now);
            Arc::from_raw(now)
        }
    }

    /// Put this one in the place of the one before, which comes back.
    pub fn replace(&self, new: Arc<T>) -> Arc<T> {
        let _turn = self.turn.lock();
        let old = self.now.swap(Arc::into_raw(new).cast_mut(), Ordering::AcqRel);
        // SAFETY: it was an `Arc`, which counted for this place, and nobody finds it here any more.
        unsafe { Arc::from_raw(old) }
    }
}

impl<T> Drop for Latest<T> {
    fn drop(&mut self) {
        // SAFETY: as above.
        drop(unsafe { Arc::from_raw(*self.now.get_mut()) });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    #[cfg(unix)]
    use std::sync::mpsc::channel;

    /// Each test that makes a child process has this together with others. A test has it alone if a child of somebody else
    /// would change what it looks at: a child has all that is lent in its parent.
    #[cfg(unix)]
    pub static FORKS: std::sync::RwLock<()> = std::sync::RwLock::new(());

    /// Whether `work` is true in a child process, which has some seconds for it.
    #[cfg(unix)]
    pub fn holds_in_a_child(work: impl FnOnce() -> bool) -> bool {
        let _others = FORKS.read().unwrap_or_else(|failed| failed.into_inner());
        holds_in_an_only_child(work)
    }

    /// The same for a test that has [`FORKS`] alone.
    #[cfg(unix)]
    pub fn holds_in_an_only_child(work: impl FnOnce() -> bool) -> bool {
        // SAFETY: the child does `work` and ends. The parent waits for it.
        unsafe {
            let child = libc::fork();
            if child == 0 {
                libc::alarm(5);
                libc::_exit(work().into());
            }
            let mut status = 0;
            libc::waitpid(child, &mut status, 0);
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 1
        }
    }

    #[test]
    fn one_thread_at_a_time() {
        let lock = Lock::new(0);
        std::thread::scope(|scope| {
            for i in 0..8 {
                let add = || *lock.lock() += 1;
                let try_to_add = || while lock.try_lock().map(|mut locked| *locked += 1).is_none() {};
                scope.spawn(move || (0..10_000).for_each(|_| if i % 2 == 0 { add() } else { try_to_add() }));
            }
        });
        let locked = lock.lock();
        assert!(*locked == 80_000 && lock.try_lock().is_none());
        drop(locked);
        assert!(lock.try_lock().is_some());
    }

    #[cfg(unix)]
    #[test]
    fn a_child_opens_what_another_thread_had_locked() {
        static LOCKS: [Lock<u32>; 2] = [const { Lock::new(5) }; 2];
        let locked = LOCKS.each_ref().map(Lock::lock);
        let (first, second) = (|| *LOCKS[0].lock() == 0, || LOCKS[1].try_lock().is_some());
        std::thread::scope(|scope| scope.spawn(|| assert!(holds_in_a_child(|| first() && second()))).join()).unwrap();
        assert_eq!(locked.map(|locked| *locked), [5; 2]);
    }

    #[test]
    fn everybody_who_waits_gets_the_value() {
        let (value, made) = (Awaited::new(), AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let waiting: Vec<_> = (0..4).map(|_| scope.spawn(|| *value.wait())).collect();
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(value.get(), None);
            assert_eq!((value.set(3), value.set(4)), (Ok(()), Err(4)));
            assert!(waiting.into_iter().all(|waiting| waiting.join().unwrap() == 3));
        });
        // One finds it out for all. If it fails, the next one tries.
        let value = Awaited::new();
        let make = || {
            assert!(made.fetch_add(1, Ordering::Relaxed) > 0, "the first one fails");
            std::thread::sleep(Duration::from_millis(5));
            5
        };
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| *value.get_or_init(make))).is_err());
        std::thread::scope(|scope| {
            (0..4).for_each(|_| _ = scope.spawn(|| assert_eq!(*value.get_or_init(make), 5)));
            assert_eq!(*value.wait(), 5);
        });
        assert_eq!((made.into_inner(), Awaited::from(6).get()), (2, Some(&6)));
    }

    #[test]
    fn something_is_found_out_once() {
        struct Counted<'a>(&'a AtomicUsize);
        impl Drop for Counted<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let (made, gone) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let once = Once::new();
        let make = || {
            made.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(5));
            Counted(&gone)
        };
        assert!(once.get().is_none());
        std::thread::scope(|scope| (0..8).for_each(|_| _ = scope.spawn(|| once.get_or_init(make))));
        assert!(once.get().is_some() && once.set(Counted(&gone)).is_err());
        assert_eq!([&made, &gone].map(|count| count.load(Ordering::Relaxed)), [1, 1]);
        drop(once);
        assert_eq!(gone.load(Ordering::Relaxed), 2);
        drop(Once::<Counted>::new());

        // After a panic, the next one does it.
        let once = Once::new();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| _ = once.get_or_init(|| panic!("no"))));
        assert!(failed.is_err() && once.set(1).is_ok());
        assert_eq!((once.get(), Once::from(2).get_or_init(|| 3)), (Some(&1), &2));
    }

    #[test]
    fn what_could_not_be_found_out_is_tried_again() {
        let once = Once::new();
        assert_eq!(once.get_or_try_init(|| Err::<u32, _>("no")), Err("no"));
        assert_eq!(once.get(), None);
        assert_eq!(once.get_or_try_init(|| Ok::<_, &str>(1)), Ok(&1));
        assert_eq!(once.get_or_try_init(|| Err::<u32, _>("no")), Ok(&1));
    }

    #[cfg(unix)]
    #[test]
    fn a_child_finds_out_what_another_thread_was_about_to() {
        static ONCE: Once<String> = Once::new();
        let ((begun, has_begun), (go_on, may_go_on)) = (channel(), channel::<()>());
        std::thread::scope(|scope| {
            let slow = move || {
                begun.send(()).unwrap();
                may_go_on.recv().unwrap();
                "parent".to_string()
            };
            scope.spawn(|| ONCE.get_or_init(slow));
            has_begun.recv().unwrap();
            assert!(holds_in_a_child(
                || ONCE.get().is_none() && ONCE.get_or_init(|| "child".into()) == "child"
            ));
            go_on.send(()).unwrap();
        });
        assert_eq!(ONCE.get().unwrap(), "parent");
        assert!(holds_in_a_child(|| ONCE.get_or_init(String::new) == "parent"));
    }

    #[test]
    fn the_latest_is_one_that_somebody_has_put_there() {
        let (first, latest) = (Arc::new(0), Latest::new(Arc::new(0)));
        std::thread::scope(|scope| {
            scope.spawn(|| (1..=10_000).for_each(|i| assert_eq!(*latest.replace(Arc::new(i)), i - 1)));
            let mut last = 0;
            for _ in 0..10_000 {
                let now = *latest.get();
                assert!(now >= std::mem::replace(&mut last, now));
            }
        });
        assert_eq!(*latest.replace(first.clone()), 10_000);
        // Also if a thread of the parent had its turn.
        let turn = latest.turn.lock();
        #[cfg(unix)]
        std::thread::scope(|scope| scope.spawn(|| assert!(holds_in_a_child(|| *latest.get() == 0))).join()).unwrap();
        drop(turn);
        assert_eq!(Arc::strong_count(&first), 2);
        drop(latest);
        assert_eq!(Arc::strong_count(&first), 1);
    }
}
