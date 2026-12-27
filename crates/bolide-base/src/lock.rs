//! A lock that a child process can open.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::Once;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// Counts the forks that led to this process, from 1.
static PROCESS: AtomicU32 = AtomicU32::new(1);

/// Another number in a child process than in its parent, once anybody has used a [`Lock`].
///
/// What has a lock of the standard library in it cannot be used in the child, because a thread of the parent may have
/// had it. So whoever keeps such things compares this number, and leaves the old ones where they are.
pub fn process() -> u32 {
    PROCESS.load(Ordering::Relaxed)
}

/// A lock for work that takes less than a microsecond, such as a look at a map.
///
/// `fork` copies only the thread that calls it. What another thread has locked at this moment stays locked in the
/// child for ever, and can be half changed. This lock notices that, and begins again with `T::default()`. So it is
/// for what can be found out again.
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

pub struct Locked<'a, T>(&'a Lock<T>);

impl<T: Default> Lock<T> {
    pub const fn new(value: T) -> Lock<T> {
        Lock {
            owner: AtomicU32::new(0),
            value: UnsafeCell::new(value),
        }
    }

    pub fn lock(&self) -> Locked<'_, T> {
        static FORKS: Once = Once::new();
        extern "C" fn count() {
            PROCESS.fetch_add(1, Ordering::Relaxed);
        }
        FORKS.call_once(|| {
            // SAFETY: `count` only adds to a number, which a child may do.
            unsafe { libc::pthread_atfork(None, None, Some(count)) };
        });
        let us = process();
        let mut other = 0;
        for look in 1u32.. {
            match self
                .owner
                .compare_exchange(other, us, Ordering::Acquire, Ordering::Relaxed)
            {
                Ok(0) => break,
                Ok(_) => {
                    // SAFETY: the thread that had it is not in this process, and we have it now. What is there may be half
                    // changed, so nobody looks at it any more, not even to drop it.
                    unsafe { self.value.get().write(T::default()) };
                    break;
                }
                Err(now) => other = now,
            }
            if other == us {
                other = self.wait(us, look);
            }
        }
        Locked(self)
    }

    /// Wait until another thread of this process may have opened it, and return what is there then. `look` is how often
    /// somebody else was quicker.
    #[cold]
    fn wait(&self, us: u32, look: u32) -> u32 {
        // Only a look that writes nothing can be done by many at once. If all of them tried to lock it all the time, each
        // would take its cache line away from the one who wants to open it.
        for look in look.. {
            match look {
                _ if look % 128 == 0 => std::thread::sleep(Duration::from_micros(50)),
                _ if look % 16 == 0 => std::thread::yield_now(),
                _ => std::hint::spin_loop(),
            }
            let now = self.owner.load(Ordering::Relaxed);
            if now != us {
                return now;
            }
        }
        us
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_thread_at_a_time() {
        let lock = Lock::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| (0..10_000).for_each(|_| *lock.lock() += 1));
            }
        });
        assert_eq!(*lock.lock(), 80_000);
    }

    #[test]
    fn a_child_opens_what_another_thread_had_locked() {
        static LOCK: Lock<u32> = Lock::new(5);
        let locked = LOCK.lock();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // SAFETY: the child only looks at the lock and ends.
                unsafe {
                    let child = libc::fork();
                    if child == 0 {
                        libc::_exit(*LOCK.lock() as i32);
                    }
                    let mut status = -1;
                    libc::waitpid(child, &mut status, 0);
                    assert_eq!(status, 0);
                }
            });
        });
        assert_eq!(*locked, 5);
    }
}
