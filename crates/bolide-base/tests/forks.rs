//! The first use of the library comes when a fork has begun already. That happens once in a process, so this test has
//! one of its own.
#![cfg(unix)]
#![allow(unsafe_code)]

use std::sync::Barrier;

use bolide_base::lock::{Lock, process};
use bolide_base::pool;

static LOCKED: Lock<u32> = Lock::new(5);

/// What another library does before each fork can take a while, and other threads go on. This stands for one of them.
extern "C" fn meanwhile() {
    std::mem::forget(LOCKED.lock());
    two_threads_meet();
}

/// It ends only if there are two threads.
fn two_threads_meet() {
    let both = Barrier::new(2);
    pool::run(2, 2, |_| _ = both.wait());
}

#[test]
fn a_child_knows_that_it_is_one_when_the_first_use_came_during_the_fork() {
    pool::set_size(2);
    let parent = process();
    // SAFETY: the handler may do anything, because no other thread has a lock now. The child does its work and ends,
    // and a signal ends it if it has to wait for ever.
    let status = unsafe {
        libc::pthread_atfork(Some(meanwhile), None, None);
        let child = libc::fork();
        if child == 0 {
            libc::alarm(5);
            two_threads_meet();
            libc::_exit((process() != parent && *LOCKED.lock() == 0).into());
        }
        let mut status = 0;
        libc::waitpid(child, &mut status, 0);
        status
    };
    assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 1, "{status}");
}
