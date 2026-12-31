//! Which ways to wait still work in a child process, if its parent has waited in that way before the fork.
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;
use std::{hint, thread};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(child: i32, status: *mut i32, options: i32) -> i32;
    fn _exit(code: i32) -> !;
    fn alarm(seconds: u32) -> u32;
}

const SOON: Duration = Duration::from_millis(20);

fn park() {
    let me = thread::current();
    let other = thread::spawn(move || {
        thread::sleep(SOON);
        me.unpark();
    });
    thread::park();
    other.join().unwrap();
}

fn condvar() {
    let both = Arc::new((Mutex::new(false), Condvar::new()));
    let theirs = both.clone();
    thread::spawn(move || {
        thread::sleep(SOON);
        *theirs.0.lock().unwrap() = true;
        theirs.1.notify_one();
    });
    let mut done = both.0.lock().unwrap();
    while !*done {
        done = both.1.wait(done).unwrap();
    }
}

static KEPT: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

fn condvar_that_stays() {
    *KEPT.0.lock().unwrap() = false;
    thread::spawn(|| {
        thread::sleep(SOON);
        *KEPT.0.lock().unwrap() = true;
        KEPT.1.notify_one();
    });
    let mut done = KEPT.0.lock().unwrap();
    while !*done {
        done = KEPT.1.wait(done).unwrap();
    }
}

fn join() {
    thread::spawn(|| thread::sleep(SOON)).join().unwrap();
}

fn scope() {
    thread::scope(|scope| _ = scope.spawn(|| thread::sleep(SOON)));
}

fn scope_with_join() {
    thread::scope(|scope| scope.spawn(|| thread::sleep(SOON)).join().unwrap());
}

fn once() {
    let once = Arc::new(OnceLock::new());
    let theirs = once.clone();
    let other = thread::spawn(move || theirs.get_or_init(|| thread::sleep(SOON)).clone());
    thread::sleep(SOON / 4);
    once.get_or_init(|| ());
    other.join().unwrap();
}

fn once_wait() {
    let once = Arc::new(OnceLock::new());
    let theirs = once.clone();
    let other = thread::spawn(move || {
        thread::sleep(SOON);
        theirs.set(1).unwrap();
    });
    hint::black_box(once.wait());
    other.join().unwrap();
}

fn channel() {
    let (send, get) = std::sync::mpsc::channel();
    thread::spawn(move || {
        thread::sleep(SOON);
        send.send(1).unwrap();
    });
    get.recv().unwrap();
}

/// How a child ends that does this, or that does nothing.
fn child(work: fn()) -> String {
    unsafe {
        let child = fork();
        if child == 0 {
            alarm(5);
            work();
            _exit(0);
        }
        let mut status = 0;
        waitpid(child, &mut status, 0);
        match status & 0x7f {
            0 => format!("exit {}", status >> 8),
            signal => format!("SIGNAL {signal}"),
        }
    }
}

fn main() {
    let ways: [(&str, fn()); 9] = [
        ("condvar", condvar),
        ("condvar that stays", condvar_that_stays),
        ("join", join),
        ("scope with join", scope_with_join),
        ("park", park),
        ("scope", scope),
        ("once", once),
        ("once, wait", once_wait),
        ("channel", channel),
    ];
    for (name, way) in ways {
        let before = child(way);
        way();
        let after = [(); 3].map(|()| child(way));
        println!("{name:20} in a child: {before}, after the parent did the same: {after:?}");
    }
}
