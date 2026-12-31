//! A child process can wait for its threads in each way in which its parent has waited for its own. On macOS, a signal
//! ends it if one of them comes down to `park`. This is a process of its own, because no other test may wait meanwhile.
#![cfg(unix)]
#![allow(unsafe_code)]

use std::io::Write;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use bolide_base::lock::Awaited;
use bolide_base::{Error, pool, slow};
use bolide_pack::deflate::Parts;

/// Long enough for the thread that waits to fall asleep.
fn take_a_while() {
    thread::sleep(Duration::from_millis(20));
}

fn for_the_pool() {
    let (caller, both) = (thread::current().id(), Barrier::new(2));
    pool::run(2, 2, |_| {
        both.wait();
        if thread::current().id() != caller {
            take_a_while();
        }
    });
}

fn for_guests() {
    slow::expect_very_slow();
    let work = |_| {
        take_a_while();
        Ok::<_, Error>(())
    };
    slow::run_each((0..8).collect(), 2, work).unwrap();
}

fn for_somebody_who_asks() {
    bolide_gather::meanwhile(take_a_while, || ());
}

fn for_a_value() {
    let value = Arc::new(Awaited::new());
    let theirs = value.clone();
    let other = thread::spawn(move || {
        take_a_while();
        theirs.set(5).unwrap();
    });
    assert_eq!(*value.wait(), 5);
    other.join().unwrap();
}

fn for_a_part_of_a_stream() {
    let bytes: Vec<u8> = (0..1_000_000_u32)
        .map(|i| (i.wrapping_mul(i) >> 7) as u8 & 31)
        .collect();
    let mut packed = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    packed.write_all(&bytes).unwrap();
    let packed = packed.finish().unwrap();
    let parts = Arc::new(Parts::of(&packed, packed.len() / 2 - 100).unwrap());
    assert_eq!(parts.count(), 2);
    thread::scope(|scope| {
        let other = scope.spawn(|| {
            take_a_while();
            parts.unpack(0);
        });
        parts.unpack(1);
        other.join().unwrap();
    });
    assert!(Arc::into_inner(parts).unwrap().finish().unwrap().0 == bytes);
}

/// Whether a child process that does this ends well. A signal ends it if it has to wait for ever.
fn works_in_a_child(work: fn()) -> bool {
    // SAFETY: the child does its work and ends, and the parent waits for it.
    unsafe {
        let child = libc::fork();
        if child == 0 {
            libc::alarm(10);
            work();
            libc::_exit(1);
        }
        let mut status = 0;
        libc::waitpid(child, &mut status, 0);
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 1
    }
}

#[test]
fn a_child_can_wait_as_its_parent_did() {
    pool::set_size(2);
    let ways: [(&str, fn()); 5] = [
        ("the pool", for_the_pool),
        ("guests", for_guests),
        ("somebody who asks", for_somebody_who_asks),
        ("a value", for_a_value),
        ("a part of a stream", for_a_part_of_a_stream),
    ];
    ways.iter().for_each(|(_, way)| way());
    let failed = ways.iter().filter(|(_, way)| !works_in_a_child(*way));
    let failed: Vec<_> = failed.map(|(name, _)| name).collect();
    assert!(failed.is_empty(), "a child cannot wait for {failed:?}");
}
