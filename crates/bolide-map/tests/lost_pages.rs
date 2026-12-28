//! What happens when a file gets shorter while somebody looks at it.
#![cfg(unix)]
#![allow(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::sync::Arc;

use std::time::Duration;

use bolide_map::Map;

/// The library once more, as another module in the same process has it.
#[path = "../src/lib.rs"]
#[allow(dead_code)]
mod other;

const SIZE: usize = 5_000_000;

/// A file that is gone when nobody needs it any more, and its bytes.
fn file(name: &str) -> (Arc<File>, Vec<u8>) {
    let path = std::env::temp_dir().join(format!("bolide-map-{}-{name}", std::process::id()));
    let bytes: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8 + 1).collect();
    fs::write(&path, &bytes).unwrap();
    let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    fs::remove_file(path).unwrap();
    (Arc::new(file), bytes)
}

fn map(file: &Arc<File>, range: std::ops::Range<u64>) -> Map {
    // SAFETY: the bytes are only compared.
    unsafe { Map::new(file.clone(), range) }.unwrap()
}

#[test]
fn any_part_of_a_file() {
    let (file, bytes) = file("parts");
    for range in [
        0..SIZE,
        0..1,
        4095..4097,
        4096..8192,
        123_456..4_000_001,
        SIZE - 1..SIZE,
    ] {
        let map = map(&file, range.start as u64..range.end as u64);
        // Not every system can show pages before somebody looks, and it makes no difference to what is there.
        let size = range.len();
        for part in [0..size, size / 3..size.div_ceil(2), size..size] {
            map.show(part);
        }
        assert!(map.bytes() == &bytes[range] && map.is_whole());
    }
    // SAFETY: as above.
    unsafe {
        assert!(Map::new(file.clone(), 7..7).is_err());
        #[expect(clippy::reversed_empty_ranges, reason = "a damaged file can have one")]
        let wrong = Map::new(file.clone(), 9..7);
        assert!(wrong.is_err());
        assert!(Map::new(file.clone(), 0..u64::MAX).is_err());
    }
}

#[test]
fn what_is_cut_off_is_empty() {
    let (file, bytes) = file("cut");
    let (whole, small) = (map(&file, 0..SIZE as u64), map(&file, 10..20));
    assert!(whole.bytes() == bytes);
    file.set_len(100_000).unwrap();
    // Several threads find out at once.
    std::thread::scope(|scope| {
        for start in 0..4 {
            let (whole, bytes) = (&whole, &bytes);
            scope.spawn(move || {
                for at in (start * 1000..SIZE).step_by(7919) {
                    let there = if at < 100_000 { bytes[at] } else { 0 };
                    assert_eq!(whole.bytes()[at], there, "{at}");
                }
            });
        }
    });
    assert!(!whole.is_whole());
    assert!(small.bytes() == &bytes[10..20] && small.is_whole());
    // The place of a lost map is as good as any other.
    drop(whole);
    let again = map(&file, 0..100_000);
    assert!(again.bytes() == &bytes[..100_000] && again.is_whole());
}

/// The system fills up the last page with zeros, and nobody gets a signal.
#[test]
fn a_few_bytes_less_are_too_few() {
    let (file, bytes) = file("few");
    let (whole, start) = (map(&file, 0..SIZE as u64), map(&file, 0..SIZE as u64 - 200));
    file.set_len(SIZE as u64 - 200).unwrap();
    assert!(whole.bytes()[SIZE - 100..].iter().all(|&byte| byte == 0) && !whole.is_whole());
    assert!(start.bytes() == &bytes[..SIZE - 200] && start.is_whole());
}

#[test]
fn there_are_only_so_many() {
    let (file, _) = file("many");
    // SAFETY: nobody looks at the bytes.
    let maps: Vec<_> = (0..1100)
        .map_while(|_| unsafe { Map::new(file.clone(), 0..10) }.ok())
        .collect();
    assert!((900..=1024).contains(&maps.len()));
    drop(maps);
    assert!(map(&file, 0..10).is_whole());
}

/// Two copies of the library put their handlers in front of each other all the time. Each gives the other one what is
/// not about its own maps.
#[test]
fn two_copies_get_along() {
    let (file, bytes) = file("copies");
    // SAFETY: the bytes are only compared.
    let theirs = unsafe { other::Map::new(file.clone(), 0..SIZE as u64) }.unwrap();
    let ours = map(&file, 0..SIZE as u64);
    file.set_len(100_000).unwrap();
    for at in (200_000..SIZE).step_by(500_000).rev() {
        ours.prepare();
        assert_eq!((theirs.bytes()[at], ours.bytes()[at]), (0, 0));
        std::thread::sleep(A_TICK);
        theirs.prepare();
        assert_eq!((ours.bytes()[at - 9000], theirs.bytes()[at - 9000]), (0, 0));
        std::thread::sleep(A_TICK);
    }
    assert!(!ours.is_whole() && !theirs.is_whole() && ours.bytes()[..100_000] == bytes[..100_000]);
}

/// The clock of the system goes on meanwhile. [`Map::prepare`] looks for the handler once in each of these steps.
const A_TICK: Duration = Duration::from_millis(11);

/// Errors that are not about a map end the process, after the handler that was there before.
#[test]
fn others_get_their_errors() {
    if let Ok(what) = std::env::var("BOLIDE_MAP_TEST") {
        return die(&what);
    }
    let run = |what: &str| {
        let mut again = Command::new(std::env::current_exe().unwrap());
        again
            .env("BOLIDE_MAP_TEST", what)
            .args(["--exact", "others_get_their_errors", "--nocapture"]);
        let done = again.output().unwrap();
        (done.status, String::from_utf8_lossy(&done.stderr).into_owned())
    };
    for what in ["default", "sent", "ignored", "loop"] {
        let (status, _) = run(what);
        assert_eq!(status.signal(), Some(libc::SIGBUS), "{what}: {status}");
    }
    for what in ["handler", "two copies", "two copies in turns"] {
        let (status, said) = run(what);
        assert!(
            status.code() == Some(7) && said.contains("ours"),
            "{what}: {status}: {said}"
        );
    }
}

fn set(action: libc::sighandler_t) {
    // SAFETY: the handlers below only write and end the process, or raise the signal again.
    unsafe {
        let mut new: libc::sigaction = std::mem::zeroed();
        new.sa_sigaction = action;
        new.sa_flags = libc::SA_NODEFER;
        assert_eq!(libc::sigaction(libc::SIGBUS, &new, std::ptr::null_mut()), 0);
    }
}

extern "C" fn say_and_exit(_: libc::c_int) {
    // SAFETY: both can be called in a handler.
    unsafe {
        libc::write(2, c"ours".as_ptr().cast(), 4);
        libc::_exit(7);
    }
}

/// Like the one of Python's `faulthandler`, which puts back what was there before, and raises the signal again.
extern "C" fn pass_on(signal: libc::c_int) {
    // SAFETY: both can be called in a handler.
    unsafe {
        let before = BEFORE.load(std::sync::atomic::Ordering::SeqCst);
        libc::sigaction(signal, before, std::ptr::null_mut());
        libc::raise(signal);
    }
}

static BEFORE: std::sync::atomic::AtomicPtr<libc::sigaction> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

fn die(what: &str) {
    let (file, _) = file(what);
    let good = map(&file, 0..100);
    // SAFETY: nobody looks at the bytes.
    let theirs = || unsafe { other::Map::new(file.clone(), 0..100) }.unwrap();
    match what {
        "two copies" => {
            set(say_and_exit as *const () as libc::sighandler_t);
            good.prepare();
            theirs();
        }
        "two copies in turns" => {
            let theirs = theirs();
            // Ours was there before this one, and comes again, and so does the other one.
            set(say_and_exit as *const () as libc::sighandler_t);
            for _ in 0..5 {
                good.prepare();
                std::thread::sleep(A_TICK);
                theirs.prepare();
                std::thread::sleep(A_TICK);
            }
        }
        "ignored" => set(libc::SIG_IGN),
        "handler" => set(say_and_exit as *const () as libc::sighandler_t),
        "loop" => {
            // Ours is there first, then another one that calls it, and then ours again.
            good.prepare();
            let mut ours = std::mem::MaybeUninit::uninit();
            // SAFETY: this only asks for the handler.
            let ours = unsafe {
                libc::sigaction(libc::SIGBUS, std::ptr::null(), ours.as_mut_ptr());
                ours.assume_init()
            };
            BEFORE.store(Box::into_raw(Box::new(ours)), std::sync::atomic::Ordering::SeqCst);
            set(pass_on as *const () as libc::sighandler_t);
        }
        _ => set(libc::SIG_DFL),
    }
    good.prepare();
    assert!(good.bytes()[0] == 1);
    if what == "sent" {
        // SAFETY: that is what is tested.
        unsafe { libc::raise(libc::SIGBUS) };
    }
    // A page that no map of ours has, and that is not in the file.
    // SAFETY: nobody else uses the new pages.
    unsafe {
        use std::os::fd::AsRawFd;
        let page = libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            1 << 30,
        );
        assert_ne!(page, libc::MAP_FAILED);
        std::ptr::read_volatile(page.cast::<u8>());
    }
    unreachable!();
}
