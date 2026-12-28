//! The handler for SIGBUS, and the list of the pages that it takes care of.
//!
//! A handler interrupts a thread anywhere, so it can only use atomic numbers and calls of the system.

use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};

/// The most maps at the same time.
const MOST: usize = 1024;
/// The start of an entry that nobody uses, and of one that somebody is about to use or has just used.
const FREE: usize = 0;
const BUSY: usize = 1;

/// Pages from `start` to `end`. An entry is right if `start` is the same before and after a look at `end`.
struct Entry {
    start: AtomicUsize,
    end: AtomicUsize,
    is_lost: AtomicBool,
}

static ENTRIES: [Entry; MOST] = [const {
    Entry {
        start: AtomicUsize::new(FREE),
        end: AtomicUsize::new(0),
        is_lost: AtomicBool::new(false),
    }
}; MOST];
/// No entry from this one on was ever in use.
static USED: AtomicUsize = AtomicUsize::new(0);

/// Pages that the handler takes care of.
pub struct Watch(&'static Entry);

impl Watch {
    pub fn new(start: usize, size: usize) -> Option<Watch> {
        let claim = |entry: &&Entry| entry.start.compare_exchange(FREE, BUSY, SeqCst, SeqCst).is_ok();
        let (index, entry) = ENTRIES.iter().enumerate().find(|(_, entry)| claim(entry))?;
        USED.fetch_max(index + 1, SeqCst);
        entry.is_lost.store(false, SeqCst);
        entry.end.store(start + size, SeqCst);
        entry.start.store(start, SeqCst);
        Some(Watch(entry))
    }

    pub fn is_lost(&self) -> bool {
        self.0.is_lost.load(SeqCst)
    }

    /// The pages belong to somebody else from now on.
    pub fn end(&self) {
        self.0.start.store(BUSY, SeqCst);
        self.0.end.store(0, SeqCst);
        self.0.start.store(FREE, SeqCst);
    }
}

pub fn page_size() -> usize {
    static SIZE: AtomicUsize = AtomicUsize::new(0);
    match SIZE.load(SeqCst) {
        0 => {
            // SAFETY: this only asks for a number.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            SIZE.store(size, SeqCst);
            size
        }
        size => size,
    }
}

type Action = libc::sigaction;
type Handler = extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void);

/// A handler that ours took the place of.
struct Other {
    /// This is never freed, because a handler can be using it.
    action: AtomicPtr<Action>,
    /// The number of the last time that this happened, which is higher for later ones, or 0.
    last: AtomicUsize,
}

/// All that were there, and not only the last one. Two copies of this library, in two modules of a process, put their
/// handlers in front of each other again and again. So each finds the other one there, and what was there before both
/// is farther back.
static OTHERS: [Other; 16] = [const {
    Other {
        action: AtomicPtr::new(ptr::null_mut()),
        last: AtomicUsize::new(0),
    }
}; 16];
/// How often ours has taken the place of another one.
static TIMES: AtomicUsize = AtomicUsize::new(0);

fn address(handler: Handler) -> libc::sighandler_t {
    handler as *const () as libc::sighandler_t
}

/// See that our handler is still the first one, but not more than once in each tick of the clock of the system, which
/// is a few milliseconds. It takes longer to ask for the handler than to copy a small part of a file. A handler would
/// have to come and a page to go within the same tick to get by.
pub fn stay_first() {
    /// The tick in which somebody has looked. A child process has not, because it often begins with a handler.
    static SEEN: AtomicI64 = AtomicI64::new(-1);
    /// Whether a child process forgets it. A `Once` would hold up a child for ever that begins while a thread is here.
    static IS_KNOWN: AtomicBool = AtomicBool::new(false);
    extern "C" fn forget() {
        SEEN.store(-1, Relaxed);
    }
    let now = tick();
    if SEEN.load(Relaxed) != now {
        if !IS_KNOWN.load(SeqCst) {
            // SAFETY: `forget` only sets a number, which a child may do, and it may do that twice.
            unsafe { libc::pthread_atfork(None, None, Some(forget)) };
            IS_KNOWN.store(true, SeqCst);
        }
        be_first();
        SEEN.store(now, Relaxed);
    }
}

/// A clock that takes some nanoseconds to read and moves on with each tick, in ns.
fn tick() -> i64 {
    #[cfg(target_os = "linux")]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC_COARSE;
    #[cfg(not(target_os = "linux"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
    const TICK: i64 = 1_000_000;
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the struct is there to be filled.
    unsafe { libc::clock_gettime(CLOCK, &mut time) };
    (time.tv_sec * 1_000_000_000 + time.tv_nsec) / TICK
}

/// See that our handler is the first one.
pub fn be_first() {
    let mut now = MaybeUninit::<Action>::uninit();
    // SAFETY: without a new action, the call only fills `now`.
    let now = unsafe {
        if libc::sigaction(libc::SIGBUS, ptr::null(), now.as_mut_ptr()) != 0 {
            return;
        }
        now.assume_init()
    };
    if now.sa_sigaction == address(on_bus_error) {
        return;
    }
    // The handler needs this number, and cannot find it out.
    page_size();
    let mut before = MaybeUninit::<Action>::uninit();
    // SAFETY: an action of zeros is one without flags and with an empty set of signals. The handler has the form that
    // SA_SIGINFO wants.
    let before = unsafe {
        let mut ours: Action = std::mem::zeroed();
        ours.sa_sigaction = address(on_bus_error);
        // Whoever is called by us can pass the signal on by raising it again, and gets there at once.
        ours.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
        if libc::sigaction(libc::SIGBUS, &ours, before.as_mut_ptr()) != 0 {
            return;
        }
        before.assume_init()
    };
    // Another thread can have been faster.
    if before.sa_sigaction != address(on_bus_error) {
        keep(before);
    }
}

/// Remember a handler that was there until now.
fn keep(action: Action) {
    let now = TIMES.fetch_add(1, SeqCst) + 1;
    let is_same = |place: &&Other| {
        // SAFETY: what is in the list is never freed, and nobody writes to it.
        let other = unsafe { place.action.load(SeqCst).as_ref() };
        other.is_some_and(|other| other.sa_sigaction == action.sa_sigaction && other.sa_flags == action.sa_flags)
    };
    let place = OTHERS.iter().find(is_same).unwrap_or_else(|| {
        let new = Box::into_raw(Box::new(action));
        let claim = |place: &&Other| {
            let done = place.action.compare_exchange(ptr::null_mut(), new, SeqCst, SeqCst);
            done.is_ok()
        };
        OTHERS.iter().find(claim).unwrap_or_else(|| {
            // Nobody has so many. The oldest one is the least likely to be missed.
            let oldest = OTHERS.iter().min_by_key(|place| place.last.load(SeqCst));
            let oldest = oldest.expect("there are places");
            oldest.action.store(new, SeqCst);
            oldest
        })
    });
    place.last.store(now, SeqCst);
}

/// Who gets a signal that so many others have got already and given back to us: the last handler that was there before
/// ours, then the one before that, and so on. After the first of all, that one comes again. If it is another copy of
/// this library, it goes on in the same way, until one of them gets to what was there before all copies.
fn before_us(tried: usize) -> Option<&'static Action> {
    let (mut found, mut end) = (ptr::null_mut::<Action>(), usize::MAX);
    for _ in 0..=tried {
        let others = OTHERS.iter().map(|place| (place.last.load(SeqCst), place));
        let earlier = others.filter(|(last, _)| (1..end).contains(last));
        let Some((last, place)) = earlier.max_by_key(|(last, _)| *last) else {
            break;
        };
        (found, end) = (place.action.load(SeqCst), last);
    }
    // SAFETY: what is there was made by `keep`, which never frees it.
    unsafe { found.as_ref() }
}

extern "C" fn on_bus_error(signal: libc::c_int, about: *mut libc::siginfo_t, context: *mut libc::c_void) {
    // SAFETY: the system gives a valid `about`. Each thread has an `errno` of its own, which the interrupted code may
    // be about to look at.
    unsafe {
        let place = errno();
        let error = *place;
        if !put_empty_pages((*about).si_addr() as usize) {
            pass_on(signal, about, context);
        }
        *place = error;
    }
}

unsafe fn errno() -> *mut libc::c_int {
    // SAFETY: it has no conditions.
    unsafe {
        #[cfg(target_os = "linux")]
        return libc::__errno_location();
        #[cfg(not(target_os = "linux"))]
        return libc::__error();
    }
}

/// Put empty pages from the one with this address to the end of its map, if it is in one of ours. So there is one
/// signal, and not one for each page.
fn put_empty_pages(at: usize) -> bool {
    for entry in &ENTRIES[..USED.load(SeqCst)] {
        let (start, end) = (entry.start.load(SeqCst), entry.end.load(SeqCst));
        if start <= BUSY || !(start..end).contains(&at) || entry.start.load(SeqCst) != start {
            continue;
        }
        entry.is_lost.store(true, SeqCst);
        let page = at - at % page_size();
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED;
        // SAFETY: these pages belong to a map that stays until the interrupted thread is done with it. Other threads
        // that look at them see the old pages or the new ones.
        let new = unsafe { libc::mmap(page as *mut libc::c_void, end - page, libc::PROT_READ, flags, -1, 0) };
        return new != libc::MAP_FAILED;
    }
    false
}

/// This is not about our pages.
///
/// # Safety
///
/// Only for the handler, with what the system gave it.
unsafe fn pass_on(signal: libc::c_int, about: *mut libc::siginfo_t, context: *mut libc::c_void) {
    /// The threads that are in the handler of somebody else now, once for each of them. If that one passes the signal
    /// on to us, the next one gets it.
    static PASSING: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
    // SAFETY: it has no conditions.
    let thread = unsafe { libc::pthread_self() } as usize;
    let tried = PASSING.iter().filter(|other| other.load(SeqCst) == thread).count();
    // Whoever has got back to us so often will do so for ever.
    let before = before_us(tried).filter(|before| {
        tried < PASSING.len() && before.sa_sigaction != libc::SIG_DFL && before.sa_sigaction != libc::SIG_IGN
    });
    let Some(before) = before else {
        // SAFETY: the default action is always possible. After an error of the program, it is repeated at once and ends
        // the process, and so does the signal if somebody sent it.
        unsafe {
            let mut nothing: Action = std::mem::zeroed();
            nothing.sa_sigaction = libc::SIG_DFL;
            libc::sigaction(signal, &nothing, ptr::null_mut());
            libc::raise(signal);
        }
        return;
    };
    let claim = |entry: &&AtomicUsize| entry.compare_exchange(0, thread, SeqCst, SeqCst).is_ok();
    let entry = PASSING.iter().find(claim);
    // SAFETY: a handler with SA_SIGINFO takes three arguments, and any other one takes the first of them.
    unsafe {
        if before.sa_flags & libc::SA_SIGINFO != 0 {
            let call: Handler = std::mem::transmute(before.sa_sigaction);
            call(signal, about, context);
        } else {
            let call: extern "C" fn(libc::c_int) = std::mem::transmute(before.sa_sigaction);
            call(signal);
        }
    }
    if let Some(entry) = entry {
        entry.store(0, SeqCst);
    }
}
