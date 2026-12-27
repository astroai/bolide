//! Disks and networks that take a while to answer, such as the shared storage of a cluster. Who asks there for one
//! piece after the other waits for each of them, maybe 50 milliseconds. Asked for all at once, they arrive together.
//! A disk nearby needs none of this. So all reads are timed, and it begins when one was slow.
//!
//! [`Timed`] and [`timed`] watch the reads. [`Soon`] asks for the next pieces while threads work on those before them, and
//! [`Together`] makes one question of those that are close together. [`wait_for_all`] is for questions that nobody can ask
//! ahead of time, for example what a small file says, or where the next one is.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::{self, Scope};
use std::time::{Duration, Instant};

use crate::array::Shared;
use crate::clock::busy;
use crate::lock::Lock;
use crate::{Result, Source, Version, steady};

/// No more bytes than this are asked for before somebody reads them, and no more pieces.
pub const WINDOW: u64 = 128 << 20;
const MOST_PIECES: usize = 4096;
/// One thread asks for about so many bytes, and at most so many pieces, before another one may ask for the next ones.
const TURN: u64 = 8 << 20;
const MOST_IN_TURN: u64 = 64;
/// What lies closer together than this comes as one.
const GAP: u64 = 256 << 10;
/// In pieces from this size on, Linux reads ahead by itself.
const LONG: u64 = 512 << 10;
/// So many threads wait at the same time, however few processors there are.
const MOST_WAITING: usize = 24;
/// So many reads count as slow after one that was, and all for so many milliseconds after they were very slow.
const AFTER: i32 = 64;
const WHILE: u64 = 2000;

/// A read that takes longer than this is slow, apart from half a nanosecond for each byte. A disk nearby has such reads
/// as well. Questions about bytes that are there cost up to a third of the time to list a file, so they end soon.
const SLOW: Duration = Duration::from_micros(50);
/// Where reads take longer than this on average, many threads should wait at the same time. One read of a disk nearby can
/// take a few milliseconds as well, so the last ones count together. Here, each byte may take 2 nanoseconds: a disk that
/// reads no more than 500 MB in a second makes nobody wait for its answer.
const VERY_SLOW: Duration = Duration::from_millis(1);
/// The average is about that of so many reads. One that takes longer than all of them may is enough.
const LAST: u64 = 8;
/// Many disks nearby have a limit for the bytes in a second, and hold back a long read until they are below it again. So
/// there only reads that are not longer than this say how long an answer takes, and one alone can count for no more
/// than the wait. A disk with moving parts is found out by the third one.
const SHORT: u64 = 64 << 10;
const MOST_WAIT_NEARBY: Duration = Duration::from_millis(4);
/// What takes less than this is no wait. Then the average stays 0, and no thread has to tell the others.
const NO_WAIT: Duration = Duration::from_micros(100);
/// Who waits for less than this in a call does not wait. After a few such calls, a thread is not needed.
const QUICK: Duration = Duration::from_micros(300);
const FEW: usize = 4;

fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// How many reads are left for which something counts.
struct Left(AtomicI32);

impl Left {
    fn begin(&self) {
        self.0.store(AFTER, Ordering::Relaxed);
    }

    /// Without a change most of the time, so that threads do not wait for each other here.
    fn count(&self) {
        if self.is_some() {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn is_some(&self) -> bool {
        self.0.load(Ordering::Relaxed) > 0
    }
}

/// How long reads take lately.
struct Pace {
    /// The next reads that count as slow.
    slow: Left,
    /// The average that `VERY_SLOW` is about, in nanoseconds.
    wait: AtomicU64,
    /// Until when all count as very slow, in milliseconds of `now`.
    very_slow_until: AtomicU64,
}

/// All files share it, because it is only a hint.
static PACE: Pace = Pace::new();

impl Pace {
    const fn new() -> Self {
        Pace {
            slow: Left(AtomicI32::new(0)),
            wait: AtomicU64::new(0),
            very_slow_until: AtomicU64::new(0),
        }
    }

    /// Note how long a read of so many bytes took.
    fn note(&self, took: Duration, bytes: u64, is_far: bool) {
        if took > SLOW + Duration::from_nanos(bytes / 2) {
            self.slow.begin();
        } else {
            self.slow.count();
        }
        if !is_far && bytes > SHORT {
            return;
        }
        let mut wait = took.saturating_sub(Duration::from_nanos(bytes.saturating_mul(2)));
        if !is_far {
            wait = wait.min(MOST_WAIT_NEARBY);
        }
        let wait = if wait < NO_WAIT { 0 } else { wait.as_nanos() as u64 };
        let before = self.wait.load(Ordering::Relaxed);
        if before > 0 || wait > 0 {
            let average = before - before.div_ceil(LAST) + wait / LAST;
            self.wait.store(average, Ordering::Relaxed);
            if average > VERY_SLOW.as_nanos() as u64 {
                self.expect_very_slow();
            }
        }
    }

    fn expect_very_slow(&self) {
        self.very_slow_until.store(now() + WHILE, Ordering::Relaxed);
    }

    fn is_slow(&self) -> bool {
        self.slow.is_some() || self.is_very_slow()
    }

    /// Whether one of the last reads was, which may have been an accident.
    fn may_be_very_slow(&self) -> bool {
        self.wait.load(Ordering::Relaxed) > VERY_SLOW.as_nanos() as u64 / LAST || self.is_very_slow()
    }

    fn is_very_slow(&self) -> bool {
        let until = self.very_slow_until.load(Ordering::Relaxed);
        until > 0 && now() < until
    }
}

/// Whether somebody had to wait for a file lately. Then it is worth to ask for what comes next, with [`Source::prepare`]
/// or [`Soon`].
pub fn is_slow() -> bool {
    PACE.is_slow()
}

/// Whether that took so long that many threads should wait at the same time, and that a megabyte would hardly have taken
/// longer than a few bytes.
pub fn is_very_slow() -> bool {
    PACE.is_very_slow()
}

/// Whether at least one of the last reads took that long. It may have been an accident, so this is for work that costs
/// little: to ask for a few hundred small files before the first one of them is read, for example.
pub fn may_be_very_slow() -> bool {
    PACE.may_be_very_slow()
}

/// Go on for two seconds as if reads were very slow. Tests need this on a quick disk, to come to code for others.
pub fn expect_very_slow() {
    PACE.expect_very_slow();
}

/// Read so many `bytes`, and note if that takes longer than to copy them from the memory of the system.
pub fn timed<T>(bytes: u64, read: impl FnOnce() -> Result<T>) -> Result<T> {
    timed_from(true, bytes, read)
}

fn timed_from<T>(is_far: bool, bytes: u64, read: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let done = read()?;
    PACE.note(start.elapsed(), bytes, is_far);
    Ok(done)
}

/// Fill `out` with the bytes of a source from `at` on, and note how long that takes.
pub fn read_at(source: &dyn Source, out: &mut [u8], at: u64) -> Result<()> {
    timed_from(source.is_far(), out.len() as u64, || source.read_at(out, at))
}

/// A source whose reads are all [`timed`].
pub struct Timed<S>(pub S);

impl<S: Source> Source for Timed<S> {
    fn size(&self) -> u64 {
        self.0.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        timed_from(self.0.is_far(), out.len() as u64, || self.0.read_at(out, at))
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.0.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        self.0.prepare(range);
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        self.0.begin(ranges);
    }

    fn version(&self) -> Option<Version> {
        self.0.version()
    }

    fn is_far(&self) -> bool {
        self.0.is_far()
    }

    fn whole(&self) -> Option<Shared> {
        self.0.whole()
    }
}

/// Calls `work` with every number below `n`, on more threads for as long as calls take a while, because all that they do
/// is to wait for the source. The answers are in order, and an error is the one of the first call that failed.
pub fn wait_for_all<T: Send>(n: usize, work: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let crew = Crew {
        n,
        work,
        next: AtomicUsize::new(0),
        count: AtomicUsize::new(1),
        failed: AtomicBool::new(false),
        noted: AtomicBool::new(false),
        answers: Mutex::default(),
    };
    thread::scope(|scope| crew.work(scope));
    if crew.noted.load(Ordering::Relaxed) {
        steady::note();
    }
    let mut answers = crew.answers.into_inner().unwrap_or_else(PoisonError::into_inner);
    answers.sort_unstable_by_key(|answer| answer.0);
    answers.into_iter().map(|(_, answer)| answer).collect()
}

/// Threads that share the calls of [`wait_for_all`].
///
/// A container often has a small share of a machine with many processors. There, threads that ask for what is known already
/// get in each other's way, and use up this share within milliseconds. Then the system stops all of them for a while. So
/// everybody who waited calls for help, the more the longer it took, and those who did not wait for a few times leave.
struct Crew<T, F> {
    n: usize,
    work: F,
    next: AtomicUsize,
    /// How many threads there are.
    count: AtomicUsize,
    failed: AtomicBool,
    /// Whether a thread has said that a file has changed. That counts for the one that waits for all answers.
    noted: AtomicBool,
    answers: Mutex<Vec<(usize, Result<T>)>>,
}

impl<T: Send, F: Fn(usize) -> Result<T> + Sync> Crew<T, F> {
    fn work<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        let (mut answers, mut quick) = (Vec::new(), 0);
        while quick < FEW || !self.leave() {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n || self.failed.load(Ordering::Relaxed) {
                break;
            }
            let (start, before) = (Instant::now(), busy());
            let answer = (self.work)(i);
            // Threads that get in each other's way are busy, and more of them would make it worse.
            let wait = start.elapsed().saturating_sub(busy().saturating_sub(before));
            self.failed.fetch_or(answer.is_err(), Ordering::Relaxed);
            answers.push((i, answer));
            let waits = (wait.as_nanos() / QUICK.as_nanos()) as usize;
            quick = if waits == 0 { quick + 1 } else { 0 };
            for _ in 0..waits.min(self.n.saturating_sub(i + 1)) {
                if self.count.fetch_add(1, Ordering::Relaxed) >= MOST_WAITING {
                    self.count.fetch_sub(1, Ordering::Relaxed);
                    break;
                }
                // Without more threads, there are fewer answers at the same time.
                if thread::Builder::new().spawn_scoped(scope, || self.work(scope)).is_err() {
                    self.count.fetch_sub(1, Ordering::Relaxed);
                    break;
                }
            }
        }
        if steady::take_note() {
            self.noted.store(true, Ordering::Relaxed);
        }
        self.answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .append(&mut answers);
    }

    /// Whether this thread can go, because it is not the last one.
    fn leave(&self) -> bool {
        let is_last = self.count.fetch_sub(1, Ordering::Relaxed) == 1;
        if is_last {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
        !is_last
    }
}

/// Calls `work` for ranges, which come in order. Those that are close together become one.
pub struct Together<F: FnMut(Range<u64>)> {
    range: Range<u64>,
    work: F,
}

impl<F: FnMut(Range<u64>)> Together<F> {
    pub fn new(work: F) -> Self {
        Together { range: 0..0, work }
    }

    pub fn add(&mut self, range: Range<u64>) {
        if range.start >= self.range.start && range.start <= self.range.end.saturating_add(GAP) {
            if self.range.is_empty() {
                self.range.start = range.start;
            }
            self.range.end = self.range.end.max(range.end);
        } else {
            self.finish();
            self.range = range;
        }
    }

    /// There are no more ranges.
    pub fn finish(&mut self) {
        let range = std::mem::take(&mut self.range);
        if !range.is_empty() {
            (self.work)(range);
        }
    }
}

/// Calls its last argument with the ranges of a piece.
pub type Ranges<'a> = dyn Fn(usize, &mut dyn FnMut(Range<u64>)) + Sync + 'a;

/// How to ask for pieces.
enum Ask<'a> {
    /// They are ranges of a source, and close ones become one question.
    Ranges(&'a dyn Source, &'a Ranges<'a>),
    /// Each is a question for itself, by its number.
    Each(&'a (dyn Fn(usize) + Sync)),
}

/// Pieces that threads read one after the other. While reads are slow, they also ask for the next ones.
pub struct Soon<'a> {
    ask: Ask<'a>,
    count: usize,
    /// How many are asked for ahead of time, and by one thread at once.
    ahead: usize,
    turn: usize,
    /// Whether it is worth to ask in any case, and now.
    needed: (bool, fn() -> bool),
    /// The first piece that nobody has asked for.
    next: Lock<usize>,
}

impl<'a> Soon<'a> {
    /// Pieces of a source. All `count` of them together have about so many bytes.
    pub fn new(source: &'a dyn Source, count: usize, bytes: u64, ranges: &'a Ranges<'a>) -> Self {
        Self::when((false, is_slow), Ask::Ranges(source, ranges), count, bytes)
    }

    /// The same for pieces that somebody only copies, without other work between them. The system itself reads ahead
    /// in long ones. On a quick disk, bytes that come long before they are needed only leave the caches again, and one
    /// with a limit does not become quicker by questions.
    pub fn of_copies(source: &'a dyn Source, count: usize, bytes: u64, ranges: &'a Ranges<'a>) -> Self {
        let is_long = bytes / count.max(1) as u64 >= LONG;
        // If there is a doubt about a network, the questions come before the first piece. Later, Linux forgets those about
        // folders that are programs (FUSE).
        let needed: (bool, fn() -> bool) = if is_long {
            (source.is_far() && PACE.may_be_very_slow(), is_very_slow)
        } else {
            (false, is_slow)
        };
        Self::when(needed, Ask::Ranges(source, ranges), count, bytes)
    }

    /// Pieces that can be anywhere, for example each in a file of its own. `ask` gets the number of a piece, and should
    /// not wait for it.
    pub fn of_each(count: usize, bytes: u64, ask: &'a (dyn Fn(usize) + Sync)) -> Self {
        Self::when((false, is_slow), Ask::Each(ask), count, bytes)
    }

    fn when(needed: (bool, fn() -> bool), ask: Ask<'a>, count: usize, bytes: u64) -> Self {
        let mean = (bytes / count.max(1) as u64).max(1);
        Soon {
            ask,
            count,
            ahead: ((WINDOW / mean) as usize).clamp(1, MOST_PIECES),
            turn: (TURN / mean).clamp(1, MOST_IN_TURN) as usize,
            needed,
            next: Lock::default(),
        }
    }

    /// Who is about to read this piece asks for it, because even one read of a long piece can become many short ones, and
    /// for others that come after it.
    pub fn ask(&self, piece: usize) {
        while self.needed.0 || (self.needed.1)() {
            let mine = {
                let mut next = self.next.lock();
                let start = (*next).max(piece);
                let end = self.count.min(piece + 1 + self.ahead);
                // Not one by one, whenever the window moves on by one piece.
                if start >= end || start > piece && end < self.count && end - start < self.turn {
                    return;
                }
                *next = end.min(start + self.turn);
                start..*next
            };
            match self.ask {
                Ask::Each(ask) => mine.for_each(ask),
                Ask::Ranges(source, ranges) => {
                    let mut together = Together::new(|range| source.prepare(range));
                    for piece in mine {
                        ranges(piece, &mut |range| together.add(range));
                    }
                    together.finish();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, pool};

    /// Remembers what it was asked for.
    #[derive(Default)]
    struct Questions(Mutex<Vec<Range<u64>>>);

    impl Source for Questions {
        fn size(&self) -> u64 {
            1 << 40
        }

        fn read_at(&self, _out: &mut [u8], _at: u64) -> Result<()> {
            Ok(())
        }

        fn prepare(&self, range: Range<u64>) {
            self.0.lock().unwrap().push(range);
        }
    }

    #[test]
    fn one_slow_read_is_an_accident() {
        let pace = Pace::new();
        let note = |took, times| (0..times).for_each(|_| pace.note(took, 0, true));
        let quick = SLOW / 2;
        note(quick, 10);
        assert!(!pace.is_slow());
        for took in [SLOW * 2, VERY_SLOW * 5] {
            note(took, 1);
            assert!(pace.is_slow() && !pace.is_very_slow());
            assert_eq!(pace.may_be_very_slow(), took > VERY_SLOW);
            note(quick, AFTER - 1);
            assert!(pace.is_slow());
            note(quick, 1);
            assert!(!pace.is_slow() && !pace.may_be_very_slow());
        }
        // What the shared storage of a cluster takes is enough at once.
        note(VERY_SLOW * 13, 1);
        assert!(pace.is_very_slow());
        note(quick, 10 * AFTER);
        assert!(pace.is_slow() && pace.is_very_slow() && pace.wait.load(Ordering::Relaxed) == 0);
        // Less than that is enough after a few reads.
        let pace = Pace::new();
        let reads = (1..100).find(|_| {
            pace.note(VERY_SLOW * 2, 0, true);
            pace.is_very_slow()
        });
        assert!((2..=8).contains(&reads.unwrap()), "{reads:?}");
        // A disk that reads 800 MB in a second, with a hiccup now and then.
        let pace = Pace::new();
        for i in 0..100 {
            pace.note(
                Duration::from_micros(if i % 30 == 0 { 9_000 } else { 2_500 }),
                2 << 20,
                true,
            );
            assert!(pace.is_slow() && !pace.is_very_slow());
        }
    }

    #[test]
    fn a_disk_nearby_has_to_be_slow_again_and_again() {
        // It gives out some megabytes at a time, so that even a short read can come late.
        let pace = Pace::new();
        for _ in 0..5 {
            pace.note(Duration::from_millis(18), 1 << 20, false);
            pace.note(Duration::from_millis(15), 4096, false);
            assert!(pace.is_slow() && !pace.is_very_slow());
            (0..20).for_each(|_| pace.note(Duration::from_micros(150), 4096, false));
        }
        // One with moving parts.
        let pace = Pace::new();
        let slow = [(); 3].map(|()| {
            pace.note(Duration::from_millis(9), 4096, false);
            pace.is_very_slow()
        });
        assert_eq!(slow, [false, false, true]);
    }

    #[test]
    fn answers_are_in_order_and_the_first_error_counts() {
        assert_eq!(wait_for_all(1000, Ok).unwrap(), (0..1000).collect::<Vec<_>>());
        // All but the first 7 calls wait for each other, which only many threads can do. One of those took long enough
        // to call for them. Each takes long enough after that as well, so that nobody leaves.
        let many = std::sync::Barrier::new(MOST_WAITING);
        let wait = |i| {
            match i {
                6 => thread::sleep(MOST_WAITING as u32 * QUICK),
                7.. => {
                    many.wait();
                    thread::sleep(QUICK);
                }
                _ => {}
            }
            Ok(i)
        };
        let n = 7 + 5 * MOST_WAITING;
        assert_eq!(wait_for_all(n, wait).unwrap(), (0..n).collect::<Vec<_>>());
        assert!(wait_for_all(0, Ok).unwrap().is_empty());
        let failed = wait_for_all(1000, |i| match i % 100 {
            7 => Err(Error::File(i.to_string())),
            _ => Ok(i),
        });
        assert!(failed.unwrap_err().to_string().contains('7'));
    }

    #[test]
    fn threads_that_do_not_wait_leave() {
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let done = wait_for_all(20_000, |i| {
            let count = now.fetch_add(1, Ordering::Relaxed) + 1;
            match i {
                0 => thread::sleep(MOST_WAITING as u32 * QUICK),
                10_000.. => drop(most.fetch_max(count, Ordering::Relaxed)),
                _ => {}
            }
            now.fetch_sub(1, Ordering::Relaxed);
            Ok(())
        });
        assert_eq!(done.unwrap().len(), 20_000);
        let most = most.into_inner();
        assert!(most < MOST_WAITING / 2, "{most} threads at the end");
    }

    #[test]
    fn close_ranges_become_one() {
        let mut found = Vec::new();
        let mut together = Together::new(|range| found.push(range));
        for range in [
            0..0,
            5..10,
            10..20,
            7..9,
            1000..1001,
            1 << 30..(1 << 30) + 1,
            3..4,
            1 << 30..1 << 31,
        ] {
            together.add(range);
        }
        together.finish();
        assert_eq!(found, [5..1001, 1 << 30..(1 << 30) + 1, 3..4, 1 << 30..1 << 31]);
    }

    #[test]
    fn pieces_are_asked_for_once_and_not_too_early() {
        const PIECE: u64 = 4 << 20;
        const COUNT: usize = 100;
        let bytes = PIECE * COUNT as u64;
        expect_very_slow();

        // One after the other, with gaps between them that are too long for one question.
        let place = |piece: usize| {
            let start = 2 * PIECE * piece as u64;
            start..start + PIECE
        };
        let ranges = |piece: usize, add: &mut dyn FnMut(Range<u64>)| add(place(piece));
        let source = Timed(Questions::default());
        let soon = Soon::new(&source, COUNT, bytes, &ranges);
        for piece in 0..COUNT {
            soon.ask(piece);
            let asked = source.0.0.lock().unwrap();
            let last = asked.last().unwrap().end;
            assert!(last >= place(piece).end && last <= place(piece).end + 2 * WINDOW);
        }
        let asked = source.0.0.into_inner().unwrap();
        let expected = (0..COUNT).map(|piece| place(piece).start);
        assert!(asked.iter().map(|range| range.start).eq(expected));
        assert!(asked.iter().all(|range| range.end == range.start + PIECE));

        // Each for itself, by several threads.
        let asked: Vec<_> = (0..COUNT).map(|_| AtomicUsize::new(0)).collect();
        let ask = |piece: usize| {
            asked[piece].fetch_add(1, Ordering::Relaxed);
        };
        let soon = Soon::of_each(COUNT, bytes, &ask);
        pool::run(COUNT, 4, |piece| soon.ask(piece));
        let asked: Vec<_> = asked.iter().map(|asked| asked.load(Ordering::Relaxed)).collect();
        assert!(
            asked.iter().all(|&asked| asked <= 1) && asked.iter().sum::<usize>() > COUNT - 10,
            "{asked:?}"
        );
    }
}
