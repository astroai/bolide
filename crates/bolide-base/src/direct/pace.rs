//! How quick disks are, and the system with their files, as far as this process has seen.

use std::collections::BTreeMap;
use std::ops::Range;
use std::time::{Duration, Instant};

use crate::lock::Lock;
use crate::memory;

/// What a disk has shown counts for so long. Then other processes may have left it, or come to it.
const WHILE: Duration = Duration::from_secs(60);
/// Any disk is slow at times. One that was too slow gets its next chance after this, and then after twice as long each
/// time.
const NEXT_CHANCE: Duration = Duration::from_secs(1);
/// A disk is quick if a byte costs a request no more nanoseconds than this. A processor takes about as long to get one
/// through the page cache, and does nothing else meanwhile.
const QUICK: f64 = 0.5;
/// So many bytes tell how long they take through the page cache.
pub const FIRST: u64 = 4 << 20;
/// So many bytes that come past it tell for how long threads have to wait for them.
pub const ENOUGH_TO_TELL: u64 = 8 << 20;
/// Bytes that would stay in the page cache only come past it if that costs less than this part of what it takes a
/// processor to bring them there. Otherwise those who come again would lose more than the first one gains.
const CHEAPER: f64 = 0.7;
/// A processor needs so many nanoseconds to copy a byte that the page cache has already.
const COPY: f64 = 0.08;
/// A thread that is busy for this part of the time does not wait for the disk.
const BUSY: f64 = 0.65;
/// So many requests are known.
const KNOWN: usize = 1 << 16;
/// Among those of a file, so many that begin before the end of a new one are compared with it.
const NEAREST: usize = 1 << 6;
/// A system that shows many pages at once needs half of this for a byte or less, and one that shows each alone twice as
/// much, which is as long as a copy takes on a good machine.
const SHOWN: f64 = 0.04;
/// To show larger pages takes less than this part of what it takes for the usual ones. Even the first larger ones need
/// only three quarters.
const SHOWN_LARGE: f64 = 0.85;
/// Files with fewer bytes than this always stay in memory.
const LARGE: u64 = 512 << 20;
/// Whoever reads fewer bytes than this gives hints for them.
pub const LONG: u64 = 8 << 20;
/// Reads without hints may take so many times as long as reads with them, and as long as so many bytes more, because
/// the system has to find out what comes next.
const AS_QUICK: f64 = 1.25;
const TO_BEGIN: u64 = 8 << 20;

/// What a disk has shown.
pub struct Disk {
    device: u64,
    /// For how long a byte that comes through the page cache keeps a processor busy.
    usual: Lock<Pace>,
    /// What one costs that comes past it, for each of [`Counts`].
    past: [Lock<Pace>; 2],
    writes: Lock<Option<Seen<Writes>>>,
    maps: Lock<Option<Seen<bool>>>,
    /// What a byte took that came through the page cache after a hint.
    hinted: Lock<Option<f64>>,
    alone: Lock<Option<Seen<bool>>>,
}

/// How to bring a long range to the page cache, when a disk has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reading {
    /// The system gets to know what comes next, and keeps it in pages of 4 KB.
    WithHints,
    /// One read begins after the other, and the system guesses what comes next. Newer ones keep the file in larger and
    /// larger pages then, and all who read it later need less time.
    Alone,
    /// The same, but nobody has seen yet whether it is as good as that.
    Try,
}

/// What a disk has shown when somebody wrote to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Writes {
    /// Whether it takes bytes quicker than the page cache does.
    pub is_quick: bool,
    /// Nanoseconds that a byte takes through the page cache.
    pub cost: f64,
}

/// What a request pays for its bytes.
#[derive(Clone, Copy, Debug)]
pub enum Counts {
    /// All of its time, because it hardly does more than to bring them to where they are wanted.
    All = 0,
    /// Only the time for which its threads wait. They do something with the bytes that takes as long on any way.
    Waits = 1,
}

/// Something that was seen, and until when that counts.
#[derive(Clone, Copy)]
struct Seen<T> {
    what: T,
    until: Instant,
    /// If it was not good, how long the next one counts that is not good either.
    next_chance: Duration,
}

impl<T: Copy> Seen<T> {
    fn last(seen: &Option<Seen<T>>) -> Option<T> {
        let seen = seen.filter(|seen| Instant::now() <= seen.until);
        seen.map(|seen| seen.what)
    }

    fn note(seen: &mut Option<Seen<T>>, what: T, is_good: bool) {
        let next_chance = seen.as_ref().map_or(NEXT_CHANCE, |seen| seen.next_chance);
        let (lasts, next_chance) = match is_good {
            true => (WHILE, NEXT_CHANCE),
            false => (next_chance, WHILE.min(next_chance * 2)),
        };
        *seen = Some(Seen {
            what,
            until: Instant::now() + lasts,
            next_chance,
        });
    }
}

/// Nanoseconds for a byte. They are known once enough bytes have shown them, of one request or of several. Every disk
/// is a little slower at times, so what was known before counts as much as what is new.
#[derive(Default)]
struct Pace {
    known: Option<Seen<f64>>,
    bytes: u64,
    nanoseconds: f64,
}

impl Pace {
    fn note(&mut self, bytes: u64, nanoseconds: f64, enough: u64, is_good: impl Fn(f64) -> bool) {
        self.bytes += bytes;
        self.nanoseconds += nanoseconds;
        if self.bytes >= enough {
            let new = self.nanoseconds / self.bytes as f64;
            let before = Seen::last(&self.known).filter(|before| before.is_finite());
            let pace = before.map_or(new, |before| (before + new) / 2.0);
            Seen::note(&mut self.known, pace, is_good(pace));
            (self.bytes, self.nanoseconds) = (0, 0.0);
        }
    }
}

static DISKS: Lock<Vec<&'static Disk>> = Lock::new(Vec::new());

impl Disk {
    /// The disk with this number, which the system gives to each.
    pub fn on(device: u64) -> &'static Disk {
        let mut disks = DISKS.lock();
        if let Some(disk) = disks.iter().find(|disk| disk.device == device) {
            return disk;
        }
        // There are never many of them.
        let disk = Box::leak(Box::new(Disk::new(device)));
        disks.push(disk);
        disk
    }

    fn new(device: u64) -> Disk {
        Disk {
            device,
            usual: Lock::default(),
            past: Default::default(),
            writes: Lock::default(),
            maps: Lock::default(),
            hinted: Lock::default(),
            alone: Lock::default(),
        }
    }

    /// A disk that nobody else has.
    #[cfg(test)]
    pub fn known(usual: Option<f64>, past: Option<f64>) -> &'static Disk {
        let disk = Box::leak(Box::new(Disk::new(0)));
        if let Some(usual) = usual {
            disk.usual.lock().note(1, usual, 1, |_| true);
        }
        if let Some(past) = past {
            disk.past.iter().for_each(|all| all.lock().note(1, past, 1, |_| true));
        }
        disk
    }

    /// As if nobody had read from it.
    #[cfg(test)]
    pub fn forget(&self) {
        *self.usual.lock() = Pace::default();
        self.past.iter().for_each(|past| *past.lock() = Pace::default());
    }

    /// For how many nanoseconds a byte that comes through the page cache keeps a processor busy, if this process has
    /// seen that lately.
    pub fn usual(&self) -> Option<f64> {
        Seen::last(&self.usual.lock().known)
    }

    /// It took a thread so long to get so many bytes through the page cache. For a part of this time it was busy, and
    /// for another one it waited until the disk began to answer. That says nothing about how quickly bytes come.
    pub fn note_usual(&self, bytes: u64, took: Duration, busy: Duration, to_answer: Duration) {
        let is_busy = busy >= took.saturating_sub(to_answer).mul_f64(BUSY);
        *self.hinted.lock() = Some(took.as_nanos() as f64 / bytes.max(1) as f64);
        self.usual
            .lock()
            .note(bytes, busy.as_nanos() as f64, FIRST, |_| is_busy);
        if !is_busy {
            // It has waited for the disk, and that takes as long on any way. Both of these count for equally long.
            Seen::note(&mut self.past[Counts::All as usize].lock().known, f64::INFINITY, false);
        }
    }

    /// How many nanoseconds a byte costs a request that comes past the page cache, if this process has seen that
    /// lately.
    pub fn past(&self, counts: Counts) -> Option<f64> {
        Seen::last(&self.past[counts as usize].lock().known)
    }

    /// So many bytes came past the page cache, and all of them together cost a request so many nanoseconds. For each
    /// one,
    /// `limit` is as much as they may.
    pub fn note_past(&self, counts: Counts, bytes: u64, cost: f64, limit: f64) {
        let is_good = |past| past <= limit;
        self.past[counts as usize]
            .lock()
            .note(bytes, cost, ENOUGH_TO_TELL, is_good);
    }

    /// So much a byte may cost a request with some threads, or it is better for it to go through the page cache.
    ///
    /// If it `stays` there, that is clearly less than what it takes a processor to bring it there and to copy it.
    pub fn limit(&self, stays: bool, counts: Counts, threads: usize) -> f64 {
        let Some(usual) = self.usual().filter(|_| stays) else {
            return QUICK;
        };
        let usual = match counts {
            // For a file that nobody has read, the system's page cache takes hardly less time with more threads.
            Counts::All => usual,
            // Each thread would do its part.
            Counts::Waits => usual / threads as f64,
        };
        QUICK.min(usual * CHEAPER)
    }

    /// Whether bytes that have come past the page cache so many times should go through it now, for a request with some
    /// threads.
    ///
    /// Nobody knows whether somebody comes once more. But when all of them together have lost as much time as it takes
    /// to bring the bytes to the page cache, it is time to do that. That is never the case if threads have so much to
    /// do with the bytes that they do not wait for the disk.
    pub fn is_often(&self, times: u32, counts: Counts, threads: usize) -> bool {
        let (Some(usual), Some(past)) = (self.usual(), self.past(counts)) else {
            return false;
        };
        let (there, usual) = match counts {
            Counts::All => (COPY / threads as f64, usual),
            // Each thread would do its part, as for the limit.
            Counts::Waits => (0.0, usual / threads as f64),
        };
        (past - there) * f64::from(times) >= usual
    }

    /// How to read so many bytes through the page cache, which does not have them.
    pub fn reading(&self, bytes: u64) -> Reading {
        match Seen::last(&self.alone.lock()) {
            _ if bytes < LONG => Reading::WithHints,
            Some(true) => Reading::Alone,
            Some(false) => Reading::WithHints,
            None => Reading::Try,
        }
    }

    /// Whether somebody has found out how it reads without hints, however long ago that was.
    #[cfg(test)]
    pub fn has_tried(&self) -> bool {
        self.alone.lock().is_some()
    }

    /// Whether this is as quick as with hints, if so many bytes took so long without any.
    pub fn is_as_quick(&self, bytes: u64, took: Duration) -> bool {
        let hinted = self.hinted.lock().unwrap_or(f64::INFINITY);
        took.as_nanos() as f64 <= hinted * AS_QUICK * (bytes + TO_BEGIN) as f64
    }

    /// A file came without hints. `shown` says how many nanoseconds the system needs afterwards to show each byte that
    /// has come after a hint, and each one that has come without.
    pub fn note_alone(&self, is_as_quick: bool, shown: impl FnOnce() -> Option<[f64; 2]>) {
        let is_better = is_as_quick && shown().is_some_and(|[hinted, alone]| alone < hinted * SHOWN_LARGE);
        Seen::note(&mut self.alone.lock(), is_better, is_better);
    }

    /// What this process has seen lately when it wrote to the disk.
    pub fn writes(&self) -> Option<Writes> {
        Seen::last(&self.writes.lock())
    }

    pub fn note_writes(&self, writes: Writes) {
        Seen::note(&mut self.writes.lock(), writes, writes.is_quick);
    }

    /// Whether the system shows a page of the disk's files in less time than it takes to copy it, if this process has
    /// seen that lately.
    pub fn shows_quickly(&self) -> Option<bool> {
        Seen::last(&self.maps.lock())
    }

    /// It took so many nanoseconds to show each byte that the page cache has.
    pub fn note_shown(&self, each: f64) -> bool {
        let is_quick = each <= SHOWN;
        Seen::note(&mut self.maps.lock(), is_quick, is_quick);
        is_quick
    }
}

/// The number of a disk, and the one of a file there.
pub type Id = [u64; 2];

/// What this process has read with large requests that the page cache could not answer.
#[derive(Default)]
struct Stream {
    /// So many bytes, without those that came again soon enough.
    bytes: u64,
    /// All requests that can still come again soon enough, by the file and the start of their ranges.
    requests: BTreeMap<(Id, u64), Request>,
}

struct Request {
    end: u64,
    /// How many bytes there were with it and before.
    bytes: u64,
    /// How often it has come.
    times: u32,
}

static STREAM: Lock<Stream> = Lock::new(Stream::EMPTY);

impl Stream {
    const EMPTY: Stream = Stream {
        bytes: 0,
        requests: BTreeMap::new(),
    };

    /// See [`will_stay`].
    fn note(&mut self, file: Id, bytes: &Range<u64>, is_huge: impl Fn(u64) -> bool) -> Option<u32> {
        let length = bytes.end - bytes.start;
        // Whoever cuts something out of an image at random places never wants quite the same.
        let is_same = |start: u64, request: &Request| {
            let in_common = request.end.min(bytes.end).saturating_sub(start.max(bytes.start));
            in_common >= length / 4 * 3
        };
        let mut before = self.requests.range((file, 0)..=(file, bytes.end)).rev().take(NEAREST);
        let before = before.find(|((_, start), request)| is_same(*start, request));
        let before = before.map(|(place, _)| *place);
        let (range, others, times) = match before.and_then(|place| Some((place.1, self.requests.remove(&place)?))) {
            Some((start, request)) => (
                start.min(bytes.start)..request.end.max(bytes.end),
                self.bytes - request.bytes,
                request.times,
            ),
            None => {
                self.bytes = self.bytes.saturating_add(length);
                (bytes.clone(), self.bytes, 0)
            }
        };
        let stays = !is_huge(others);
        if !stays && before.is_some() {
            // By now it is like something new.
            self.bytes = self.bytes.saturating_add(length);
        }
        if self.requests.len() >= KNOWN {
            let all = self.bytes;
            self.requests.retain(|_, request| !is_huge(all - request.bytes));
            if self.requests.len() >= KNOWN {
                self.requests.clear();
            }
        }
        let request = Request {
            end: range.end,
            bytes: self.bytes,
            times: times.saturating_add(1),
        };
        self.requests.insert((file, range.start), request);
        stays.then_some(times)
    }
}

/// Whether the page cache would still have these bytes when somebody wants them again, as far as this process can tell,
/// and how often somebody has wanted most of them already. Now somebody is about to read them.
///
/// Whoever wants the same again after less than the memory can hold will do so once more. Nobody knows that when bytes
/// come for the first time. But whoever has read through more than that is likely to go on like this.
pub fn will_stay(file: Id, bytes: &Range<u64>) -> Option<u32> {
    STREAM.lock().note(file, bytes, is_huge)
}

/// Forget what this process has read.
pub fn forget() {
    *STREAM.lock() = Stream::EMPTY;
}

/// Let this process have read through more than any memory can hold. Tests need this to come past the page cache with
/// small files.
#[doc(hidden)]
pub fn read_through_everything() {
    STREAM.lock().bytes = u64::MAX;
}

/// Whether so many bytes would hardly stay in memory.
pub fn is_huge(bytes: u64) -> bool {
    bytes >= LARGE && bytes > memory::roughly_available() / 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_has_to_cost_less_than_it_does_through_the_page_cache() {
        use Counts::{All, Waits};
        let ms = Duration::from_millis;
        let is_about = |a: f64, b: f64| (a - b).abs() < 1e-3;
        let disk = Disk::known(None, None);
        assert_eq!((disk.usual(), disk.past(All), disk.past(Waits)), (None, None, None));
        assert_eq!((disk.limit(true, All, 1), disk.limit(false, Waits, 1)), (QUICK, QUICK));
        disk.note_usual(100_000_000, ms(40), ms(30), ms(0));
        assert_eq!((disk.usual(), disk.past(All)), (Some(0.3), None));
        assert!([1, 2, 8].iter().all(|&n| is_about(disk.limit(true, All, n), 0.21)));
        assert!(
            [1, 2, 8]
                .iter()
                .all(|&n| is_about(disk.limit(true, Waits, n), 0.21 / n as f64))
        );
        assert!([1, 2, 8].iter().all(|&n| disk.limit(false, Waits, n) == QUICK));
        // Several requests together can have enough bytes to tell.
        let some = ENOUGH_TO_TELL / 4 * 3;
        disk.note_past(All, some, 0.1 * some as f64, 0.2);
        assert_eq!(disk.past(All), None);
        disk.note_past(All, some, 0.3 * some as f64, 0.2);
        assert!(disk.past(All).is_some_and(|past| is_about(past, 0.2)));
        // One that is slower does not change much.
        disk.note_past(All, 2 * some, 0.3 * 2.0 * some as f64, 0.2);
        assert!(disk.past(All).is_some_and(|past| is_about(past, 0.25)));
        assert_eq!(disk.past(Waits), None);
        // A processor that takes so long does not make a slow disk quicker.
        disk.note_usual(FIRST, ms(1000), ms(1000), ms(0));
        assert_eq!([All, Waits].map(|counts| disk.limit(true, counts, 2)), [QUICK; 2]);
        // It took the disk a while to answer, but then the bytes came quickly.
        disk.note_usual(FIRST, ms(1000), ms(600), ms(100));
        assert!(disk.past(All).is_some_and(f64::is_finite));
        // This thread has waited for the disk. Whoever goes past the page cache would do so, too, unless there is
        // something else to do meanwhile.
        disk.note_usual(FIRST, ms(1000), ms(600), ms(50));
        assert_eq!((disk.past(All), disk.past(Waits)), (Some(f64::INFINITY), None));
        // Only a request that measures says how long it takes now.
        disk.note_past(All, 2 * some, 0.1 * 2.0 * some as f64, 0.2);
        assert!(disk.past(All).is_some_and(|past| is_about(past, 0.1)));
        assert!(!is_huge(1 << 20) && is_huge(u64::MAX));
    }

    #[test]
    fn what_comes_often_should_be_in_the_page_cache() {
        use Counts::{All, Waits};
        let disk = Disk::known(None, None);
        assert!(!disk.is_often(1000, All, 1));
        disk.note_usual(
            100_000_000,
            Duration::from_millis(40),
            Duration::from_millis(40),
            Duration::ZERO,
        );
        let first = |counts, threads| (0..1000).find(|&times| disk.is_often(times, counts, threads));
        // More threads would take the bytes from the page cache in less time.
        disk.note_past(All, 100_000_000, 0.17 * 1e8, 1.0);
        assert_eq!([1, 2, 8].map(|threads| first(All, threads)), [5, 4, 3].map(Some));
        assert_eq!(first(Waits, 1), None);
        disk.note_past(Waits, 100_000_000, 0.05 * 1e8, 1.0);
        assert_eq!([1, 2].map(|threads| first(Waits, threads)), [8, 4].map(Some));
        // Nobody has waited.
        disk.past[Waits as usize].lock().known = None;
        disk.note_past(Waits, 100_000_000, 0.0, 1.0);
        assert_eq!(first(Waits, 1), None);
    }

    #[test]
    fn what_comes_again_soon_enough_stays() {
        let mut stream = Stream::EMPTY;
        let is_huge = |bytes| bytes > 1000;
        let mut note = |file, bytes: Range<u64>| stream.note([0, file], &bytes, is_huge);
        // Up to so many bytes, everything can come again.
        assert_eq!(
            [note(1, 0..400), note(2, 0..600), note(3, 0..1)],
            [Some(0), Some(0), None]
        );
        // This did, or nearly the same, and some others as well.
        assert_eq!(
            [note(1, 0..400), note(1, 100..300), note(1, 80..410)],
            [1, 2, 3].map(Some)
        );
        assert_eq!([note(3, 0..1), note(1, 0..410)], [Some(1), Some(4)]);
        // Only half of it is the same.
        assert_eq!(note(1, 200..620), None);
        // Something else in the same file came between two that are the same.
        assert_eq!(
            [note(4, 5000..5300), note(4, 0..200), note(4, 5000..5300)],
            [None, None, Some(1)]
        );
        // These have come between the two times when somebody wanted the same.
        assert_eq!([note(5, 0..1001), note(3, 0..1), note(3, 0..1)], [None, None, Some(3)]);
    }

    #[test]
    fn requests_are_known_as_long_as_they_can_come_again_soon_enough() {
        let mut stream = Stream::EMPTY;
        let is_huge = |bytes| bytes > KNOWN as u64 / 2;
        let mut note = |file| stream.note([0, file], &(0..1), is_huge);
        for file in 0..KNOWN as u64 {
            assert_eq!(note(file).is_some(), file < KNOWN as u64 / 2);
        }
        // Now there is no room for one more, so the older half goes.
        assert_eq!(
            [note(KNOWN as u64), note(KNOWN as u64 - 9), note(9)],
            [None, Some(1), None]
        );
        assert!((KNOWN / 2..KNOWN / 2 + 9).contains(&stream.requests.len()));
    }

    #[test]
    fn a_disk_that_was_slow_gets_another_chance() {
        let disk = Disk::known(None, None);
        let note = |is_quick| {
            disk.note_writes(Writes { is_quick, cost: 0.5 });
            let seen = disk.writes.lock().unwrap();
            (seen.until - Instant::now()).as_secs_f64().ceil() as u64
        };
        assert_eq!([false, false, false, true, false].map(note), [1, 2, 4, 60, 1]);
        assert_eq!((0..9).map(|_| note(false)).max(), Some(60));
        assert!(!disk.writes().unwrap().is_quick);
        assert_eq!(disk.shows_quickly(), None);
        assert!(disk.note_shown(0.02) && disk.shows_quickly() == Some(true));
        assert!(!disk.note_shown(0.08) && disk.shows_quickly() == Some(false));
    }

    #[test]
    fn hints_are_for_disks_and_systems_that_need_them() {
        let disk = Disk::known(None, None);
        let ms = Duration::from_millis;
        assert_eq!(
            [LONG - 1, LONG].map(|bytes| disk.reading(bytes)),
            [Reading::WithHints, Reading::Try]
        );
        // Nobody has seen how long it takes with hints.
        assert!(disk.is_as_quick(1, ms(1000)));
        disk.note_usual(4 << 20, ms(4), ms(1), ms(1));
        // The first bytes may take longer.
        assert_eq!([11, 16].map(|took| disk.is_as_quick(4 << 20, ms(took))), [true, false]);
        assert_eq!([80, 95].map(|took| disk.is_as_quick(64 << 20, ms(took))), [true, false]);
        let read = |is_as_quick, shown| {
            disk.note_alone(is_as_quick, || shown);
            [LONG - 1, LONG].map(|bytes| disk.reading(bytes))
        };
        let (hints, alone) = ([Reading::WithHints; 2], [Reading::WithHints, Reading::Alone]);
        assert_eq!(read(true, Some([0.02, 0.012])), alone);
        // Somebody who reads the file later gains nothing, or nobody knows.
        assert_eq!([read(true, Some([0.02, 0.019])), read(true, None)], [hints; 2]);
        assert_eq!(read(false, Some([0.02, 0.012])), hints);
    }
}
