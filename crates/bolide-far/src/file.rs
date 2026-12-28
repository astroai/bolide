//! One file that is far away, for readers that know nothing about servers.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::file::check;
use bolide_base::lock::Lock;
use bolide_base::slow::{WINDOW, timed};
use bolide_base::{Error, Result, Source};

use crate::coming::Coming;
use crate::{Asked, Far, GAP, Part, Store, Wanted};

/// Who reads less than this gets it with what is behind it, because a reader often goes through the head of a file in
/// small steps. A question about so many bytes takes hardly longer than one about a few.
const LEAST: u64 = 1 << 16;
/// So many bytes that somebody has read stay in memory. What was read first goes first.
const KEPT: u64 = 1 << 26;
/// So many bytes can be on their way, or here for somebody who has not read them yet. [`WINDOW`] says how many a reader
/// asks for ahead of time, and if the first ones were let go of before their turn, they would all come twice.
const AHEAD: u64 = 2 * WINDOW;
/// Who reads as much at once hardly comes back for it, so it does not stay.
const LONG: u64 = 1 << 22;

/// One file of a [`Store`], as a [`Source`].
///
/// [`prepare`](Source::prepare) and [`begin`](Source::begin) ask for bytes at once, and [`read_at`](Source::read_at)
/// waits for them. So a reader that says early what it needs waits for one round trip, and not for one with each read.
/// Those of `bolide_base::slow` do that by themselves once reads take long, as they do for a slow disk.
pub struct FarFile {
    far: Far,
    path: String,
    size: u64,
    here: Lock<Here>,
}

/// Answers that are here or on their way, by the place of their first byte. None of them lies within another one, so the
/// last one that begins before some place also ends last.
#[derive(Default)]
struct Here {
    parts: BTreeMap<u64, Known>,
    /// Those that somebody still wants to read, and those that have been read.
    ahead: Line,
    read: Line,
    /// How many numbers have been given out in the two lines.
    count: u64,
}

struct Known {
    coming: Arc<Coming>,
    /// How many bytes of it somebody still wants to read.
    left: u64,
    /// Its number in the line where it stands.
    number: u64,
}

/// The first bytes of answers, those that go first at the beginning, and how many bytes all of them have.
#[derive(Default)]
struct Line {
    starts: BTreeMap<u64, u64>,
    bytes: u64,
}

impl Known {
    fn size(&self) -> u64 {
        let range = self.coming.range();
        range.end - range.start
    }
}

impl Here {
    /// The answer that has these bytes. So many of them are read now, or so many more will be.
    fn find(&mut self, range: &Range<u64>, change: impl FnOnce(u64) -> u64) -> Option<Arc<Coming>> {
        loop {
            let (&start, known) = self.parts.range(..=range.start).next_back()?;
            if known.coming.range().end < range.end {
                return None;
            }
            if known.coming.is_of_use() {
                let known = self.take(start)?;
                let coming = known.coming.clone();
                self.put(known.coming, change(known.left));
                return Some(coming);
            }
            self.take(start);
        }
    }

    fn line(&mut self, left: u64) -> &mut Line {
        if left > 0 { &mut self.ahead } else { &mut self.read }
    }

    fn take(&mut self, start: u64) -> Option<Known> {
        let known = self.parts.remove(&start)?;
        let line = self.line(known.left);
        line.starts.remove(&known.number);
        line.bytes -= known.size();
        Some(known)
    }

    fn put(&mut self, coming: Arc<Coming>, left: u64) {
        self.count += 1;
        let (start, number) = (coming.range().start, self.count);
        let known = Known { coming, left, number };
        let line = self.line(left);
        line.starts.insert(number, start);
        line.bytes += known.size();
        self.parts.insert(start, known);
    }

    /// Keep an answer of which somebody wants to read so many bytes.
    fn keep(&mut self, coming: Arc<Coming>, mut left: u64, old: &mut Vec<Known>) {
        let range = coming.range();
        // Another thread may have been quicker.
        if self.find(&range, |before| before + left).is_none() {
            while let Some((&start, known)) = self.parts.range(range.start..).next()
                && known.coming.range().end <= range.end
                && let Some(known) = self.take(start)
            {
                left += known.left;
                old.push(known);
            }
            self.put(coming, left);
        }
    }

    /// What nobody needs any more, or what is too much. To give back its memory can take a while, so whoever gets it
    /// lets others go on before that.
    fn shrink(&mut self, old: &mut Vec<Known>) {
        while self.read.bytes > KEPT
            && let Some((_, &start)) = self.read.starts.first_key_value()
        {
            old.extend(self.take(start));
        }
        while self.ahead.bytes > AHEAD
            && let Some((_, &start)) = self.ahead.starts.first_key_value()
        {
            old.extend(self.take(start));
        }
    }
}

impl FarFile {
    /// The only file of a store. This asks how long it is.
    pub fn open(store: Arc<dyn Store>) -> Result<FarFile> {
        let size = store.size()?;
        Ok(FarFile::new(Far::new(store), "", size))
    }

    /// A file of so many bytes, with its path in the store.
    pub fn new(far: Far, path: impl Into<String>, size: u64) -> FarFile {
        FarFile {
            far,
            path: path.into(),
            size,
            here: Lock::default(),
        }
    }

    /// Ask for ranges of the file, and do not wait for any. This is for whoever knows what to do with each of them. The
    /// file keeps none.
    pub fn ask(&self, ranges: &[Range<u64>]) -> Result<Vec<Asked>> {
        let wanted = ranges.iter().map(|range| {
            check(range, self.size)?;
            Ok(Wanted {
                path: self.path.clone(),
                part: Part::Between(range.start, range.end),
            })
        });
        self.far.ask(&wanted.collect::<Result<Vec<_>>>()?)
    }

    /// Ask for those of the ranges that are not here, and keep what comes.
    fn bring(&self, ranges: &[Range<u64>]) {
        let (mut bytes, mut end) = (0, 0);
        let mut wanted: Vec<Range<u64>> = Vec::new();
        for range in ranges {
            let size = range.end.saturating_sub(range.start);
            if size == 0 || check(range, self.size).is_err() {
                continue;
            }
            if self.here.lock().find(range, |left| left + size).is_some() {
                continue;
            }
            // What lies between two parts can come with them.
            let between = range
                .start
                .checked_sub(end)
                .filter(|&between| end > 0 && between <= GAP);
            bytes += size + between.unwrap_or(0);
            if bytes > AHEAD {
                break;
            }
            end = range.end;
            wanted.push(range.clone());
        }
        if wanted.is_empty() {
            return;
        }
        // If this fails, so does the read, which then says why.
        let Ok(asked) = self.ask(&wanted) else { return };
        // Several of them can have the same answer, and it counts once.
        let mut answers: Vec<_> = asked
            .into_iter()
            .zip(wanted)
            .map(|(asked, range)| (asked.coming, range))
            .collect();
        answers.sort_by_key(|(coming, range)| (coming.range().start, Arc::as_ptr(coming), range.start));
        let mut old = Vec::new();
        for those in answers.chunk_by(|a, b| Arc::ptr_eq(&a.0, &b.0)) {
            let left = those.iter().map(|(_, range)| range.end - range.start).sum();
            let mut here = self.here.lock();
            here.keep(those[0].0.clone(), left, &mut old);
            here.shrink(&mut old);
        }
    }

    /// Let go of an answer that is no use, so that the next one who wants the same asks again.
    fn forget(&self, coming: &Arc<Coming>) {
        let mut here = self.here.lock();
        let start = coming.range().start;
        let is_same = here
            .parts
            .get(&start)
            .is_some_and(|known| Arc::ptr_eq(&known.coming, coming));
        let old = if is_same { here.take(start) } else { None };
        drop(here);
        drop(old);
    }

    /// What has these bytes, and maybe some around them.
    fn known(&self, range: &Range<u64>) -> Result<Arc<Coming>> {
        let size = range.end - range.start;
        let mut old = Vec::new();
        let found = {
            let mut here = self.here.lock();
            let found = here.find(range, |left| left.saturating_sub(size));
            here.shrink(&mut old);
            found
        };
        if let Some(coming) = found {
            return Ok(coming);
        }
        let end = range.end.max(range.start.saturating_add(LEAST).min(self.size));
        let asked = self.ask(&[range.start..end])?.pop();
        let coming = asked
            .ok_or_else(|| Error::Internal("a question has no answer".into()))?
            .coming;
        if end - range.start < LONG {
            let mut here = self.here.lock();
            here.keep(coming.clone(), 0, &mut old);
            here.shrink(&mut old);
        }
        Ok(coming)
    }
}

impl Source for FarFile {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let range = at..at.saturating_add(out.len() as u64);
        check(&range, self.size)?;
        if range.is_empty() {
            return Ok(());
        }
        timed(range.end - range.start, || {
            let coming = self.known(&range)?;
            let gone = || Err(Error::Missing("the server does not have this file any more".into()));
            let bytes = coming.wait().and_then(|bytes| bytes.map_or_else(gone, Ok));
            let bytes = bytes.inspect_err(|_| self.forget(&coming))?;
            out.copy_from_slice(&(*bytes).as_ref()[(at - coming.range().start) as usize..][..out.len()]);
            Ok(())
        })
    }

    fn prepare(&self, range: Range<u64>) {
        self.bring(&[range]);
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        self.bring(ranges);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::Server;

    fn read(file: &FarFile, range: Range<usize>) -> Result<Vec<u8>> {
        let mut out = vec![0; range.len()];
        file.read_at(&mut out, range.start as u64).map(|()| out)
    }

    /// So many bytes are here for somebody who will read them, and so many have been read. All of it has to be in order.
    fn in_memory(file: &FarFile) -> (u64, u64) {
        let here = file.here.lock();
        for (line, is_ahead) in [(&here.ahead, true), (&here.read, false)] {
            let those = here.parts.values().filter(|known| (known.left > 0) == is_ahead);
            assert_eq!(those.map(Known::size).sum::<u64>(), line.bytes);
            for (number, start) in &line.starts {
                assert_eq!(here.parts[start].number, *number);
            }
        }
        assert_eq!(here.parts.len(), here.ahead.starts.len() + here.read.starts.len());
        let ranges: Vec<_> = here.parts.values().map(|known| known.coming.range()).collect();
        assert!(
            ranges
                .windows(2)
                .all(|two| two[0].start < two[1].start && two[0].end < two[1].end)
        );
        (here.ahead.bytes, here.read.bytes)
    }

    #[test]
    fn small_steps_take_few_questions() {
        let server = Server::new(300_000);
        let file = FarFile::open(server.clone()).unwrap();
        assert_eq!(file.size(), 300_000);
        for start in (0..300_000).step_by(1000) {
            assert_eq!(
                read(&file, start..start + 1000).unwrap(),
                server.bytes[start..start + 1000]
            );
        }
        assert_eq!(server.questions(), 5, "one for 64 KB each");
        assert_eq!(read(&file, 299_999..300_000).unwrap(), server.bytes[299_999..]);
        assert!(read(&file, 7..7).unwrap().is_empty());
        assert_eq!(server.questions(), 0);
        for range in [299_999..300_001, 400_000..400_001] {
            assert!(read(&file, range).unwrap_err().to_string().contains("is it complete?"));
        }
    }

    #[test]
    fn what_was_prepared_is_here() {
        let server = Server::new(10_000_000);
        let file = FarFile::open(server.clone()).unwrap();
        file.begin(&[0..100, 1000..200_000, 5_000_000..9_000_000]);
        assert_eq!(server.questions(), 2, "the first two are close to each other");
        file.prepare(9_500_000..9_600_000);
        file.prepare(9_500_100..9_500_200);
        file.prepare(9_999_999..10_000_001);
        assert_eq!(server.questions(), 1);
        for range in [
            0..100,
            1500..2000,
            1000..200_000,
            5_000_000..9_000_000,
            9_500_000..9_500_001,
        ] {
            assert_eq!(read(&file, range.clone()).unwrap(), server.bytes[range]);
        }
        assert_eq!(server.questions(), 0);
        // A long read does not stay.
        for _ in 0..2 {
            assert_eq!(read(&file, 0..9_999_999).unwrap(), server.bytes[..9_999_999]);
            assert_eq!(server.questions(), 1);
        }
    }

    #[test]
    fn only_so_much_stays_in_memory() {
        let server = Server::new(200 << 20);
        let file = FarFile::open(server.clone()).unwrap();
        let here = |file: &FarFile| {
            let (ahead, read) = in_memory(file);
            (ahead >> 20, read >> 20)
        };
        for i in 0..200 {
            file.prepare(i << 20..(i + 1) << 20);
        }
        assert_eq!((server.questions(), here(&file)), (200, (200, 0)));
        for i in 0..200 {
            read(&file, i << 20..(i + 1) << 20).unwrap();
        }
        assert_eq!((server.questions(), here(&file)), (0, (0, 64)));
        // The last ones are here, and the first ones are not.
        read(&file, 199 << 20..200 << 20).unwrap();
        assert_eq!(server.questions(), 0);
        read(&file, 0..1 << 20).unwrap();
        assert_eq!(server.questions(), 1);
        // Who asks for one of them again wants to read it.
        file.prepare(199 << 20..200 << 20);
        assert_eq!((server.questions(), here(&file)), (0, (1, 63)));

        let server = Server::new(300 << 20);
        let file = FarFile::open(server.clone()).unwrap();
        // Nobody asks for more than that at once, and what nobody reads goes in the end.
        file.begin(&(0..300).map(|i| i << 20..(i + 1) << 20).collect::<Vec<_>>());
        assert_eq!((server.questions(), here(&file)), (16, (AHEAD >> 20, 0)));
        file.prepare(299 << 20..300 << 20);
        assert_eq!(here(&file), (241, 0), "16 MB have come together, and go together");
    }

    /// Whatever somebody asks for, reads, and does not get.
    #[test]
    fn it_stays_in_order() {
        let mut state = 1u64;
        let mut random = |most: u64| {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 33) % most
        };
        let server = Server::new(3 << 20);
        let all_right = |file: &FarFile, range: Range<u64>| {
            let range = range.start as usize..range.end as usize;
            // Each question that went wrong is only found out about once.
            let found = (0..100).find_map(|_| read(file, range.clone()).ok());
            assert!(found.unwrap() == server.bytes[range]);
        };
        for _ in 0..30 {
            let file = FarFile::open(server.clone()).unwrap();
            let mut wanted = Vec::new();
            for _ in 0..100 {
                let mut some = || {
                    let start = random(3 << 20);
                    let most = [100, 10_000, 1 << 20][random(3) as usize];
                    start..(start + random(most)).min(3 << 20)
                };
                let ranges: Vec<_> = (0..5).map(|_| some()).collect();
                match random(4) {
                    0 => {
                        file.begin(&ranges);
                        wanted.extend(ranges);
                    }
                    1 => server.fail(1),
                    _ => {
                        let range = wanted.pop().unwrap_or(ranges[0].clone());
                        all_right(&file, range);
                    }
                }
                in_memory(&file);
            }
            wanted.into_iter().for_each(|range| all_right(&file, range));
            in_memory(&file);
        }
    }

    #[test]
    fn after_an_error_it_asks_again() {
        let server = Server::new(1000);
        let file = FarFile::open(server.clone()).unwrap();
        server.fail(1);
        file.prepare(0..10);
        assert!(read(&file, 0..10).unwrap_err().to_string().contains("busy"));
        assert_eq!(read(&file, 0..10).unwrap(), server.bytes[..10]);
        server.lose();
        let error = read(&FarFile::open(server.clone()).unwrap(), 0..10).unwrap_err();
        assert!(matches!(error, Error::Missing(_)), "{error}");
    }
}
