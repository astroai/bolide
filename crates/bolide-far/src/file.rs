//! One file that is far away, for readers that know nothing about servers.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::file::check;
use bolide_base::lock::Lock;
use bolide_base::slow::{WINDOW, timed};
use bolide_base::{Error, Result, Source};

use crate::coming::Coming;
use crate::edition::Pinned;
use crate::{Asked, Edition, Far, GAP, LONG, Part, Store, Wanted};

/// Who reads less than this gets it with what is behind it, because a reader often goes through the head of a file in
/// small steps. A question about so many bytes takes hardly longer than one about a few.
const LEAST: u64 = 1 << 16;
/// So many bytes that somebody has read stay in memory. What was read first goes first.
const KEPT: u64 = 1 << 26;
/// So many bytes can be on their way, or here for somebody who has not read them yet. [`WINDOW`] says how many a reader
/// asks for ahead of time, and if the first ones were let go of before their turn, they would all come twice.
const AHEAD: u64 = 2 * WINDOW;
/// Who reads as much at once hardly comes back for it, so it does not stay.
const PASSING: u64 = 1 << 22;

/// One file of a [`Store`], as a [`Source`].
///
/// [`prepare`](Source::prepare) and [`begin`](Source::begin) ask for bytes at once, and [`read_at`](Source::read_at)
/// waits for them. So a reader that says early what it needs waits for one round trip, and not for one with each read.
/// Those of `bolide_base::slow` do that by themselves once reads take long, as they do for a slow disk.
///
/// All bytes are from one version of the file, if the server says enough about it with each answer, as S3 and most web
/// servers do. Once somebody has replaced the file, a read of what is not here yet is an error.
pub struct FarFile {
    far: Far,
    path: String,
    size: u64,
    pinned: Arc<Pinned>,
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
    /// The first bytes of a range: as many as one answer has, or those that nobody has asked for. `change` gets how many
    /// bytes of that answer somebody still wants to read, and how many these are, and says how many it is then.
    fn first(&mut self, range: &Range<u64>, change: impl Fn(u64, u64) -> u64) -> (Range<u64>, Option<Arc<Coming>>) {
        while let Some((&start, known)) = self.parts.range(..=range.start).next_back()
            && let end = known.coming.range().end
            && end > range.start
        {
            let is_of_use = known.coming.is_of_use();
            if let Some(known) = self.take(start)
                && is_of_use
            {
                let (piece, coming) = (range.start..end.min(range.end), known.coming.clone());
                self.put(known.coming, change(known.left, piece.end - piece.start));
                return (piece, Some(coming));
            }
        }
        let next = self.parts.range(range.start..range.end).next();
        let end = next.map_or(range.end, |(&start, _)| start);
        (range.start..end.min(range.start + LONG), None)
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
        if let Some((&start, known)) = self.parts.range(..=range.start).next_back()
            && known.coming.range().end >= range.end
            && known.coming.is_of_use()
        {
            // Another thread was quicker.
            if let Some(known) = self.take(start) {
                self.put(known.coming, known.left + left);
            }
            return;
        }
        while let Some((&start, known)) = self.parts.range(range.start..).next()
            && known.coming.range().end <= range.end
            && let Some(known) = self.take(start)
        {
            left += known.left;
            old.push(known);
        }
        self.put(coming, left);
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
        FarFile::open_with(store, 0)
    }

    /// The same, for a reader that needs so many bytes of the beginning first, up to 8 MB. They come together with the
    /// size, so it saves a round trip. If they do not come, a read asks for them as for all others.
    ///
    /// The end of a file cannot come like that: some servers do not know what the last bytes are, and send all of them.
    pub fn open_with(store: Arc<dyn Store>, first: u64) -> Result<FarFile> {
        let wanted = Wanted {
            path: String::new(),
            part: Part::Between(0, first.min(LONG)),
        };
        let asked = if first > 0 { store.ask(&[wanted]) } else { Ok(vec![]) };
        let about = store.size_with_edition();
        let answer = asked.unwrap_or_default().pop();
        let answer = answer.and_then(|answer| answer.wait_with_edition().ok()?);
        // Somebody can replace the file between the two answers. Most servers say the size with the bytes, too.
        let with_bytes = answer
            .as_ref()
            .and_then(|(_, edition)| Some((edition.size?, edition.clone())));
        let (size, edition) = match (with_bytes, about) {
            (None, about) => about?,
            // Some servers say the tag only without bytes.
            (Some((size, edition)), Ok((_, about))) if !edition.is_other(&about) => {
                let (tag, time) = (edition.tag.or(about.tag), edition.time.or(about.time));
                (size, Edition { tag, time, ..edition })
            }
            (Some(with_bytes), _) => with_bytes,
        };
        let first = first.min(LONG).min(size);
        // A server that does not know parts has sent the whole file.
        let answer = answer.filter(|(bytes, of_bytes)| {
            first > 0 && (**bytes).as_ref().len() as u64 == first && !edition.is_other(of_bytes)
        });
        let file = FarFile::pinned(Far::new(store), "", size, edition);
        if let Some((bytes, edition)) = answer {
            let coming = Arc::new(Coming::here(0..first, bytes, edition));
            file.here.lock().keep(coming, first, &mut Vec::new());
        }
        Ok(file)
    }

    /// A file of so many bytes, with its path in the store.
    pub fn new(far: Far, path: impl Into<String>, size: u64) -> FarFile {
        FarFile::pinned(far, path, size, Edition::default())
    }

    fn pinned(far: Far, path: impl Into<String>, size: u64, edition: Edition) -> FarFile {
        let edition = Edition {
            size: Some(size),
            ..edition
        };
        FarFile {
            far,
            path: path.into(),
            size,
            pinned: Arc::new(Pinned::new(edition)),
            here: Lock::default(),
        }
    }

    /// Ask for ranges of the file, and do not wait for any. This is for whoever knows what to do with each of them. The
    /// file keeps none, but nobody has to ask for what it has.
    pub fn ask(&self, ranges: &[Range<u64>]) -> Result<Vec<Asked>> {
        let mut here = self.here.lock();
        let known = ranges.iter().map(|range| {
            let (piece, coming) = here.first(range, |left, _| left);
            let coming = coming.filter(|_| piece == *range)?;
            let start = coming.range().start;
            Some(Asked {
                coming,
                range: Some(range.start - start..range.end - start),
                pinned: Some(self.pinned.clone()),
            })
        });
        let known: Vec<_> = known.collect();
        drop(here);
        let missing = ranges.iter().zip(&known).filter(|(_, known)| known.is_none());
        let wanted = missing.map(|(range, _)| {
            check(range, self.size)?;
            Ok(Wanted {
                path: self.path.clone(),
                part: Part::Between(range.start, range.end),
            })
        });
        let wanted: Vec<_> = wanted.collect::<Result<_>>()?;
        if !wanted.is_empty() {
            self.pinned.check_whether_it_is_there()?;
        }
        let asked = self.far.ask_edition(&wanted, &self.pinned.edition())?.into_iter();
        let mut asked = asked.map(|asked| Asked {
            pinned: Some(self.pinned.clone()),
            ..asked
        });
        Ok(known
            .into_iter()
            .filter_map(|known| known.or_else(|| asked.next()))
            .collect())
    }

    /// Ask for those of the ranges that are not here, and keep what comes.
    fn bring(&self, ranges: &[Range<u64>]) {
        let (mut bytes, mut end) = (0, 0);
        let mut wanted: Vec<Range<u64>> = Vec::new();
        'all: for range in ranges {
            if range.is_empty() || check(range, self.size).is_err() {
                continue;
            }
            let mut next = range.start;
            while next < range.end {
                let (piece, coming) = self.here.lock().first(&(next..range.end), |left, size| left + size);
                next = piece.end;
                if coming.is_some() {
                    continue;
                }
                // What lies between two parts can come with them.
                let between = piece.start.checked_sub(end);
                let between = between.filter(|&between| end > 0 && between <= GAP);
                bytes += piece.end - piece.start + between.unwrap_or(0);
                if bytes > AHEAD {
                    break 'all;
                }
                end = piece.end;
                wanted.push(piece);
            }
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

    /// The answers that have these bytes, one after the other. For as many as may be on their way at the same time, this
    /// takes what is here and asks for the others.
    fn find(&self, range: &Range<u64>, does_stay: bool) -> Result<Vec<(Range<u64>, Arc<Coming>)>> {
        let (mut found, mut missing, mut old) = (Vec::new(), Vec::new(), Vec::new());
        let mut next = range.start;
        let mut here = self.here.lock();
        while next < range.end && next - range.start < WINDOW {
            let (piece, coming) = here.first(&(next..range.end), |left, size| left.saturating_sub(size));
            next = piece.end;
            if coming.is_none() {
                missing.push(piece.clone());
            }
            found.push((piece, coming));
        }
        here.shrink(&mut old);
        drop(here);
        if let Some(last) = missing.last_mut().filter(|last| last.end == range.end) {
            last.end = last.end.max(last.start.saturating_add(LEAST).min(self.size));
        }
        let mut asked = match missing[..] {
            [] => Vec::new(),
            _ => self.ask(&missing)?,
        };
        if does_stay {
            let mut here = self.here.lock();
            let mut last = None;
            for Asked { coming, .. } in &asked {
                // Two pieces that lie close together have one answer.
                if last.replace(Arc::as_ptr(coming)) != Some(Arc::as_ptr(coming)) {
                    here.keep(coming.clone(), 0, &mut old);
                }
            }
            here.shrink(&mut old);
        }
        let mut asked = asked.drain(..).map(|asked| asked.coming);
        let all = found
            .into_iter()
            .map(|(piece, coming)| Some((piece, coming.or_else(|| asked.next())?)));
        all.collect::<Option<_>>()
            .ok_or_else(|| Error::Internal("a question has no answer".into()))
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
        let does_stay = range.end - range.start < PASSING;
        timed(range.end - range.start, || {
            let (mut rest, mut left) = (range.clone(), &mut out[..]);
            let mut coming = VecDeque::new();
            while !left.is_empty() {
                // With each piece that has come, the next one can go on its way.
                if !rest.is_empty()
                    && coming
                        .front()
                        .is_none_or(|(first, _): &(Range<u64>, _)| rest.start - first.start < WINDOW)
                {
                    let end = coming.front().map_or(rest.start, |first| first.0.start) + WINDOW;
                    let found = self.find(&(rest.start..end.min(rest.end)), does_stay)?;
                    rest.start = found.last().map_or(rest.end, |last| last.0.end);
                    coming.extend(found);
                }
                let Some((piece, answer)) = coming.pop_front() else {
                    break;
                };
                let gone = || Err(Error::Missing("the server does not have this file any more".into()));
                let found = answer.wait().and_then(|found| found.map_or_else(gone, Ok));
                let checked = found.and_then(|(bytes, edition)| self.pinned.check(&edition).map(|()| bytes));
                let bytes = checked.inspect_err(|_| self.forget(&answer))?;
                let (out, others) = left.split_at_mut((piece.end - piece.start) as usize);
                out.copy_from_slice(&(*bytes).as_ref()[(piece.start - answer.range().start) as usize..][..out.len()]);
                left = others;
            }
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
    use bolide_base::array::Shared;

    use super::*;
    use crate::Answer;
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
    fn the_beginning_comes_with_the_size() {
        let server = Server::new(300_000);
        for first in [0, 1000, 299_999, 300_000, 1 << 20] {
            let file = FarFile::open_with(server.clone(), first).unwrap();
            assert_eq!((server.questions(), file.size()), (usize::from(first > 0), 300_000));
            let first = first.min(300_000);
            let asked = file.ask(&[0..first, first / 3..first / 2, 5..5]).unwrap();
            let found: Vec<_> = asked.iter().map(|asked| asked.wait().unwrap().unwrap()).collect();
            assert_eq!(found[0].get(), &server.bytes[..first as usize]);
            assert_eq!(found[1].get(), &server.bytes[first as usize / 3..first as usize / 2]);
            assert!(found[2].get().is_empty());
            assert_eq!(server.questions(), 0);
            in_memory(&file);
            assert_eq!(read(&file, 0..300_000).unwrap(), server.bytes);
            assert_eq!(server.questions(), usize::from(first < 300_000));
        }
        // One question brings no more than 8 MB, whatever somebody wants.
        let long = Server::new(LONG as usize + 1000);
        let file = FarFile::open_with(long.clone(), u64::MAX).unwrap();
        assert_eq!((long.questions(), in_memory(&file)), (1, (LONG, 0)));
        assert_eq!(read(&file, 0..LONG as usize + 1000).unwrap(), long.bytes);
        assert_eq!(long.questions(), 1);
        // What goes wrong with it is no error yet, and the next question has an answer.
        server.fail(1);
        let file = FarFile::open_with(server.clone(), 1000).unwrap();
        assert_eq!(read(&file, 0..1000).unwrap(), server.bytes[..1000]);
        assert_eq!(server.questions(), 2);
        assert_eq!(FarFile::open_with(Server::new(0), 1000).unwrap().size(), 0);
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
        // A long read takes what is here, asks for what is between, and does not stay.
        for _ in 0..2 {
            assert_eq!(read(&file, 0..9_999_999).unwrap(), server.bytes[..9_999_999]);
            assert_eq!(server.questions(), 3);
        }
        // A short one that begins in what is here only asks for the rest.
        assert_eq!(read(&file, 199_000..201_000).unwrap(), server.bytes[199_000..201_000]);
        assert_eq!(read(&file, 201_000..265_536).unwrap(), server.bytes[201_000..265_536]);
        assert_eq!(server.questions(), 1, "64 KB from where the first bytes were missing");
        assert_eq!(read(&file, 265_000..265_537).unwrap(), server.bytes[265_000..265_537]);
        assert_eq!(server.questions(), 1);
    }

    /// A server that notes the length of each question, and how many bytes were on their way at the same time.
    struct Watched {
        server: Arc<Server>,
        questions: Lock<Vec<u64>>,
        way: Arc<Lock<(u64, u64)>>,
    }

    struct Awaited(Box<dyn Answer>, u64, Arc<Lock<(u64, u64)>>);

    impl Answer for Awaited {
        fn wait(self: Box<Self>) -> Result<Option<Shared>> {
            self.2.lock().0 -= self.1;
            self.0.wait()
        }
    }

    impl Store for Watched {
        fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
            let answers = wanted.iter().zip(self.server.ask(wanted)?).map(|(wanted, answer)| {
                let Part::Between(start, end) = wanted.part else {
                    panic!("{wanted:?}")
                };
                self.questions.lock().push(end - start);
                let mut way = self.way.lock();
                way.0 += end - start;
                way.1 = way.1.max(way.0);
                Box::new(Awaited(answer, end - start, self.way.clone())) as Box<dyn Answer>
            });
            Ok(answers.collect())
        }

        fn size(&self) -> Result<u64> {
            self.server.size()
        }
    }

    #[test]
    fn a_long_piece_comes_in_parts_at_the_same_time() {
        let server = Server::new(300 << 20);
        let store = Arc::new(Watched {
            server: server.clone(),
            questions: Lock::default(),
            way: Arc::default(),
        });
        let file = FarFile::open(store.clone()).unwrap();
        let cases = [
            (300_000_000, 36, WINDOW),
            (20 << 20, 3, 20 << 20),
            (5 << 20, 1, 5 << 20),
        ];
        for (start, (len, count, most)) in (5..).zip(cases) {
            assert!(read(&file, start..start + len).unwrap() == server.bytes[start..start + len]);
            let questions = std::mem::take(&mut *store.questions.lock());
            assert_eq!((questions.len(), questions.iter().sum::<u64>()), (count, len as u64));
            assert!(questions.iter().all(|&bytes| bytes <= 8 << 20));
            assert_eq!(std::mem::take(&mut *store.way.lock()), (0, most));
        }
        // The same for somebody who says it early.
        file.prepare(7..50_000_000);
        assert_eq!((store.questions.lock().len(), store.way.lock().0), (6, 49_999_993));
        assert!(read(&file, 7..50_000_000).unwrap() == server.bytes[7..50_000_000]);
        assert_eq!(store.questions.lock().len(), 6);
        // After an error, nobody waits for the others.
        server.fail(1);
        assert!(read(&file, 100_000_000..150_000_000).is_err());
        assert_eq!(store.way.lock().1, 50_000_000);
        assert!(read(&file, 100_000_000..150_000_000).unwrap() == server.bytes[100_000_000..150_000_000]);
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
        assert_eq!((server.questions(), here(&file)), (32, (AHEAD >> 20, 0)));
        file.prepare(299 << 20..300 << 20);
        assert_eq!(here(&file), (249, 0), "8 MB have come together, and go together");
    }

    #[test]
    fn a_part_that_was_read_leaves_the_rest_to_be_read() {
        let server = Server::new(1_000_000);
        let file = FarFile::open(server.clone()).unwrap();
        file.begin(&[500_000..600_000]);
        assert_eq!(in_memory(&file), (100_000, 0));
        read(&file, 510_000..520_000).unwrap();
        assert_eq!(in_memory(&file), (100_000, 0), "90,000 are left");
        read(&file, 500_000..590_000).unwrap();
        assert_eq!(in_memory(&file), (0, 100_000));
        // Two threads can ask at the same time. The answer of the first one stays, for both.
        let answer = |start, end| Arc::new(Coming::new(Part::Between(start, end)));
        let mut here = Here::default();
        here.keep(answer(1000, 2000), 1000, &mut Vec::new());
        here.keep(answer(1000, 1500), 500, &mut Vec::new());
        let left: Vec<_> = here.parts.values().map(|known| known.left).collect();
        assert_eq!((left, here.ahead.bytes), (vec![1500], 1000));
    }

    #[test]
    fn short_reads_stay_wherever_they_are() {
        let server = Server::new(20_000_000);
        let file = FarFile::open(server.clone()).unwrap();
        for (at, len, questions) in [(15_000_000, 1000, [1, 0]), (3, PASSING as usize, [1, 1])] {
            for count in questions {
                assert_eq!(read(&file, at..at + len).unwrap(), server.bytes[at..at + len]);
                assert_eq!(server.questions(), count, "{len} bytes at {at}");
            }
        }
    }

    #[test]
    fn a_range_that_the_file_does_not_have_does_not_matter_for_the_others() {
        let server = Server::new(1_000_000);
        let file = FarFile::open(server.clone()).unwrap();
        file.begin(&[0..100, 7..7, 999_999..1_000_001, 500_000..500_100]);
        assert_eq!(server.questions(), 2);
        read(&file, 0..100).unwrap();
        read(&file, 500_000..500_100).unwrap();
        assert_eq!(server.questions(), 0);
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
