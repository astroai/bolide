//! One file that is far away, for readers that know nothing about servers.

use std::collections::VecDeque;
use std::ops::Range;
use std::slice;
use std::sync::Arc;

use bolide_base::file::check;
use bolide_base::lock::Lock;
use bolide_base::slow::timed;
use bolide_base::{Error, Result, Source};

use crate::{Asked, Far, Part, Store, Wanted};

/// Who reads less than this gets it with what is behind it, because a reader often goes through the head of a file in
/// small steps. A question about so many bytes takes hardly longer than one about a few.
const LEAST: u64 = 1 << 16;
/// So many bytes stay in memory, or are on their way. What was asked for first goes first.
const KEPT: u64 = 1 << 26;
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

/// What somebody has asked for, the last one at the end.
#[derive(Default)]
struct Here {
    parts: VecDeque<Known>,
    bytes: u64,
}

#[derive(Clone)]
struct Known {
    range: Range<u64>,
    asked: Asked,
}

impl Known {
    fn has(&self, range: &Range<u64>) -> bool {
        self.range.start <= range.start && range.end <= self.range.end
    }

    fn size(&self) -> u64 {
        self.range.end - self.range.start
    }
}

impl Here {
    fn find(&self, range: &Range<u64>) -> Option<&Known> {
        let is_right = |known: &&Known| known.has(range) && known.asked.coming.is_of_use();
        self.parts.iter().rev().find(is_right)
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
        let mut bytes = 0;
        let mut wanted: Vec<Range<u64>> = Vec::new();
        for range in ranges {
            if check(range, self.size).is_err() || range.is_empty() || self.here.lock().find(range).is_some() {
                continue;
            }
            bytes += range.end - range.start;
            if bytes > KEPT {
                break;
            }
            wanted.push(range.clone());
        }
        if wanted.is_empty() {
            return;
        }
        // If this fails, so does the read, which then says why.
        if let Ok(asked) = self.ask(&wanted) {
            self.keep(
                wanted
                    .into_iter()
                    .zip(asked)
                    .map(|(range, asked)| Known { range, asked }),
            );
        }
    }

    fn keep(&self, new: impl Iterator<Item = Known>) {
        let mut here = self.here.lock();
        for known in new {
            here.bytes += known.size();
            here.parts.push_back(known);
        }
        let mut old = Vec::new();
        while here.bytes > KEPT
            && let Some(known) = here.parts.pop_front()
        {
            here.bytes -= known.size();
            old.push(known);
        }
        // To give back their memory can take a while.
        drop(here);
        drop(old);
    }

    /// Let go of an answer that is no use, so that the next one who wants the same asks again.
    fn forget(&self, range: &Range<u64>) {
        let mut here = self.here.lock();
        let mut old = Vec::new();
        here.parts.retain(|known| {
            let is_old = known.has(range);
            old.extend(is_old.then(|| known.clone()));
            !is_old
        });
        here.bytes -= old.iter().map(Known::size).sum::<u64>();
        drop(here);
        drop(old);
    }

    /// What has these bytes, and maybe some behind them.
    fn known(&self, range: &Range<u64>) -> Result<Known> {
        if let Some(known) = self.here.lock().find(range) {
            return Ok(known.clone());
        }
        let end = range.end.max(range.start.saturating_add(LEAST).min(self.size));
        let range = range.start..end;
        let asked = self.ask(slice::from_ref(&range))?.pop();
        let asked = asked.ok_or_else(|| Error::Internal("a question has no answer".into()))?;
        let known = Known { range, asked };
        if known.size() < LONG {
            self.keep([known.clone()].into_iter());
        }
        Ok(known)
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
            let known = self.known(&range)?;
            let gone = || Err(Error::Missing("the server does not have this file any more".into()));
            let piece = known.asked.wait().and_then(|piece| piece.map_or_else(gone, Ok));
            let piece = piece.inspect_err(|_| self.forget(&range))?;
            out.copy_from_slice(&piece.get()[(at - known.range.start) as usize..][..out.len()]);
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
        for i in 0..200 {
            file.prepare(i << 20..(i + 1) << 20);
        }
        assert_eq!(server.questions(), 200);
        let here = |file: &FarFile| {
            let here = file.here.lock();
            (here.bytes, here.parts.len())
        };
        assert_eq!(here(&file), (KEPT, 64));
        // The last ones are here, and the first ones are not.
        read(&file, 199 << 20..200 << 20).unwrap();
        assert_eq!(server.questions(), 0);
        read(&file, 0..1 << 20).unwrap();
        assert_eq!(server.questions(), 1);
        // Nobody asks for more than that at once.
        file.begin(&(0..100).map(|i| i << 20..(i + 1) << 20).collect::<Vec<_>>());
        assert!(here(&file).0 <= KEPT);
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
