//! Reads files that are not on a disk of this machine, such as the objects of a server.
//!
//! Each question costs a round trip, but many of them can be on their way at the same time. So a reader says early what
//! it will need, and waits for it late. [`Far`] puts parts together that lie close to each other, and what is on its
//! way is there for everybody who wants the same. Who gets the bytes is not decided here: a [`Store`] does that, and
//! with the feature `python`, there is one for all that fsspec knows, and one for files that are open in Python.
//!
//! [`FarFile`] is for a reader that knows nothing about servers. It is a [`Source`](bolide_base::Source) as a file on a
//! disk is.
//!
//! If a server says with each answer which [`Edition`] of a file it is from, all that somebody reads from a `FarFile`
//! is of the same one, or it is an error. Other files have to stay as they are for as long as somebody has them open.
//!
//! ```
//! use std::sync::Arc;
//!
//! use bolide_base::array::Shared;
//! use bolide_far::{Answer, Far, Part, Store, Wanted};
//!
//! /// A server with a single file, whose bytes are here from the beginning.
//! struct Here(Vec<u8>);
//!
//! struct Known(Vec<u8>);
//!
//! impl Store for Here {
//!     fn ask(&self, wanted: &[Wanted]) -> bolide_base::Result<Vec<Box<dyn Answer>>> {
//!         println!("{} questions", wanted.len());
//!         let part = |wanted: &Wanted| match wanted.part {
//!             Part::Between(start, end) => &self.0[start as usize..self.0.len().min(end as usize)],
//!             Part::Last(count) => &self.0[self.0.len().saturating_sub(count as usize)..],
//!             Part::Whole(_) => &self.0,
//!         };
//!         Ok(wanted.iter().map(|wanted| Box::new(Known(part(wanted).to_vec())) as Box<dyn Answer>).collect())
//!     }
//!
//!     fn size(&self) -> bolide_base::Result<u64> {
//!         Ok(self.0.len() as u64)
//!     }
//! }
//!
//! impl Answer for Known {
//!     fn wait(self: Box<Self>) -> bolide_base::Result<Option<Shared>> {
//!         Ok(Some(Arc::new(self.0)))
//!     }
//! }
//!
//! let far = Far::new(Arc::new(Here((0..100).collect())));
//! let part = |start, end| Wanted { path: String::new(), part: Part::Between(start, end) };
//! // These are so close to each other that it takes one question.
//! let asked = far.ask(&[part(10, 13), part(50, 52)])?;
//! assert_eq!(asked[0].wait()?.unwrap().get(), [10, 11, 12]);
//! assert_eq!(asked[1].wait()?.unwrap().get(), [50, 51]);
//! # Ok::<_, bolide_base::Error>(())
//! ```

mod cache;
mod coming;
mod edition;
mod file;
#[cfg(feature = "python")]
pub mod python;

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Weak};

use bolide_base::array::Shared;
use bolide_base::lock::Lock;
use bolide_base::{Error, Result};
pub use cache::{Cache, Cached};
use coming::Coming;
pub use edition::Edition;
use edition::Pinned;
pub use file::FarFile;

/// Parts of a file that lie closer together than this come as one, because that costs less than another question.
const GAP: u64 = 1 << 16;
/// No question that is made of several is about more bytes. A longer piece of one file comes with several questions at the
/// same time, because one connection brings only so many bytes in a second.
const LONG: u64 = 1 << 23;

/// Somebody who can get the files of a folder that is far away, or a single file. They are named by their paths in it,
/// with `/` between the parts. The path of a single file is empty.
pub trait Store: Send + Sync {
    /// Ask for all of these at the same time, and do not wait for any. There is one answer for each.
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>>;

    /// The same, but say which edition of each file is here already, if there is one. If the server has no other one,
    /// the [news](Answer::news) can be just that, without the bytes.
    fn ask_if_new(&self, wanted: &[Wanted], _known: &[Option<Edition>]) -> Result<Vec<Box<dyn Answer>>> {
        self.ask(wanted)
    }

    /// The same for somebody who has a file open, and can only use parts of this edition. Bytes of another one say so.
    fn ask_edition(&self, wanted: &[Wanted], _edition: &Edition) -> Result<Vec<Box<dyn Answer>>> {
        self.ask(wanted)
    }

    /// How many bytes there are, if this is a single file.
    fn size(&self) -> Result<u64>;

    /// The same, with what the server says about the version of the file.
    fn size_with_edition(&self) -> Result<(u64, Edition)> {
        Ok((self.size()?, Edition::default()))
    }

    /// The names of all folders in a folder.
    fn folders(&self, _path: &str) -> Result<Vec<String>> {
        Err(Error::Unsupported("nobody lists these files".into()))
    }

    /// How many bytes each of these files has, or None if it is not there. All of them are asked for at the same time.
    fn sizes(&self, _paths: &[String]) -> Result<Vec<Option<u64>>> {
        Err(Error::Unsupported("nobody says how long these files are".into()))
    }

    /// Write whole files at the same time, in the place of those that have these paths, and do not wait for any. There
    /// is one answer for each, of which only the error means something. [`Far::put`] is for those who also read.
    fn put(&self, _files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
        Err(Error::Unsupported("nobody can write these files".into()))
    }

    /// Delete files, and wait until they are gone. It is no error if one was not there. [`Far::delete`] is for those
    /// who also read.
    fn delete(&self, _paths: &[String]) -> Result<()> {
        Err(Error::Unsupported("nobody can delete these files".into()))
    }
}

/// Bytes that are on their way, or a file that is on its way to the server. Whoever lets go of it without a wait does
/// not need it, so it may never arrive.
pub trait Answer: Send {
    /// Wait for them. There are none if there is no such file.
    fn wait(self: Box<Self>) -> Result<Option<Shared>>;

    /// The same, with what the server says about the version of the file.
    fn wait_with_edition(self: Box<Self>) -> Result<Option<(Shared, Edition)>> {
        Ok(self.wait()?.map(|bytes| (bytes, Edition::default())))
    }

    /// The same for an answer to [`Store::ask_if_new`].
    fn news(self: Box<Self>) -> Result<News> {
        let found = self.wait_with_edition()?;
        Ok(found.map_or(News::Gone, |(bytes, edition)| News::Bytes(bytes, edition)))
    }
}

/// What a server says to somebody who has a file already.
pub enum News {
    /// It has no other edition.
    Same,
    /// There is no such file any more.
    Gone,
    /// These bytes are from the edition that it has now.
    Bytes(Shared, Edition),
}

/// What somebody wants from a [`Store`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Wanted {
    /// The path of a file in the store.
    pub path: String,
    /// Some of its bytes, or all of them.
    pub part: Part,
}

/// Which bytes of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// All of them. It is an error if there are more than so many.
    Whole(u64),
    /// So many at the end.
    Last(u64),
    /// From the first number up to the second one, without that. Somebody who does not know the size yet may ask for more
    /// than there is, and gets what there is or an error.
    Between(u64, u64),
}

impl Part {
    /// Whether nobody has to ask for this.
    fn is_nothing(self) -> bool {
        match self {
            Part::Whole(_) => false,
            Part::Last(count) => count == 0,
            Part::Between(start, end) => end <= start,
        }
    }
}

/// A store, and what somebody has asked it for.
pub struct Far {
    store: Arc<dyn Store>,
    /// What is on its way, and what has come and is still in use.
    coming: Arc<Lock<HashMap<Wanted, Known>>>,
}

struct Known {
    coming: Weak<Coming>,
    range: Option<Range<u64>>,
}

/// What somebody has asked for. It is let go of with the last one who has it.
#[derive(Clone)]
pub struct Asked {
    coming: Arc<Coming>,
    /// Where the bytes are, if they come with others.
    range: Option<Range<u64>>,
    /// The version of the file from which they have to be, if somebody has said that.
    pinned: Option<Arc<Pinned>>,
}

impl Far {
    /// A store of which nobody wants anything yet.
    pub fn new(store: Arc<dyn Store>) -> Far {
        Far {
            store,
            coming: Arc::default(),
        }
    }

    /// Who gets the files.
    pub fn store(&self) -> &dyn Store {
        &*self.store
    }

    /// Ask for all of these that are not on their way yet, and do not wait for any.
    ///
    /// Parts that lie close together come with one answer. If that is an error, or the file ends within it, all of them
    /// fail, so a reader should compare what it has read from a file with the size of the file before it asks. The size
    /// also tells a server that sends its whole files, because the length of such an answer is wrong, unless the part
    /// begins behind the end of the file.
    pub fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Asked>> {
        self.ask_with(wanted, |questions| self.store.ask(questions))
    }

    /// The same for parts that are of no use if they are from another edition of the file.
    fn ask_edition(&self, wanted: &[Wanted], edition: &Edition) -> Result<Vec<Asked>> {
        self.ask_with(wanted, |questions| self.store.ask_edition(questions, edition))
    }

    fn ask_with(
        &self,
        wanted: &[Wanted],
        ask: impl FnOnce(&[Wanted]) -> Result<Vec<Box<dyn Answer>>>,
    ) -> Result<Vec<Asked>> {
        let mut coming = self.coming.lock();
        let known = |wanted: &Wanted| {
            if wanted.part.is_nothing() {
                return Some(Asked::nothing());
            }
            let known = coming.get(wanted)?;
            let answer = known.coming.upgrade().filter(|answer| answer.is_of_use())?;
            Some(Asked {
                coming: answer,
                range: known.range.clone(),
                pinned: None,
            })
        };
        let mut asked: Vec<_> = wanted.iter().map(known).collect();
        let missing: Vec<_> = (0..wanted.len()).filter(|&i| asked[i].is_none()).collect();
        if missing.is_empty() {
            return Ok(asked.into_iter().flatten().collect());
        }
        let questions = together(wanted, missing);
        // Those that nobody has any more go when there are many, and then not again before there are twice as many.
        let count: usize = questions.iter().map(|question| question.parts.len()).sum();
        if coming.len() + count > coming.capacity().max(1024) {
            coming.retain(|_, known| known.coming.strong_count() > 0);
        }
        let new = questions
            .iter()
            .map(|question| Arc::new(Coming::new(question.whole.part)));
        let open = Open(new.collect());
        let mut whole = Vec::with_capacity(questions.len());
        for (question, answer) in questions.into_iter().zip(&open.0) {
            whole.push(question.whole);
            for (i, range) in question.parts {
                let known = Known {
                    coming: Arc::downgrade(answer),
                    range: range.clone(),
                };
                coming.insert(wanted[i].clone(), known);
                asked[i] = Some(Asked {
                    coming: answer.clone(),
                    range,
                    pinned: None,
                });
            }
        }
        // Everybody else who wants the same finds it now. To send a question can take a while.
        drop(coming);
        open.get(ask(&whole))?;
        Ok(asked.into_iter().flatten().collect())
    }

    /// Write whole small files at the same time, in the place of those that have these paths, and do not wait for any.
    ///
    /// [Wait](Written::wait) for each of them, and before there is another one for the same path. Who asks for such a
    /// file after that gets the new one. Who asks while it is on its way gets the old one or the new one.
    pub fn put(&self, files: Vec<(String, Vec<u8>)>) -> Result<Vec<Written>> {
        let paths: Vec<_> = files.iter().map(|(path, _)| path.clone()).collect();
        let answers = self.store.put(files)?;
        if answers.len() != paths.len() {
            let text = format!("{} files have {} answers", paths.len(), answers.len());
            return Err(Error::Internal(text));
        }
        let written = |(path, answer)| Written {
            coming: self.coming.clone(),
            path,
            answer,
        };
        Ok(paths.into_iter().zip(answers).map(written).collect())
    }

    /// Delete files, and wait until they are gone. It is no error if one was not there.
    pub fn delete(&self, paths: &[String]) -> Result<()> {
        let done = self.store.delete(paths);
        let gone: HashSet<_> = paths.iter().collect();
        // After an error, some are gone as well.
        forget(&self.coming, |path| gone.contains(path));
        done
    }
}

/// Nobody gets an answer about these files any more that somebody else has asked for before.
fn forget(coming: &Lock<HashMap<Wanted, Known>>, is_old: impl Fn(&String) -> bool) {
    coming.lock().retain(|wanted, _| !is_old(&wanted.path));
}

/// A file that is on its way to the server.
#[must_use = "whoever does not wait for it does not know whether it has arrived"]
pub struct Written {
    coming: Arc<Lock<HashMap<Wanted, Known>>>,
    path: String,
    answer: Box<dyn Answer>,
}

impl Written {
    /// Wait until the server has all of it.
    pub fn wait(self) -> Result<()> {
        let done = self.answer.wait();
        // After an error, nobody knows which one the server has.
        forget(&self.coming, |path| *path == self.path);
        done.map(drop)
    }
}

/// Questions that are about to go out. If nobody can send them, all who wait for the answers have to hear of it.
struct Open(Vec<Arc<Coming>>);

impl Open {
    fn get(self, answers: Result<Vec<Box<dyn Answer>>>) -> Result<()> {
        let count = self.0.len();
        let all = answers.and_then(|answers| {
            let text = || format!("{count} questions have {} answers", answers.len());
            if answers.len() == count {
                Ok(answers)
            } else {
                Err(Error::Internal(text()))
            }
        });
        match all {
            Ok(answers) => self
                .0
                .iter()
                .zip(answers)
                .for_each(|(coming, answer)| coming.get(Ok(answer))),
            Err(error) => {
                self.0.iter().for_each(|coming| coming.get(Err(error.clone())));
                return Err(error);
            }
        }
        Ok(())
    }
}

impl Drop for Open {
    /// This only does something after a panic in the store.
    fn drop(&mut self) {
        for coming in &self.0 {
            coming.get(Err(Error::Internal("nobody has asked for this".into())));
        }
    }
}

/// One question to the store, about one file or parts of it that lie close together.
struct Question {
    whole: Wanted,
    /// Which of the wanted ones it answers, and where in the answer they are.
    parts: Vec<(usize, Option<Range<u64>>)>,
}

/// The questions for these of the wanted ones, in about the same order.
fn together(wanted: &[Wanted], missing: Vec<usize>) -> Vec<Question> {
    let mut parts = Vec::new();
    let mut questions = Vec::new();
    for i in missing {
        match wanted[i].part {
            Part::Between(start, end) => parts.push((&wanted[i].path, start, end, i)),
            _ => questions.push(Question {
                whole: wanted[i].clone(),
                parts: vec![(i, None)],
            }),
        }
    }
    parts.sort_unstable();
    let mut rest = &parts[..];
    while let [(path, start, end, _), ..] = *rest {
        let (mut last, mut count) = (end, 0);
        while let Some((next, from, to, _)) = rest.get(count)
            && *next == path
            && *from <= last.saturating_add(GAP)
            && (count == 0 || to.saturating_sub(start) <= LONG)
        {
            last = last.max(*to);
            count += 1;
        }
        let (these, others) = rest.split_at(count);
        rest = others;
        questions.push(Question {
            whole: Wanted {
                path: path.clone(),
                part: Part::Between(start, last),
            },
            parts: these
                .iter()
                .map(|&(_, from, to, i)| (i, Some(from - start..to - start)))
                .collect(),
        });
    }
    questions.sort_by_key(|question| question.parts.iter().map(|part| part.0).min());
    questions
}

/// Bytes that have come, alone or with others.
#[derive(Clone)]
pub struct Piece {
    bytes: Shared,
    range: Range<usize>,
}

impl Piece {
    /// The bytes that somebody asked for.
    pub fn get(&self) -> &[u8] {
        &(*self.bytes).as_ref()[self.range.clone()]
    }

    /// The same bytes, without many others that would stay in memory with them.
    pub fn alone(self) -> Piece {
        if 2 * self.range.len() >= (*self.bytes).as_ref().len() {
            return self;
        }
        let bytes = self.get().to_vec();
        Piece {
            range: 0..bytes.len(),
            bytes: Arc::new(bytes),
        }
    }
}

impl AsRef<[u8]> for Piece {
    fn as_ref(&self) -> &[u8] {
        self.get()
    }
}

impl Asked {
    /// No bytes, for which nobody has to ask.
    fn nothing() -> Asked {
        Asked {
            coming: Arc::new(Coming::nothing()),
            range: None,
            pinned: None,
        }
    }

    /// Wait for the bytes. There are none if there is no such file.
    ///
    /// What has gone wrong is not asked for again by this, but by the next [`Far::ask`]. That is also the way for a child
    /// process that has this from its parent.
    pub fn wait(&self) -> Result<Option<Piece>> {
        let Some((bytes, edition)) = self.coming.wait()? else {
            return Ok(None);
        };
        if let Some(pinned) = &self.pinned {
            pinned.check(&edition)?;
        }
        let size = (*bytes).as_ref().len();
        let range = self.range.as_ref();
        let range = range.map_or(0..size, |range| range.start as usize..range.end as usize);
        Ok(Some(Piece { bytes, range }))
    }

    /// Wait for the bytes, and say which version of the file they are from. Whoever reads one part of a file to find
    /// another one, such as the index at the end of it, can [compare](Edition::is_other) the two. A [`FarFile`] does.
    pub fn edition(&self) -> Result<Edition> {
        Ok(self.coming.wait()?.map(|(_, edition)| edition).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    use super::*;

    /// A server with one file. It counts the questions, and can do wrong what servers do wrong.
    pub struct Server {
        pub bytes: Vec<u8>,
        questions: AtomicUsize,
        /// So many answers fail.
        failures: AtomicUsize,
        is_lost: AtomicBool,
        /// Whether it sends the whole file, whatever somebody asks for.
        knows_no_parts: AtomicBool,
    }

    impl Server {
        pub fn new(size: usize) -> Arc<Server> {
            Arc::new(Server {
                bytes: (0..size).map(|i| (i * 7 + i / 256) as u8).collect(),
                questions: AtomicUsize::new(0),
                failures: AtomicUsize::new(0),
                is_lost: AtomicBool::new(false),
                knows_no_parts: AtomicBool::new(false),
            })
        }

        /// How many questions there were since the last time.
        pub fn questions(&self) -> usize {
            self.questions.swap(0, Relaxed)
        }

        pub fn fail(&self, times: usize) {
            self.failures.store(times, Relaxed);
        }

        pub fn lose(&self) {
            self.is_lost.store(true, Relaxed);
        }
    }

    /// The answer is there at once, but nobody knows it before they ask for it.
    struct Ready(Result<Option<Vec<u8>>>);

    impl Answer for Ready {
        fn wait(self: Box<Self>) -> Result<Option<Shared>> {
            self.0.map(|bytes| bytes.map(|bytes| Arc::new(bytes) as Shared))
        }
    }

    impl Store for Server {
        fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
            self.questions.fetch_add(wanted.len(), Relaxed);
            let answer = |wanted: &Wanted| {
                let left = self.failures.load(Relaxed);
                self.failures.store(left.saturating_sub(1), Relaxed);
                if left > 0 {
                    return Err(Error::File("the server is busy".into()));
                }
                if self.is_lost.load(Relaxed) || wanted.path == "nothing" {
                    return Ok(None);
                }
                let size = self.bytes.len();
                let range = match wanted.part {
                    _ if self.knows_no_parts.load(Relaxed) => 0..size,
                    Part::Whole(_) => 0..size,
                    Part::Last(count) => size.saturating_sub(count as usize)..size,
                    Part::Between(start, end) => start as usize..(end as usize).min(size),
                };
                Ok(Some(self.bytes[range].to_vec()))
            };
            let answers = wanted
                .iter()
                .map(|wanted| Box::new(Ready(answer(wanted))) as Box<dyn Answer>);
            Ok(answers.collect())
        }

        fn size(&self) -> Result<u64> {
            Ok(self.bytes.len() as u64)
        }
    }

    fn wanted(path: &str, part: Part) -> Wanted {
        Wanted {
            path: path.into(),
            part,
        }
    }

    fn between(start: u64, end: u64) -> Wanted {
        wanted("", Part::Between(start, end))
    }

    #[test]
    fn what_nobody_has_any_more_goes_from_the_list() {
        let server = Server::new(1 << 20);
        let far = Far::new(server.clone());
        let first = far.ask(&[between(0, 10)]).unwrap();
        for i in 1..20_000 {
            far.ask(&[between(20 * i, 20 * i + 10)]).unwrap();
        }
        let len = far.coming.lock().len();
        assert!(len < 4000, "{len} are in the list");
        // Whoever has something keeps it there.
        server.questions();
        let same = far.ask(&[between(0, 10)]).unwrap();
        assert!(server.questions() == 0 && Arc::ptr_eq(&first[0].coming, &same[0].coming));
        assert!(server.folders("").unwrap_err().to_string().contains("nobody lists"));
    }

    #[test]
    fn close_parts_come_together_and_in_any_order() {
        let server = Server::new(1 << 25);
        let far = Far::new(server.clone());
        let parts = [
            between(10_000_000, 10_000_005),
            between(3, 9),
            between(9_999_000, 9_999_001),
            between(5, 5),
            between(5, 7),
            wanted("", Part::Last(6)),
            wanted("other", Part::Between(3, 4)),
            wanted("nothing", Part::Whole(5)),
            wanted("", Part::Whole(1 << 25)),
        ];
        let asked = far.ask(&parts).unwrap();
        assert_eq!(server.questions(), 6);
        let found: Vec<_> = asked.iter().map(|asked| asked.wait().unwrap()).collect();
        let bytes = |range: Range<usize>| Some(server.bytes[range].to_vec());
        let end = 1 << 25;
        let right = [
            bytes(10_000_000..10_000_005),
            bytes(3..9),
            bytes(9_999_000..9_999_001),
            bytes(5..5),
            bytes(5..7),
            bytes(end - 6..end),
            bytes(3..4),
            None,
            bytes(0..end),
        ];
        assert!(
            found
                .iter()
                .map(|found| found.as_ref().map(|piece| piece.get().to_vec()))
                .eq(right)
        );

        // Whoever wants the same gets it without a question, for as long as somebody has it.
        let again = far.ask(&parts[..5]).unwrap();
        assert_eq!(server.questions(), 0);
        assert_eq!(again[1].wait().unwrap().unwrap().get(), &server.bytes[3..9]);
        drop((asked, again, found));
        far.ask(&parts[..5]).unwrap();
        assert_eq!(server.questions(), 2);
    }

    #[test]
    fn one_question_is_not_about_too_much() {
        let far = Far::new(Server::new(0));
        let parts: Vec<_> = (0..100).map(|i| between(i << 20, (i + 1) << 20)).collect();
        assert_eq!(together(&parts, (0..100).collect()).len(), 13, "8 MB each");
        // One that is longer goes alone.
        let long = [between(0, 1 << 30), between(1 << 30, (1 << 30) + 5)];
        assert_eq!(together(&long, vec![0, 1]).len(), 2);
        assert!(far.ask(&[]).unwrap().is_empty());
    }

    /// Bytes at other places than somebody asked for look like any others.
    #[test]
    fn a_server_that_knows_no_parts_gives_no_wrong_bytes() {
        let server = Server::new(1000);
        server.knows_no_parts.store(true, Relaxed);
        let far = Far::new(server.clone());
        for part in [
            Part::Between(0, 10),
            Part::Between(10, 20),
            Part::Between(990, 1000),
            Part::Last(10),
        ] {
            let error = far.ask(&[wanted("", part)]).unwrap()[0].wait().err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("the server has sent 1000 bytes, and not the 10"),
                "{error}"
            );
        }
        let all = far.ask(&[between(0, 1000), wanted("", Part::Whole(1000))]).unwrap();
        assert!(all.iter().all(|all| all.wait().unwrap().unwrap().get() == server.bytes));
        let error = far.ask(&[wanted("", Part::Whole(999))]).unwrap()[0]
            .wait()
            .err()
            .unwrap();
        assert!(error.to_string().contains("more than 999 bytes"), "{error}");
    }

    #[test]
    fn a_file_that_ends_early_is_an_error() {
        let far = Far::new(Server::new(1000));
        let asked = far.ask(&[between(0, 10), between(500, 1001)]).unwrap();
        // They come together, so nobody knows which bytes these are.
        assert!(asked.iter().all(|asked| asked.wait().is_err()));
        assert!(far.ask(&[wanted("", Part::Last(1001))]).unwrap()[0].wait().is_err());
    }

    #[test]
    fn an_error_is_for_all_who_wait_and_not_for_later_ones() {
        let server = Server::new(1000);
        let far = Far::new(server.clone());
        server.fail(1);
        let asked = far.ask(&[between(0, 10), between(20, 30)]).unwrap();
        for asked in &asked {
            assert!(asked.wait().err().unwrap().to_string().contains("busy"));
        }
        assert_eq!(server.questions(), 1);
        // Even while somebody still has the error.
        assert!(far.ask(&[between(0, 10)]).unwrap()[0].wait().is_ok());
    }

    /// Those who want the same while a question goes out must not wait for ever if that goes wrong.
    #[test]
    fn a_question_that_nobody_can_send() {
        struct Broken(std::sync::Barrier, bool);

        impl Store for Broken {
            fn ask(&self, _: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
                self.0.wait();
                // The other one has time to ask for the same.
                std::thread::sleep(std::time::Duration::from_millis(20));
                assert!(!self.1, "a fault in the store");
                Err(Error::File("no network".into()))
            }

            fn size(&self) -> Result<u64> {
                Ok(10)
            }
        }

        for (panics, says) in [(false, "no network"), (true, "nobody has asked for this")] {
            let store = Arc::new(Broken(std::sync::Barrier::new(2), panics));
            let far = Far::new(store.clone());
            std::thread::scope(|scope| {
                let first = scope.spawn(|| far.ask(&[between(0, 5)]).map(drop));
                store.0.wait();
                let second = far.ask(&[between(0, 5)]).unwrap().remove(0);
                assert!(second.wait().err().unwrap().to_string().contains(says));
                assert_eq!(first.join().is_err(), panics);
            });
        }
    }

    /// Files that somebody can write. A new one is there once somebody waits for it.
    #[derive(Clone, Default)]
    struct Shelf(Arc<Lock<HashMap<String, Vec<u8>>>>);

    struct Coming(Shelf, String, Vec<u8>);

    impl Answer for Coming {
        fn wait(self: Box<Self>) -> Result<Option<Shared>> {
            let Coming(shelf, path, bytes) = *self;
            if bytes == b"too much" {
                return Err(Error::File("the server is full".into()));
            }
            shelf.0.lock().insert(path, bytes);
            Ok(None)
        }
    }

    impl Store for Shelf {
        fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
            let files = self.0.lock();
            let answer = |wanted: &Wanted| Box::new(Ready(Ok(files.get(&wanted.path).cloned()))) as Box<dyn Answer>;
            Ok(wanted.iter().map(answer).collect())
        }

        fn size(&self) -> Result<u64> {
            Err(Error::Unsupported("this is no file".into()))
        }

        fn put(&self, files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
            let coming = |(path, bytes)| Box::new(Coming(self.clone(), path, bytes)) as Box<dyn Answer>;
            Ok(files.into_iter().map(coming).collect())
        }

        fn delete(&self, paths: &[String]) -> Result<()> {
            self.0.lock().retain(|path, _| !paths.contains(path));
            match paths.iter().any(|path| path == "locked") {
                true => Err(Error::File("this one has to stay".into())),
                false => Ok(()),
            }
        }
    }

    #[test]
    fn nobody_gets_an_old_answer_about_a_new_file() {
        let far = Far::new(Arc::new(Shelf::default()));
        let ask = |path: &str| far.ask(&[wanted(path, Part::Whole(100))]).unwrap().remove(0);
        let get = |asked: &Asked| asked.wait().unwrap().map(|piece| piece.get().to_vec());
        let put = |path: &str, bytes: &[u8]| {
            let mut written = far.put(vec![(path.into(), bytes.into())]).unwrap();
            written.remove(0)
        };
        put("a", b"old").wait().unwrap();
        // Somebody has these all the time, so everybody else would get the same.
        let (old, other) = (ask("a"), ask("b"));
        assert_eq!((get(&old), get(&other)), (Some(b"old".into()), None));
        let written = [put("a", b"new"), put("b", b"b")];
        let early = ask("a");
        written.into_iter().for_each(|written| written.wait().unwrap());
        assert_eq!(
            (get(&ask("a")), get(&ask("b"))),
            (Some(b"new".into()), Some(b"b".into()))
        );
        assert_eq!((get(&old), get(&early)), (Some(b"old".into()), Some(b"old".into())));

        // After an error, nobody knows what the server has, so it gets the question again.
        let before = ask("a");
        put("a", b"too much").wait().unwrap_err();
        assert!(!Arc::ptr_eq(&before.coming, &ask("a").coming));
        let (before, stays) = (ask("a"), ask("b"));
        far.delete(&["a".into(), "locked".into()]).unwrap_err();
        assert_eq!((get(&before), get(&ask("a"))), (Some(b"new".into()), None));
        assert!(Arc::ptr_eq(&stays.coming, &ask("b").coming));
    }

    #[test]
    fn a_store_only_has_to_read() {
        let far = Far::new(Server::new(10));
        let put = far.put(vec![("a".into(), vec![])]).map(drop);
        for refused in [put, far.delete(&["a".into()]), far.store().sizes(&[]).map(drop)] {
            assert!(matches!(refused, Err(Error::Unsupported(_))));
        }
    }

    #[test]
    fn nobody_asks_for_no_bytes() {
        let server = Server::new(10);
        let none = [between(5, 5), between(5, 3), wanted("", Part::Last(0))];
        let far = Far::new(server.clone());
        let empty = |asked: &Asked| asked.wait().unwrap().unwrap().get().is_empty();
        assert!(far.ask(&none).unwrap().iter().all(empty));
        assert_eq!(server.questions(), 0);
    }

    #[test]
    fn several_threads_get_one_answer() {
        let server = Server::new(1000);
        let far = Far::new(server.clone());
        let asked = far.ask(&[between(100, 200)]).unwrap().remove(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| assert_eq!(asked.wait().unwrap().unwrap().get(), &server.bytes[100..200]));
            }
        });
        assert_eq!(server.questions(), 1);
    }

    #[test]
    fn a_small_piece_leaves_the_others() {
        let server = Server::new(100_000);
        let asked = Far::new(server.clone())
            .ask(&[between(0, 10), between(50_000, 100_000)])
            .unwrap();
        let [small, large] = [0, 1].map(|i| asked[i].wait().unwrap().unwrap());
        let size = |piece: &Piece| (*piece.bytes).as_ref().len();
        assert_eq!((size(&small), size(&large)), (100_000, 100_000));
        let (small, large) = (small.alone(), large.alone());
        assert_eq!((size(&small), size(&large)), (10, 100_000));
        assert!(small.get() == &server.bytes[..10] && large.as_ref() == &server.bytes[50_000..]);
    }

    /// What nobody has any more does not pile up.
    #[test]
    fn old_questions_are_forgotten() {
        let far = Far::new(Server::new(1 << 20));
        for start in 0..100_000 {
            far.ask(&[between(start, start + 1)]).unwrap();
        }
        assert!(far.coming.lock().len() < 10_000);
    }
}
