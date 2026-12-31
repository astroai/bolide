//! Files of servers whose bytes stay on a disk of this machine.
//!
//! A [`Cache`] is a folder that all processes of a machine can use at the same time, and later ones as well. None of
//! them waits for another one, and it does not matter when a process or the machine stops. That is so because of how
//! the bytes are kept:
//!
//! - A file of a server is here in shares of 16 MB, each in a file of its own. Its first page says from which
//!   [`Edition`] the bytes are, and that never changes. Another edition gets another file, which takes the place of the
//!   old one.
//! - A share has parts of 64 KB, and the first page also has a checksum for each that is there. Whoever writes a part
//!   puts its checksum there afterwards, and whoever reads it compares the two. If they do not fit, for whatever
//!   reason, the part is not there. Two who write the same part write the same bytes.
//!
//! Nobody gets old bytes from here: [`Cached`] asks the server about each file once more, in a way that it only sends
//! bytes if it has another edition.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use bolide_base::array::Shared;
use bolide_base::publish::Draft;
use bolide_base::system::{FileExt, try_lock, unlock};
use bolide_base::{Error, Result, pool};

use crate::{Answer, Edition, News, Part, Piece, Store, Wanted};

/// A part is there as a whole or not at all. No reader of this crate asks for less.
const PART: u64 = 1 << 16;
/// So many bytes of a file are in one file here. If there is no room any more, all of them go.
const SHARE: u64 = 1 << 24;
const PARTS: usize = (SHARE / PART) as usize;
/// What is in front of the bytes: first what it is, and then the checksums.
const HEAD: usize = 4096;
const SUMS: usize = HEAD - 8 * PARTS;
/// Another number for each way to write these files. Those of others are not for us.
const KIND: &[u8; 8] = b"bolide 1";
/// Tags are short. Whatever is longer than this is not kept.
const LONGEST_TAG: usize = 1024;
/// A file whose time is older than this gets a new one when somebody uses it. What nobody has used for longest goes
/// first.
const USED: Duration = Duration::from_secs(60);
/// A file without its name is from somebody who is writing it, or who had to stop.
const STOPPED: Duration = Duration::from_secs(3600);
/// Programs for backups leave a folder alone that has such a file: <https://bford.info/cachedir>.
const TAG: (&str, &str) = ("CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55\n");

/// A folder with what has come from servers.
#[derive(Debug)]
pub struct Cache {
    folder: PathBuf,
    most: u64,
}

/// What the first page of a share says.
struct Head {
    edition: Edition,
    sums: Vec<u64>,
}

impl Cache {
    /// A cache in this folder, which only its owner can read. It is made if it is not there. There are never many more
    /// than `most` bytes in it.
    pub fn new(folder: impl AsRef<Path>, most: u64) -> Result<Cache> {
        let make = || {
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            builder.recursive(true).create(folder.as_ref())?;
            let tag = folder.as_ref().join(TAG.0);
            if !tag.exists() {
                fs::write(tag, TAG.1)?;
            }
            Ok(())
        };
        make().map_err(|error: io::Error| Error::File(format!("{}: {error}", folder.as_ref().display())))?;
        let folder = folder.as_ref().to_owned();
        Ok(Cache { folder, most })
    }

    /// Where it is.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// How many bytes there may be.
    pub fn most(&self) -> u64 {
        self.most
    }

    fn path(&self, file: u128, share: u64) -> PathBuf {
        let name = format!("{file:032x}");
        self.folder.join(&name[..2]).join(format!("{}.{share}", &name[2..]))
    }

    /// The file with this share, whichever edition it is from.
    fn open(&self, file: u128, share: u64, writes: bool) -> Option<(File, Head)> {
        // Windows changes the time only of a file to which somebody can write.
        let mut options = OpenOptions::new();
        options.read(true).write(writes || cfg!(windows));
        let opened = options.open(self.path(file, share)).ok()?;
        let mut page = [0; HEAD];
        opened.read_exact_at(&mut page, 0).ok()?;
        let head = Head::of(&page, share)?;
        let about = opened.metadata().ok()?;
        if about.len() != HEAD as u64 + share_of(head.edition.size?, share) {
            return None;
        }
        if about.modified().ok()?.elapsed().is_ok_and(|time| time > USED) {
            let _ = opened.set_modified(SystemTime::now());
        }
        Some((opened, head))
    }

    /// The same, if it is from this edition.
    fn open_edition(&self, file: u128, share: u64, edition: &Edition) -> Option<(File, Head)> {
        self.open(file, share, false).filter(|(_, head)| head.is_from(edition))
    }

    /// Which edition of a file is here. The first share is always there for that, even if it has no bytes.
    fn edition(&self, file: u128) -> Option<Edition> {
        Some(self.open(file, 0, false)?.1.edition)
    }

    /// The parts that somebody has to ask for to have all of a range, from the first one up to the last one.
    fn missing(&self, file: u128, edition: &Edition, range: &Range<u64>) -> Range<u64> {
        let (mut first, mut last) = (u64::MAX, 0);
        for (share, range) in shares(range) {
            let sums = self.open_edition(file, share, edition).map(|(_, head)| head.sums);
            let is_there = |part: u64| {
                sums.as_ref()
                    .is_some_and(|sums| sums[(part % PARTS as u64) as usize] != 0)
            };
            for part in (range.start / PART..range.end.div_ceil(PART)).filter(|&part| !is_there(part)) {
                (first, last) = (first.min(part), last.max(part + 1));
            }
        }
        let end = (last * PART).min(edition.size.unwrap_or(0));
        first.saturating_mul(PART).min(end)..end
    }

    /// The bytes of a range, if all of them are here.
    fn read(&self, file: u128, edition: &Edition, range: &Range<u64>) -> Option<Shared> {
        let size = edition.size?;
        let whole = range.start / PART * PART..range.end.checked_next_multiple_of(PART)?.min(size);
        if range.is_empty() {
            return Some(Arc::new([]));
        }
        let mut bytes = vec![0; usize::try_from(whole.end.checked_sub(whole.start)?).ok()?];
        let mut rest = &mut bytes[..];
        for (share, range) in shares(&whole) {
            let (opened, head) = self.open_edition(file, share, edition)?;
            let (here, others) = rest.split_at_mut((range.end - range.start) as usize);
            rest = others;
            opened.read_exact_at(here, HEAD as u64 + range.start % SHARE).ok()?;
            for (part, bytes) in (range.start / PART..).zip(here.chunks(PART as usize)) {
                let should_be = head.sums[(part % PARTS as u64) as usize];
                if should_be != sum(bytes, part) {
                    if should_be != 0 {
                        // It is damaged, and has to come once more.
                        let _ = fs::remove_file(self.path(file, share));
                    }
                    return None;
                }
            }
        }
        let range = (range.start - whole.start) as usize..(range.end - whole.start) as usize;
        let bytes: Shared = Arc::new(bytes);
        Some(Arc::new(Piece { bytes, range }))
    }

    /// Keep bytes that begin at `start`. It is no error if that does not work, because they are only here to save time.
    fn keep(&self, file: u128, edition: &Edition, start: u64, bytes: &[u8]) {
        let (Some(size), end) = (edition.size, start + bytes.len() as u64) else {
            return;
        };
        let whole = start.next_multiple_of(PART)..if end == size { end } else { end / PART * PART };
        // Tags that are too long, and files of which nobody knows when they change.
        if edition.tag.as_ref().is_none_or(|tag| tag.len() > LONGEST_TAG)
            || whole.is_empty() && size > 0
            || end > size
            || bytes.len() as u64 > self.most / 2
        {
            return;
        }
        let keep = || {
            if (whole.start >= SHARE || whole.is_empty()) && self.open_edition(file, 0, edition).is_none() {
                self.write(file, edition, 0, &[])?;
            }
            for (_, range) in shares(&whole) {
                let bytes = &bytes[(range.start - start) as usize..(range.end - start) as usize];
                self.write(file, edition, range.start, bytes)?;
            }
            self.count((whole.end - whole.start).div_ceil(PART) as usize + 1)
        };
        if keep().is_err_and(|error: io::Error| error.kind() == io::ErrorKind::StorageFull) {
            // Others need the disk as well.
            let _ = self.shrink(self.most / 2);
        }
    }

    /// Write parts of one share.
    fn write(&self, file: u128, edition: &Edition, at: u64, bytes: &[u8]) -> io::Result<()> {
        let share = at / SHARE;
        let sums: Vec<u8> = (at / PART..)
            .zip(bytes.chunks(PART as usize))
            .flat_map(|(part, bytes)| sum(bytes, part).to_le_bytes())
            .collect();
        let write = |to: &File| {
            to.write_all_at(bytes, HEAD as u64 + at % SHARE)?;
            to.write_all_at(&sums, SUMS as u64 + at % SHARE / PART * 8)
        };
        let path = self.path(file, share);
        loop {
            let there = self.open(file, share, true);
            if let Some((opened, _)) = there.as_ref().filter(|(_, head)| head.is_from(edition)) {
                return write(opened);
            }
            // Another edition, or something that nobody can use.
            let replaces = there.is_some() || path.exists();
            let folder = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
            let (draft, new) = match Draft::new(&path, replaces, ".new") {
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir_all(folder)?;
                    Draft::new(&path, replaces, ".new")?
                }
                made => made?,
            };
            new.set_len(HEAD as u64 + share_of(edition.size.unwrap_or(0), share))?;
            new.write_all_at(&Head::page(edition, share), 0)?;
            write(&new)?;
            match draft.publish(new, false) {
                // Somebody else was quicker, and has other parts of it.
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                done => return done,
            }
        }
    }

    /// Note that so many parts are new, for all processes together: a file gets one byte for each. If they are many,
    /// make room.
    fn count(&self, parts: usize) -> io::Result<()> {
        let path = self.folder.join("new");
        let mut new = OpenOptions::new().create(true).append(true).open(path)?;
        new.write_all(&vec![b'.'; parts])?;
        if new.metadata()?.len() * PART > self.most / 8 {
            self.shrink(self.most - self.most / 8)?;
        }
        Ok(())
    }

    /// Delete what nobody has used for longest until there are no more than so many bytes.
    fn shrink(&self, most: u64) -> io::Result<()> {
        let mut options = OpenOptions::new();
        let new = options
            .create(true)
            .write(true)
            .truncate(false)
            .open(self.folder.join("new"))?;
        if try_lock(&new, false).is_err() {
            // Somebody is at it.
            return Ok(());
        }
        let _ = new.set_len(0);
        let mut files = Vec::new();
        for folder in fs::read_dir(&self.folder)?
            .flatten()
            .filter(|entry| entry.path().is_dir())
        {
            for file in fs::read_dir(folder.path())?.flatten() {
                let Ok(about) = file.metadata() else { continue };
                let time = about.modified()?;
                if file.file_name().as_encoded_bytes().starts_with(b".") {
                    if time.elapsed().is_ok_and(|time| time > STOPPED) {
                        let _ = fs::remove_file(file.path());
                    }
                    continue;
                }
                #[cfg(unix)]
                let bytes = std::os::unix::fs::MetadataExt::blocks(&about) * 512;
                #[cfg(not(unix))]
                let bytes = about.len();
                files.push((time, bytes, file.path()));
            }
        }
        files.sort_unstable();
        let mut bytes: u64 = files.iter().map(|file| file.1).sum();
        for (_, size, path) in files {
            if bytes <= most {
                break;
            }
            // Whoever has it open can still read it.
            if fs::remove_file(path).is_ok() {
                bytes -= size;
            }
        }
        unlock(&new)
    }
}

impl Head {
    /// Whoever reads a file may believe that two tags with the same time stand for the same bytes. What is here for a
    /// long time has to be sure.
    fn is_from(&self, edition: &Edition) -> bool {
        self.edition.size == edition.size && self.edition.tag == edition.tag
    }

    fn of(page: &[u8; HEAD], share: u64) -> Option<Head> {
        let (about, sums) = page.split_at(SUMS);
        let (about, sum_of_it) = about.split_last_chunk()?;
        if !about.starts_with(KIND) || u64::from_le_bytes(*sum_of_it) != sum(about, share) {
            return None;
        }
        let number = |at: usize| Some(u64::from_le_bytes(*about.get(at..)?.first_chunk()?));
        let text = |at: usize| {
            let length = number(at)? as usize;
            String::from_utf8(about.get(at + 8..)?.get(..length)?.to_vec()).ok()
        };
        let (size, tag) = (number(8)?, text(16)?);
        let time = text(24 + tag.len())?;
        let edition = Edition {
            size: Some(size),
            tag: Some(tag),
            time: Some(time).filter(|time| !time.is_empty()),
        };
        let sums = sums.as_chunks().0.iter().map(|&sum| u64::from_le_bytes(sum));
        Some(Head {
            edition,
            sums: sums.collect(),
        })
    }

    fn page(edition: &Edition, share: u64) -> Vec<u8> {
        let (tag, time) = (
            edition.tag.as_deref().unwrap_or(""),
            edition.time.as_deref().unwrap_or(""),
        );
        // A time that is not one says nothing.
        let time = if time.len() < 100 { time } else { "" };
        let mut page = KIND.to_vec();
        page.extend(edition.size.unwrap_or(0).to_le_bytes());
        for text in [tag, time] {
            page.extend((text.len() as u64).to_le_bytes());
            page.extend(text.as_bytes());
        }
        page.resize(SUMS - 8, 0);
        page.extend(sum(&page, share).to_le_bytes());
        page
    }
}

/// How many bytes of a file are in one of its shares.
fn share_of(size: u64, share: u64) -> u64 {
    size.saturating_sub(share.saturating_mul(SHARE)).min(SHARE)
}

/// The pieces of a range in each share.
fn shares(range: &Range<u64>) -> impl Iterator<Item = (u64, Range<u64>)> + use<> {
    let Range { start, end } = *range;
    let shares = start / SHARE..if start < end { end.div_ceil(SHARE) } else { 0 };
    shares.map(move |share| (share, start.max(share * SHARE)..end.min((share + 1) * SHARE)))
}

/// A number for some bytes and their place, which is another one if a disk or a program has made a mistake. It is never
/// 0, which stands for a part that is not there. It takes a tenth of the time that the bytes take from the system.
fn sum(bytes: &[u8], place: u64) -> u64 {
    const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |sum: u64, number: u64| (sum.rotate_left(26) ^ number).wrapping_mul(FACTOR);
    let mut sums = [1, 2, 3, 4].map(|i| mix(place, i));
    let (rows, rest) = bytes.as_chunks::<32>();
    for row in rows {
        for (sum, number) in sums.iter_mut().zip(row.as_chunks().0) {
            *sum = mix(*sum, u64::from_le_bytes(*number));
        }
    }
    let mut last = [0; 32];
    last[..rest.len()].copy_from_slice(rest);
    let last = last.as_chunks().0.iter().map(|&number| u64::from_le_bytes(number));
    let all = sums.into_iter().chain(last).fold(bytes.len() as u64, mix);
    (all ^ all >> 32).max(1)
}

/// A name of 128 bits for an address: FNV-1a.
fn name_of(address: &str) -> u128 {
    address
        .bytes()
        .fold(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d, |name, byte| {
            (name ^ u128::from(byte)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b)
        })
}

/// A store whose files stay in a [`Cache`].
///
/// Only files with a tag do, which S3 and most web servers give them. What this passes on is always from the edition
/// that the server has: a question about a file that is here says which edition that is, and the server sends its bytes
/// only if it has another one. A [`FarFile`](crate::FarFile) asks once for its edition, and then gets from the disk
/// what is there without a question.
pub struct Cached {
    store: Arc<dyn Store>,
    cache: Arc<Cache>,
    address: String,
}

impl Cached {
    /// The address has to be another one for each folder or file of each server.
    pub fn new(store: Arc<dyn Store>, cache: Arc<Cache>, address: impl Into<String>) -> Cached {
        let address = address.into();
        Cached { store, cache, address }
    }

    fn name(&self, path: &str) -> u128 {
        match path {
            "" => name_of(&self.address),
            _ => name_of(&format!("{}/{path}", self.address)),
        }
    }

    /// What to do for a part of a file whose edition nobody knows yet. If the disk has it, the server gets to hear
    /// which one that is.
    fn look_up(&self, wanted: Wanted) -> Plan {
        let file = self.name(&wanted.path);
        let known = self.cache.edition(file).filter(|edition| {
            let range = range_of(wanted.part, edition.size.unwrap_or(0));
            range.is_some_and(|range| self.cache.missing(file, edition, &range).is_empty())
        });
        let question = match wanted.part {
            Part::Whole(most) => Part::Whole(most),
            // Nobody knows where the parts begin that are there as a whole.
            Part::Last(count) => Part::Last(count.saturating_add(PART)),
            Part::Between(start, end) => {
                Part::Between(start / PART * PART, end.checked_next_multiple_of(PART).unwrap_or(end))
            }
        };
        Plan {
            file,
            wanted,
            known,
            is_open: false,
            question: Some(question),
        }
    }

    /// The same for somebody who has this edition of a file open. What is on the disk takes no question.
    fn look_up_edition(&self, wanted: Wanted, edition: &Edition) -> Plan {
        let file = self.name(&wanted.path);
        let range = range_of(wanted.part, edition.size.unwrap_or(0));
        let missing = range.map(|range| self.cache.missing(file, edition, &range));
        let question = missing.map_or(Some(wanted.part), |missing| {
            (!missing.is_empty()).then_some(Part::Between(missing.start, missing.end))
        });
        Plan {
            file,
            wanted,
            known: Some(edition.clone()),
            is_open: true,
            question,
        }
    }

    /// Ask for what these plans need.
    fn carry_out(
        &self,
        plans: Vec<Plan>,
        ask: impl FnOnce(&[Wanted]) -> Result<Vec<Box<dyn Answer>>>,
    ) -> Result<Vec<Box<dyn Answer>>> {
        let question = |plan: &Plan| {
            let path = plan.wanted.path.clone();
            plan.question.map(|part| Wanted { path, part })
        };
        let questions: Vec<_> = plans.iter().filter_map(question).collect();
        let answers = if questions.is_empty() {
            Vec::new()
        } else {
            ask(&questions)?
        };
        if answers.len() != questions.len() {
            let text = format!("{} questions have {} answers", questions.len(), answers.len());
            return Err(Error::Internal(text));
        }
        let mut answers = answers.into_iter();
        let with_answer = |plan: Plan| {
            let question = plan.question.and_then(|part| Some((part, answers.next()?)));
            Box::new(Planned {
                store: self.store.clone(),
                cache: self.cache.clone(),
                plan,
                question,
            }) as Box<dyn Answer>
        };
        Ok(plans.into_iter().map(with_answer).collect())
    }
}

/// Where a part is in a file of so many bytes, as far as the file has it.
fn range_of(part: Part, size: u64) -> Option<Range<u64>> {
    match part {
        Part::Whole(most) => (size <= most).then_some(0..size),
        Part::Last(count) => Some(size.saturating_sub(count)..size),
        Part::Between(start, end) => (start <= size).then_some(start..end.min(size)),
    }
}

impl Store for Cached {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let look_up = |wanted| Ok::<_, Error>(self.look_up(wanted));
        let plans = pool::map_each(wanted.to_vec(), pool::available(), look_up)?;
        let known: Vec<_> = plans.iter().map(|plan| plan.known.clone()).collect();
        self.carry_out(plans, |questions| self.store.ask_if_new(questions, &known))
    }

    fn ask_edition(&self, wanted: &[Wanted], edition: &Edition) -> Result<Vec<Box<dyn Answer>>> {
        if edition.size.is_none() || edition.tag.is_none() {
            return self.store.ask_edition(wanted, edition);
        }
        let look_up = |wanted| Ok::<_, Error>(self.look_up_edition(wanted, edition));
        let plans = pool::map_each(wanted.to_vec(), pool::available(), look_up)?;
        self.carry_out(plans, |questions| self.store.ask_edition(questions, edition))
    }

    fn size(&self) -> Result<u64> {
        self.store.size()
    }

    fn size_with_edition(&self) -> Result<(u64, Edition)> {
        self.store.size_with_edition()
    }

    fn folders(&self, path: &str) -> Result<Vec<String>> {
        self.store.folders(path)
    }

    fn sizes(&self, paths: &[String]) -> Result<Vec<Option<u64>>> {
        self.store.sizes(paths)
    }

    fn put(&self, files: Vec<(String, Vec<u8>)>) -> Result<Vec<Box<dyn Answer>>> {
        self.store.put(files)
    }

    fn delete(&self, paths: &[String]) -> Result<()> {
        self.store.delete(paths)
    }
}

/// How to get a part of a file.
struct Plan {
    file: u128,
    wanted: Wanted,
    /// The edition that is on the disk, or that somebody has open.
    known: Option<Edition>,
    is_open: bool,
    /// What the server has to answer, if anything.
    question: Option<Part>,
}

/// Bytes that come from the disk or from the server.
struct Planned {
    store: Arc<dyn Store>,
    cache: Arc<Cache>,
    plan: Plan,
    question: Option<(Part, Box<dyn Answer>)>,
}

impl Planned {
    /// The bytes, if the plan works out.
    fn find(cache: &Cache, plan: &Plan, news: Option<(Part, News)>) -> Option<(Shared, Edition)> {
        let edition = match news {
            Some((part, News::Bytes(bytes, edition))) => {
                let length = (*bytes).as_ref().len() as u64;
                let size = match part {
                    Part::Whole(_) => edition.size.unwrap_or(length),
                    _ => edition.size?,
                };
                let mut edition = Edition {
                    size: Some(size),
                    ..edition
                };
                let new = range_of(part, size).filter(|new| new.end - new.start == length)?;
                if let Some(open) = plan.known.as_ref().filter(|_| plan.is_open) {
                    if open.is_other(&edition) {
                        return None;
                    }
                    // Some servers say the tag only without the bytes. These have come after the server has said this
                    // one, and nobody uses them before it has said the same once more. So it was the same meanwhile.
                    edition.tag = edition.tag.or_else(|| open.tag.clone());
                }
                cache.keep(plan.file, &edition, new.start, (*bytes).as_ref());
                let range = range_of(plan.wanted.part, size)?;
                if new.start <= range.start && range.end <= new.end {
                    let range = (range.start - new.start) as usize..(range.end - new.start) as usize;
                    return Some((Arc::new(Piece { bytes, range }), edition));
                }
                edition
            }
            _ => plan.known.clone()?,
        };
        let range = range_of(plan.wanted.part, edition.size?)?;
        Some((cache.read(plan.file, &edition, &range)?, edition))
    }
}

impl Answer for Planned {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        Ok(self.wait_with_edition()?.map(|(bytes, _)| bytes))
    }

    fn wait_with_edition(self: Box<Self>) -> Result<Option<(Shared, Edition)>> {
        let Planned {
            store,
            cache,
            plan,
            question,
        } = *self;
        let found = match question {
            None => Planned::find(&cache, &plan, None),
            Some((part, answer)) => match answer.news() {
                Ok(News::Gone) => return Ok(None),
                Ok(news) => Planned::find(&cache, &plan, Some((part, news))),
                // Without a cache, the question would have been the same.
                Err(error) if plan.is_open || plan.known.is_none() && part == plan.wanted.part => return Err(error),
                // Some servers refuse a part that ends behind the end of the file, or a question about a tag.
                Err(_) => None,
            },
        };
        if found.is_some() {
            return Ok(found);
        }
        // Somebody has deleted it from the disk meanwhile, or the server has said too little or something else. Whoever
        // wants this part knows best what is wrong with the answer.
        let mut answers = store.ask(&[plan.wanted])?;
        let answer = answers
            .pop()
            .ok_or_else(|| Error::Internal("a question has no answer".into()))?;
        answer.wait_with_edition()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_page_says_what_it_was_told() {
        let time = Some("Thu, 31 Dec 2026 15:00:00 GMT".to_string());
        for (size, tag, time) in [(0, String::new(), None), (u64::MAX, "é".repeat(LONGEST_TAG / 2), time)] {
            let edition = Edition {
                size: Some(size),
                tag: Some(tag),
                time,
            };
            let mut page = [0; HEAD];
            page[..SUMS].copy_from_slice(&Head::page(&edition, 7));
            page[SUMS + 8] = 5;
            let head = Head::of(&page, 7).unwrap();
            assert_eq!(head.edition, edition);
            assert!(head.sums.len() == PARTS && head.sums[..3] == [0, 5, 0]);
            assert!(Head::of(&page, 8).is_none(), "this is another share");
            for i in [0, 7, 9, 20, SUMS - 9, SUMS - 1] {
                page[i] ^= 4;
                assert!(Head::of(&page, 7).is_none(), "byte {i}");
                page[i] ^= 4;
            }
        }
    }

    #[test]
    fn a_checksum_tells_of_every_byte() {
        let mut bytes: Vec<u8> = (0..1000_u32).map(|i| ((i * i) >> 5) as u8).collect();
        for length in [0, 1, 31, 32, 33, 1000] {
            let right = sum(&bytes[..length], 3);
            assert!(right != 0 && right != sum(&bytes[..length], 4));
            for i in 0..length {
                bytes[i] ^= 1 << (i % 8);
                assert_ne!(sum(&bytes[..length], 3), right, "byte {i} of {length}");
                bytes[i] ^= 1 << (i % 8);
            }
        }
        // Zeros are what a disk gives most often instead of the right bytes.
        assert_ne!(sum(&[0; 31], 0), sum(&[0; 32], 0));
        assert_ne!(sum(&[0; 64], 0), sum(&[0; 64], 1));
    }

    #[test]
    fn where_the_shares_begin() {
        let of = |start, end| shares(&(start..end)).collect::<Vec<_>>();
        assert_eq!(of(5, 5), []);
        assert_eq!(of(SHARE, SHARE), []);
        assert_eq!(of(0, SHARE), [(0, 0..SHARE)]);
        assert_eq!(
            of(SHARE - 1, 2 * SHARE + 1),
            [
                (0, SHARE - 1..SHARE),
                (1, SHARE..2 * SHARE),
                (2, 2 * SHARE..2 * SHARE + 1),
            ]
        );
        assert_eq!([0, 1, 2].map(|share| share_of(SHARE + 5, share)), [SHARE, 5, 0]);
        // This is what others call the hash of these bytes.
        assert_eq!(name_of("foobar"), 0x343e_1662_793c_64bf_6f0d_3597_ba44_6f18);
    }
}
