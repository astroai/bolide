//! A FITS file and its HDUs.
//!
//! The way to an HDU leads over the headers of all HDUs before it. What was found there belongs to what is known about
//! this version of the file, and nobody has to go there again.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;

use bolide::Image;
use bolide::disk::{self, Disk, Keep, Reading};
use bolide::image::Options;
use bolide_base::file::Bytes;
use bolide_base::files::{self, Fact};
use bolide_base::lock::{Lock, Once, process};
use bolide_base::memory::Buffer;
use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source, Version};
use bolide_compat::cards::Card;
use bolide_compat::errors::{self, Done, Fail};
use bolide_compat::header::Header;
use bolide_compat::packed::{self, Unpacked};
use bolide_compat::structure::{self, ASCII_TBL, Column, IMAGE_HDU};
use bolide_compat::{cards, names as compat_names, open, status};

use crate::about::{self, Columns};
use crate::cut;
use crate::guess::Guess;
use crate::names;
use crate::skim::Skim;
use crate::tables::{self, Reader, Table};

/// Headers have whole blocks, and so do data.
pub const BLOCK: u64 = 2880;
const CARD: u64 = 80;
/// Read so many blocks of a header at once at the beginning, and at most so many.
const FIRST_BLOCKS: u64 = 2;
const MOST_BLOCKS: u64 = 64;
/// Most headers are not longer than this.
const MOST_HEADERS: u64 = 1 << 14;
/// What comes first for somebody who opens a file. The first image is never compressed, so no table follows its header, and
/// a part of it can be anywhere.
fn first_reads(hdu: i64, needs: Needs) -> &'static [Range<u64>] {
    match (hdu, needs) {
        (0, Needs::Some | Needs::Boxes { .. }) => slice::from_ref(&(0..MOST_HEADERS)),
        _ => &disk::FIRST_READS,
    }
}

/// Let a disk begin with the header here and what follows it. Whoever opened the file has done that for the first ones.
pub(crate) fn begin_at(source: &dyn Source, start: u64) {
    if start >= disk::FIRST_READS[1].end {
        source
            .begin(&disk::FIRST_READS.map(|range| start.saturating_add(range.start)..start.saturating_add(range.end)));
    }
}

/// What somebody needs of an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs<'a> {
    /// All of its pixels.
    All,
    /// Some of them, or nobody knows.
    Some,
    /// So many columns and rows from each of these corners. A corner is a column and a row.
    Boxes { corners: &'a [i64], size: [i64; 2] },
}

/// What a name can lack, in the order in which CFITSIO tries it.
const ENDINGS: [&str; 7] = [".gz", ".bz2", ".Z", ".z", ".zip", "-z", "-gz"];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    /// An image that a table holds in compressed tiles.
    CompressedImage,
    AsciiTable,
    BinaryTable,
}

/// What the header of an HDU says.
pub struct Hdu {
    /// Counted from 0.
    pub index: usize,
    /// The first byte of the header.
    pub start: u64,
    pub kind: Kind,
    /// Where the data begin, and where the next HDU does.
    pub data: Range<u64>,
    pub header: Header,
    /// The type and the size of an image, also of a compressed one, in the order of NAXISn.
    pub bitpix: i32,
    pub axes: Vec<i64>,
    pub rows: i64,
    /// Bytes of a row.
    pub row: i64,
    /// Where the heap begins in the data, and its size.
    pub heap: i64,
    pub heap_size: i64,
    /// Those of a table. An image has two: its parameters and its pixels.
    pub columns: Vec<Column>,
    /// The scale of a compressed image.
    pub scale: f64,
    pub zero: f64,
    /// What users call the columns, once somebody has asked.
    pub(crate) names: Once<Columns>,
}

/// An HDU by its number, counted from 0, or by its name.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject))]
pub enum Which {
    Number(i64),
    Name(String),
}

/// What is known about one version of a file.
#[derive(Default)]
struct Known {
    facts: Lock<Facts>,
    /// The images that somebody has read. It takes longer to find out where the tiles of one are than to read some.
    images: Lock<HashMap<usize, Arc<Image>>>,
    tables: Lock<HashMap<usize, Arc<Table>>>,
}

#[derive(Clone, Default)]
struct Facts {
    /// Whether somebody has looked if the file is packed.
    was_seen: bool,
    /// The whole file, if it was packed with gzip or something else.
    unpacked: Option<Arc<dyn Source>>,
    /// Whether the end of the packed file was missing.
    is_cut: bool,
    /// Where the HDUs begin, and what the headers say that somebody has read.
    hdus: Vec<(u64, Option<Arc<Hdu>>)>,
    /// Where the one behind them begins.
    next: u64,
    /// How many there are, once somebody has looked for the last one.
    count: Option<usize>,
    numbers: HashMap<Vec<u8>, usize>,
    /// How often somebody has added something that was in the file, and how much of that is from before somebody has seen
    /// that nobody had written to the file.
    added: usize,
    sure: usize,
}

impl Facts {
    /// Remember an HDU. Another thread can have been here meanwhile.
    fn put(&mut self, index: usize, start: u64, next: u64, hdu: Option<Arc<Hdu>>) {
        self.added += 1;
        if index == self.hdus.len() {
            self.hdus.push((start, hdu));
            self.next = next;
        } else if let Some((_, known @ None)) = self.hdus.get_mut(index) {
            *known = hdu;
        }
    }
}

impl Fact for Known {
    fn memory(&self) -> usize {
        let images: usize = self.images.lock().values().map(|image| image.memory()).sum();
        let facts = self.facts.lock();
        let headers = facts.hdus.iter().filter_map(|(_, hdu)| hdu.as_ref());
        let headers: usize = headers.map(|hdu| hdu.memory()).sum::<usize>() + size_of_val(&facts.hdus[..]);
        let tables: usize = self.tables.lock().values().map(|table| table.memory()).sum();
        images + tables + headers + facts.unpacked.as_ref().map_or(0, |bytes| bytes.size() as usize)
    }
}

/// A FITS file that is open for reading.
#[derive(Clone)]
pub struct Fits {
    source: Arc<dyn Source>,
    file: Option<Arc<File>>,
    known: Arc<Known>,
    /// The HDU that the name of the file asked for. All others are counted from it.
    first: usize,
    /// Which copy of the tiles of an image stays.
    keep: Keep,
}

/// Two are the same if they are the same version of the same file, because everything else follows from that.
impl Hash for Fits {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.version(), self.first).hash(state);
    }
}

/// Why an HDU could not be read, as an exception says it.
pub(crate) fn error(what: impl std::fmt::Display, Fail(status): Fail) -> Error {
    let mut text = String::new();
    while let Some(message) = errors::pop() {
        // Messages quote cards, and those can hold any byte.
        let message = message.trim_ascii_end();
        if !message.is_empty() {
            let separator = if text.is_empty() { "" } else { "; " };
            text.push_str(separator);
            text.extend(
                message
                    .iter()
                    .map(|&c| if (b' '..=b'~').contains(&c) { c as char } else { '?' }),
            );
        }
    }
    let text = if text.is_empty() { status::text(status) } else { &text };
    Error::File(format!("{what} ({text})"))
}

/// The file at this path, which can lack some endings. `name` is what the caller asked for. For the rest, see
/// [`files::open_with`].
fn find_file(
    path: &str,
    name: &str,
    first: &[Range<u64>],
    start: u64,
    more: impl FnOnce(&File) -> Vec<Range<u64>>,
) -> Result<(Arc<File>, Option<Buffer>)> {
    let at_home = || Some(PathBuf::from(std::env::var_os("HOME")?).join(path.strip_prefix("~/")?));
    let at_home = if path.starts_with("~/") { at_home() } else { None };
    let place = at_home.as_deref().unwrap_or(Path::new(path));
    let mut file = files::open_with(place, first, start as usize, more);
    if let Err(Error::Missing(_)) = file {
        let packed = ENDINGS.iter().find_map(|ending| {
            let mut place = place.as_os_str().to_owned();
            place.push(ending);
            files::open(place).ok()
        });
        file = packed.map_or(file, |file| Ok((file, None)));
    }
    file.map_err(|error| {
        let why = error.text();
        let why = why
            .strip_prefix(path)
            .and_then(|why| why.strip_prefix(": "))
            .unwrap_or(why);
        let text = format!("Could not open FITS file: {name} ({why})");
        match error {
            Error::Missing(_) => Error::Missing(text),
            Error::Forbidden(_) => Error::Forbidden(text),
            _ => Error::File(text),
        }
    })
}

impl Fits {
    /// Open what a name asks for, see [`names`].
    pub fn open(name: &str) -> Result<Fits> {
        let parts = names::parse(name)?;
        errors::clear();
        let failed = |fail| error(format_args!("Could not open FITS file: {name}"), fail);
        let mut fits = if parts.has_section {
            // The file with nothing but this section, in memory. CFITSIO reads some names, such as `stdin.fits`, from
            // somewhere else, but none that has a folder.
            let folder = if parts.path.starts_with(['/', '~']) { "" } else { "./" };
            let in_folder = format!("{folder}{}{}", parts.path, parts.rest);
            let text = name;
            let name = compat_names::Existing::parse(in_folder.as_bytes()).map_err(failed)?;
            let cut = || {
                let storage = open::find(&name, false)?;
                let is_cut = storage.is_cut;
                let mut file = open::begin(&name, storage, false)?;
                if let Some(extension) = &name.extension {
                    open::go_to(&mut file, extension)?;
                }
                let file = open::copy_section(&mut file, &name, name.section.as_deref().unwrap_or_default())?;
                let first = file.current() as usize;
                Ok((file.storage().bytes().unwrap_or_default().to_vec(), first, is_cut))
            };
            let (bytes, first, is_cut) = match cut() {
                Err(Fail(status::NOT_IMAGE)) => {
                    return names::refuse(
                        text,
                        "a section selects pixels of an image, and this HDU is a table; pass row_slice= to \
                         torchfits.table.read",
                    );
                }
                cut => cut.map_err(failed)?,
            };
            if is_cut {
                cut::found(&find_file(parts.path, text, &[], 0, |_| Vec::new())?.0);
            }
            let fits = Fits {
                first,
                ..Fits::in_memory(bytes)
            };
            fits.check(text, &[])?;
            fits
        } else {
            let start = FIRST_BLOCKS * BLOCK;
            let (file, start) = find_file(parts.path, name, &disk::FIRST_READS, start, |_| Vec::new())?;
            Fits::new(file, start, name)?
        };
        if !parts.rest.is_empty() && !parts.has_section {
            let name = compat_names::Existing::parse(name.as_bytes()).map_err(failed)?;
            if let Some(extension) = name.extension {
                fits.first = fits.make(|fits| fits.go_to(&extension).map_err(failed))?;
            }
        }
        Ok(fits)
    }

    /// Open the file at this path. Brackets in it are a part of the path, and no extension or section.
    pub fn open_path(path: &str) -> Result<Fits> {
        let start = (FIRST_BLOCKS * BLOCK) as usize;
        let (file, start) = files::open_with(path, &disk::FIRST_READS, start, |_| Vec::new())?;
        Fits::new(file, start, path)
    }

    /// The image in an HDU of what a name asks for.
    pub fn open_image_of(name: &str, hdu: &Which, needs: Needs) -> Result<Arc<Image>> {
        Ok(Fits::open_with_image(name, hdu, needs)?.2)
    }

    /// The same with its file, and with the number of the HDU.
    pub fn open_with_image(name: &str, hdu: &Which, needs: Needs) -> Result<(Fits, i64, Arc<Image>)> {
        // The first two HDUs are found without everything that the headers say, which takes longer than a small image.
        if let &Which::Number(number @ 0..=1) = hdu
            && names::is_plain(name)
        {
            let mut guess = Guess::new(name, number as usize, needs);
            let first = first_reads(number, needs);
            let start = if number == 0 { MOST_HEADERS } else { first[0].end };
            if let Ok((file, start)) = find_file(name, name, first, start, |file| guess.ranges(file)) {
                let size = file.size();
                let (mut fits, was_seen) = Fits::begin(file);
                if let Some(image) = fits.known_image(number) {
                    return Ok((fits, number, image));
                }
                if let Some(image) = fits.open_first_image(number as usize, start, was_seen) {
                    guess.learn(size, image.layout());
                    return Ok((fits, number, image));
                }
            }
        }
        let fits = Fits::open(name)?;
        let number = match hdu {
            Which::Number(number) => *number,
            Which::Name(name) => fits.make(|fits| fits.find(name))?,
        };
        let image = fits.image(number)?;
        Ok((fits, number, image))
    }

    /// Make something of this version of the file. Afterwards, this looks whether another program has written to it
    /// meanwhile, so that whoever does this and opens the file within [`steady`] gets what is right.
    pub fn make<T>(&self, work: impl FnOnce(&Fits) -> Result<T>) -> Result<T> {
        let made = work(self);
        let Some(file) = &self.file else {
            return made;
        };
        let added = self.known.facts.lock().added;
        if !file.is_unchanged() {
            return file.check().and(made);
        }
        let mut facts = self.known.facts.lock();
        facts.sure = facts.sure.max(added);
        made
    }

    /// The same for a request to an image. Each of these looks at the file when it is done, unless that was unpacked.
    pub fn ask<T>(&self, image: &Image, work: impl FnOnce(&Image) -> Result<T>) -> Result<T> {
        if image.file().is_some() {
            work(image)
        } else {
            self.make(|_| work(image))
        }
    }

    /// The same as [`Fits::make`] for what follows from headers alone. If somebody has read these before, and the file was
    /// still the same afterwards, nobody has to look at it again.
    pub fn make_from_headers<T>(&self, work: impl FnOnce(&Fits) -> Result<T>) -> Result<T> {
        let made = work(self);
        let is_sure = {
            let facts = self.known.facts.lock();
            facts.sure == facts.added
        };
        if made.is_ok() && is_sure {
            made
        } else {
            self.make(|_| made)
        }
    }

    /// Whether another program has written to the file since it was opened, or whether [nobody can know](File::is_young).
    /// This is for those who cannot do all of their work within [`steady`].
    pub fn has_changed(&self) -> bool {
        self.file.as_ref().is_some_and(|file| !file.is_unchanged())
    }

    /// The image in one of the first two HDUs, if that is quickly found. One read takes the header, and also shows
    /// whether the file is packed. That can be the one that brought the `start` of the file.
    fn open_first_image(&mut self, index: usize, start: Option<Buffer>, was_seen: bool) -> Option<Arc<Image>> {
        if self.known_hdu(index).is_some() {
            return None;
        }
        let mut disk = self.disk().ok()?;
        // If somebody has seen the file, it can be one that was unpacked.
        if let Some(start) = start.filter(|_| !was_seen) {
            disk = disk.with_start(start);
        }
        if !was_seen {
            let start = if index == 0 {
                disk.read_at_least(MOST_HEADERS, 0..2)
            } else {
                disk.read(0..2)
            };
            let start = start.ok()?;
            if packed::is_packed([start[0], start[1]]) {
                return None;
            }
            self.keep_source(None);
        }
        let image = self.image_from(disk, index, None).ok()?;
        Some(self.keep_image(index, image))
    }

    /// A file that is open already, and of which the first bytes may be here. CFITSIO reads the first header at once, so a
    /// file that is none does not open.
    fn new(file: Arc<File>, start: Option<Buffer>, name: &str) -> Result<Fits> {
        let made = Fits::new_from(&file, start, name);
        // An error can come from bytes of another version of the file.
        made.inspect_err(|_| drop(file.check()))
    }

    fn new_from(file: &Arc<File>, start: Option<Buffer>, name: &str) -> Result<Fits> {
        let (mut fits, was_seen) = Fits::begin(file.clone());
        // If somebody has seen the file, it can be one that was unpacked.
        let mut known = start.as_deref().filter(|_| !was_seen).unwrap_or_default();
        if !was_seen {
            let read = || {
                let mut first = [0; 2];
                file.read_at(&mut first, 0).ok().map(|()| first)
            };
            let mut unpacked = None;
            if known
                .first_chunk()
                .copied()
                .or_else(read)
                .is_some_and(packed::is_packed)
            {
                known = &[];
                let all = packed::unpack(&file.read_all()?);
                unpacked = Some(all.map_err(|_| {
                    let why = "failed to uncompress file into memory (compress_open)";
                    Error::File(format!("Could not open FITS file: {name} ({why})"))
                })?);
            }
            fits.keep_source(unpacked);
        }
        fits.check(name, known)?;
        Ok(fits)
    }

    /// The file with what is known about it, and whether somebody has looked if it is packed. If not, it is taken as it
    /// is.
    fn begin(file: Arc<File>) -> (Fits, bool) {
        let known = file.known::<Known>();
        let (was_seen, unpacked, is_cut) = {
            let facts = known.facts.lock();
            (facts.was_seen, facts.unpacked.clone(), facts.is_cut)
        };
        if is_cut {
            cut::found(&file);
        }
        let fits = Fits {
            source: unpacked.unwrap_or_else(|| file.clone()),
            file: Some(file),
            known,
            first: 0,
            keep: Keep::Mapped,
        };
        (fits, was_seen)
    }

    /// Remember that somebody has looked, and the whole file if it was packed.
    fn keep_source(&mut self, unpacked: Option<Unpacked>) {
        let is_cut = unpacked.as_ref().is_some_and(|unpacked| unpacked.is_cut);
        if let Some(file) = self.file.as_ref().filter(|_| is_cut) {
            cut::found(file);
        }
        let source = unpacked.map(|Unpacked { bytes, .. }| Arc::new(Bytes(Arc::new(bytes))) as Arc<dyn Source>);
        let mut facts = self.known.facts.lock();
        (facts.was_seen, facts.unpacked, facts.is_cut) = (true, source.clone(), is_cut);
        drop(facts);
        if let Some(bytes) = source {
            self.source = bytes;
        }
    }

    pub fn in_memory(bytes: Vec<u8>) -> Fits {
        Fits {
            source: Arc::new(Bytes(Arc::new(bytes))),
            file: None,
            known: Arc::default(),
            first: 0,
            keep: Keep::Mapped,
        }
    }

    /// The same file for somebody who will read many small parts of its images, for which it can pay to keep a copy of
    /// all their tiles.
    pub fn for_many_parts(&self) -> Fits {
        let facts = Lock::new(self.known.facts.lock().clone());
        let (images, tables) = Default::default();
        Fits {
            known: Arc::new(Known { facts, images, tables }),
            keep: Keep::Copied,
            ..self.clone()
        }
    }

    /// Read the first header, of which the first bytes may be `known`.
    fn check(&self, name: &str, known: &[u8]) -> Result<()> {
        errors::clear();
        let header = self.load_with(0, known);
        let header = header.and_then(|header| header.ok_or(Fail(status::END_OF_FILE)));
        header.map_err(|fail| error(format_args!("Could not open FITS file: {name}"), fail))?;
        Ok(())
    }

    /// The same file as it is now, with nothing known about it.
    fn again(&self) -> Result<Fits> {
        let known = Arc::default();
        let Some(file) = &self.file else {
            return Ok(Fits { known, ..self.clone() });
        };
        let (first, keep) = (self.first, self.keep);
        let file = Arc::new(file.again()?);
        let name = file.path().display().to_string();
        Ok(Fits {
            first,
            keep,
            ..Fits::new(file, None, &name)?
        })
    }

    /// Where the bytes come from.
    pub fn source(&self) -> &Arc<dyn Source> {
        &self.source
    }

    /// The file on disk, if there is one.
    pub fn file(&self) -> Option<&Arc<File>> {
        self.file.as_ref()
    }

    /// The version of the file on disk, if there is one.
    pub fn version(&self) -> Option<Version> {
        self.file.as_ref().and_then(|file| file.version())
    }

    /// Whether the file on disk is packed as a whole, so that nobody can change it in its place.
    pub fn is_packed(&self) -> bool {
        self.known.facts.lock().unpacked.is_some()
    }

    /// The HDU that the name of the file asked for, counted from 0.
    pub fn first(&self) -> usize {
        self.first
    }

    /// The number of an HDU, counted from [`Fits::first`].
    pub fn number(&self, hdu: &Which) -> Result<i64> {
        match hdu {
            Which::Number(number) => Ok(*number),
            Which::Name(name) => self.find(name),
        }
    }

    fn index(&self, number: i64) -> Option<usize> {
        usize::try_from(number).ok()?.checked_add(self.first)
    }

    /// An HDU, counted from [`Fits::first`]. `reader` is who asks, for the message.
    pub fn hdu(&self, number: i64, reader: &str) -> Result<Arc<Hdu>> {
        let cannot = || format!("{reader}: could not move to HDU");
        let index = self.index(number).ok_or_else(|| Error::File(cannot()))?;
        errors::clear();
        let hdu = self.load(index).map_err(|fail| error(cannot(), fail))?;
        hdu.ok_or_else(|| Error::File(cannot()))
    }

    /// The HDU with this index, or None behind the last one.
    fn load(&self, index: usize) -> Done<Option<Arc<Hdu>>> {
        self.load_with(index, &[])
    }

    /// The same if the first bytes of it may be `known`.
    fn load_with(&self, index: usize, known: &[u8]) -> Done<Option<Arc<Hdu>>> {
        if let Some(hdu) = self.known_hdu(index) {
            return Ok(Some(hdu));
        }
        let Some(start) = self.start(index)? else {
            return Ok(None);
        };
        let hdu = Arc::new(self.read(index, start, known)?);
        let mut facts = self.known.facts.lock();
        facts.put(index, start, hdu.data.end, Some(hdu.clone()));
        Ok(Some(hdu))
    }

    fn known_hdu(&self, index: usize) -> Option<Arc<Hdu>> {
        let facts = self.known.facts.lock();
        facts.hdus.get(index).and_then(|(_, hdu)| hdu.clone())
    }

    /// Where the header of the HDU with this index begins, or None behind the last one.
    fn start(&self, index: usize) -> Done<Option<u64>> {
        let mut skim = Skim::default();
        loop {
            let (known, start) = {
                let facts = self.known.facts.lock();
                match facts.hdus.get(index) {
                    Some((start, _)) => return Ok(Some(*start)),
                    None => (facts.hdus.len(), facts.next),
                }
            };
            if start >= self.source.size() {
                return Ok(None);
            }
            if known == index {
                return Ok(Some(start));
            }
            self.pass(known, start, &mut skim)?;
        }
    }

    /// The image in an HDU, counted from [`Fits::first`], ready to give its pixels. Each request to it looks at the file
    /// when it is done, so nobody needs [`Fits::make`] for that.
    pub fn image(&self, number: i64) -> Result<Arc<Image>> {
        if let Some(image) = self.known_image(number) {
            return Ok(image);
        }
        errors::clear();
        let start = self.index(number).map(|index| (index, self.start(index)));
        let no_image = |why: &str| self.make(|_| Err(Error::File(why.into())));
        let Some((index, Ok(Some(start)))) = start else {
            return no_image("Could not move to HDU");
        };
        if self.known_hdu(index).is_some_and(|hdu| !hdu.is_image()) {
            return no_image("Could not read image parameters");
        }
        match self.open_image(index, Some(start)) {
            Ok(image) => Ok(self.keep_image(index, image)),
            Err(error) => self.make(|fits| Err(fits.why_no_image(number, &error))),
        }
    }

    /// The table in an HDU, counted from [`Fits::first`], ready to give its rows.
    pub fn table(&self, number: i64) -> Result<Arc<Table>> {
        let index = self.index(number);
        if let Some(table) = index.and_then(|index| self.known.tables.lock().get(&index).cloned()) {
            return Ok(table);
        }
        let hdu = self.hdu(number, "read_table")?;
        let size = self.source.size();
        let table = Arc::new(if about::is_packed(&hdu) {
            Table::unpacked(&hdu, Arc::new(hdu.unpacked()?), size)?
        } else {
            Table::new(&hdu, size)?
        });
        self.known.tables.lock().insert(hdu.index, table.clone());
        Ok(table)
    }

    /// What reads the rows of a table.
    pub fn reader<'a>(&'a self, table: &'a Table, threads: usize) -> Reader<'a> {
        let is_plain = self.source.whole().is_none();
        Reader {
            table,
            source: &*self.source,
            file: self.file.as_deref().filter(|_| is_plain),
            threads,
        }
    }

    /// The image in an HDU, if somebody has asked for it before.
    pub fn known_image(&self, number: i64) -> Option<Arc<Image>> {
        let index = self.index(number)?;
        self.known.images.lock().get(&index).cloned()
    }

    fn keep_image(&self, index: usize, image: Image) -> Arc<Image> {
        let image = Arc::new(image);
        let old = self.known.images.lock().insert(index, image.clone());
        drop(old);
        image
    }

    fn open_image(&self, index: usize, start: Option<u64>) -> bolide::Result<Image> {
        self.image_from(self.disk()?, index, start)
    }

    /// Where an image reads its bytes.
    fn disk(&self) -> bolide::Result<Disk> {
        match (self.source.whole(), &self.file) {
            (Some(bytes), _) => Ok(Disk::from_memory(bytes)),
            (None, Some(file)) => Ok(Disk::of(file, Reading::default())),
            (None, None) => Err(bolide::Error::File("its bytes are not here".into())),
        }
    }

    fn image_from(&self, disk: Disk, index: usize, start: Option<u64>) -> bolide::Result<Image> {
        let options = Options {
            hdu: Some(index),
            header: start,
            index: None,
            cell_px: None,
            keep: self.keep,
            reading: Reading::default(),
        };
        Image::from(disk, &options)
    }

    /// What a user can understand about an HDU that did not open as an image.
    fn why_no_image(&self, number: i64, error: &bolide::Error) -> Error {
        let Ok(hdu) = self.hdu(number, "") else {
            return Error::File("Could not move to HDU".into());
        };
        if !hdu.is_image() {
            return Error::File("Could not read image parameters".into());
        }
        if hdu.axes.len() > bolide::layout::MOST_AXES {
            return Error::File(format!(
                "torchfits supports FITS images with at most {} axes; got NAXIS={}",
                bolide::layout::MOST_AXES,
                hdu.axes.len()
            ));
        }
        if about::kind(&hdu) == "RANDOM_GROUPS" {
            return Error::File(
                "Random Groups FITS images (GROUPS=T) are not a single image: read them with torchfits.read(path, \
                 hdu=0), which returns torchfits.hdu.RandomGroups"
                    .into(),
            );
        }
        let cells = if hdu.kind == Kind::Image {
            hdu.heap
        } else {
            hdu.row.saturating_mul(hdu.rows)
        };
        let declared = cells.saturating_add(hdu.heap_size);
        let (end, size) = (declared.saturating_add_unsigned(hdu.data.start), self.source.size());
        if end > size as i64 {
            return Error::File(format!(
                "FITS image is truncated: its header declares {declared} data bytes through offset {end} but the file \
                 holds only {size} bytes; the copy is incomplete or the header is corrupt"
            ));
        }
        Error::File(format!("Error reading image data: {error}"))
    }

    /// Find out where the HDU behind this one begins. That needs little of the header if it is a usual one.
    fn pass(&self, index: usize, start: u64, skim: &mut Skim) -> Done {
        let next = if index == 0 {
            None
        } else {
            skim.next(&*self.source, start).ok().flatten()
        };
        let (next, hdu) = match next {
            Some(next) => (next, None),
            None => {
                let hdu = self.read(index, start, skim.known(start))?;
                (hdu.data.end, Some(Arc::new(hdu)))
            }
        };
        self.known.facts.lock().put(index, start, next, hdu);
        Ok(())
    }

    /// Read a header, of which the first bytes may be `known`.
    fn read(&self, index: usize, start: u64, known: &[u8]) -> Done<Hdu> {
        let size = self.source.size();
        if known.is_empty() {
            begin_at(&*self.source, start);
        }
        let mut more = |cards: &mut Vec<Card>| {
            let at = start + cards.len() as u64 * CARD;
            // As many as there are already.
            let blocks = (cards.len() as u64 * CARD / BLOCK).clamp(FIRST_BLOCKS, MOST_BLOCKS);
            // The last block can be cut. That is an error only for somebody who needs what it lacks.
            let count = (size.saturating_sub(at) / CARD).min(blocks * BLOCK / CARD) as usize;
            if count == 0 {
                return Err(Fail(status::END_OF_FILE));
            }
            let known = cards.len();
            cards.resize(known + count, [0; CARD as usize]);
            let done = self.source.read_at(cards[known..].as_flattened_mut(), at);
            done.map_err(|error| {
                errors::push(error.text());
                Fail(status::READ_ERROR)
            })
        };
        let cards = structure::Cards {
            found: known.as_chunks().0.to_vec(),
            more: &mut more,
        };
        understand(cards, index, start)
    }

    /// How many HDUs the file has.
    ///
    /// The count ends at the first header that cannot be read. Anything may follow after the last HDU, but the
    /// beginning of a header says that one was cut or damaged there.
    pub fn count(&self) -> Result<usize> {
        if let Some(count) = self.known.facts.lock().count {
            return Ok(count);
        }
        errors::clear();
        let mut skim = Skim::default();
        let (count, end) = loop {
            let (count, end) = {
                let facts = self.known.facts.lock();
                (facts.hdus.len(), facts.next)
            };
            if end >= self.source.size() || self.pass(count, end, &mut skim).is_err() {
                break (count, end);
            }
        };
        let mut start = [0; 9];
        let is_there = end.saturating_add(9) <= self.source.size() && self.source.read_at(&mut start, end).is_ok();
        // What a packed file lacks shows when it is unpacked.
        let is_on_disk = self.source.version().is_some();
        if is_on_disk && is_there && (&start == b"SIMPLE  =" || &start == b"XTENSION=") {
            let name = self.file.as_ref().map(|file| file.path().display().to_string());
            return Err(Error::File(format!(
                "FITS file appears truncated or corrupt: the HDU scan parsed {count} HDU(s) but another HDU header at \
                 byte {end} could not be parsed: {}",
                name.unwrap_or_default()
            )));
        }
        let mut facts = self.known.facts.lock();
        facts.count = Some(count);
        facts.added += 1;
        Ok(count)
    }

    /// The number of the first HDU with this EXTNAME or HDUNAME, counted from [`Fits::first`].
    pub fn find(&self, name: &str) -> Result<i64> {
        let key = name.trim_ascii().to_ascii_uppercase().into_bytes();
        if name.is_empty() {
            return Err(Error::File("HDU name cannot be empty".into()));
        }
        let known = self.known.facts.lock().numbers.get(&key).copied();
        let index = match known {
            Some(index) => index,
            None => {
                errors::clear();
                let index = self.search(None, name.as_bytes(), 0).map_err(|Fail(why)| {
                    let why = status::text(why);
                    Error::File(format!("Could not resolve HDU name '{name}': {why}"))
                })?;
                self.known.facts.lock().numbers.insert(key, index);
                index
            }
        };
        Ok(index as i64 - self.first as i64)
    }

    /// The number of a table. An image can have the same name as a table, and then it does not count.
    pub fn number_of_table(&self, hdu: &Which) -> Result<i64> {
        if let Which::Name(name) = hdu {
            let name = name.trim_ascii().as_bytes();
            let mut hdus = (0..).map_while(|index| self.load(index).ok().flatten());
            let is_table = |hdu: &Hdu| matches!(hdu.kind, Kind::AsciiTable | Kind::BinaryTable);
            if let Some(hdu) = hdus.find(|hdu| is_table(hdu) && hdu.is_named(name)) {
                return Ok(hdu.index as i64 - self.first as i64);
            }
        }
        self.number(hdu)
    }

    fn go_to(&self, extension: &compat_names::Extension) -> Done<usize> {
        let found = match extension {
            compat_names::Extension::Number(number) => {
                let index = *number as usize;
                self.load(index)
                    .and_then(|hdu| hdu.map(|_| index).ok_or(Fail(status::END_OF_FILE)))
            }
            compat_names::Extension::Name { kind, name, version } => {
                let kind = usize::try_from(*kind).ok();
                self.search(kind, name, i64::from(*version))
            }
        };
        found.inspect_err(|_| {
            errors::push("ffopen could not move to the specified extension:");
            match extension {
                compat_names::Extension::Number(number) => {
                    errors::push(format!(
                        " extension number {number} doesn't exist or couldn't be opened."
                    ));
                }
                compat_names::Extension::Name { name, version, .. } => {
                    errors::push_line([b" extension with EXTNAME = ", &name[..], b","].concat());
                    if *version != 0 {
                        errors::push(format!("           and with EXTVERS = {version},"));
                    }
                    errors::push(" doesn't exist or couldn't be opened.");
                }
            }
        })
    }

    /// The first HDU with this name, and with this type and version if they matter.
    fn search(&self, kind: Option<usize>, name: &[u8], version: i64) -> Done<usize> {
        const KINDS: [&[Kind]; 3] = [
            &[Kind::Image, Kind::CompressedImage],
            &[Kind::AsciiTable],
            &[Kind::BinaryTable, Kind::CompressedImage],
        ];
        for index in 0.. {
            let Ok(Some(hdu)) = self.load(index) else { break };
            let fits = kind
                .and_then(|kind| KINDS.get(kind))
                .is_none_or(|kinds| kinds.contains(&hdu.kind));
            if fits && hdu.is_named(name) && (version == 0 || hdu.integer(b"EXTVER").unwrap_or(1) == version) {
                return Ok(index);
            }
        }
        Err(Fail(status::BAD_HDU_NUM))
    }
}

/// What the cards of a header say about the HDU that begins at `start`.
fn understand(cards: structure::Cards<'_>, index: usize, start: u64) -> Done<Hdu> {
    let hdu = structure::read(cards, index, start as i64)?;
    let layout = hdu.layout;
    let is_compressed = layout.compressimg != 0;
    let mut hdu = Hdu {
        index,
        start,
        kind: match layout.hdutype {
            _ if is_compressed => Kind::CompressedImage,
            IMAGE_HDU => Kind::Image,
            ASCII_TBL => Kind::AsciiTable,
            _ => Kind::BinaryTable,
        },
        data: layout.datastart as u64..hdu.next as u64,
        header: hdu.header,
        bitpix: if is_compressed { layout.zbitpix } else { hdu.bitpix },
        axes: hdu.axes,
        rows: layout.numrows,
        row: layout.rowlength,
        heap: layout.heapstart,
        heap_size: layout.heapsize,
        columns: hdu.columns,
        scale: layout.cn_bscale,
        zero: layout.cn_bzero,
        names: Once::new(),
    };
    if is_compressed {
        hdu.axes = layout.znaxis[..layout.zndim as usize].to_vec();
    }
    Ok(hdu)
}

/// A file that somebody keeps open, whatever its name leads to later.
pub struct Held {
    name: String,
    state: Lock<State>,
}

#[derive(Clone, Default)]
enum State {
    /// Another thread was at work on it when the parent of this process made it.
    #[default]
    Lost,
    /// With the process that opened it.
    Open(Fits, u32),
    Closed,
}

impl Held {
    pub fn new(fits: Fits, name: &str) -> Held {
        Held {
            name: name.to_owned(),
            state: Lock::new(State::Open(fits, process())),
        }
    }

    /// The file as it is now, or None if somebody has closed it. Another program may have written to it since the last
    /// call. In a child process, it is opened once more, because threads of the parent may have been at work on it.
    pub fn now(&self) -> Result<Option<Fits>> {
        let state = self.state.lock().clone();
        let us = process();
        let (now, is_ours) = match state {
            State::Closed => return Ok(None),
            State::Lost => (Fits::open(&self.name)?, false),
            State::Open(fits, owner) => {
                if owner == us && fits.file.as_ref().is_none_or(|file| file.is_unchanged()) {
                    return Ok(Some(fits));
                }
                let now = fits.again();
                if owner != us {
                    std::mem::forget(fits);
                }
                (now?, owner == us)
            }
        };
        let mut state = self.state.lock();
        // Somebody else can have closed it meanwhile, and then it stays closed.
        if matches!(*state, State::Closed) {
            return Ok(None);
        }
        let old = std::mem::replace(&mut *state, State::Open(now.clone(), us));
        drop(state);
        if !is_ours {
            std::mem::forget(old);
        }
        Ok(Some(now))
    }

    /// The file as the last call found it. Nobody asks the system here whether it is still the same, so this is only for
    /// work that finds out afterwards. The result is None if it is not known, and then [`Held::now`] tells more.
    pub fn last(&self) -> Option<Fits> {
        match &*self.state.lock() {
            State::Open(fits, owner) if *owner == process() => Some(fits.clone()),
            _ => None,
        }
    }

    /// Make something of the file as it is now, and make it again if another program writes to it meanwhile. `closed` is
    /// what to say if somebody has closed it.
    pub fn make<T: Hash>(&self, closed: &str, mut work: impl FnMut(&Fits) -> Result<T>) -> Result<T> {
        self.watch(closed, |fits| fits.make(&mut work))
    }

    /// The same for a request to one of its images.
    pub fn ask<T: Hash>(&self, closed: &str, number: i64, mut work: impl FnMut(&Image) -> Result<T>) -> Result<T> {
        self.watch(closed, |fits| match fits.known_image(number) {
            Some(image) => fits.ask(&image, &mut work),
            // If there is no such image, another program may be writing to the file.
            None => fits.make(|fits| work(&*fits.image(number)?)),
        })
    }

    /// Do something that looks at the file at its end, until nobody has written to the file meanwhile.
    fn watch<T: Hash>(&self, closed: &str, mut work: impl FnMut(&Fits) -> Result<T>) -> Result<T> {
        // If nobody has written to the file until the end, nobody had before, and one question to the system is enough.
        let mut last = self.last();
        steady(|| {
            let fits = match last.take() {
                Some(fits) => fits,
                None => self.now()?.ok_or_else(|| Error::File(closed.into()))?,
            };
            work(&fits)
        })
    }

    pub fn close(&self) {
        let old = std::mem::replace(&mut *self.state.lock(), State::Closed);
        if let State::Open(_, owner) = &old
            && *owner != process()
        {
            std::mem::forget(old);
        }
    }

    pub fn is_closed(&self) -> bool {
        matches!(*self.state.lock(), State::Closed)
    }
}

impl std::fmt::Display for Which {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Which::Number(number) => write!(f, "{number}"),
            Which::Name(name) => write!(f, "'{name}'"),
        }
    }
}

/// The place and the header, because everything else follows from these.
impl Hash for Hdu {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.index, self.start).hash(state);
        state.write(self.header.cards().as_flattened());
    }
}

impl Hdu {
    pub fn is_image(&self) -> bool {
        matches!(self.kind, Kind::Image | Kind::CompressedImage)
    }

    fn memory(&self) -> usize {
        size_of::<Hdu>() + self.header.cards().len() * 88 + self.columns.len() * size_of::<Column>()
    }

    /// The value of the first card with this name, as it is written.
    pub fn value(&self, name: &[u8]) -> Option<Vec<u8>> {
        let at = self.header.find(name, 0)?;
        cards::parse(cards::text(&self.header.cards()[at]))
            .ok()
            .map(|(value, _)| value)
    }

    pub fn string(&self, name: &[u8]) -> Option<Vec<u8>> {
        cards::string(&self.value(name)?).ok()
    }

    pub fn integer(&self, name: &[u8]) -> Option<i64> {
        cards::integer(&self.value(name)?).ok()
    }

    /// What the header of a compressed table would say if it were not compressed.
    pub fn unpacked(&self) -> Result<Hdu> {
        let mut found = tables::packed::plain_cards(self.header.cards())?;
        let mut end = [b' '; CARD as usize];
        end[..3].copy_from_slice(b"END");
        found.push(end);
        let more = &mut |_: &mut Vec<Card>| Err(Fail(status::END_OF_FILE));
        let hdu = understand(structure::Cards { found, more }, self.index, self.start);
        errors::clear();
        hdu.map_err(|Fail(code)| {
            let what = status::text(code);
            Error::Argument(format!(
                "corrupt tile-compressed table: its columns make no table ({what})"
            ))
        })
    }

    fn is_named(&self, name: &[u8]) -> bool {
        let has = |root: &[u8]| {
            self.string(root)
                .is_some_and(|value| bolide_compat::header::matches(name, &value, false).1)
        };
        has(b"EXTNAME") || has(b"HDUNAME")
    }
}
