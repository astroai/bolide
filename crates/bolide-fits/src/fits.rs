//! A FITS file and its HDUs.
//!
//! The way to an HDU leads over the headers of all HDUs before it. What was found there belongs to what is known about
//! this version of the file, and nobody has to go there again.

use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::files::{self, Fact};
use bolide_base::lock::Lock;
use bolide_base::{Error, File, Result, Source, Version};
use bolide_compat::cards::Card;
use bolide_compat::errors::{self, Done, Fail};
use bolide_compat::header::Header;
use bolide_compat::structure::{self, ASCII_TBL, Column, IMAGE_HDU};
use bolide_compat::{cards, names as compat_names, open, packed, status};

use crate::names;

/// Headers have whole blocks, and so do data.
pub const BLOCK: u64 = 2880;
const CARD: u64 = 80;
/// Read so many blocks of a header at once at the beginning, and at most so many.
const FIRST_BLOCKS: u64 = 2;
const MOST_BLOCKS: u64 = 64;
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
}

/// What is known about one version of a file.
#[derive(Default)]
struct Known(Lock<Facts>);

#[derive(Default)]
struct Facts {
    /// Whether somebody has looked if the file is packed.
    was_seen: bool,
    /// The whole file, if it was packed with gzip or something else.
    unpacked: Option<Arc<dyn Source>>,
    hdus: Vec<Arc<Hdu>>,
    /// How many there are, once somebody has looked for the last one.
    count: Option<usize>,
    numbers: HashMap<Vec<u8>, usize>,
}

impl Fact for Known {
    fn memory(&self) -> usize {
        let facts = self.0.lock();
        let headers: usize = facts.hdus.iter().map(|hdu| hdu.memory()).sum();
        headers + facts.unpacked.as_ref().map_or(0, |bytes| bytes.size() as usize)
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
}

/// Why an HDU could not be read, as an exception says it.
fn error(what: impl std::fmt::Display, Fail(status): Fail) -> Error {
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

impl Fits {
    /// Open what a name asks for, see [`names`].
    pub fn open(name: &str) -> Result<Fits> {
        let parts = names::parse(name)?;
        errors::clear();
        let failed = |fail| error(format_args!("Could not open FITS file: {name}"), fail);
        let mut fits = if parts.has_section {
            // The file with nothing but this section, in memory.
            let name = compat_names::Existing::parse(name.as_bytes()).map_err(failed)?;
            let cut = || {
                let mut file = open::begin(&name, open::find(&name, false)?, false)?;
                if let Some(extension) = &name.extension {
                    open::go_to(&mut file, extension)?;
                }
                let file = open::copy_section(&mut file, &name, name.section.as_deref().unwrap_or_default())?;
                let first = file.current() as usize;
                Ok((file.storage().bytes().unwrap_or_default().to_vec(), first))
            };
            let (bytes, first) = cut().map_err(failed)?;
            Fits {
                first,
                ..Fits::in_memory(bytes)
            }
        } else {
            Fits::open_file(parts.path, name)?
        };
        // CFITSIO reads the first header at once, so a file that is none does not open.
        fits.load(0)
            .map_err(failed)?
            .ok_or_else(|| failed(Fail(status::END_OF_FILE)))?;
        if !parts.rest.is_empty() && !parts.has_section {
            let name = compat_names::Existing::parse(name.as_bytes()).map_err(failed)?;
            if let Some(extension) = name.extension {
                fits.first = fits.go_to(&extension).map_err(failed)?;
            }
        }
        Ok(fits)
    }

    /// Open a file by its path.
    fn open_file(path: &str, name: &str) -> Result<Fits> {
        let place = |ending: &str| match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
            (Some(rest), Some(home)) => PathBuf::from(home).join(format!("{rest}{ending}")),
            _ => PathBuf::from(format!("{path}{ending}")),
        };
        let mut file = files::open(place(""));
        if let Err(Error::Missing(_)) = file {
            let packed = ENDINGS.iter().find_map(|ending| files::open(place(ending)).ok());
            file = packed.map_or(file, Ok);
        }
        let file = file.map_err(|error| {
            let text = format!("Could not open FITS file: {name} ({})", error.text());
            match error {
                Error::Missing(_) => Error::Missing(text),
                Error::Forbidden(_) => Error::Forbidden(text),
                _ => Error::File(text),
            }
        })?;
        Fits::new(file, name)
    }

    pub fn new(file: Arc<File>, name: &str) -> Result<Fits> {
        let known = file.known::<Known>();
        let (was_seen, unpacked) = {
            let facts = known.0.lock();
            (facts.was_seen, facts.unpacked.clone())
        };
        let mut source = unpacked;
        if !was_seen {
            let mut start = [0; 2];
            if file.size() >= 2 && file.read_at(&mut start, 0).is_ok() && packed::is_packed(start) {
                let unpacked = packed::unpack(&file.read_range(0..file.size())?);
                let bytes = unpacked.map_err(|_| {
                    let why = "failed to uncompress file into memory (compress_open)";
                    Error::File(format!("Could not open FITS file: {name} ({why})"))
                })?;
                source = Some(Arc::new(Bytes(Arc::new(bytes))));
            }
            let mut facts = known.0.lock();
            (facts.was_seen, facts.unpacked) = (true, source.clone());
        }
        Ok(Fits {
            source: source.unwrap_or_else(|| file.clone()),
            file: Some(file),
            known,
            first: 0,
        })
    }

    pub fn in_memory(bytes: Vec<u8>) -> Fits {
        Fits {
            source: Arc::new(Bytes(Arc::new(bytes))),
            file: None,
            known: Arc::default(),
            first: 0,
        }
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

    /// The HDU that the name of the file asked for, counted from 0.
    pub fn first(&self) -> usize {
        self.first
    }

    /// An HDU, counted from [`Fits::first`]. `reader` is who asks, for the message.
    pub fn hdu(&self, number: i64, reader: &str) -> Result<Arc<Hdu>> {
        let index = usize::try_from(number)
            .ok()
            .and_then(|number| number.checked_add(self.first));
        errors::clear();
        let hdu = index.map_or(Ok(None), |index| self.load(index));
        // The messages of CFITSIO say nothing that helps.
        hdu.ok()
            .flatten()
            .ok_or_else(|| Error::File(format!("{reader}: could not move to HDU")))
    }

    /// The HDU with this index, or None behind the last one.
    fn load(&self, index: usize) -> Done<Option<Arc<Hdu>>> {
        loop {
            let (next, start) = {
                let facts = self.known.0.lock();
                if let Some(hdu) = facts.hdus.get(index) {
                    return Ok(Some(hdu.clone()));
                }
                (facts.hdus.len(), facts.hdus.last().map_or(0, |hdu| hdu.data.end))
            };
            if start >= self.source.size() {
                return Ok(None);
            }
            let hdu = Arc::new(self.read(next, start)?);
            let mut facts = self.known.0.lock();
            // Another thread can have been here meanwhile.
            if facts.hdus.len() == next {
                facts.hdus.push(hdu);
            }
        }
    }

    fn read(&self, index: usize, start: u64) -> Done<Hdu> {
        let size = self.source.size();
        let mut blocks = FIRST_BLOCKS;
        let mut more = |cards: &mut Vec<Card>| {
            let at = start + cards.len() as u64 * CARD;
            // The last block can be cut. That is an error only for somebody who needs what it lacks.
            let count = (size.saturating_sub(at) / CARD).min(blocks * BLOCK / CARD) as usize;
            if count == 0 {
                return Err(Fail(status::END_OF_FILE));
            }
            blocks = (blocks * 2).min(MOST_BLOCKS);
            let known = cards.len();
            cards.resize(known + count, [b' '; CARD as usize]);
            let done = self.source.read_at(cards[known..].as_flattened_mut(), at);
            done.map_err(|error| {
                errors::push(error.text());
                Fail(status::READ_ERROR)
            })
        };
        let cards = structure::Cards {
            found: Vec::new(),
            more: &mut more,
        };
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
        };
        if is_compressed {
            hdu.axes = layout.znaxis[..layout.zndim as usize].to_vec();
        }
        Ok(hdu)
    }

    /// How many HDUs the file has.
    ///
    /// The count ends at the first header that cannot be read. Anything may follow after the last HDU, but the
    /// beginning of a header says that one was cut or damaged there.
    pub fn count(&self) -> Result<usize> {
        if let Some(count) = self.known.0.lock().count {
            return Ok(count);
        }
        errors::clear();
        let (mut count, mut end) = (0, 0);
        while let Ok(Some(hdu)) = self.load(count) {
            count += 1;
            end = hdu.data.end;
        }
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
        self.known.0.lock().count = Some(count);
        Ok(count)
    }

    /// The number of the first HDU with this EXTNAME or HDUNAME, counted from [`Fits::first`].
    pub fn find(&self, name: &str) -> Result<i64> {
        let key = name.trim_ascii().to_ascii_uppercase().into_bytes();
        if name.is_empty() {
            return Err(Error::File("HDU name cannot be empty".into()));
        }
        let known = self.known.0.lock().numbers.get(&key).copied();
        let index = match known {
            Some(index) => index,
            None => {
                errors::clear();
                let index = self.search(None, name.as_bytes(), 0).map_err(|Fail(why)| {
                    let why = status::text(why);
                    Error::File(format!("Could not resolve HDU name '{name}': {why}"))
                })?;
                self.known.0.lock().numbers.insert(key, index);
                index
            }
        };
        Ok(index as i64 - self.first as i64)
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

    fn is_named(&self, name: &[u8]) -> bool {
        let has = |root: &[u8]| {
            self.string(root)
                .is_some_and(|value| bolide_compat::header::matches(name, &value, false).1)
        };
        has(b"EXTNAME") || has(b"HDUNAME")
    }
}
