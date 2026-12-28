//! The HDUs of a file: one after the other, by their names, and as errors list them.

use crate::disk::Disk;
use crate::fits::Header;
use crate::layout::{by, shape_of};
use crate::{Error, Result, file_error};

/// An error lists no more HDUs than this. Each one can take a round trip to the storage.
const MOST_LISTED: usize = 20;

pub struct Hdu {
    /// Counted from 0.
    pub number: usize,
    /// Where the header starts in the file, and where the next one does.
    pub start: u64,
    pub end: u64,
    pub header: Header,
}

impl Hdu {
    pub fn read(disk: &Disk, number: usize, start: u64) -> Result<Hdu> {
        let header = Header::read(disk, start)?;
        let [end, other] = header
            .data_sizes()?
            .map(|size| (start + header.size).saturating_add(size));
        // Only one of them is where another header begins.
        let is_right = end == other || end >= disk.size || disk.read(end..end + 8)?.starts_with(b"XTENSION");
        Ok(Hdu {
            number,
            start,
            end: if is_right { end } else { other },
            header,
        })
    }
}

/// The HDUs from this one on, which has this number and starts at this byte. The first error ends them.
pub fn hdus(disk: &Disk, number: usize, start: u64) -> impl Iterator<Item = Result<Hdu>> {
    let mut next = Some((number, start));
    std::iter::from_fn(move || {
        let (number, start) = next.take().filter(|&(_, start)| start < disk.size)?;
        let hdu = Hdu::read(disk, number, start);
        next = hdu.as_ref().ok().map(|hdu| (number + 1, hdu.end));
        Some(hdu)
    })
}

/// The name of an image, which is EXTNAME or HDUNAME, in letters of any size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    text: String,
    /// EXTVER, which is 1 in a header without it. None if any will do.
    version: Option<i64>,
}

impl Name {
    pub fn new(text: &str, version: Option<i64>) -> Result<Name> {
        let text = text.trim().to_owned();
        if text.is_empty() {
            return Err(Error::Argument("the name of an HDU cannot be empty".to_owned()));
        }
        Ok(Name { text, version })
    }

    pub fn is_of(&self, header: &Header) -> bool {
        let is_same = |key| {
            header
                .text(key)
                .is_some_and(|name| name.eq_ignore_ascii_case(&self.text))
        };
        let version = || header.integer("EXTVER").ok().flatten().unwrap_or(1);
        (is_same("EXTNAME") || is_same("HDUNAME")) && self.version.is_none_or(|wanted| wanted == version())
    }

    /// The first image that has this name. A table can have the same one, and does not count.
    pub fn find(&self, disk: &Disk) -> Result<Hdu> {
        for hdu in hdus(disk, 0, 0) {
            let hdu = hdu?;
            if hdu.header.is_image() && self.is_of(&hdu.header) {
                return Ok(hdu);
            }
        }
        Err(file_error!("there is no image {self}{}", listed(disk)))
    }
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.text)?;
        self.version
            .map_or(Ok(()), |version| write!(f, " of version {version}"))
    }
}

/// What an error says about the HDUs of a file, for somebody who has asked for another one.
pub fn listed(disk: &Disk) -> String {
    let mut all = Vec::new();
    // What comes behind damage does not matter here.
    for hdu in hdus(disk, 0, 0).map_while(Result::ok) {
        if all.len() == MOST_LISTED {
            all.push("more".to_owned());
            break;
        }
        let kind = match shape_of(&hdu) {
            Ok(None) => "a table".to_owned(),
            Ok(Some(shape)) if shape.contains(&0) => "no pixels".to_owned(),
            Ok(Some(shape)) => format!("an image of {}", by(&shape)),
            Err(_) => "an image that is damaged".to_owned(),
        };
        let text = hdu.header.text("EXTNAME").or_else(|| hdu.header.text("HDUNAME"));
        let name = text.map(|text| Name {
            text: text.to_owned(),
            version: hdu.header.integer("EXTVER").ok().flatten(),
        });
        let name = name.map_or(String::new(), |name| format!(" {name}"));
        all.push(format!("{}{name}: {kind}", hdu.number));
    }
    if all.is_empty() {
        return String::new();
    }
    format!(". The HDUs are {}", all.join(", "))
}
