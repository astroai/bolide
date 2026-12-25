//! Files made of parts of other files, so that an HDU that stays the same keeps all of its bytes.

use std::fs::OpenOptions;
use std::ops::Range;
use std::os::unix::fs::FileExt;

use bolide_base::{Error, Result, file};

use crate::Fits;

/// What comes next in a new file.
pub enum Piece {
    Bytes(Vec<u8>),
    /// What a FITS file has in this range, or from here to its end.
    Part { path: String, from: u64, to: Option<u64> },
}

/// Where an HDU is in its file, and its header.
pub struct Place {
    pub start: u64,
    /// Where its data begin, and where the next HDU does.
    pub data: Range<u64>,
    pub header: Vec<u8>,
}

/// The places of all HDUs, in the bytes of the FITS file, which are others than those on the disk if it is packed.
pub fn places(fits: &Fits) -> Result<Vec<Place>> {
    let count = fits.count()?;
    let first = fits.first() as i64;
    let place = |index: usize| {
        let hdu = fits.hdu(index as i64 - first, "layout")?;
        Ok(Place {
            start: hdu.start,
            data: hdu.data.clone(),
            header: fits.source().read_range(hdu.start..hdu.data.start)?,
        })
    };
    (0..count).map(place).collect()
}

/// Create a file of these pieces.
pub fn assemble(path: &str, pieces: &[Piece]) -> Result<()> {
    let cannot = |error| Error::io(path.as_ref(), &error);
    let out = OpenOptions::new().write(true).create_new(true).open(path).map_err(cannot)?;
    let mut at = 0;
    for piece in pieces {
        at += match piece {
            Piece::Bytes(bytes) => {
                out.write_all_at(bytes, at).map_err(cannot)?;
                bytes.len() as u64
            }
            Piece::Part { path, from, to } => {
                let fits = Fits::open(path)?;
                let source = fits.source();
                let range = *from..to.unwrap_or(source.size());
                file::check(&range, source.size())?;
                match fits.file().filter(|_| source.version().is_some()) {
                    Some(file) => file::copy(file.file(), range.clone(), &out, at).map_err(cannot)?,
                    // It was packed as a whole, and is in memory now.
                    None => out.write_all_at(&source.read_range(range.clone())?, at).map_err(cannot)?,
                }
                range.end - range.start
            }
        };
    }
    Ok(())
}
