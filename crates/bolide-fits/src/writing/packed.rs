//! Compress a table of one file into another one, and the other way round.

use std::fs::OpenOptions;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use bolide_base::{Error, Result, pool};

use super::check_source;
use crate::Fits;
use crate::fits::BLOCK;
use crate::tables::Table;
use crate::tables::packed::Summary;

/// Compress a table, and write the data of the new one from the byte `at` of the file `out`, which exists.
pub fn pack(path: &str, hdu: usize, out: &str, at: u64, codecs: &[String], rows: usize) -> Result<Summary> {
    let (fits, table) = open(path, hdu)?;
    if table.is_text || table.packed.is_some() {
        return Err(Error::Argument("only binary tables can be tile-compressed".into()));
    }
    let out = Out::open(out)?;
    let reader = fits.reader(&table, pool::available());
    let made = reader.pack(codecs, rows, |bytes, place| out.write(bytes, at + place))?;
    check_source(&fits, &out.file)?;
    Ok(made)
}

/// Write a compressed table as it was before, with its header, from the byte `at` of the file `out`, which exists and ends
/// there. Return where the file ends then.
pub fn unpack(path: &str, hdu: usize, out: &str, at: u64) -> Result<u64> {
    let (fits, table) = open(path, hdu)?;
    let without = || Error::Argument("not a tile-compressed table (ZTABLE is not T)".into());
    let packed = table.packed.as_ref().ok_or_else(without)?;
    let size = packed.old_heap()?.end;
    let out = Out::open(out)?;
    let mut header = packed.plain.header.cards().as_flattened().to_vec();
    header.extend(b"END");
    header.resize(header.len().next_multiple_of(BLOCK as usize), b' ');
    out.write(&header, at)?;
    let at = at + header.len() as u64;
    let end = at + size.next_multiple_of(BLOCK);
    out.file.set_len(end).map_err(|error| out.failed(&error))?;
    fits.reader(&table, pool::available())
        .restore(packed, |bytes, place| out.write(bytes, at + place))?;
    check_source(&fits, &out.file)?;
    Ok(end)
}

fn open(path: &str, hdu: usize) -> Result<(Fits, Arc<Table>)> {
    let fits = Fits::open(path)?;
    let table = fits.table(hdu as i64 - fits.first() as i64)?;
    Ok((fits, table))
}

struct Out<'a> {
    file: std::fs::File,
    path: &'a str,
}

impl Out<'_> {
    fn open(path: &str) -> Result<Out<'_>> {
        let file = OpenOptions::new().write(true).open(path);
        let file = file.map_err(|error| Error::io(path.as_ref(), &error))?;
        Ok(Out { file, path })
    }

    fn write(&self, bytes: &[u8], at: u64) -> Result<()> {
        self.file.write_all_at(bytes, at).map_err(|error| self.failed(&error))
    }

    fn failed(&self, error: &io::Error) -> Error {
        Error::io(self.path.as_ref(), error)
    }
}
