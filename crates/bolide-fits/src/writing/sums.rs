//! DATASUM after a change of some rows, from what it was before. So nobody has to read all the others, and damage that
//! was there before the change still shows.

use std::ops::Range;
use std::os::unix::fs::FileExt;

use bolide_base::{Error, Result};
use bolide_compat::errors::Done;
use bolide_compat::file::File;

use super::{failed, set_checksums, sum_up};
use crate::checksums::{self, difference};

/// The number in DATASUM, which is a string.
pub fn stated(text: &[u8]) -> Option<u32> {
    let number: f64 = str::from_utf8(text).ok()?.trim().parse().ok()?;
    Some(number as u32)
}

/// Some bytes of a file that others replace, and those behind them that move because of that.
pub struct Moves {
    pub old: Range<u64>,
    /// How many bytes come in their place.
    pub new: u64,
    /// Where the last byte is that moves.
    pub end: u64,
}

/// Which part of an HDU a change is about.
pub enum What {
    Header,
    Rows(Moves),
    Anything,
}

/// What a change does to the checksums of the current HDU, which has some.
pub enum Sums {
    /// All data have to be read.
    Unknown,
    /// The data stay, and this is their sum.
    Same(u32),
    /// The old sum, and those of what goes away and of what is somewhere else now.
    Changed([u32; 3], Moves),
}

impl Sums {
    /// Look at the file before the change, unless its HDU has no checksums.
    pub fn before(file: &mut File, what: What, threads: usize) -> Result<Option<Sums>> {
        let has = |name| file.find(name, 0).is_some();
        let (has_checksum, has_datasum) = (has("CHECKSUM"), has("DATASUM"));
        if !has_checksum && !has_datasum {
            return Ok(None);
        }
        file.header.next = 0;
        let sum = file.header.text(b"DATASUM").ok().and_then(|text| stated(&text));
        let moves = match (what, sum) {
            (What::Header, Some(sum)) if has_checksum => return Ok(Some(Sums::Same(sum))),
            (What::Rows(moves), Some(_)) if has_checksum => moves,
            _ => return Ok(Some(Sums::Unknown)),
        };
        let gone = part(file, moves.old.clone(), threads)?;
        let filling = part(file, moves.end..u64::MAX, threads)?;
        let mut gone = checksums::add(gone, filling);
        let (by, mut elsewhere) = ((moves.old.start + moves.new).wrapping_sub(moves.old.end) as u32 % 4, 0);
        if by != 0 {
            // The same bytes belong to other digits of the numbers now.
            let there = part(file, moves.old.end..moves.end, threads)?;
            (gone, elsewhere) = (checksums::add(gone, there), there.rotate_right(8 * by));
        }
        Ok(Some(Sums::Changed([sum.unwrap_or(0), gone, elsewhere], moves)))
    }

    /// Write the checksums after the change.
    pub fn after(self, file: &mut File, threads: usize) -> Result<()> {
        let ([sum, gone, elsewhere], moves) = match self {
            Sums::Unknown => return sum_up(file, threads),
            Sums::Same(sum) => return set_checksums(file, Some(sum)),
            Sums::Changed(sums, moves) => (sums, moves),
        };
        settle(file)?;
        let Moves { old, new, end } = moves;
        let come = part(file, old.start..old.start + new, threads)?;
        let filling = part(file, old.start + new + (end - old.end)..u64::MAX, threads)?;
        let come = checksums::add(checksums::add(come, elsewhere), filling);
        match difference(sum, gone, come) {
            Some(sum) => set_checksums(file, Some(sum)),
            // There are two zeros, and only all of the data can tell which one is right.
            None => sum_up(file, threads),
        }
    }
}

/// Everything that was written gets into the file.
pub(super) fn settle(file: &mut File) -> Result<()> {
    let mut done = || -> Done {
        file.finish()?;
        file.flush()
    };
    done().map_err(|fail| failed("Failed to write FITS checksums", fail))
}

/// The sum of a part of the data, which ends at the latest where they do.
fn part(file: &File, range: Range<u64>, threads: usize) -> Result<u32> {
    let end = range.end.min(file.next_start().min(file.size()) as u64);
    let Some(disk) = file.storage().file() else {
        return Err(Error::Internal("a file in memory has no sums".into()));
    };
    let read = |bytes: &mut [u8], at| {
        let done = disk.read_exact_at(bytes, at);
        done.map_err(|error| Error::File(format!("cannot read the data for their checksum: {error}")))
    };
    let sum = checksums::sum(range.start..end, threads, read, |_| ())?;
    Ok(sum.rotate_right(range.start as u32 % 4 * 8))
}
