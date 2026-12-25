//! Files made of parts of other files, so that an HDU that stays the same keeps all of its bytes.

use std::fs::{self, OpenOptions};
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;

use bolide_base::{Error, Result, file};

use crate::Fits;

/// What comes next in a new file.
pub enum Piece {
    Bytes(Vec<u8>),
    /// What a FITS file has in this range, or from here to its end.
    Part {
        path: String,
        from: u64,
        to: Option<u64>,
    },
    /// Rows of a new table, whose cells come from the same rows of others.
    Rows {
        count: usize,
        tables: Vec<Rows>,
        cells: Vec<Cells>,
    },
}

/// The rows of a table: where the first one is, and the bytes of each.
pub struct Rows {
    pub path: String,
    pub from: u64,
    pub size: usize,
}

/// Some bytes that every row of a table has at the same place.
pub struct Cells {
    /// Which of the tables.
    pub table: usize,
    pub start: usize,
    pub size: usize,
}

/// So many bytes of rows are read at once.
const AT_ONCE: usize = 256 << 10;
/// So many of them get all of their cells before the next ones do, because they stay in the nearest cache.
const NEAR: usize = 16 << 10;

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
    let out = OpenOptions::new().write(true).create_new(true).open(path);
    let out = Out {
        file: out.map_err(|error| Error::io(path.as_ref(), &error))?,
        path,
        at: 0,
    };
    pieces.iter().try_fold(out, |out, piece| match piece {
        Piece::Bytes(bytes) => out.write(bytes),
        Piece::Part { path, from, to } => out.copy(path, *from, *to),
        Piece::Rows { count, tables, cells } => out.write_rows(*count, tables, cells),
    })?;
    Ok(())
}

/// A file that grows.
struct Out<'a> {
    file: fs::File,
    path: &'a str,
    at: u64,
}

impl Out<'_> {
    fn failed(&self, error: &io::Error) -> Error {
        Error::io(self.path.as_ref(), error)
    }

    fn write(mut self, bytes: &[u8]) -> Result<Self> {
        self.file
            .write_all_at(bytes, self.at)
            .map_err(|error| self.failed(&error))?;
        self.at += bytes.len() as u64;
        Ok(self)
    }

    fn copy(mut self, path: &str, from: u64, to: Option<u64>) -> Result<Self> {
        let fits = Fits::open(path)?;
        let source = fits.source();
        let range = from..to.unwrap_or(source.size());
        file::check(&range, source.size())?;
        let Some(file) = fits.file().filter(|_| source.version().is_some()) else {
            // It was packed as a whole, and is in memory now.
            return self.write(&source.read_range(range)?);
        };
        file::copy(file.file(), range.clone(), &self.file, self.at).map_err(|error| self.failed(&error))?;
        self.at += range.end - range.start;
        Ok(self)
    }

    fn write_rows(mut self, count: usize, tables: &[Rows], cells: &[Cells]) -> Result<Self> {
        let is_inside = |cells: &Cells| {
            let end = cells.start.checked_add(cells.size);
            end.zip(tables.get(cells.table))
                .is_some_and(|(end, table)| end <= table.size)
        };
        if !cells.iter().all(is_inside) {
            return Err(Error::Argument("some of the cells are outside of their rows".into()));
        }
        let files: Vec<Fits> = tables
            .iter()
            .map(|table| Fits::open(&table.path))
            .collect::<Result<_>>()?;
        // The tables are files, so none of these numbers can get too large.
        let size: usize = cells.iter().map(|cells| cells.size).sum();
        let longest = tables.iter().map(|table| table.size).fold(size, usize::max).max(1);
        let (at_once, near) = ((AT_ONCE / longest).max(1), (NEAR / longest).max(1));
        let mut room: Vec<Vec<u8>> = vec![Vec::new(); tables.len()];
        let mut out = vec![0; at_once.min(count) * size];
        for first in (0..count).step_by(at_once) {
            let rows = at_once.min(count - first);
            for ((table, file), room) in tables.iter().zip(&files).zip(&mut room) {
                room.resize(rows * table.size, 0);
                let at = (first as u64)
                    .checked_mul(table.size as u64)
                    .and_then(|at| at.checked_add(table.from));
                file.source().read_at(room, at.unwrap_or(u64::MAX))?;
            }
            let out = &mut out[..rows * size];
            for (block, out) in out.chunks_mut((near * size).max(1)).enumerate() {
                let mut place = 0;
                for cells in cells {
                    let row = tables[cells.table].size;
                    let from = &room[cells.table][block * near * row + cells.start..];
                    copy_cells(from, row, &mut out[place..], size, cells.size);
                    place += cells.size;
                }
            }
            self = self.write(out)?;
        }
        Ok(self)
    }
}

/// Copy `count` bytes of each row. The next row begins `step` bytes later here, and `stride` bytes there.
fn copy_cells(from: &[u8], step: usize, out: &mut [u8], stride: usize, count: usize) {
    fn copy<const N: usize>(from: &[u8], step: usize, out: &mut [u8], stride: usize) {
        for (from, out) in from.chunks(step).zip(out.chunks_mut(stride)) {
            if let (Some(from), Some(out)) = (from.first_chunk::<N>(), out.first_chunk_mut()) {
                *out = *from;
            }
        }
    }
    // A number of bytes that the compiler knows is copied a lot faster than any other.
    let mut done = 0;
    while done < count {
        let (from, out) = (&from[done..], &mut out[done..]);
        done += match count - done {
            32.. => {
                copy::<32>(from, step, out, stride);
                32
            }
            8.. => {
                copy::<8>(from, step, out, stride);
                8
            }
            4.. => {
                copy::<4>(from, step, out, stride);
                4
            }
            _ => {
                copy::<1>(from, step, out, stride);
                1
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_of_two_tables_become_rows() {
        let folder = std::env::temp_dir();
        let name = |name: &str| {
            folder
                .join(format!("bolide-splice-{}-{name}", std::process::id()))
                .display()
                .to_string()
        };
        // Any FITS file has bytes that can be taken for rows.
        let mut header = String::new();
        for card in [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ] {
            header += &format!("{card:80}");
        }
        header += &format!("{:80}", "END");
        let mut bytes = format!("{header:2880}").into_bytes();
        bytes.extend((0..40_000u32).map(|i| (i % 251) as u8));
        let (a, b, new) = (name("a"), name("b"), name("new"));
        std::fs::write(&a, &bytes).unwrap();
        std::fs::write(&b, &bytes).unwrap();
        let tables = |from| {
            let a = Rows {
                path: a.clone(),
                from,
                size: 50,
            };
            vec![
                a,
                Rows {
                    path: b.clone(),
                    from: 2880,
                    size: 7,
                },
            ]
        };
        let cells = |start| {
            vec![
                Cells {
                    table: 0,
                    start: 0,
                    size: 3,
                },
                Cells {
                    table: 1,
                    start: 0,
                    size: 7,
                },
                Cells {
                    table: 0,
                    start,
                    size: 43,
                },
            ]
        };
        let pieces = [
            Piece::Bytes(b"start".to_vec()),
            Piece::Rows {
                count: 700,
                tables: tables(2900),
                cells: cells(5),
            },
        ];
        assemble(&new, &pieces).unwrap();
        let found = std::fs::read(&new).unwrap();
        let mut wanted = b"start".to_vec();
        for row in 0..700 {
            let (a, b) = (&bytes[2900 + row * 50..][..50], &bytes[2880 + row * 7..][..7]);
            wanted.extend([&a[..3], b, &a[5..48]].concat());
        }
        assert!(found == wanted);
        std::fs::remove_file(&new).unwrap();
        // What the files or their rows do not have.
        for piece in [
            Piece::Rows {
                count: 900,
                tables: tables(2900),
                cells: cells(5),
            },
            Piece::Rows {
                count: 1,
                tables: tables(2900),
                cells: cells(8),
            },
            Piece::Rows {
                count: usize::MAX,
                tables: tables(u64::MAX - 5),
                cells: cells(5),
            },
            Piece::Part {
                path: a.clone(),
                from: 50_000,
                to: None,
            },
        ] {
            assert!(assemble(&new, &[piece]).is_err());
            std::fs::remove_file(&new).unwrap();
        }
        assert!(places(&Fits::open(&a).unwrap()).unwrap()[0].header == bytes[..2880]);
        std::fs::remove_file(&a).unwrap();
        std::fs::remove_file(&b).unwrap();
    }
}
