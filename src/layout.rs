//! Tile-compressed images, section 10 of the FITS standard 4.0: which pixels are where in the file.
//!
//! Where files differ from the standard, this follows CFITSIO.

use std::ops::Range;

use crate::disk::Disk;
use crate::fits::{Column, Header};
use crate::kernels::Scaling;
use crate::rice::{Rice, wrap};
use crate::{Result, file_error};

/// DEFLATE cannot pack anything more tightly than this.
const MOST_INFLATION: u64 = 1032;

/// How an image is cut into tiles. Tiles at the far edges can be smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
    pub tile_height: usize,
    pub tile_width: usize,
}

impl Grid {
    fn new(header: &Header) -> Result<Grid> {
        if header.size("ZNAXIS", None)? != 2 {
            return Err(file_error!("the image does not have two axes"));
        }
        let (width, height) = (header.size("ZNAXIS1", None)?, header.size("ZNAXIS2", None)?);
        // Without these keywords, every row of the image is a tile.
        let (tile_width, tile_height) = (header.size("ZTILE1", Some(width))?, header.size("ZTILE2", Some(1))?);
        let bytes = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(size_of::<f64>() as u64));
        if bytes.is_none_or(|bytes| bytes == 0) || tile_width == 0 || tile_height == 0 {
            return Err(file_error!(
                "{height} x {width} pixels in tiles of {tile_height} x {tile_width} is no image"
            ));
        }
        // A tile can be larger than the image, but beyond the edge there is nothing in it.
        let (tile_width, tile_height) = (tile_width.min(width), tile_height.min(height));
        let [height, width, tile_height, tile_width] = [height, width, tile_height, tile_width].map(|n| n as usize);
        Ok(Grid {
            height,
            width,
            tile_height,
            tile_width,
        })
    }

    /// The number of tiles side by side.
    pub fn across(&self) -> usize {
        self.width.div_ceil(self.tile_width)
    }

    /// The rows and the columns of the image that a tile covers.
    pub fn tile(&self, tile: usize) -> (Range<usize>, Range<usize>) {
        let (y, x) = (
            tile / self.across() * self.tile_height,
            tile % self.across() * self.tile_width,
        );
        (
            y..self.height.min(y + self.tile_height),
            x..self.width.min(x + self.tile_width),
        )
    }

    pub fn pixels(&self, tile: usize) -> usize {
        let (rows, columns) = self.tile(tile);
        rows.len() * columns.len()
    }

    /// The pixels in each tile, faster than one by one.
    fn sizes(&self) -> impl Iterator<Item = usize> {
        let sides = |size: usize, side: usize| (0..size).step_by(side).map(move |start| side.min(size - start));
        let (width, tile_width) = (self.width, self.tile_width);
        sides(self.height, self.tile_height).flat_map(move |rows| sides(width, tile_width).map(move |n| rows * n))
    }
}

/// How the pixels of a tile are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    /// Integers, compressed with RICE_1.
    Rice,
    /// Floats, packed with GZIP. CFITSIO writes them when it cannot turn the floats of a tile into integers.
    Gzip,
    /// The same floats as they are. CFITSIO wrote them until May 2011.
    Plain,
}

/// One tile: where its bytes are in the file, and what its pixels mean.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub start: u64,
    pub len: u32,
    pub coding: Coding,
    pub scaling: Scaling,
}

impl Tile {
    pub fn range(&self) -> Range<u64> {
        self.start..self.start + u64::from(self.len)
    }
}

/// Subtractive dithering: a random number was added to every pixel before it was rounded, and is taken away again.
#[derive(Clone, Copy, Debug)]
pub struct Dither {
    /// The sequence of random numbers for the first tile, counted from 0.
    pub first: usize,
    /// Pixels that are exactly 0 have a code of their own.
    pub exact_zero: bool,
}

impl Dither {
    fn new(header: &Header) -> Result<Option<Dither>> {
        let exact_zero = match header.text("ZQUANTIZ") {
            None | Some("NO_DITHER" | "NONE") => return Ok(None),
            Some("SUBTRACTIVE_DITHER_1") => false,
            Some("SUBTRACTIVE_DITHER_2") => true,
            Some(other) => return Err(file_error!("ZQUANTIZ = {other} is not supported")),
        };
        match header.integer("ZDITHER0")?.unwrap_or(1) {
            seed @ 1..=10_000 => Ok(Some(Dither {
                first: seed as usize - 1,
                exact_zero,
            })),
            seed => Err(file_error!("ZDITHER0 = {seed} is not between 1 and 10000")),
        }
    }
}

/// Everything that is known about a tile-compressed image before any pixel is decoded.
#[derive(Debug)]
pub struct Layout {
    pub hdu: usize,
    pub grid: Grid,
    pub rice: Rice,
    pub dither: Option<Dither>,
    pub tiles: Vec<Tile>,
    /// Bytes of a float, in the tiles that hold floats.
    pub float_size: usize,
    /// Where the header and the table are in the file. They tell this image from others.
    pub head: Range<u64>,
}

impl Layout {
    /// Read the description of one HDU, counted from 0, or of the first compressed image. The search begins with the
    /// HDU number `first`, whose header is at byte `start`.
    pub fn read(disk: &Disk, wanted: Option<usize>, first: usize, mut start: u64) -> Result<Layout> {
        for hdu in first.. {
            if start >= disk.size {
                let wanted = wanted.map_or("a tile-compressed image".to_string(), |wanted| format!("HDU {wanted}"));
                return Err(file_error!("the file ends after {hdu} HDUs, without {wanted}"));
            }
            let header = Header::read(disk, start)?;
            let data = start + header.size;
            if wanted.is_none_or(|wanted| wanted == hdu) {
                if header.text("XTENSION") == Some("BINTABLE") && header.text("ZIMAGE") == Some("T") {
                    return Layout::new(disk, hdu, &header, data);
                } else if wanted.is_some() {
                    return Err(file_error!("HDU {hdu} is not a tile-compressed image"));
                }
            }
            start = data.saturating_add(header.data_size()?);
        }
        unreachable!("every HDU takes room in the file")
    }

    fn new(disk: &Disk, hdu: usize, header: &Header, start: u64) -> Result<Layout> {
        let (rice, grid) = (rice(header)?, Grid::new(header)?);
        let (row_size, rows) = (header.size("NAXIS1", None)?.max(1), header.size("NAXIS2", None)?);
        let tiles = grid.across().checked_mul(grid.height.div_ceil(grid.tile_height));
        if tiles != Some(rows as usize) || rows > u64::from(u32::MAX) {
            return Err(file_error!(
                "the table should have a row for every tile, but it has {rows}"
            ));
        }
        let table_size = row_size.saturating_mul(rows);
        let table = disk.read(start..start.saturating_add(table_size))?;
        let heap = start.saturating_add(header.size("THEAP", Some(table_size))?);
        let columns = Columns::new(header, rice, heap)?;
        let mut tiles = Vec::with_capacity(rows as usize);
        for (i, (row, pixels)) in table.chunks_exact(row_size as usize).zip(grid.sizes()).enumerate() {
            let tile = columns.tile(row, pixels as u64, disk.size);
            tiles.push(tile.map_err(|error| file_error!("tile {i}: {error}"))?);
        }
        // If tiles could share bytes, a small file could claim any number of pixels.
        if tiles.iter().map(|tile| u64::from(tile.len)).sum::<u64>() > disk.size {
            return Err(file_error!("the tiles overlap"));
        }
        Ok(Layout {
            hdu,
            grid,
            rice,
            dither: Dither::new(header)?,
            tiles,
            float_size: columns.float_size as usize,
            head: start - header.size..start + table_size,
        })
    }
}

/// The codec with its parameters. Only RICE_1 can start in the middle of a tile.
fn rice(header: &Header) -> Result<Rice> {
    match header.text("ZCMPTYPE") {
        Some("RICE_1" | "RICE_ONE") => {}
        other => {
            return Err(file_error!(
                "{} is not supported, only RICE_1",
                other.unwrap_or("a missing ZCMPTYPE")
            ));
        }
    }
    // The standard's defaults, for files that leave out these parameters.
    let (mut block, mut bytepix) = (32, 4);
    for i in 1..=99 {
        let value = header.integer(&format!("ZVAL{i}"));
        match header.text(&format!("ZNAME{i}")) {
            Some("BLOCKSIZE") => block = value?.unwrap_or(block),
            Some("BYTEPIX") => bytepix = value?.unwrap_or(bytepix),
            Some(_) => {}
            None => break,
        }
    }
    if ![16, 32].contains(&block) || ![1, 2, 4].contains(&bytepix) {
        return Err(file_error!(
            "RICE_1 with BLOCKSIZE = {block} and BYTEPIX = {bytepix} is not supported"
        ));
    }
    Ok(Rice {
        bytepix: bytepix as i32,
        block: block as i32,
    })
}

/// How to read a tile from its row of the table.
struct Columns {
    heap: u64,
    compressed: Column,
    /// Another column for the tiles that hold floats, and how they are stored there.
    floats: Option<(Column, Coding)>,
    rice: Rice,
    /// Bytes of a float, or 0 when the image holds integers.
    float_size: u64,
    /// The floats were turned into integers, so there is a scale for the way back.
    quantized: bool,
    scale: Number,
    zero: Number,
    blank: Option<Number>,
    /// BSCALE and BZERO, which come on top of the scaling of each tile.
    outer: (f64, f64),
}

/// A number that has a column in the table, or a keyword when it is the same for all tiles.
#[derive(Clone, Copy)]
enum Number {
    Column(Column),
    Same(f64),
}

impl Number {
    fn get(&self, row: &[u8]) -> Option<f64> {
        match self {
            Number::Column(column) => column.number(row),
            Number::Same(number) => Some(*number),
        }
    }
}

impl Columns {
    fn new(header: &Header, rice: Rice, heap: u64) -> Result<Columns> {
        let columns = header.columns()?;
        let column = |name: &str| columns.get(name).copied();
        let number = |name: &str| -> Result<Option<Number>> {
            Ok(column(name)
                .map(Number::Column)
                .or(header.real(name)?.map(Number::Same)))
        };
        let float_size = match header.integer("ZBITPIX")? {
            Some(8 | 16 | 32) => 0,
            Some(-32) => 4,
            Some(-64) => 8,
            other => return Err(file_error!("ZBITPIX = {} is not supported", other.unwrap_or_default())),
        };
        let scale = number("ZSCALE")?;
        let plain = column("UNCOMPRESSED_DATA").map(|column| (column, Coding::Plain));
        let packed = column("GZIP_COMPRESSED_DATA").map(|column| (column, Coding::Gzip));
        Ok(Columns {
            heap,
            compressed: column("COMPRESSED_DATA").ok_or_else(|| file_error!("COMPRESSED_DATA is missing"))?,
            floats: plain.or(packed).filter(|_| float_size > 0),
            rice,
            float_size,
            quantized: scale.is_some() && header.text("ZQUANTIZ") != Some("NONE"),
            scale: scale.unwrap_or(Number::Same(1.0)),
            zero: number("ZZERO")?.unwrap_or(Number::Same(0.0)),
            blank: number("ZBLANK")?.or(header.real("BLANK")?.map(Number::Same)),
            outer: (
                header.real("BSCALE")?.unwrap_or(1.0),
                header.real("BZERO")?.unwrap_or(0.0),
            ),
        })
    }

    /// The tile of a row.
    fn tile(&self, row: &[u8], pixels: u64, file_size: u64) -> Result<Tile> {
        let unreadable = || file_error!("its row in the table cannot be read");
        let (mut len, mut offset) = self.compressed.descriptor(row).ok_or_else(unreadable)?;
        let mut coding = Coding::Rice;
        if len == 0 {
            let (column, other) = self.floats.ok_or_else(|| file_error!("it has no compressed data"))?;
            (len, offset) = column.descriptor(row).ok_or_else(unreadable)?;
            coding = other;
        } else if self.float_size > 0 && !self.quantized {
            return Err(file_error!(
                "RICE_1 cannot hold floats that were not turned into integers"
            ));
        }
        // Every pixel takes some room, so no header can claim more of them than the file has bytes for.
        let least = match coding {
            Coding::Rice => self.rice.least_bits(pixels).div_ceil(8),
            Coding::Gzip => (pixels * self.float_size).div_ceil(MOST_INFLATION),
            Coding::Plain => pixels * self.float_size,
        };
        if coding == Coding::Plain {
            len = len.saturating_mul(self.float_size); // the table counts floats here
        }
        if len < least || len > u64::from(u32::MAX / 8) {
            return Err(file_error!("{len} bytes cannot hold {pixels} pixels"));
        }
        let start = self.heap.saturating_add(offset);
        if start.saturating_add(len) > file_size {
            return Err(file_error!("it reaches past the end of the file"));
        }
        Ok(Tile {
            start,
            len: len as u32,
            coding,
            scaling: self.scaling(row).ok_or_else(unreadable)?,
        })
    }

    fn scaling(&self, row: &[u8]) -> Option<Scaling> {
        let (mut scale, mut zero) = (self.scale.get(row)?, self.zero.get(row)?);
        if self.float_size > 0 && self.outer != (1.0, 0.0) {
            (scale, zero) = (scale * self.outer.0, zero * self.outer.0 + self.outer.1);
        }
        if (scale, zero) == (1.0, 0.0) {
            (scale, zero) = self.outer;
        }
        let blank = match self.blank {
            Some(blank) => Some(wrap(blank.get(row)? as i64 as u32, self.rice.bytepix)),
            None => None,
        };
        Some(Scaling { scale, zero, blank })
    }
}
