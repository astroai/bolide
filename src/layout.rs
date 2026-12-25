//! Which pixels are where in the file, for tile-compressed images (section 10 of the FITS standard 4.0) and plain ones.
//!
//! A plain image is cut into tiles too, so that the rest of the core sees no difference. Where files differ from the
//! standard, this follows CFITSIO.

use std::ops::Range;

use crate::disk::Disk;
use crate::fits::{Column, Header};
use crate::hcompress;
use crate::kernels::Scaling;
use crate::numbers::Kind;
use crate::rice::{Rice, wrap};
use crate::{Result, file_error};

/// DEFLATE cannot pack anything more tightly than this.
const MOST_INFLATION: u64 = 1032;
/// The longest run that a word of PLIO_1 can stand for.
const LONGEST_RUN: u64 = 4095;
/// Unsigned 16-bit integers have BZERO = 32768. CFITSIO adds this number to the stored integers before it compresses
/// them with PLIO_1, which knows no negative numbers.
const PLIO_SHIFT: i64 = 32768;
/// More pixels than this are never decoded at once. HCOMPRESS_1 can store so many equal ones in a few bytes.
const LARGEST_TILE: u64 = 1 << 28;
/// Pixels in the tiles into which a plain image is cut.
const PLAIN_TILE: u64 = 1 << 20;
/// The highest NAXIS that the standard allows.
const MOST_AXES: i64 = 999;

/// How an image is cut into tiles. Tiles at the far edges can be smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
    pub tile_height: usize,
    pub tile_width: usize,
}

impl Grid {
    fn compressed(header: &Header) -> Result<Grid> {
        let (width, height) = (header.size("ZNAXIS1", None)?, header.size("ZNAXIS2", None)?);
        // Without these keywords, every row of the image is a tile.
        let (tile_width, tile_height) = (header.size("ZTILE1", Some(width))?, header.size("ZTILE2", Some(1))?);
        Grid::new(height, width, tile_height, tile_width)
    }

    /// The tiles of a plain image are whole rows or parts of one, so that the pixels of each lie side by side.
    fn plain(header: &Header) -> Result<Grid> {
        let (width, height) = (header.size("NAXIS1", None)?, header.size("NAXIS2", None)?);
        Grid::new(height, width, (PLAIN_TILE / width.max(1)).max(1), PLAIN_TILE)
    }

    fn new(height: u64, width: u64, tile_height: u64, tile_width: u64) -> Result<Grid> {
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

    /// The number of the tile that holds a pixel.
    pub fn tile_at(&self, y: usize, x: usize) -> usize {
        y / self.tile_height * self.across() + x / self.tile_width
    }

    /// The number of all tiles.
    pub fn tiles(&self) -> usize {
        self.across() * self.height.div_ceil(self.tile_height)
    }

    pub fn pixels(&self, tile: usize) -> usize {
        let (rows, columns) = self.tile(tile);
        rows.len() * columns.len()
    }
}

/// How the pixels of a tile are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    /// Integers, compressed with RICE_1. Only this codec can start in the middle of a tile.
    Rice,
    /// Numbers as they are.
    Plain(Kind),
    /// Numbers packed with DEFLATE. GZIP_2 is `shuffled`: it puts the first bytes of all numbers first, then the second
    /// ones, and so on. The numbers are integers, or `floats` that were not turned into integers.
    Gzip { shuffled: bool, floats: bool },
    /// Integers, compressed with PLIO_1.
    Plio,
    /// Integers, compressed with HCOMPRESS_1. CFITSIO calculates with 64 bits when they are `wide`.
    Hcompress { wide: bool, smooth: bool },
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

/// Everything that is known about an image before any pixel is decoded.
#[derive(Debug)]
pub struct Layout {
    pub hdu: usize,
    pub grid: Grid,
    /// The parameters of the tiles with `Coding::Rice`, or the standard's defaults when there are none.
    pub rice: Rice,
    pub dither: Option<Dither>,
    pub tiles: Vec<Tile>,
    /// Where the header and the table are in the file. They tell this image from others.
    pub head: Range<u64>,
}

impl Layout {
    /// Read the description of one HDU, counted from 0, or of the first one that holds an image with two axes. The search
    /// begins with the HDU number `first`, whose header is at byte `start`.
    pub fn read(disk: &Disk, wanted: Option<usize>, first: usize, mut start: u64) -> Result<Layout> {
        for hdu in first.. {
            if start >= disk.size {
                let wanted = wanted.map_or("an image with two axes".to_string(), |wanted| format!("HDU {wanted}"));
                return Err(file_error!("the file ends after {hdu} HDUs, without {wanted}"));
            }
            let header = Header::read(disk, start)?;
            let data = start + header.size;
            if wanted.is_none_or(|wanted| wanted == hdu) {
                match header.text("XTENSION") {
                    Some("BINTABLE") if header.text("ZIMAGE") == Some("T") && has_two_axes(&header, "ZNAXIS") => {
                        return Layout::compressed(disk, hdu, &header, data);
                    }
                    None | Some("IMAGE") if has_two_axes(&header, "NAXIS") => {
                        return Layout::plain(disk, hdu, &header, data);
                    }
                    _ if wanted.is_some() => return Err(file_error!("HDU {hdu} is not an image with two axes")),
                    _ => {}
                }
            }
            start = data.saturating_add(header.data_size()?);
        }
        unreachable!("every HDU takes room in the file")
    }

    fn plain(disk: &Disk, hdu: usize, header: &Header, start: u64) -> Result<Layout> {
        let (grid, kind) = (Grid::plain(header)?, Kind::of_header(header, "BITPIX")?);
        let size = kind.size() as u64;
        // `Grid` has checked that this fits into 64 bits.
        let bytes = (grid.height * grid.width) as u64 * size;
        if start.saturating_add(bytes) > disk.size {
            return Err(file_error!(
                "the file ends at byte {}, in the middle of the image",
                disk.size
            ));
        }
        let scaling = Scaling {
            scale: header.real("BSCALE")?.unwrap_or(1.0),
            zero: header.real("BZERO")?.unwrap_or(0.0),
            blank: if kind.is_float() {
                None
            } else {
                header.integer("BLANK")?
            },
        };
        let tile = |i| {
            let (rows, columns) = grid.tile(i);
            Tile {
                start: start + (rows.start * grid.width + columns.start) as u64 * size,
                len: (grid.pixels(i) as u64 * size) as u32, // a tile has at most `PLAIN_TILE` pixels
                coding: Coding::Plain(kind),
                scaling,
            }
        };
        Ok(Layout {
            hdu,
            grid,
            rice: Rice::DEFAULT,
            dither: None,
            tiles: (0..grid.tiles()).map(tile).collect(),
            head: start - header.size..start,
        })
    }

    fn compressed(disk: &Disk, hdu: usize, header: &Header, start: u64) -> Result<Layout> {
        let (rice, grid) = (rice(header)?, Grid::compressed(header)?);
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
        for (i, row) in table.chunks_exact(row_size as usize).enumerate() {
            let tile = columns.tile(row, grid.pixels(i) as u64, disk.size);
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
            // Some headers of integers were copied from an image of floats.
            dither: if columns.holds_floats {
                Dither::new(header)?
            } else {
                None
            },
            tiles,
            head: start - header.size..start + table_size,
        })
    }
}

/// Whether an image has two axes. Images from radio telescopes often have more, for the frequency and the polarization,
/// with a length of 1. They count as well.
fn has_two_axes(header: &Header, name: &str) -> bool {
    let is_one = |axis| matches!(header.integer(&format!("{name}{axis}")), Ok(Some(1)));
    matches!(header.integer(name), Ok(Some(axes)) if (2..=MOST_AXES).contains(&axes) && (3..=axes).all(is_one))
}

/// A parameter of the codec, which the header gives by its name.
fn parameter(header: &Header, wanted: &str) -> Result<Option<i64>> {
    for i in 1..=99 {
        match header.text(&format!("ZNAME{i}")) {
            Some(name) if name == wanted => return header.integer(&format!("ZVAL{i}")),
            Some(_) => {}
            None => break,
        }
    }
    Ok(None)
}

/// The parameters of RICE_1. Files with another codec have none, and get the defaults.
fn rice(header: &Header) -> Result<Rice> {
    if !matches!(header.text("ZCMPTYPE"), Some("RICE_1" | "RICE_ONE")) {
        return Ok(Rice::DEFAULT);
    }
    let block = parameter(header, "BLOCKSIZE")?.unwrap_or(Rice::DEFAULT.block.into());
    let bytepix = parameter(header, "BYTEPIX")?.unwrap_or(Rice::DEFAULT.bytepix.into());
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
    /// The column COMPRESSED_DATA, and how the tiles in it are stored.
    compressed: Option<(Column, Coding)>,
    /// Another column, for the tiles that the codec could not compress.
    other: Option<(Column, Coding)>,
    rice: Rice,
    scale: Number,
    zero: Number,
    /// The value of missing pixels, which can also be different from tile to tile.
    blank: Option<i64>,
    blanks: Option<Column>,
    /// Bytes of a stored integer.
    int_size: usize,
    /// BSCALE and BZERO, which come on top of the scaling of each tile. CFITSIO applies them twice when both together
    /// are 1 and 0.
    outer: (f64, f64),
    holds_floats: bool,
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
        let (kind, scale) = (Kind::of_header(header, "ZBITPIX")?, number("ZSCALE")?);
        let is_quantized = kind.is_float() && scale.is_some() && header.text("ZQUANTIZ") != Some("NONE");
        let floats = kind.is_float() && !is_quantized;
        let codec = header.text("ZCMPTYPE").unwrap_or("a missing ZCMPTYPE");
        let coding = match codec {
            "RICE_1" | "RICE_ONE" => Coding::Rice,
            "GZIP_1" | "GZIP_2" => Coding::Gzip {
                shuffled: codec == "GZIP_2",
                floats,
            },
            "PLIO_1" => Coding::Plio,
            "HCOMPRESS_1" => Coding::Hcompress {
                wide: !matches!(kind, Kind::U8 | Kind::I16),
                smooth: parameter(header, "SMOOTH")?.unwrap_or(0) != 0,
            },
            "NOCOMPRESS" => Coding::Plain(if is_quantized { Kind::I32 } else { kind }),
            _ => return Err(file_error!("{codec} is not supported")),
        };
        let holds_anything = matches!(coding, Coding::Gzip { .. } | Coding::Plain(_));
        if !holds_anything && (floats || kind == Kind::I64) {
            let bitpix = header.text("ZBITPIX").unwrap_or_default();
            return Err(file_error!("{codec} cannot hold the numbers of ZBITPIX = {bitpix}"));
        }
        let int_size = match coding {
            Coding::Rice => rice.bytepix as usize,
            Coding::Gzip { .. } | Coding::Plain(_) if !is_quantized => kind.size(),
            _ => 4,
        };
        // Until May 2011, CFITSIO stored the floats of a tile as they are when it could not turn them into integers,
        // and it still stores whole images in this way. Now it packs such floats with GZIP.
        let plain = column("UNCOMPRESSED_DATA").and_then(|column| Some((column, Coding::Plain(column.elements?))));
        let packed = Coding::Gzip {
            shuffled: false,
            floats: true,
        };
        let packed = column("GZIP_COMPRESSED_DATA").map(|column| (column, packed));
        let blank = match header.integer("ZBLANK")? {
            Some(blank) => Some(blank),
            None => header.integer("BLANK")?,
        };
        Ok(Columns {
            heap,
            compressed: column("COMPRESSED_DATA").map(|column| (column, coding)),
            other: plain.or(packed.filter(|_| kind.is_float())),
            rice,
            scale: scale.unwrap_or(Number::Same(1.0)),
            zero: number("ZZERO")?.unwrap_or(Number::Same(0.0)),
            blank,
            blanks: column("ZBLANK"),
            int_size,
            outer: (
                header.real("BSCALE")?.unwrap_or(1.0),
                header.real("BZERO")?.unwrap_or(0.0),
            ),
            holds_floats: kind.is_float(),
        })
    }

    /// The tile of a row.
    fn tile(&self, row: &[u8], pixels: u64, file_size: u64) -> Result<Tile> {
        let unreadable = || file_error!("its row in the table cannot be read");
        // Where the array of this row is in the heap, unless it is empty.
        let find = |place: Option<(Column, Coding)>| -> Result<_> {
            let Some((column, coding)) = place else { return Ok(None) };
            let (count, offset) = column.descriptor(row).ok_or_else(unreadable)?;
            let len = count.saturating_mul(column.elements.map_or(1, Kind::size) as u64);
            Ok((len > 0).then_some((len, offset, coding)))
        };
        let (compressed, other) = (find(self.compressed)?, find(self.other)?);
        let (len, offset, coding) = compressed.or(other).ok_or_else(|| file_error!("it has no data"))?;
        // Every pixel takes some room, so no header can claim more of them than the file has bytes for.
        let least = match coding {
            Coding::Rice => self.rice.least_bits(pixels).div_ceil(8),
            Coding::Plain(kind) => pixels * kind.size() as u64,
            _ if pixels > LARGEST_TILE => {
                return Err(file_error!("{pixels} pixels are too many for one tile"));
            }
            Coding::Gzip { .. } => pixels.div_ceil(MOST_INFLATION),
            Coding::Plio => Kind::I16.size() as u64 * pixels.div_ceil(LONGEST_RUN),
            Coding::Hcompress { .. } => hcompress::LEAST_BYTES,
        };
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
            scaling: self.scaling(row, coding, compressed.is_none()).ok_or_else(unreadable)?,
        })
    }

    fn scaling(&self, row: &[u8], coding: Coding, is_other: bool) -> Option<Scaling> {
        let (mut scale, mut zero) = if is_other {
            (1.0, 0.0)
        } else {
            (self.scale.get(row)?, self.zero.get(row)?)
        };
        if self.outer != (1.0, 0.0) {
            (scale, zero) = (scale * self.outer.0, zero * self.outer.0 + self.outer.1);
        }
        let blank = match self.blanks {
            Some(column) => Some(column.number(row)? as i64),
            None => self.blank,
        };
        let mut blank = blank.map(|blank| match self.int_size {
            8 => blank,
            size => wrap(blank as u32, size as i32).into(),
        });
        if coding == Coding::Plio && !self.holds_floats && self.outer.1 == PLIO_SHIFT as f64 {
            zero -= PLIO_SHIFT as f64;
            blank = blank.map(|blank| blank + PLIO_SHIFT);
        }
        Some(Scaling { scale, zero, blank })
    }
}
