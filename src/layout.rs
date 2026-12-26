//! Which pixels are where in the file, for tile-compressed images (section 10 of the FITS standard 4.0) and plain ones.
//!
//! A plain image is cut into tiles too, for those who ask for tiles. Where files differ from the standard, this follows
//! CFITSIO.

use std::ops::Range;

use crate::disk::Disk;
use crate::fits::{Column, Header};
use crate::hcompress;
use crate::kernels::Scaling;
use crate::numbers::{Kind, Type, UNSIGNED};
use crate::rice::{Rice, wrap};
use crate::{Error, Result, file_error};

/// DEFLATE cannot pack anything more tightly than this.
const MOST_INFLATION: u64 = 1032;
/// Neither can bzip2: a block of it takes more than 10 bytes and holds up to 900,000, of which 5 stand for up to 259.
const MOST_BZIP2_INFLATION: u64 = 900_000 / 5 * 259 / 10;
/// The longest run that a word of PLIO_1 can stand for.
const LONGEST_RUN: u64 = 4095;
/// Unsigned 16-bit integers have BZERO = 32768. CFITSIO adds this number to the stored integers before it compresses
/// them with PLIO_1, which knows no negative numbers.
const PLIO_SHIFT: i32 = 32768;
/// More pixels than this are never decoded at once. HCOMPRESS_1 can store so many equal ones in a few bytes.
const LARGEST_TILE: u64 = 1 << 28;
/// An image with more damaged tiles than this cannot be opened, because an error for each would take a lot of memory.
const MOST_DAMAGED: usize = 1 << 20;
/// Pixels in the tiles into which a plain image is cut.
const PLAIN_TILE: usize = 1 << 18;
/// The most axes that an image can have, and one that is compressed.
pub const MOST_AXES: usize = 9;
const MOST_COMPRESSED_AXES: usize = 6;

/// How an image is cut into tiles. Tiles at the far edges can be smaller.
///
/// Whatever the number of axes, the rest of the core sees rows of pixels. A plane has the last two axes, and planes
/// that share their tiles are a layer. The rows are counted through all layers, one after the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    /// All axes of the image and of its tiles, the fastest one last.
    pub shape: Vec<usize>,
    pub tile: Vec<usize>,
    pub width: usize,
    pub tile_height: usize,
    pub tile_width: usize,
    /// Rows in a layer.
    height: usize,
    /// Tiles next to each other, and on top of each other in a layer.
    across: usize,
    down: usize,
    /// For each layer, the number of planes in its tiles.
    depths: Vec<usize>,
    /// From the first row of a layer to the first one of the next. In a plain image, this is from plane to plane.
    pitch: usize,
}

impl Grid {
    /// The tiles of a compressed image, which can reach over several planes.
    pub fn compressed(shape: Vec<usize>, tile: Vec<usize>) -> Grid {
        // A tile can be larger than the image, but beyond the edge there is nothing in it.
        let tile: Vec<usize> = shape
            .iter()
            .zip(tile)
            .map(|(&side, tile)| tile.min(side).max(1))
            .collect();
        let (height, width, outer) = planes(&shape);
        let (tile_height, tile_width, _) = planes(&tile);
        let mut depths = vec![1];
        for (&side, &tile) in outer.iter().zip(&tile) {
            let depth = |first: usize| tile.min(side - first);
            let parts: Vec<usize> = (0..side).step_by(tile).map(depth).collect();
            depths = depths
                .iter()
                .flat_map(|depth| parts.iter().map(move |part| depth * part))
                .collect();
        }
        let down = height.div_ceil(tile_height);
        Grid {
            width,
            tile_height,
            tile_width,
            height,
            across: width.div_ceil(tile_width),
            down,
            depths,
            pitch: down * tile_height,
            shape,
            tile,
        }
    }

    /// The tiles of a plain image are whole rows or parts of one, so that the pixels of each lie side by side.
    pub fn plain(shape: Vec<usize>) -> Grid {
        let (plane, width, outer) = planes(&shape);
        let height = plane * outer.iter().product::<usize>();
        let tile_height = (PLAIN_TILE / width.max(1)).clamp(1, height.max(1));
        let tile_width = PLAIN_TILE.min(width).max(1);
        let mut tile = vec![1; shape.len()];
        for (tile, size) in tile.iter_mut().rev().zip([tile_width, tile_height.min(plane.max(1))]) {
            *tile = size;
        }
        Grid {
            width,
            tile_height,
            tile_width,
            height,
            across: width.div_ceil(tile_width),
            down: height.div_ceil(tile_height),
            depths: vec![1],
            pitch: plane,
            shape,
            tile,
        }
    }

    /// The number of tiles side by side.
    pub fn across(&self) -> usize {
        self.across
    }

    /// The number of rows of tiles, in all layers.
    pub fn down(&self) -> usize {
        self.down * self.depths.len()
    }

    /// The number of all tiles.
    pub fn tiles(&self) -> usize {
        self.across * self.down()
    }

    /// The rows that a row of tiles covers, and the number of planes in its tiles.
    pub fn rows(&self, row: usize) -> (Range<usize>, usize) {
        let (layer, start) = (row / self.down, row * self.tile_height);
        let end = layer * self.down * self.tile_height + self.height;
        (start..end.min(start + self.tile_height), self.depths[layer])
    }

    /// The columns that the tiles above and below each other cover.
    pub fn columns(&self, column: usize) -> Range<usize> {
        let start = column * self.tile_width;
        start..self.width.min(start + self.tile_width)
    }

    /// The number of pixels in a tile.
    pub fn pixels(&self, tile: usize) -> usize {
        let (rows, depth) = self.rows(tile / self.across);
        rows.len() * depth * self.columns(tile % self.across).len()
    }

    /// The number of tiles that hold some of these rows and columns.
    pub fn touched(&self, rows: Range<usize>, columns: Range<usize>) -> usize {
        let count = |range: Range<usize>, tile: usize| range.end.div_ceil(tile) - range.start / tile;
        count(rows, self.tile_height) * count(columns, self.tile_width)
    }

    /// The number of the tile that holds a pixel.
    pub fn tile_at(&self, y: usize, x: usize) -> usize {
        y / self.tile_height * self.across + x / self.tile_width
    }

    /// The number of pixels in all tiles.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Where a plane is, which `at` names by its place on all axes but the last two: its first row, and how many planes
    /// come before it in the same tiles.
    pub fn plane(&self, at: &[usize]) -> (usize, usize) {
        let (mut layer, mut depth) = (0, 0);
        for ((at, side), tile) in at.iter().zip(&self.shape).zip(&self.tile) {
            let first = at / tile * tile;
            layer = layer * side.div_ceil(*tile) + at / tile;
            depth = depth * tile.min(&(side - first)) + at - first;
        }
        (layer * self.pitch, depth)
    }

    /// The rows and columns that a codec for two axes sees in the tile of a compressed image. As in CFITSIO, axes of
    /// length 1 do not count, and all but the fastest one of the others are one axis.
    pub fn as_rows(&self, tile: usize) -> (usize, usize) {
        let (mut rest, mut width) = (tile, 1);
        for (&side, &tile) in self.shape.iter().zip(&self.tile).rev() {
            let count = side.div_ceil(tile);
            if width == 1 {
                width = tile.min(side - rest % count * tile);
            }
            rest /= count;
        }
        (self.pixels(tile) / width, width)
    }
}

/// The last two axes and the others. An image with one axis has one row.
fn planes(shape: &[usize]) -> (usize, usize, &[usize]) {
    match shape {
        [outer @ .., height, width] => (*height, *width, outer),
        [width] => (1, *width, &[]),
        [] => (0, 0, &[]),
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
    /// Integers of this type, packed with bzip2.
    Bzip2(Kind),
    /// Integers, compressed with PLIO_1 after `shift` was added to them.
    Plio { shift: i32 },
    /// Integers, compressed with HCOMPRESS_1. CFITSIO calculates with 64 bits when they are `wide`.
    Hcompress { wide: bool, smooth: bool },
}

/// One tile: where its bytes are in the file, and what its pixels mean before BSCALE and BZERO are applied.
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

    /// What stands for a tile that cannot be read.
    fn without_bytes(start: u64) -> Tile {
        let (len, coding) = (0, Coding::Plain(Kind::U8));
        let (scale, zero, blank) = (1.0, 0.0, None);
        Tile {
            start,
            len,
            coding,
            scaling: Scaling { scale, zero, blank },
        }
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
    /// What the header of a compressed image says. That counts only when integers stand for floats, because some
    /// headers of integers were copied from an image of floats.
    fn new(header: &Header, is_quantized: bool) -> Result<Option<Dither>> {
        if !is_quantized {
            return Ok(None);
        }
        let exact_zero = match header.text("ZQUANTIZ") {
            None | Some("NO_DITHER" | "NONE") => return Ok(None),
            Some("SUBTRACTIVE_DITHER_1") => false,
            Some("SUBTRACTIVE_DITHER_2") => true,
            Some(other) => return Err(file_error!("ZQUANTIZ = {other} is not supported")),
        };
        // It counts from 1 to 10000. Other numbers go round in the same circle.
        let seed = header.integer("ZDITHER0")?.unwrap_or(1).rem_euclid(10_000);
        Ok(Some(Dither {
            first: (seed as usize + 9_999) % 10_000,
            exact_zero,
        }))
    }
}

/// Everything that is known about an image before any pixel is decoded.
#[derive(Debug)]
pub struct Layout {
    pub hdu: usize,
    pub grid: Grid,
    pub is_compressed: bool,
    /// The type of the stored numbers, which BITPIX or ZBITPIX names, and the one that can hold their values.
    pub kind: Kind,
    pub values: Type,
    /// BSCALE and BZERO, which come on top of the scaling of each tile. CFITSIO applies them twice when both together
    /// are 1 and 0.
    scale: (f64, f64),
    /// The parameters of the tiles with `Coding::Rice`, or the standard's defaults when there are none.
    pub rice: Rice,
    pub dither: Option<Dither>,
    pub tiles: Vec<Tile>,
    /// Which tiles have a damaged row in the table, and what is wrong with it. They have no bytes.
    damaged: Vec<(usize, Error)>,
    /// Where the header and the table are in the file. They tell this image from others.
    pub head: Range<u64>,
}

impl Layout {
    /// Read the description of one HDU, counted from 0, or of the first one that holds pixels of an image. The search
    /// begins with the HDU number `first`, whose header is at byte `start`.
    pub fn read(disk: &Disk, wanted: Option<usize>, first: usize, mut start: u64) -> Result<Layout> {
        for hdu in first.. {
            if start >= disk.size {
                let wanted = wanted.map_or("an image".to_string(), |wanted| format!("HDU {wanted}"));
                return Err(file_error!("the file ends after {hdu} HDUs, without {wanted}"));
            }
            let header = Header::read(disk, start)?;
            let data = start + header.size;
            let end = data.saturating_add(header.data_size()?);
            if wanted.is_none_or(|wanted| wanted == hdu) {
                let is_plain = !header.is_table();
                if is_plain || header.is_true("ZIMAGE") {
                    let (name, most) = if is_plain {
                        ("NAXIS", MOST_AXES)
                    } else {
                        ("ZNAXIS", MOST_COMPRESSED_AXES)
                    };
                    let shape = shape(&header, name, most)?;
                    if wanted.is_some() || !shape.contains(&0) {
                        let read = if is_plain { Layout::plain } else { Layout::compressed };
                        return read(disk, hdu, &header, data, shape);
                    }
                } else if wanted.is_some() {
                    return Err(file_error!("HDU {hdu} is not an image"));
                }
            }
            start = end;
        }
        unreachable!("every HDU takes room in the file")
    }

    fn plain(disk: &Disk, hdu: usize, header: &Header, start: u64, shape: Vec<usize>) -> Result<Layout> {
        if header.is_true("GROUPS") {
            return Err(file_error!("HDU {hdu} holds random groups"));
        }
        let (grid, kind) = (Grid::plain(shape), Kind::of_header(header, "BITPIX")?);
        let size = kind.size() as u64;
        // There can be parameters before the pixels. `shape` has checked that the size of the image fits into 64 bits.
        let first = header.count("PCOUNT", 0)?.saturating_mul(size).saturating_add(start);
        check_end(disk, &grid, first.saturating_add(grid.size() as u64 * size))?;
        let scale = (
            header.last_number("BSCALE").unwrap_or(1.0),
            header.last_number("BZERO").unwrap_or(0.0),
        );
        let blank = header.last_integer("BLANK").filter(|_| !kind.is_float());
        let tile = |i| {
            let (y, x) = (
                i / grid.across() * grid.tile_height,
                i % grid.across() * grid.tile_width,
            );
            Tile {
                start: first + (y * grid.width + x) as u64 * size,
                len: (grid.pixels(i) as u64 * size) as u32, // a tile has at most `PLAIN_TILE` pixels
                coding: Coding::Plain(kind),
                scaling: Scaling {
                    scale: 1.0,
                    zero: 0.0,
                    blank,
                },
            }
        };
        Ok(Layout {
            hdu,
            is_compressed: false,
            kind,
            values: type_of_values(kind, scale, blank.is_some()),
            scale,
            rice: Rice::DEFAULT,
            dither: None,
            tiles: (0..grid.tiles()).map(tile).collect(),
            damaged: Vec::new(),
            grid,
            head: start - header.size..start,
        })
    }

    fn compressed(disk: &Disk, hdu: usize, header: &Header, start: u64, shape: Vec<usize>) -> Result<Layout> {
        let (row_size, rows) = (header.size("NAXIS1", None)?.max(1), header.size("NAXIS2", None)?);
        // Without these keywords, every row of the image is a tile.
        let tile = (0..shape.len()).map(|i| {
            let default = if i + 1 == shape.len() { shape[i] } else { 1 };
            header.size(&format!("ZTILE{}", shape.len() - i), Some(default as u64))
        });
        let tile: Vec<u64> = tile.collect::<Result<_>>()?;
        if tile.contains(&0) {
            return Err(file_error!("a tile has no pixels"));
        }
        // As in CFITSIO, an axis without pixels has one tile, unless the tiles have a length of 1.
        let count = |(&side, &tile): (&usize, &u64)| {
            if side == 0 {
                u64::from(tile > 1)
            } else {
                (side as u64).div_ceil(tile)
            }
        };
        let count = shape.iter().zip(&tile).map(count).try_fold(1, u64::checked_mul);
        if count != Some(rows) || rows == 0 || rows > u64::from(u32::MAX) {
            return Err(file_error!(
                "the table should have a row for every tile, but it has {rows}"
            ));
        }
        let table_size = row_size.saturating_mul(rows);
        let table = disk.read(start..start.saturating_add(table_size))?;
        let (mut tiles, mut damaged) = (Vec::new(), Vec::new());
        let no_memory = |_| file_error!("there is no memory for a table of {rows} tiles");
        tiles.try_reserve_exact(rows as usize).map_err(no_memory)?;
        let grid = Grid::compressed(shape, tile.iter().map(|&tile| tile as usize).collect());
        let end = start
            .saturating_add(table_size)
            .saturating_add(header.count("PCOUNT", 0)?);
        check_end(disk, &grid, end)?;
        let rice = rice(header)?;
        let heap = start.saturating_add(header.size("THEAP", Some(table_size))?);
        let columns = Columns::new(header, rice, heap)?;
        for (i, row) in table.chunks_exact(row_size as usize).take(grid.tiles()).enumerate() {
            let tile = columns.tile(row, grid.pixels(i) as u64, disk.size);
            tiles.push(tile.unwrap_or_else(|error| {
                damaged.push((i, file_error!("tile {i}: {error}")));
                Tile::without_bytes(heap)
            }));
            if damaged.len() > MOST_DAMAGED {
                break;
            }
        }
        // When this is true for all tiles, the header is wrong, and nobody should make room for the pixels it promises.
        if damaged.len() > MOST_DAMAGED || !damaged.is_empty() && damaged.len() == tiles.len() {
            return Err(damaged.swap_remove(0).1);
        }
        // If tiles could share bytes, a small file could claim any number of pixels.
        if tiles.iter().map(|tile| u64::from(tile.len)).sum::<u64>() > disk.size {
            return Err(file_error!("the tiles overlap"));
        }
        let scale = (
            header.first_number("BSCALE").unwrap_or(1.0),
            header.first_number("BZERO").unwrap_or(0.0),
        );
        // CFITSIO does not look for ZBLANK here.
        let has_blank = header.first_integer("BLANK").is_some();
        Ok(Layout {
            hdu,
            grid,
            is_compressed: true,
            kind: columns.kind,
            values: type_of_values(columns.kind, scale, has_blank),
            scale,
            rice,
            dither: Dither::new(header, columns.is_quantized)?,
            tiles,
            damaged,
            head: start - header.size..start + table_size,
        })
    }

    /// A tile that somebody wants to read. When its row in the table is damaged, that is an error only now.
    pub fn tile(&self, tile: usize) -> Result<&Tile> {
        match self.damaged.binary_search_by_key(&tile, |(tile, _)| *tile) {
            Ok(i) => Err(self.damaged[i].1.clone()),
            Err(_) => Ok(&self.tiles[tile]),
        }
    }

    /// What turns the stored integers of a tile into values, or into the numbers to which BSCALE and BZERO apply.
    pub fn scaling(&self, tile: usize, is_raw: bool) -> Scaling {
        let how = self.tiles[tile].scaling;
        if is_raw || self.scale == (1.0, 0.0) {
            return how;
        }
        let (scale, zero) = self.scale;
        let (scale, zero, mut blank) = (how.scale * scale, how.zero * scale + zero, how.blank);
        let mut shift = 0;
        if let Coding::Plio { shift: added } = self.tiles[tile].coding {
            shift = added;
            blank = blank.map(|blank| blank + i64::from(shift));
        }
        Scaling {
            scale,
            zero: zero - f64::from(shift),
            blank,
        }
    }
}

/// Refuse a file that was cut off in the data of an image, also when the pixels that somebody wants are still there.
fn check_end(disk: &Disk, grid: &Grid, end: u64) -> Result<()> {
    if end > disk.size && grid.size() > 0 {
        return Err(file_error!(
            "the file ends at byte {}, in the middle of the image",
            disk.size
        ));
    }
    Ok(())
}

/// The axes of an image, the fastest one last. An image without any has one that is empty.
fn shape(header: &Header, name: &str, most: usize) -> Result<Vec<usize>> {
    let axes = header.size(name, None)?;
    if axes > most as u64 {
        return Err(file_error!(
            "{name} = {axes}, but an image can have {most} axes at most"
        ));
    }
    let shape: Vec<u64> = (1..=axes)
        .rev()
        .map(|axis| header.size(&format!("{name}{axis}"), None))
        .collect::<Result<_>>()?;
    let bytes = shape
        .iter()
        .try_fold(size_of::<f64>() as u64, |size, &side| size.checked_mul(side.max(1)));
    if bytes.is_none_or(|bytes| bytes > i64::MAX as u64) {
        return Err(file_error!("an image of {shape:?} pixels is larger than any file"));
    }
    if shape.is_empty() {
        return Ok(vec![0]);
    }
    Ok(shape.into_iter().map(|side| side as usize).collect())
}

/// The type that can hold the values of an image. Integers become others when BZERO only moves them into the range of
/// that type, and floats when anything else scales them or when some can be missing.
fn type_of_values(kind: Kind, (scale, zero): (f64, f64), has_blank: bool) -> Type {
    if kind.is_float() || !has_blank && (scale, zero) == (1.0, 0.0) {
        return kind.into();
    }
    // CFITSIO is as generous as this.
    let is_near = |number: f64| (zero - number).abs() < 1e-5;
    match kind {
        Kind::U8 if !has_blank && (scale, zero) == (1.0, -128.0) => Type::I8,
        Kind::I16 if !has_blank && scale == 1.0 && is_near(32_768.0) => Type::U16,
        Kind::I32 if !has_blank && scale == 1.0 && is_near(2_147_483_648.0) => Type::U32,
        Kind::I64 if !has_blank && (scale, zero) == (1.0, UNSIGNED) => Type::U64,
        Kind::U8 | Kind::I16 => Type::F32,
        _ => Type::F64,
    }
}

/// A parameter of the codec. The header gives it a name, or else its place counts.
fn parameter(header: &Header, wanted: &str, place: usize) -> Result<Option<i64>> {
    let name = |i: usize| header.text(&format!("ZNAME{i}"));
    let named = (1..=9).find(|&i| name(i) == Some(wanted));
    let place = named.or_else(|| Some(place).filter(|&place| name(place).is_none()));
    place.map_or(Ok(None), |place| header.integer(&format!("ZVAL{place}")))
}

/// The parameters of RICE_1. Files with another codec have none, and get the defaults.
fn rice(header: &Header) -> Result<Rice> {
    if !matches!(header.text("ZCMPTYPE"), Some("RICE_1" | "RICE_ONE")) {
        return Ok(Rice::DEFAULT);
    }
    let block = parameter(header, "BLOCKSIZE", 1)?.unwrap_or(Rice::DEFAULT.block.into());
    let bytepix = parameter(header, "BYTEPIX", 2)?.unwrap_or(Rice::DEFAULT.bytepix.into());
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
    kind: Kind,
    /// Whether integers stand for floats.
    is_quantized: bool,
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
        let number = |name: &str| {
            let same = || header.first_number(name).map(Number::Same);
            column(name).map(Number::Column).or_else(same)
        };
        let (kind, scale) = (Kind::of_header(header, "ZBITPIX")?, number("ZSCALE"));
        let is_quantized = kind.is_float() && scale.is_some() && header.text("ZQUANTIZ") != Some("NONE");
        let floats = kind.is_float() && !is_quantized;
        let codec = header.text("ZCMPTYPE").unwrap_or("a missing ZCMPTYPE");
        let coding = match codec {
            "RICE_1" | "RICE_ONE" => Coding::Rice,
            "GZIP_1" | "GZIP_2" => Coding::Gzip {
                shuffled: codec == "GZIP_2",
                floats,
            },
            "BZIP2_1" => Coding::Bzip2(if is_quantized { Kind::I32 } else { kind }),
            "PLIO_1" => Coding::Plio {
                shift: match (kind, header.first_number("BZERO")) {
                    (Kind::I16 | Kind::I32, Some(zero)) if zero == f64::from(PLIO_SHIFT) => PLIO_SHIFT,
                    _ => 0,
                },
            },
            "HCOMPRESS_1" => Coding::Hcompress {
                wide: !matches!(kind, Kind::U8 | Kind::I16),
                smooth: parameter(header, "SMOOTH", 2)?.unwrap_or(0) != 0,
            },
            "NOCOMPRESS" => Coding::Plain(if is_quantized { Kind::I32 } else { kind }),
            _ => return Err(file_error!("{codec} is not supported")),
        };
        let can_hold = match coding {
            Coding::Gzip { .. } | Coding::Plain(_) => true,
            Coding::Bzip2(kind) => kind.size() <= 4, // as in CFITSIO
            _ => !floats && kind != Kind::I64,
        };
        if !can_hold {
            let bitpix = header.text("ZBITPIX").unwrap_or_default();
            return Err(file_error!("{codec} cannot hold the numbers of ZBITPIX = {bitpix}"));
        }
        let int_size = match coding {
            Coding::Rice => rice.bytepix as usize,
            Coding::Gzip { .. } | Coding::Bzip2(_) | Coding::Plain(_) if !is_quantized => kind.size(),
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
        let blank = |name| {
            header
                .first_integer(name)
                .or_else(|| Some(header.first_number(name)? as i64))
        };
        Ok(Columns {
            heap,
            compressed: column("COMPRESSED_DATA").map(|column| (column, coding)),
            other: plain.or(packed.filter(|_| kind.is_float())),
            rice,
            scale: scale.unwrap_or(Number::Same(1.0)),
            zero: number("ZZERO").unwrap_or(Number::Same(0.0)),
            blank: blank("ZBLANK").or_else(|| blank("BLANK")),
            blanks: column("ZBLANK"),
            int_size,
            kind,
            is_quantized,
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
            Coding::Bzip2(_) => pixels.div_ceil(MOST_BZIP2_INFLATION),
            Coding::Plio { .. } => Kind::I16.size() as u64 * pixels.div_ceil(LONGEST_RUN),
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
            scaling: self.scaling(row, compressed.is_none()).ok_or_else(unreadable)?,
        })
    }

    fn scaling(&self, row: &[u8], is_other: bool) -> Option<Scaling> {
        let (scale, zero) = if is_other {
            (1.0, 0.0)
        } else {
            (self.scale.get(row)?, self.zero.get(row)?)
        };
        let blank = match self.blanks {
            Some(column) => Some(column.number(row)? as i64),
            None => self.blank,
        };
        let blank = match self.int_size {
            8 => blank,
            // CFITSIO does not know a number that is larger than this.
            size => blank
                .and_then(|blank| i32::try_from(blank).ok())
                .map(|blank| wrap(blank as u32, size as i32).into()),
        };
        Some(Scaling { scale, zero, blank })
    }
}
