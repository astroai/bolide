//! The cell index: decoder states inside the tiles, so that decoding can start near the pixels that are wanted.
//!
//! Every tile has a state at the start of each cell, and one more after its last pixel. A cell was decoded correctly
//! when its decoder ends in the state that comes next. `docs/index-format.md` describes the file.

use std::fs;
use std::path::Path;

use crate::disk::{Disk, Source};
use crate::layout::{Coding, Layout, Tile};
use crate::rice::{self, Rice, State, unzigzag, wrap, zigzag};
use crate::{Error, HASH_START, Result, file_error, hash};

/// The name of the format and its version.
const MAGIC: [u8; 8] = *b"RLCELLS\x01";
/// Larger cells would need large buffers and gain nothing.
const LARGEST_CELL: usize = 1 << 20;

pub struct Index {
    pub cell_px: usize,
    /// The states of tile `i` are `states[starts[i]..starts[i + 1]]`.
    states: Vec<State>,
    starts: Vec<usize>,
}

impl Index {
    /// An index without its states, or None if cells cannot have this size.
    fn new(layout: &Layout, cell_px: usize) -> Option<Index> {
        if cell_px == 0 || cell_px > LARGEST_CELL || !cell_px.is_multiple_of(layout.rice.block as usize) {
            return None;
        }
        let (mut starts, mut end) = (vec![0], 0);
        for (i, tile) in layout.tiles.iter().enumerate() {
            if tile.coding == Coding::Rice {
                end += layout.grid.pixels(i).div_ceil(cell_px) + 1;
            }
            starts.push(end);
        }
        Some(Index {
            cell_px,
            states: vec![State::default(); end],
            starts,
        })
    }

    /// The states of a tile. Cell `i` is between `[i]` and `[i + 1]`. A tile that holds floats has none.
    pub fn states(&self, tile: usize) -> &[State] {
        &self.states[self.starts[tile]..self.starts[tile + 1]]
    }

    fn states_mut(&mut self, tile: usize) -> &mut [State] {
        &mut self.states[self.starts[tile]..self.starts[tile + 1]]
    }

    /// Decode the whole image once, and note a state every `cell_px` pixels.
    pub fn build(layout: &Layout, source: &Source, cell_px: usize) -> Result<Index> {
        let mut index = Index::new(layout, cell_px).ok_or_else(|| {
            let block = layout.rice.block;
            let range = format!("{block} between {block} and {LARGEST_CELL}");
            Error::Argument(format!("cell_px = {cell_px} is not a multiple of {range}"))
        })?;
        let mut pixels = vec![0; cell_px.min(layout.grid.pixels(0))];
        for (i, tile) in layout.tiles.iter().enumerate() {
            if tile.coding != Coding::Rice {
                continue;
            }
            source.with(
                || Ok(vec![tile.range()]),
                |bytes| {
                    let (stream, n_px) = (bytes.get(tile.range()), layout.grid.pixels(i));
                    let noted = note_states(stream, layout.rice, n_px, &mut pixels, index.states_mut(i));
                    noted.map_err(|cell| file_error!("tile {i}, cell {cell}: the compressed data are damaged"))
                },
            )?;
        }
        Ok(index)
    }
}

/// Decode a tile and write down its states. The error is the number of the cell that cannot be right.
fn note_states(stream: &[u8], rice: Rice, n_px: usize, pixels: &mut [i32], states: &mut [State]) -> Result<(), usize> {
    let cell_px = pixels.len();
    let mut state = State::first(stream, rice);
    states[0] = state;
    for (cell, note) in states[1..].iter_mut().enumerate() {
        let start = state.bit;
        state = rice::decode(stream, state, rice, &mut pixels[..cell_px.min(n_px - cell * cell_px)]);
        if state.bit <= start || u64::from(state.bit) > 8 * stream.len() as u64 {
            return Err(cell);
        }
        *note = state;
    }
    Ok(())
}

/// The file.
impl Index {
    pub fn save(&self, layout: &Layout, file_size: u64, path: &Path) -> Result<()> {
        let mut bytes = head(layout, file_size);
        bytes.extend((self.cell_px as u32).to_le_bytes());
        let mut last = 0;
        for tile in 0..layout.tiles.len() {
            let mut bit = layout.rice.first_bits();
            for state in self.states(tile) {
                write_number(&mut bytes, state.bit - bit);
                write_number(&mut bytes, zigzag(state.last.wrapping_sub(last)));
                (bit, last) = (state.bit, state.last);
            }
        }
        bytes.extend(hash(HASH_START, &bytes).to_le_bytes());
        // Nobody should ever find half an index, so it only gets its name when it is complete.
        let mut draft = path.as_os_str().to_owned();
        draft.push(format!(".{}.tmp", std::process::id()));
        let written = fs::write(&draft, bytes).and_then(|()| fs::rename(&draft, path));
        written.map_err(|error| {
            fs::remove_file(&draft).ok();
            file_error!("writing the index {}: {error}", path.display())
        })
    }

    pub fn load(layout: &Layout, file_size: u64, path: &Path) -> Result<Index> {
        let read = || {
            let disk = Disk::open(path)?;
            let bytes = disk.read(0..disk.size)?;
            if !bytes.starts_with(&MAGIC) {
                return Err(file_error!("this is not a cell index of version {}", MAGIC[7]));
            }
            let body = bytes
                .split_last_chunk()
                .filter(|(body, sum)| hash(HASH_START, body).to_le_bytes() == **sum);
            let (body, _) = body.ok_or_else(|| file_error!("it is damaged"))?;
            let states = body.strip_prefix(&head(layout, file_size)[..]);
            let states = states.ok_or_else(|| file_error!("it belongs to another image"))?;
            Index::parse(layout, states).ok_or_else(|| file_error!("it does not fit the image"))
        };
        read().map_err(|error| file_error!("the index {}: {error}", path.display()))
    }

    fn parse(layout: &Layout, bytes: &[u8]) -> Option<Index> {
        let (cell_px, mut rest) = bytes.split_first_chunk()?;
        let mut index = Index::new(layout, u32::from_le_bytes(*cell_px) as usize)?;
        let mut last = 0_i32;
        for (tile, Tile { len, .. }) in layout.tiles.iter().enumerate() {
            let mut bit = layout.rice.first_bits();
            for (i, state) in index.states_mut(tile).iter_mut().enumerate() {
                let step = read_number(&mut rest)?;
                bit = bit.checked_add(step)?;
                last = last.wrapping_add(unzigzag(read_number(&mut rest)?));
                // The first cell starts after the first pixel, every cell takes some bits, all of them are in the
                // stream, and a pixel is no wider than the image says.
                let is_possible = (step == 0) == (i == 0) && bit.div_ceil(8) <= *len;
                if !is_possible || wrap(last as u32, layout.rice.bytepix) != last {
                    return None;
                }
                *state = State { bit, last };
            }
        }
        rest.is_empty().then_some(index)
    }
}

/// The start of the file: everything that must match before its states can be used.
fn head(layout: &Layout, file_size: u64) -> Vec<u8> {
    [
        MAGIC,
        file_size.to_le_bytes(),
        layout.fingerprint.to_le_bytes(),
        (layout.hdu as u64).to_le_bytes(),
    ]
    .concat()
}

/// Seven bits per byte, the lowest first. The highest bit says that more follow.
fn write_number(bytes: &mut Vec<u8>, mut number: u32) {
    while number >= 0x80 {
        bytes.push(number as u8 | 0x80);
        number >>= 7;
    }
    bytes.push(number as u8);
}

fn read_number(bytes: &mut &[u8]) -> Option<u32> {
    let mut number = 0;
    for shift in (0..u32::BITS).step_by(7) {
        let byte;
        (byte, *bytes) = bytes.split_first()?;
        number |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(number);
        }
    }
    None
}
