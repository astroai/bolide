//! An open image: from the corners of cutouts to their pixels.

use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

use flate2::bufread::GzDecoder;

use crate::disk::{Bytes, Disk, Store, in_parallel, merge};
use crate::index::{Index, Saved, Visit, damaged_group};
use crate::kernels::{ALIGNMENT, Cell, Kernels, prefetch};
use crate::layout::{Coding, Layout, Tile};
use crate::plan::{Chunk, Place, Segment, TileCell, split, walk};
use crate::rice::State;
use crate::{Error, Result, dither, file_error};

/// About this many pixels are decoded before they are converted, so that they are still in the cache.
const PIXELS_AT_ONCE: usize = 1 << 15;
/// There are more of them only when a single tile is large, and never many more than this.
const MOST_PIXELS: usize = 1 << 20;
/// When the file is not in memory, a large request is carried out in parts with this many bytes of output.
const LARGEST_PART: usize = 1 << 26;
/// Every thread gets several parts of a request, so that nobody waits long for the slowest one.
const PARTS_PER_THREAD: usize = 8;
/// So many tiles without states are decoded side by side, unless their cells are large.
const VISITS_AT_ONCE: usize = 64;
/// Whole tiles are decoded in groups of about this many bytes.
const LARGEST_GROUP: u64 = 1 << 20;
/// A longer buffer for compressed bytes is not kept for the next request.
const LARGEST_SPARE: usize = 1 << 22;

/// How to open an image.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// The HDU, counted from 0, or None for the one that the index is about, or for the first compressed image.
    pub hdu: Option<usize>,
    /// A saved index. Without it, tiles are decoded from their starts until they were visited twice.
    pub index: Option<&'a Path>,
    /// Pixels per cell when there is no saved index. None lets the index choose.
    pub cell_px: Option<usize>,
    /// Whether the compressed image may stay in memory, once that has paid off.
    pub keep: bool,
    /// The number of reads at the same time, for every thread of a request.
    pub readers: usize,
    /// Ranges of the file that are closer than this many bytes are read as one.
    pub gap: u64,
}

/// What a request takes when the index is complete and the image is not in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    /// Compressed bytes, and the number of ranges in which they are read.
    pub bytes: u64,
    pub requests: usize,
    /// Cells, and the pixels in them. A tile that holds floats counts as one cell.
    pub cells: usize,
    pub pixels: usize,
}

pub struct Image {
    layout: Layout,
    index: Index,
    store: Store,
    kernels: Mutex<Kernels>,
    /// The memory of finished requests, for the next ones.
    spare: Mutex<Vec<Scratch>>,
}

struct Scratch {
    chunk: Chunk,
    bytes: Bytes,
}

impl Image {
    /// Read the header and the table. Everything else is read when it is first needed.
    pub fn open(path: &Path, options: &Options) -> Result<Image> {
        let open = || {
            let disk = Disk::open(path)?;
            let saved = options.index.map(Saved::open).transpose()?;
            let layout = match &saved {
                None => Layout::read(&disk, options.hdu, 0, 0)?,
                Some(saved) => {
                    saved.check(&disk, options.hdu)?;
                    Layout::read(&disk, Some(saved.head.hdu), saved.head.hdu, saved.head.range.start)?
                }
            };
            let index = Index::new(&layout, options.cell_px, saved)?;
            let tiles = layout.tiles.iter().map(|tile| tile.range());
            let tiles = tiles.reduce(|all, tile| all.start.min(tile.start)..all.end.max(tile.end));
            let store = Store::new(disk, tiles.unwrap_or(0..0), options.keep, options.readers, options.gap);
            let (kernels, spare) = Default::default();
            Ok(Image {
                layout,
                index,
                store,
                kernels,
                spare,
            })
        };
        open().map_err(|error| match error {
            Error::File(text) => file_error!("{}: {text}", path.display()),
            error => error,
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Complete the index, on up to `threads` threads.
    pub fn build_index(&self, threads: usize) -> Result<()> {
        let tiles: Vec<usize> = (0..self.layout.tiles.len()).collect();
        self.complete(&tiles, threads)
    }

    /// Complete the index and write it to a file.
    pub fn save_index(&self, path: &Path) -> Result<()> {
        self.build_index(1)?;
        self.index.save(&self.layout, self.store.disk(), path)
    }

    /// The states of a tile, or None when it is not compressed with RICE_1.
    pub fn states(&self, tile: usize) -> Result<Option<&[State]>> {
        self.complete(&[tile], 1)?;
        Ok(self.index.states(tile))
    }

    /// Give these tiles, which are in the order of the image, the states that they do not have yet.
    fn complete(&self, tiles: &[usize], threads: usize) -> Result<()> {
        self.index.load(&self.layout, tiles, &self.store)?;
        let tiles = self.index.missing(&self.layout, tiles.iter().copied());
        if tiles.is_empty() {
            return Ok(());
        }
        let ranges = |tiles: &[usize]| {
            let ranges = tiles.iter().map(|&tile| self.layout.tiles[tile].range());
            merge(ranges.collect(), self.store.gap)
        };
        let all = ranges(&tiles);
        let bytes: u64 = all.iter().map(|range| range.end - range.start).sum();
        let held = self.store.pay(all.iter());
        let kernels = *self.kernels.lock().unwrap();
        let groups = (bytes / LARGEST_GROUP) as usize + 1;
        in_parallel(threads, tiles.chunks(tiles.len().div_ceil(groups)).collect(), |tiles| {
            self.with_scratch(|chunk, bytes| {
                let bytes = match held {
                    Some(held) => held,
                    None => {
                        self.store.read(&ranges(tiles), bytes)?;
                        bytes
                    }
                };
                tiles.chunks(self.visits_at_once()).try_for_each(|tiles| {
                    let visit = |&tile: &usize| {
                        let range = self.layout.tiles[tile].range();
                        Visit {
                            tile,
                            stream: bytes.padded(range.start, range.end),
                            n_px: self.layout.grid.pixels(tile),
                        }
                    };
                    let visits: Vec<Visit> = tiles.iter().map(visit).collect();
                    self.index
                        .visit(&self.layout, &kernels, &visits, &mut chunk.pixels, |_, _, _| {})
                })
            })
        })
    }

    /// One cell of each of these tiles is in memory at a time.
    fn visits_at_once(&self) -> usize {
        VISITS_AT_ONCE.min(MOST_PIXELS / self.index.cell_px)
    }

    /// Change the kernels for all requests that start later.
    pub fn set_kernels(&self, change: impl FnOnce(&mut Kernels)) {
        change(&mut self.kernels.lock().unwrap());
    }

    /// The compressed bytes of a tile.
    pub fn stream(&self, tile: usize) -> Result<Vec<u8>> {
        let range = self.layout.tiles[tile].range();
        let ranges = std::slice::from_ref(&range);
        if let Some(held) = self.store.pay(ranges.iter()) {
            return Ok(held.get(range).to_vec());
        }
        let mut bytes = Bytes::default();
        self.store.read(ranges, &mut bytes)?;
        Ok(bytes.get(range).to_vec())
    }

    /// Fill `out` with cutouts of `height` x `width` pixels. A corner is the lowest pixel (y, x) of a cutout.
    pub fn cutouts(
        &self,
        corners: &[[i64; 2]],
        height: usize,
        width: usize,
        threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let places = self.places(corners, height, width)?;
        if Some(out.len()) != places.len().checked_mul(height * width) {
            return Err(Error::Argument(
                "the output does not have the size of the cutouts".to_string(),
            ));
        }
        let mut parts = if threads > 1 { threads * PARTS_PER_THREAD } else { 1 };
        if self.store.all().is_none() {
            parts = parts.max(size_of_val(out).div_ceil(LARGEST_PART));
        }
        let mut jobs: Vec<_> = places.into_iter().zip(out.chunks_exact_mut(height * width)).collect();
        jobs.sort_unstable_by_key(|(place, _)| (place.y, place.x));
        let kernels = *self.kernels.lock().unwrap();
        let parts = split(&self.layout.grid, jobs, width, parts);
        let parts: Vec<(Vec<Place>, Vec<&mut [f32]>)> =
            parts.into_iter().map(|jobs| jobs.into_iter().unzip()).collect();
        if self.index.is_loading() {
            let mut tiles = Vec::new();
            for (places, _) in &parts {
                tiles.extend(self.touched(places, width)?);
            }
            self.index.load(&self.layout, &tiles, &self.store)?;
        }
        // The whole request is planned before anything is read, to know what all of its reads would cost.
        let mut held = self.store.all();
        let mut ranges = vec![Vec::new(); parts.len()];
        if held.is_none() {
            for (ranges, (places, _)) in ranges.iter_mut().zip(&parts) {
                *ranges = self.ranges(places, width, self.store.gap_now())?;
            }
            held = self.store.pay(ranges.iter().flatten());
        }
        in_parallel(
            threads,
            parts.into_iter().zip(ranges).collect(),
            |((places, outputs), ranges)| {
                self.with_scratch(|chunk, bytes| {
                    let bytes = match held {
                        Some(held) => held,
                        None => {
                            self.store.read(&ranges, bytes)?;
                            bytes
                        }
                    };
                    let mut worker = Worker {
                        image: self,
                        kernels,
                        bytes,
                        outputs,
                        chunk,
                        visits: Vec::new(),
                        wanted: Vec::new(),
                    };
                    walk(&self.layout.grid, &places, width, |tile, segments| {
                        worker.add(tile, segments)
                    })?;
                    worker.visit()?;
                    worker.decode()
                })
            },
        )
    }

    /// What a request takes when the index is complete and the image is not in memory. To find out, tiles that nobody
    /// touched before get their states.
    pub fn explain(&self, corners: &[[i64; 2]], height: usize, width: usize) -> Result<Cost> {
        let mut places = self.places(corners, height, width)?;
        places.sort_unstable_by_key(|place| place.y);
        self.complete(&self.touched(&places, width)?, 1)?;
        let ranges = self.ranges(&places, width, self.store.gap)?;
        let mut cost = Cost {
            bytes: ranges.iter().map(|range| range.end - range.start).sum(),
            requests: ranges.len(),
            cells: 0,
            pixels: 0,
        };
        let grid = &self.layout.grid;
        let mut chunk = Chunk::new(self.index.cell_px, usize::MAX);
        walk(grid, &places, width, |tile, segments| {
            if self.layout.tiles[tile].coding != Coding::Rice {
                cost.cells += 1;
                cost.pixels += grid.pixels(tile);
                return Ok(());
            }
            chunk.clear();
            chunk.add(tile, grid.pixels(tile), segments);
            cost.cells += chunk.cells.len();
            cost.pixels += chunk.n_px;
            Ok(())
        })?;
        Ok(cost)
    }

    fn places(&self, corners: &[[i64; 2]], height: usize, width: usize) -> Result<Vec<Place>> {
        let grid = &self.layout.grid;
        if height == 0 || width == 0 || height > grid.height || width > grid.width {
            let image = format!("an image of {} x {}", grid.height, grid.width);
            return Err(Error::Argument(format!(
                "cutouts of {height} x {width} pixels do not fit into {image}"
            )));
        }
        let place = |&[y, x]: &[i64; 2]| {
            let start = |at: i64, most: usize| usize::try_from(at).ok().filter(|&at| at <= most);
            match (start(y, grid.height - height), start(x, grid.width - width)) {
                (Some(y), Some(x)) => Ok(Place { y, x, rows: height }),
                _ => Err(Error::Argument(format!(
                    "the cutout at ({y}, {x}) reaches out of the image"
                ))),
            }
        };
        corners.iter().map(place).collect()
    }

    /// The tiles that a request touches, in the order of the image.
    fn touched(&self, places: &[Place], width: usize) -> Result<Vec<usize>> {
        let mut tiles = Vec::new();
        walk(&self.layout.grid, places, width, |tile, _| {
            tiles.push(tile);
            Ok(())
        })?;
        Ok(tiles)
    }

    /// Where the bytes are that a request needs. Ranges that are closer than `gap` become one.
    fn ranges(&self, places: &[Place], width: usize, gap: u64) -> Result<Vec<Range<u64>>> {
        let mut ranges = Vec::new();
        walk(&self.layout.grid, places, width, |tile, segments| {
            self.ranges_in_tile(tile, segments, &mut ranges);
            Ok(())
        })?;
        Ok(merge(ranges, gap))
    }

    /// The bytes that these segments of a tile need.
    fn ranges_in_tile(&self, tile: usize, segments: &[Segment], ranges: &mut Vec<Range<u64>>) {
        let Tile { start, .. } = self.layout.tiles[tile];
        // A tile without states is decoded from its start, and nobody knows where in its bytes that will end.
        let Some(states) = self.index.states(tile) else {
            ranges.push(self.layout.tiles[tile].range());
            return;
        };
        let cell_px = self.index.cell_px;
        ranges.extend(segments.iter().map(|segment| {
            let (from, to) = (segment.pixel / cell_px, (segment.pixel + segment.n).div_ceil(cell_px));
            start + u64::from(states[from].bit / 8)..start + u64::from(states[to].bit.div_ceil(8))
        }));
    }

    /// A cell for the kernel, and the state in which it should end. Its bytes start to move into the cache.
    fn prepare<'a>(&self, cell: &TileCell, bytes: &'a Bytes) -> (Cell<'a>, State) {
        let tile = self.layout.tiles[cell.tile].range();
        let states = self.index.states(cell.tile).expect("only tiles with states have cells");
        let (from, to) = (states[cell.cell], states[cell.cell + 1]);
        let first = from.bit / 8;
        let stream = bytes.padded(tile.start + u64::from(first), tile.end);
        prefetch(&stream[..(to.bit.div_ceil(8) - first) as usize]);
        (Cell::new(stream, from.later(8 * first)), to.later(8 * first))
    }

    /// Do some work with memory that was used before, if there is any.
    fn with_scratch<T>(&self, work: impl FnOnce(&mut Chunk, &mut Bytes) -> Result<T>) -> Result<T> {
        let spare = self.spare.lock().unwrap().pop();
        let mut scratch = spare.unwrap_or_else(|| Scratch {
            chunk: Chunk::new(self.index.cell_px, MOST_PIXELS),
            bytes: Bytes::default(),
        });
        let result = work(&mut scratch.chunk, &mut scratch.bytes)?;
        if scratch.bytes.room() > LARGEST_SPARE {
            scratch.bytes = Bytes::default();
        }
        self.spare.lock().unwrap().push(scratch);
        Ok(result)
    }

    /// The values of a tile that holds floats.
    fn floats(&self, tile: usize, stored: &[u8]) -> Result<Vec<f32>> {
        let (coding, size) = (self.layout.tiles[tile].coding, self.layout.float_size);
        let all = self.layout.grid.pixels(tile) * size;
        // One byte more than there should be is enough to see that something is wrong.
        let (mut data, most) = (Vec::new(), all as u64 + 1);
        let read = match coding {
            Coding::Gzip => GzDecoder::new(stored).take(most).read_to_end(&mut data),
            _ => stored.take(most).read_to_end(&mut data),
        };
        if read.is_err() || data.len() != all {
            return Err(file_error!("tile {tile}: the compressed data are damaged"));
        }
        // When an image has a number for missing pixels, CFITSIO takes infinite values for missing as well.
        let has_blank = self.layout.tiles[tile].scaling.blank.is_some();
        let value = |bytes: &[u8]| {
            let value = match size {
                4 => f64::from(f32::from_be_bytes(bytes.try_into().unwrap())),
                _ => f64::from_be_bytes(bytes.try_into().unwrap()),
            };
            if has_blank && value.is_infinite() {
                f32::NAN
            } else {
                value as f32
            }
        };
        Ok(data.chunks_exact(size).map(value).collect())
    }
}

/// Carries out one part of a request.
struct Worker<'a> {
    image: &'a Image,
    kernels: Kernels,
    bytes: &'a Bytes,
    outputs: Vec<&'a mut [f32]>,
    chunk: &'a mut Chunk,
    /// Tiles without states, and what is wanted from each of them, in the order of the pixels.
    visits: Vec<Visit<'a>>,
    wanted: Vec<Vec<Segment>>,
}

impl Worker<'_> {
    fn add(&mut self, tile: usize, segments: &mut [Segment]) -> Result<()> {
        let layout = &self.image.layout;
        if layout.tiles[tile].coding != Coding::Rice {
            let values = self.image.floats(tile, self.bytes.get(layout.tiles[tile].range()))?;
            for &mut Segment { pixel, n, place, at } in segments {
                self.outputs[place][at..at + n].copy_from_slice(&values[pixel..pixel + n]);
            }
            return Ok(());
        }
        let Some(states) = self.image.index.states(tile) else {
            segments.sort_unstable_by_key(|segment| segment.pixel);
            let ends = segments.iter().map(|segment| segment.pixel + segment.n);
            let (range, n_px) = (layout.tiles[tile].range(), ends.max().unwrap_or(0));
            let stream = self.bytes.padded(range.start, range.end);
            self.visits.push(Visit { tile, stream, n_px });
            self.wanted.push(segments.to_vec());
            return if self.visits.len() < self.image.visits_at_once() {
                Ok(())
            } else {
                self.visit()
            };
        };
        for segment in &*segments {
            prefetch(&states[segment.pixel / self.image.index.cell_px..][..1]);
        }
        let tile_px = layout.grid.pixels(tile);
        if tile_px > MOST_PIXELS {
            // This can take more than one chunk. In order of the pixels, the chunks have few cells in common.
            segments.sort_unstable_by_key(|segment| segment.pixel);
        }
        let mut rest = &*segments;
        while !rest.is_empty() {
            rest = self.chunk.add(tile, tile_px, rest);
            if self.chunk.n_px >= PIXELS_AT_ONCE {
                self.decode()?;
            }
        }
        Ok(())
    }

    /// Decode the tiles without states from their starts, and put their values where they are wanted.
    fn visit(&mut self) -> Result<()> {
        let (layout, visits) = (&self.image.layout, std::mem::take(&mut self.visits));
        let wanted = std::mem::take(&mut self.wanted);
        let mut done = vec![0; visits.len()]; // so many of the wanted segments are complete
        // Between two calls of the kernel, nobody uses the pixels of the chunk.
        let (index, buffer) = (&self.image.index, &mut self.chunk.pixels);
        index.visit(layout, &self.kernels, &visits, buffer, |i, first, stored| {
            let (end, segments) = (first + stored.len(), &wanted[i][done[i]..]);
            for segment in segments.iter().take_while(|segment| segment.pixel < end) {
                let (from, to) = (segment.pixel.max(first), end.min(segment.pixel + segment.n));
                if from < to {
                    let out = &mut self.outputs[segment.place][segment.at + from - segment.pixel..][..to - from];
                    let stored = &stored[from - first..to - first];
                    convert(&self.kernels, layout, visits[i].tile, from, stored, out);
                }
            }
            let is_done = |segment: &&Segment| segment.pixel + segment.n <= end;
            done[i] += segments.iter().take_while(is_done).count();
        })
    }

    /// Decode the cells of the chunk, and put their values where they are wanted.
    fn decode(&mut self) -> Result<()> {
        let starts = self.run_kernel()?;
        let (layout, chunk) = (&self.image.layout, &mut *self.chunk);
        for run in &chunk.runs {
            let (cell, skip) = (&chunk.cells[run.cell], run.skip);
            let stored = &chunk.pixels[starts[run.cell] + skip..][..run.n];
            let out = &mut self.outputs[run.place][run.at..][..run.n];
            let first = cell.cell * self.image.index.cell_px + skip;
            convert(&self.kernels, layout, cell.tile, first, stored, out);
        }
        chunk.clear();
        Ok(())
    }

    /// Decode the cells of the chunk, and check where they end. Returns where the pixels of each cell start.
    fn run_kernel(&mut self) -> Result<Vec<usize>> {
        let (image, bytes, chunk) = (self.image, self.bytes, &mut *self.chunk);
        let wanted = &chunk.cells;
        // All bytes are on their way to the cache when the first cell is decoded.
        let located: Vec<(Cell, State)> = wanted.iter().map(|cell| image.prepare(cell, bytes)).collect();

        let room = chunk.n_px + ALIGNMENT * (wanted.len() + 1);
        if chunk.pixels.len() < room {
            chunk.pixels.resize(room, 0);
        }
        let first = chunk.pixels.as_ptr().align_offset(ALIGNMENT * size_of::<i32>());
        let mut used = 0; // pixels, counted from the first one that is aligned
        let mut starts = vec![0; wanted.len()];
        // A kernel takes cells of one length at a time, and those at the end of a tile can be shorter than the others.
        let mut order: Vec<usize> = (0..wanted.len()).collect();
        order.sort_by_key(|&i| wanted[i].n_px);
        for group in order.chunk_by(|&i, &j| wanted[i].n_px == wanted[j].n_px) {
            let n_px = wanted[group[0]].n_px;
            let cells: Vec<Cell> = group.iter().map(|&i| located[i].0).collect();
            let mut ends = vec![NOWHERE; cells.len()];
            let pixels = &mut chunk.pixels[first + used..][..cells.len() * n_px];
            let is_damaged = self
                .kernels
                .rice_cells(&cells, image.layout.rice, n_px, pixels, &mut ends);
            for (&i, end) in group.iter().zip(ends) {
                let TileCell { tile, cell, .. } = wanted[i];
                if end != located[i].1 {
                    return Err(file_error!(
                        "tile {tile}, cell {cell}: it does not end where the index says"
                    ));
                }
                starts[i] = first + used;
                used += n_px;
            }
            if is_damaged {
                let (from, to) = (wanted[group[0]].tile, wanted[group[group.len() - 1]].tile);
                return Err(damaged_group(from, to));
            }
            used = used.next_multiple_of(ALIGNMENT);
        }
        Ok(starts)
    }
}

/// No cell ends here, so a kernel that forgets to write a state is noticed.
const NOWHERE: State = State { bit: u32::MAX, last: 0 };

/// Turn stored integers into values. The first one is pixel number `first` of its tile.
fn convert(kernels: &Kernels, layout: &Layout, tile: usize, first: usize, stored: &[i32], out: &mut [f32]) {
    let scaling = &layout.tiles[tile].scaling;
    let Some(dither) = layout.dither else {
        return kernels.to_float32(stored, scaling, None, false, out);
    };
    let mut done = 0;
    while done < stored.len() {
        let numbers = dither::numbers(dither.first + tile, first + done);
        let end = stored.len().min(done + numbers.len());
        let numbers = &numbers[..end - done];
        kernels.to_float32(
            &stored[done..end],
            scaling,
            Some(numbers),
            dither.exact_zero,
            &mut out[done..end],
        );
        done = end;
    }
}
