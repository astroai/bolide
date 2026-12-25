//! An open image: from the corners of cutouts to their pixels.

use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

use flate2::bufread::GzDecoder;

use crate::disk::{Bytes, Disk, Source, in_parallel, merge};
use crate::index::Index;
use crate::kernels::{ALIGNMENT, Cell, Kernels, prefetch};
use crate::layout::{Coding, Layout};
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

/// How to open an image.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// The HDU, counted from 0, or None for the first compressed image.
    pub hdu: Option<usize>,
    /// A saved index. Without it, the image is decoded once to build one.
    pub index: Option<&'a Path>,
    /// Pixels per cell of a new index.
    pub cell_px: usize,
    /// 0 to keep the compressed image in memory. Otherwise every request reads what it needs from the file, and every
    /// thread has this many reads under way at the same time.
    pub readers: usize,
    /// Ranges of the file that are closer than this many bytes are read as one.
    pub gap: u64,
}

/// What a request takes when the image is not in memory.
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
    source: Source,
    file_size: u64,
    gap: u64,
    kernels: Mutex<Kernels>,
    /// The chunks of finished requests. The next ones use their memory again.
    spare: Mutex<Vec<Chunk>>,
}

impl Image {
    pub fn open(path: &Path, options: &Options) -> Result<Image> {
        let open = || {
            let disk = Disk::open(path)?;
            let (file_size, layout) = (disk.size, Layout::read(&disk, options.hdu)?);
            let source = if options.readers == 0 {
                let all = merge(layout.tiles.iter().map(|tile| tile.range()).collect(), u64::MAX);
                Source::Memory(disk.read_many(&all, 1)?)
            } else {
                Source::Disk {
                    disk,
                    readers: options.readers,
                }
            };
            let index = match options.index {
                Some(index) => Index::load(&layout, file_size, index)?,
                None => Index::build(&layout, &source, options.cell_px)?,
            };
            let (kernels, spare) = Default::default();
            Ok(Image {
                layout,
                index,
                source,
                file_size,
                gap: options.gap,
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

    pub fn save_index(&self, path: &Path) -> Result<()> {
        self.index.save(&self.layout, self.file_size, path)
    }

    /// Change the kernels for all requests that start later.
    pub fn set_kernels(&self, change: impl FnOnce(&mut Kernels)) {
        change(&mut self.kernels.lock().unwrap());
    }

    /// The compressed bytes of a tile.
    pub fn stream(&self, tile: usize) -> Result<Vec<u8>> {
        let range = self.layout.tiles[tile].range();
        self.source.with(
            || Ok(vec![range.clone()]),
            |bytes| Ok(bytes.get(range.clone()).to_vec()),
        )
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
        if let Source::Disk { .. } = self.source {
            parts = parts.max(size_of_val(out).div_ceil(LARGEST_PART));
        }
        let mut jobs: Vec<_> = places.into_iter().zip(out.chunks_exact_mut(height * width)).collect();
        jobs.sort_unstable_by_key(|(place, _)| (place.y, place.x));
        let kernels = *self.kernels.lock().unwrap();
        in_parallel(threads, split(&self.layout.grid, jobs, width, parts), |jobs| {
            let (places, outputs): (Vec<_>, Vec<_>) = jobs.into_iter().unzip();
            let ranges = || Ok(merge(self.plan(&places, width)?.0, self.gap));
            self.source.with(ranges, |bytes| {
                let mut worker = Worker {
                    image: self,
                    kernels,
                    bytes,
                    outputs,
                    chunk: self.take_chunk(),
                };
                walk(&self.layout.grid, &places, width, |tile, segments| {
                    worker.add(tile, segments)
                })?;
                worker.decode()?;
                self.spare.lock().unwrap().push(worker.chunk);
                Ok(())
            })
        })
    }

    /// What a request takes when the image is not in memory. Nothing is read or decoded to find out.
    pub fn explain(&self, corners: &[[i64; 2]], height: usize, width: usize) -> Result<Cost> {
        let mut places = self.places(corners, height, width)?;
        places.sort_unstable_by_key(|place| place.y);
        let (ranges, pixels) = self.plan(&places, width)?;
        let cells = ranges.len();
        let ranges = merge(ranges, self.gap);
        let bytes = ranges.iter().map(|range| range.end - range.start).sum();
        Ok(Cost {
            bytes,
            requests: ranges.len(),
            cells,
            pixels,
        })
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

    /// Where the bytes are that a request needs, cell by cell, and how many pixels there are in these cells.
    fn plan(&self, places: &[Place], width: usize) -> Result<(Vec<Range<u64>>, usize)> {
        let grid = &self.layout.grid;
        let mut chunk = Chunk::new(self.index.cell_px, grid.pixels(0), usize::MAX);
        let (mut ranges, mut pixels) = (Vec::new(), 0);
        walk(grid, places, width, |tile, segments| {
            if self.layout.tiles[tile].coding != Coding::Rice {
                ranges.push(self.layout.tiles[tile].range());
                pixels += grid.pixels(tile);
                return Ok(());
            }
            chunk.clear();
            chunk.add(tile, grid.pixels(tile), segments);
            ranges.extend(chunk.cells.iter().map(|cell| self.locate(cell).0));
            pixels += chunk.n_px;
            Ok(())
        })?;
        Ok((ranges, pixels))
    }

    /// The bytes of a cell, and its states at both ends, counted from the first of these bytes.
    fn locate(&self, cell: &TileCell) -> (Range<u64>, State, State) {
        let tile = self.layout.tiles[cell.tile].start;
        let states = &self.index.states(cell.tile)[cell.cell..];
        let (from, to) = (states[0], states[1]);
        let first = from.bit / 8;
        let range = tile + u64::from(first)..tile + u64::from(to.bit.div_ceil(8));
        (range, from.later(8 * first), to.later(8 * first))
    }

    /// A cell for the kernel, and the state in which it should end. Its bytes start to move into the cache.
    fn prepare<'a>(&self, cell: &TileCell, bytes: &'a Bytes) -> (Cell<'a>, State) {
        let (range, from, to) = self.locate(cell);
        let stream = bytes.padded(range.start, self.layout.tiles[cell.tile].range().end);
        prefetch(&stream[..(range.end - range.start) as usize]);
        (Cell::new(stream, from), to)
    }

    /// An empty chunk, if possible with memory that was used before.
    fn take_chunk(&self) -> Chunk {
        let spare = self.spare.lock().unwrap().pop();
        spare.unwrap_or_else(|| Chunk::new(self.index.cell_px, self.layout.grid.pixels(0), MOST_PIXELS))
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
    chunk: Chunk,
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

    /// Decode the cells of the chunk, and put their values where they are wanted.
    fn decode(&mut self) -> Result<()> {
        let starts = self.run_kernel()?;
        let (layout, chunk) = (&self.image.layout, &mut self.chunk);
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
        let (image, bytes, chunk) = (self.image, self.bytes, &mut self.chunk);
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
                return Err(file_error!(
                    "tiles {from} to {to}: the kernel says that one of them is damaged"
                ));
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
