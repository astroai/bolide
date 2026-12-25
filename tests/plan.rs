//! The plan against a slow one that looks at every pixel.

mod common;

use std::collections::HashSet;

use common::Random;
use bolide::layout::Grid;
use bolide::plan::{Chunk, Place, Run, split, walk};

/// Here the value of a pixel is its number in the image, so the outputs show where each value came from.
#[test]
fn every_wanted_pixel_comes_from_the_smallest_set_of_cells() {
    for seed in 0..3000 {
        let random = &mut Random(seed);
        let (height, width) = (1 + random.below(60), 1 + random.below(60));
        let (tile_height, tile_width) = (1 + random.below(height), 1 + random.below(width));
        let grid = Grid {
            height,
            width,
            tile_height,
            tile_width,
        };
        let cell_px = 16 * (1 + random.below(4));
        let most_px = random.pick(&[usize::MAX, usize::MAX, 1, 100]);

        let (rows, columns) = (1 + random.below(height), 1 + random.below(width));
        let mut places: Vec<Place> = (0..random.below(20))
            .map(|_| Place {
                y: random.below(height - rows + 1),
                x: random.below(width - columns + 1),
                rows,
            })
            .collect();
        places.sort_by_key(|place| (place.y, place.x));
        let mut values = vec![-1.0; places.len() * rows * columns];
        let jobs = places
            .iter()
            .copied()
            .zip(values.chunks_exact_mut(rows * columns))
            .collect();

        let mut listed = Vec::new();
        for part in split(&grid, jobs, columns, random.pick(&[1, 2, 5, usize::MAX])) {
            let (places, mut outputs): (Vec<_>, Vec<_>) = part.into_iter().unzip();
            let mut chunk = Chunk::new(cell_px, grid.pixels(0), most_px);
            walk(&grid, &places, columns, |tile, segments| {
                let mut rest = &*segments;
                while !rest.is_empty() {
                    rest = chunk.add(tile, grid.pixels(tile), rest);
                    listed.extend(chunk.cells.iter().map(|cell| (cell.tile, cell.cell)));
                    assert_eq!(chunk.n_px, chunk.cells.iter().map(|cell| cell.n_px).sum());
                    if let Some(next) = rest.first() {
                        let mut cells = next.pixel / cell_px..(next.pixel + next.n).div_ceil(cell_px);
                        let is_new = |cell| !chunk.cells.iter().any(|old| (old.tile, old.cell) == (tile, cell));
                        assert!(
                            cells.any(is_new),
                            "seed {seed}: these cells are decoded again for nothing"
                        );
                    }
                    for Run {
                        mut cell,
                        mut skip,
                        n,
                        place,
                        at,
                    } in chunk.runs.drain(..)
                    {
                        for value in &mut outputs[place][at..at + n] {
                            if skip == chunk.cells[cell].n_px {
                                assert_eq!(skip, cell_px, "seed {seed}: a run goes on after a short cell");
                                (cell, skip) = (cell + 1, 0);
                            }
                            let pixel = chunk.cells[cell].cell * cell_px + skip;
                            let (tile_rows, tile_columns) = grid.tile(chunk.cells[cell].tile);
                            let y = tile_rows.start + pixel / tile_columns.len();
                            let x = tile_columns.start + pixel % tile_columns.len();
                            *value = (y * width + x) as f32;
                            skip += 1;
                        }
                    }
                    chunk.clear();
                }
                Ok(())
            })
            .unwrap();
        }

        let mut wanted = HashSet::new();
        let mut values = values.into_iter();
        for (y, x) in places.iter().flat_map(|place| {
            let columns = place.x..place.x + columns;
            (place.y..place.y + place.rows).flat_map(move |y| columns.clone().map(move |x| (y, x)))
        }) {
            assert_eq!(values.next(), Some((y * width + x) as f32), "seed {seed}");
            let tile = y / tile_height * grid.across() + x / tile_width;
            let pixel = y % tile_height * grid.tile(tile).1.len() + x % tile_width;
            wanted.insert((tile, pixel / cell_px));
        }
        assert_eq!(listed.iter().copied().collect::<HashSet<_>>(), wanted, "seed {seed}");
        assert!(
            most_px < usize::MAX || listed.len() == wanted.len(),
            "seed {seed}: a cell is listed twice"
        );
    }
}
