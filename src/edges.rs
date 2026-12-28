//! Boxes that reach over the edges of an image, or lie beside it. Pixels that the image does not have get a number that
//! the caller chooses.
//!
//! Most boxes of a request are inside, and all of them stay one request. Those that are not are moved until they are,
//! and once everything is read, their pixels go where they belong.

use bolide_base::slow;

use crate::image::Image;
use crate::numbers::Type;
use crate::outputs::Outputs;
use crate::{Error, Result};

impl Image {
    /// Like [`read`](Image::read), for boxes anywhere. `fill` holds the bytes of the number that all other pixels get.
    #[allow(clippy::too_many_arguments)]
    pub fn read_filled(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        fill: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        let layout = self.layout();
        let image = &layout.grid.shape;
        if shape.len() != image.len() || shape.contains(&0) || layout.check_boxes(starts, shape).is_ok() {
            return self.read(to, is_raw, starts, shape, threads, out);
        }
        layout.check_type(to, is_raw)?;
        let n = starts.len() / shape.len();
        // The image has no such sides, so nobody knows yet whether a number can hold their product.
        let room = shape
            .iter()
            .try_fold(n * to.size(), |room, &side| room.checked_mul(side));
        if (starts.len(), Some(out.len()), fill.len()) != (n * shape.len(), room, to.size()) {
            let text = "the boxes, the output or the number for pixels outside do not have the size that they need";
            return Err(Error::Argument(text.to_owned()));
        }
        let boxes = Boxes::new(starts, shape, image);
        let Some(moved) = boxes.moved() else {
            repeat(fill, out);
            return self.look_at_file();
        };
        let read = n * boxes.part.iter().product::<usize>() * to.size();
        match self.read(to, is_raw, &moved, &boxes.part, threads, &mut out[..read]) {
            // A box that was moved can meet damage where it wants no pixels. Alone, it reads only what it wants.
            Err(Error::File(_)) if n > 1 => {
                let mut each = starts.chunks(shape.len()).zip(out.chunks_mut(out.len() / n));
                each.try_for_each(|(start, out)| self.read_filled(to, is_raw, start, shape, threads, fill, out))
            }
            done => {
                done?;
                boxes.spread(&moved, fill, out);
                Ok(())
            }
        }
    }
}

impl Image {
    /// The same for boxes whose pixels go to different places. Each of them has an output of its size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_apart_filled(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        fill: &[u8],
        is_long: bool,
        outs: &mut [&mut [u8]],
    ) -> Result<()> {
        let layout = self.layout();
        let (mut inside, mut to_inside, mut others) = (Vec::with_capacity(starts.len()), Vec::new(), Vec::new());
        for (start, out) in starts.chunks(shape.len()).zip(outs) {
            if layout.has(start, shape) {
                inside.extend_from_slice(start);
                to_inside.push(&mut **out);
            } else {
                others.push((start, &mut **out));
            }
        }
        let outs = Outputs::apart(&mut to_inside);
        self.read_to(to, is_raw, &inside, shape, threads, is_long, outs)?;
        // They are few, so each of them is a request of its own.
        slow::run_each(others, 1, |(start, out)| {
            self.read_filled(to, is_raw, start, shape, threads, fill, out)
        })
    }
}

struct Boxes<'a> {
    starts: &'a [i64],
    shape: &'a [usize],
    image: &'a [usize],
    /// The shape of what is read of each box. The image has it, and all pixels of the box that it has are in there.
    part: Vec<usize>,
}

impl<'a> Boxes<'a> {
    fn new(starts: &'a [i64], shape: &'a [usize], image: &'a [usize]) -> Boxes<'a> {
        let sides = shape.iter().zip(image);
        let part = if starts.len() == shape.len() {
            let sides = sides.zip(starts);
            sides.map(|((&side, &most), &at)| overlap(at, side, most).1).collect()
        } else {
            sides.map(|(&side, &most)| side.min(most)).collect()
        };
        Boxes {
            starts,
            shape,
            image,
            part,
        }
    }

    fn each<'s>(&self, starts: &'s [i64]) -> impl DoubleEndedIterator<Item = &'s [i64]> + ExactSizeIterator + use<'s> {
        starts.chunks(self.shape.len())
    }

    /// Whether the image has any pixel of the box.
    fn touches(&self, start: &[i64]) -> bool {
        let mut sides = start.iter().zip(self.shape.iter().zip(self.image));
        sides.all(|(&at, (&side, &most))| overlap(at, side, most).1 > 0)
    }

    /// Where the parts are read: as near to their boxes as the image allows. For a box that lies outside, it is where
    /// another one is. None if all of them do.
    fn moved(&self) -> Option<Vec<i64>> {
        let mut near = self.each(self.starts).find(|start| self.touches(start))?;
        let mut moved = Vec::with_capacity(self.starts.len());
        for start in self.each(self.starts) {
            if self.touches(start) {
                near = start;
            }
            let most = self
                .image
                .iter()
                .zip(&self.part)
                .map(|(&most, &side)| (most - side) as i64);
            moved.extend(near.iter().zip(most).map(|(&at, most)| at.clamp(0, most)));
        }
        Some(moved)
    }

    /// The parts follow each other at the begin of `out`. Give each box its own pixels, and the number to all others. A
    /// box takes at least as much room as its part, so the last one goes first.
    fn spread(&self, moved: &[i64], fill: &[u8], out: &mut [u8]) {
        let [part_size, box_size] = [&self.part, self.shape].map(|sides| sides.iter().product::<usize>() * fill.len());
        let mut part = Vec::new();
        for (i, (start, moved)) in self.each(self.starts).zip(self.each(moved)).enumerate().rev() {
            if start == moved && self.part == self.shape {
                continue;
            }
            part.clear();
            part.extend_from_slice(&out[i * part_size..][..part_size]);
            let out = &mut out[i * box_size..][..box_size];
            repeat(fill, out);
            if self.touches(start) {
                copy(&self.shared(start, moved), &part, out);
            }
        }
    }

    /// What a box and its part have in common.
    fn shared(&self, start: &[i64], moved: &[i64]) -> Vec<Shared> {
        let axes = start.iter().zip(moved).enumerate();
        let axes = axes.map(|(axis, (&at, &moved))| {
            let (to, n) = overlap(at, self.shape[axis], self.image[axis]);
            Shared {
                from: (at + to as i64 - moved) as usize,
                to,
                n,
                sides: [self.part[axis], self.shape[axis]],
            }
        });
        axes.collect()
    }
}

/// On one axis: the first pixel of a box that the image has, and how many of them follow each other.
fn overlap(at: i64, side: usize, most: usize) -> (usize, usize) {
    let first = usize::try_from(at.saturating_neg()).unwrap_or(0).min(side);
    let end = (most as i64).saturating_sub(at).clamp(first as i64, side as i64);
    (first, end as usize - first)
}

/// The same number everywhere.
fn repeat(number: &[u8], out: &mut [u8]) {
    let mut done = number.len().min(out.len());
    out[..done].copy_from_slice(&number[..done]);
    while done < out.len() {
        let more = done.min(out.len() - done);
        out.copy_within(..more, done);
        done += more;
    }
}

/// What two arrays have in common on one axis: where it begins in both, how long it is, and how long they are.
struct Shared {
    from: usize,
    to: usize,
    n: usize,
    sides: [usize; 2],
}

/// Copy the numbers that two arrays in C order have in common.
fn copy(axes: &[Shared], from: &[u8], to: &mut [u8]) {
    let [axis, rest @ ..] = axes else { return };
    let steps = [from.len() / axis.sides[0], to.len() / axis.sides[1]];
    let from = &from[axis.from * steps[0]..][..axis.n * steps[0]];
    let to = &mut to[axis.to * steps[1]..][..axis.n * steps[1]];
    if rest.is_empty() {
        to.copy_from_slice(from);
    } else {
        let parts = from.chunks(steps[0]).zip(to.chunks_mut(steps[1]));
        parts.for_each(|(from, to)| copy(rest, from, to));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::disk::Disk;
    use crate::held::tests::{SEEN, row};

    #[test]
    fn boxes_that_no_memory_can_hold_are_an_error() {
        let image = Image::from(Disk::from_memory(Arc::new(row(&[1, 2, 3]))), &SEEN).unwrap();
        let read = |starts: &[i64], shape: [usize; 2], out: &mut [u8]| {
            image.read_filled(Type::U8, false, starts, &shape, 1, &[7], out)
        };
        let mut out = [0; 4];
        read(&[0, 1], [2, 2], &mut out).unwrap();
        assert_eq!(out, [2, 3, 7, 7]);
        // So many pixels are 0 modulo 2^64.
        for starts in [&[0; 2][..], &[0; 4]] {
            assert!(matches!(read(starts, [1 << 32; 2], &mut []), Err(Error::Argument(_))));
        }
        read(&[], [1 << 32; 2], &mut []).unwrap();
    }
}
