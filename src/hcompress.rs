//! HCOMPRESS_1, section 10.4.4 of the FITS standard 4.0. `docs/hcompress.md` explains the method in plain words.
//!
//! An image tile is stored as a pyramid. Four neighbouring pixels are replaced by their sum h0 and three differences:
//! hx between the rows, hy between the columns, hc across the diagonals. The sums form a picture of half the size, which
//! is treated in the same way, until one number is left. The coefficients of a tile fill an array of the tile's size:
//!
//! ```text
//! h0 | hy        and the quarter h0 is divided again in the same way
//! ---+---
//! hx | hc
//! ```
//!
//! The stream holds the four quarters one after the other. Each quarter is cut into bit planes, the highest one first,
//! and each plane is a tree whose nodes have four children, or a plain bitmap where the tree would be longer. One sign
//! for every coefficient that is not zero ends the stream.
//!
//! All coefficients have to be read, but a pixel depends only on those above it in the pyramid. So the way back to
//! pixels is computed for the wanted box only. Damaged streams can make the numbers overflow. They wrap around then, as
//! in CFITSIO.

use std::num::Wrapping;
use std::ops::{Add, BitAnd, BitOrAssign, BitXor, Mul, Neg, Range, Shl, Shr, Sub};

/// The stream starts with the magic number, rows, columns, scale, the sum of all pixels and the number of bit planes.
const HEADER: usize = 2 + 4 + 4 + 4 + 8 + 3;
/// Even a tile of equal pixels has the zero that ends the bit planes.
pub const LEAST_BYTES: u64 = HEADER as u64 + 1;

/// Decode a box, which is a range of rows and one of columns, of a tile with `shape` = (rows, columns). None means that
/// the stream is damaged.
pub fn decode(
    stream: &[u8],
    shape: (usize, usize),
    wanted: (Range<usize>, Range<usize>),
    wide: bool,
    smooth: bool,
) -> Option<Vec<i32>> {
    if wide {
        decode_as::<Wrapping<i64>>(stream, shape, wanted, smooth)
    } else {
        decode_as::<Wrapping<i32>>(stream, shape, wanted, smooth)
    }
}

/// A coefficient of 32 or 64 bits that wraps around.
trait Number:
    Copy
    + Ord
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + BitAnd<Output = Self>
    + BitXor<Output = Self>
    + BitOrAssign
    + Shl<usize, Output = Self>
    + Shr<usize, Output = Self>
{
    const BITS: usize;
    fn new(number: i64) -> Self;
    fn low(self) -> i32;
}

impl Number for Wrapping<i32> {
    const BITS: usize = 32;
    #[inline(always)]
    fn new(number: i64) -> Self {
        Wrapping(number as i32)
    }
    #[inline(always)]
    fn low(self) -> i32 {
        self.0
    }
}

impl Number for Wrapping<i64> {
    const BITS: usize = 64;
    #[inline(always)]
    fn new(number: i64) -> Self {
        Wrapping(number)
    }
    #[inline(always)]
    fn low(self) -> i32 {
        self.0 as i32
    }
}

/// The size of an axis after `k` halvings, each rounded up.
fn shrink(size: usize, k: usize) -> usize {
    size.div_ceil(1 << k)
}

/// How many halvings it takes until both axes have the size 1.
fn halvings(height: usize, width: usize) -> usize {
    height.max(width).next_power_of_two().ilog2() as usize
}

fn decode_as<N: Number>(
    stream: &[u8],
    (height, width): (usize, usize),
    (rows, columns): (Range<usize>, Range<usize>),
    smooth: bool,
) -> Option<Vec<i32>> {
    let header = stream.first_chunk::<HEADER>()?;
    let number = |at: usize| i32::from_be_bytes(*header[at..].first_chunk().unwrap());
    if header[..2] != [0xdd, 0x99] || height < 2 || width < 2 {
        return None;
    }
    if [number(2), number(6)].map(|size| size as usize) != [height, width] {
        return None;
    }
    let (scale, sum) = (number(10), i64::from_be_bytes(*header[14..].first_chunk().unwrap()));
    let planes = [header[22], header[23], header[24]].map(usize::from);
    let mut coefficients = vec![N::default(); height * width];
    read_coefficients(stream, planes, &mut coefficients, height, width)?;
    coefficients[0] = N::new(sum);

    // The pyramid from its top, which is one number, to the wanted box. At every level only the blocks that the box
    // depends on are computed, and when differences are smoothed, their neighbours too.
    let levels = halvings(height, width);
    let margin = usize::from(smooth && scale > 1);
    let mut boxes = vec![Box { rows, columns }];
    for k in 1..=levels {
        let Box { rows, columns } = &boxes[k - 1];
        let blocks = |range: &Range<usize>, size: usize| {
            (range.start / 2).saturating_sub(margin)..(range.end.div_ceil(2) + margin).min(shrink(size, k))
        };
        boxes.push(Box {
            rows: blocks(rows, height),
            columns: blocks(columns, width),
        });
    }
    let scale = N::new(scale.max(1).into());
    let limit = if margin > 0 { scale >> 1 } else { N::default() };
    let mut picture = Picture {
        top: 0,
        left: 0,
        width: 1,
        pixels: vec![nearest(coefficients[0] * scale, N::new(2) << levels)],
    };
    for k in (0..levels).rev() {
        let pyramid = Level {
            coefficients: &coefficients,
            pitch: width,
            height: shrink(height, k),
            width: shrink(width, k),
            k,
            scale,
            limit,
        };
        picture = pyramid.expand(&picture, &boxes[k]);
    }
    let Box { rows, columns } = &boxes[0];
    let mut out = Vec::with_capacity(rows.len() * columns.len());
    for y in rows.clone() {
        out.extend(
            picture.row(y)[columns.start - picture.left..][..columns.len()]
                .iter()
                .map(|pixel| pixel.low()),
        );
    }
    Some(out)
}

// ---- from pyramid to pixels ----------------------------------------------------------------------------------------

struct Box {
    rows: Range<usize>,
    columns: Range<usize>,
}

/// A part of a level of the pyramid, with whole blocks of 2 x 2 pixels.
struct Picture<N> {
    top: usize,
    left: usize,
    width: usize,
    pixels: Vec<N>,
}

impl<N> Picture<N> {
    fn row(&self, y: usize) -> &[N] {
        &self.pixels[(y - self.top) * self.width..][..self.width]
    }
}

/// Level 0 is the tile, and level k + 1 has half the rows and columns of level k.
struct Level<'a, N> {
    coefficients: &'a [N],
    pitch: usize,
    height: usize,
    width: usize,
    k: usize,
    scale: N,
    /// The most that smoothing changes, or 0.
    limit: N,
}

impl<N: Number> Level<'_, N> {
    /// Compute the pixels of a box from the level above, which holds one sum for every block.
    fn expand(&self, sums: &Picture<N>, wanted: &Box) -> Picture<N> {
        let halve = |range: &Range<usize>| range.start / 2..range.end.div_ceil(2);
        let (rows, columns) = (halve(&wanted.rows), halve(&wanted.columns));
        let (n, skip) = (columns.len(), columns.start - sums.left);
        let mut out = Picture {
            top: 2 * rows.start,
            left: 2 * columns.start,
            width: 2 * n,
            pixels: vec![N::default(); 4 * n * rows.len()],
        };
        let [mut hx, mut hy, mut hc] = [(); 3].map(|()| vec![N::default(); n]);
        let (lower, right) = (self.height.div_ceil(2), self.width.div_ceil(2));
        for (y, pixels) in rows.zip(out.pixels.chunks_exact_mut(4 * n)) {
            self.load(y + lower, columns.start, &mut hx);
            self.load(y, columns.start + right, &mut hy);
            self.load(y + lower, columns.start + right, &mut hc);
            if self.limit > N::default() {
                for (i, x) in columns.clone().enumerate() {
                    let inner = (y > 0 && y + 1 < lower, x > 0 && x + 1 < right);
                    smooth(sums, y, x, inner, self.limit, [&mut hx[i], &mut hy[i], &mut hc[i]]);
                }
            }
            let (upper, lower) = pixels.split_at_mut(2 * n);
            let two = upper.chunks_exact_mut(2).zip(lower.chunks_exact_mut(2));
            let differences = hx.iter().zip(&hy).zip(&hc);
            for (((upper, lower), &h0), ((&hx, &hy), &hc)) in two.zip(&sums.row(y)[skip..]).zip(differences) {
                [upper[0], upper[1], lower[0], lower[1]] = split(h0, hx, hy, hc, self.k);
            }
        }
        out
    }

    /// Coefficients that lie side by side. Where an axis is odd, the last blocks are cut in half and lack some of them.
    fn load(&self, y: usize, x: usize, out: &mut [N]) {
        out.fill(N::default());
        if y < self.height && x < self.width {
            let stored = &self.coefficients[y * self.pitch..][x..self.width];
            out.iter_mut()
                .zip(stored)
                .for_each(|(out, &stored)| *out = stored * self.scale);
        }
    }
}

/// Turn one sum and three differences of level `k` back into four pixels. The compressor dropped the lowest bits of h0,
/// hx and hy, because they follow from the bits of hc and from each other.
#[inline(always)]
fn split<N: Number>(h0: N, hx: N, hy: N, hc: N, k: usize) -> [N; 4] {
    let (bit0, bit1) = (N::new(1) << k, N::new(2) << k);
    let shift = if k == 0 { 2 } else { 1 };
    let hc = nearest(hc, bit0);
    let low0 = hc & bit0;
    let hx = towards_zero(nearest(hx, bit1), low0);
    let hy = towards_zero(nearest(hy, bit1), low0);
    let low1 = (hc ^ hx ^ hy) & bit1;
    let zero = N::default();
    let h0 = if h0 < zero && low0 == zero {
        h0 + low1
    } else {
        h0 + low0 - low1
    };
    [
        h0 - hx - hy + hc,
        h0 - hx + hy - hc,
        h0 + hx - hy - hc,
        h0 + hx + hy + hc,
    ]
    .map(|pixel| pixel >> shift)
}

/// The nearest multiple of `unit`, a power of two. Halves go away from zero.
#[inline(always)]
fn nearest<N: Number>(number: N, unit: N) -> N {
    let half = unit >> 1;
    // one less for negative numbers, unless `unit` is 1 and there is nothing to round
    let below = if half > N::default() { half - N::new(1) } else { half };
    (number + if number >= N::default() { half } else { below }) & -unit
}

#[inline(always)]
fn towards_zero<N: Number>(number: N, step: N) -> N {
    if number >= N::default() {
        number - step
    } else {
        number + step
    }
}

/// Smoothing changes the differences of a block so that it fits the sums of its eight neighbours. A block at an edge
/// has no neighbour to compare with, and `inner` says where it has some: above and below, left and right.
fn smooth<N: Number>(sums: &Picture<N>, y: usize, x: usize, inner: (bool, bool), limit: N, [hx, hy, hc]: [&mut N; 3]) {
    let zero = N::default();
    let sum = |down: usize, right: usize| sums.row(y + down - 1)[x + right - 1 - sums.left];
    let here = sums.row(y)[x - sums.left];
    // the range between two steps that go in the same direction, or an empty one
    let range = |a: N, b: N| (a.max(b).min(zero) << 2, a.min(b).max(zero) << 2);
    if inner.0 {
        let (above, below) = (sum(0, 1), sum(2, 1));
        *hx = adjust(*hx, below - above, range(here - above, below - here), 3, limit);
    }
    if inner.1 {
        let (left, right) = (sum(1, 0), sum(1, 2));
        *hy = adjust(*hy, right - left, range(here - left, right - here), 3, limit);
    }
    if inner.0 && inner.1 {
        let [a, b, c, d] = [sum(2, 2) - here, here - sum(2, 0), here - sum(0, 2), sum(0, 0) - here];
        let (x, y) = (*hx << 1, *hy << 1);
        let high = [
            a.max(zero) - x - y,
            b.max(zero) + x - y,
            c.max(zero) - x + y,
            d.max(zero) + x + y,
        ];
        let low = [
            a.min(zero) - x - y,
            b.min(zero) + x - y,
            c.min(zero) - x + y,
            d.min(zero) + x + y,
        ];
        let (low, high) = (low.into_iter().max().unwrap(), high.into_iter().min().unwrap());
        let slope = sum(2, 2) + sum(0, 0) - sum(0, 2) - sum(2, 0);
        *hc = adjust(*hc, slope, (low << 4, high << 4), 6, limit);
    }
}

/// Move a difference towards the slope that its surroundings suggest, by at most `limit`. The slope has the scale of
/// the difference times 2^`unit`.
fn adjust<N: Number>(number: N, slope: N, (low, high): (N, N), unit: usize, limit: N) -> N {
    if low >= high {
        return number;
    }
    let step = slope.min(high).max(low) - (number << unit);
    // divide, and round towards zero
    let step = if step >= N::default() {
        step >> unit
    } else {
        -(-step >> unit)
    };
    number + step.min(limit).max(-limit)
}

// ---- from the stream to the pyramid --------------------------------------------------------------------------------

/// The bits of a stream, the highest of each byte first. Bits after the end are zero, so the reader checks the position.
struct Bits<'a> {
    stream: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    /// At least [`Bits::READY`] bits, the first one highest.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let rest = self.stream.get(self.at / 8..).unwrap_or_default();
        let next = match rest.first_chunk() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => {
                let mut bytes = [0; 8];
                bytes[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(bytes)
            }
        };
        next << (self.at % 8)
    }
    const READY: usize = 57;

    fn take(&mut self, n: usize) -> u64 {
        let bits = self.peek() >> (64 - n);
        self.at += n;
        bits
    }

    fn is_past_the_end(&self) -> bool {
        self.at > 8 * self.stream.len()
    }
}

/// The codes of the nodes of a tree. The four bits of a node say which of its children hold a one: 8 upper left,
/// 4 upper right, 2 lower left, 1 lower right.
const CODES: [(usize, usize); 16] = [
    // (length, bits) for the nodes 0 to 15
    (6, 0b111110),
    (3, 0b000),
    (3, 0b001),
    (4, 0b1000),
    (3, 0b010),
    (4, 0b1001),
    (5, 0b11010),
    (5, 0b11011),
    (3, 0b011),
    (5, 0b11100),
    (4, 0b1010),
    (5, 0b11101),
    (4, 0b1011),
    (5, 0b11110),
    (6, 0b111111),
    (4, 0b1100),
];
const LONGEST_CODE: usize = 6;

/// The node and the length of the code that starts with these six bits.
static NODES: [(u8, u8); 1 << LONGEST_CODE] = {
    let mut nodes = [(0, 0); 1 << LONGEST_CODE];
    let mut node = 0;
    while node < CODES.len() {
        let (length, bits) = CODES[node];
        let spare = LONGEST_CODE - length;
        let mut rest = 0;
        while rest < 1 << spare {
            nodes[bits << spare | rest] = (node as u8, length as u8);
            rest += 1;
        }
        node += 1;
    }
    nodes
};

/// A node of a tree that holds a one: its place in the level, and its four bits.
#[derive(Clone, Copy)]
struct Node {
    y: u32,
    x: u32,
    bits: u8,
}

/// Fill the array of coefficients. Afterwards the first one still lacks its value, which is the sum of all pixels.
fn read_coefficients<N: Number>(
    stream: &[u8],
    planes: [usize; 3],
    coefficients: &mut [N],
    height: usize,
    width: usize,
) -> Option<()> {
    let mut bits = Bits { stream, at: 8 * HEADER };
    for (lower, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let mut quarter = Quarter {
            first: lower * height.div_ceil(2) * width + right * width.div_ceil(2),
            pitch: width,
            height: (height - lower).div_ceil(2),
            width: (width - right).div_ceil(2),
            coefficients,
        };
        let planes = planes[lower + right];
        if planes >= N::BITS {
            return None;
        }
        for plane in (0..planes).rev() {
            match bits.take(4) {
                0 => quarter.read_bitmap(&mut bits, plane)?,
                15 => quarter.read_tree(&mut bits, plane)?,
                _ => return None,
            }
            if bits.is_past_the_end() {
                return None;
            }
        }
    }
    if bits.take(4) != 0 {
        return None;
    }
    bits.at = bits.at.next_multiple_of(8);
    read_signs(&mut bits, coefficients);
    (!bits.is_past_the_end()).then_some(())
}

/// A sign for every coefficient that is not zero.
fn read_signs<N: Number>(bits: &mut Bits, coefficients: &mut [N]) {
    for coefficients in coefficients.chunks_mut(Bits::READY) {
        if coefficients.iter().all(|&number| number == N::default()) {
            continue;
        }
        let mut next = bits.peek();
        for number in coefficients {
            let has_sign = u32::from(*number != N::default());
            // all ones for a negative number, whose bits are turned around before 1 is added
            let sign = N::new(-i64::from((next >> 63) as u32 & has_sign));
            *number = (*number ^ sign) - sign;
            next <<= has_sign;
            bits.at += has_sign as usize;
        }
    }
}

/// One of the four quarters of the coefficients.
struct Quarter<'a, N> {
    coefficients: &'a mut [N],
    first: usize,
    pitch: usize,
    height: usize,
    width: usize,
}

impl<N: Number> Quarter<'_, N> {
    /// A bitmap has the four bits of all blocks of 2 x 2 coefficients.
    fn read_bitmap(&mut self, bits: &mut Bits, plane: usize) -> Option<()> {
        let (rows, columns) = (self.height.div_ceil(2), self.width.div_ceil(2));
        if 8 * bits.stream.len() < bits.at + 4 * rows * columns {
            return None;
        }
        for y in 0..rows {
            for x in 0..columns {
                self.set(y, x, bits.take(4) as u8, plane)?;
            }
        }
        Some(())
    }

    /// A tree goes level by level from the root to the blocks of 2 x 2 coefficients. Each level goes from its last node
    /// to its first, and only nodes that hold a one are in the stream.
    fn read_tree(&mut self, bits: &mut Bits, plane: usize) -> Option<()> {
        let (rows, columns) = (self.height.div_ceil(2), self.width.div_ceil(2));
        let mut nodes = vec![Node { y: 0, x: 0, bits: 0 }];
        for level in (0..=halvings(rows, columns)).rev() {
            for nodes in nodes.chunks_mut(Bits::READY / LONGEST_CODE) {
                let mut next = bits.peek();
                for node in nodes {
                    let (found, length) = NODES[(next >> (64 - LONGEST_CODE)) as usize];
                    node.bits = found;
                    next <<= length;
                    bits.at += usize::from(length);
                }
            }
            // This also bounds the number of nodes, because each of them has taken some bits.
            if bits.is_past_the_end() {
                return None;
            }
            if level > 0 {
                nodes = children(&nodes, shrink(rows, level - 1), shrink(columns, level - 1))?;
            }
        }
        nodes
            .iter()
            .try_for_each(|node| self.set(node.y as usize, node.x as usize, node.bits, plane))
    }

    /// Set a bit of the coefficients of a block. A one outside of the quarter is damage.
    #[inline(always)]
    fn set(&mut self, y: usize, x: usize, bits: u8, plane: usize) -> Option<()> {
        let is_outside =
            (2 * y + 1 == self.height && bits & 0b0011 != 0) || (2 * x + 1 == self.width && bits & 0b0101 != 0);
        if is_outside {
            return None;
        }
        let first = self.first + 2 * y * self.pitch + 2 * x;
        for (bit, at) in [
            (3, first),
            (2, first + 1),
            (1, first + self.pitch),
            (0, first + self.pitch + 1),
        ] {
            if bits >> bit & 1 != 0 {
                self.coefficients[at] |= N::new(1) << plane;
            }
        }
        Some(())
    }
}

/// The nodes of the next level, which has this size, from the last one to the first. A node outside of it is damage.
fn children(parents: &[Node], height: usize, width: usize) -> Option<Vec<Node>> {
    let mut nodes = Vec::with_capacity(2 * parents.len());
    for row in parents.chunk_by(|a, b| a.y == b.y) {
        for (down, right_bit, left_bit) in [(1, 0b0001, 0b0010), (0, 0b0100, 0b1000)] {
            for &Node { y, x, bits } in row {
                for (right, bit) in [(1, right_bit), (0, left_bit)] {
                    if bits & bit != 0 {
                        let (y, x) = (2 * y + down, 2 * x + right);
                        if y as usize >= height || x as usize >= width {
                            return None;
                        }
                        nodes.push(Node { y, x, bits: 0 });
                    }
                }
            }
        }
    }
    Some(nodes)
}
