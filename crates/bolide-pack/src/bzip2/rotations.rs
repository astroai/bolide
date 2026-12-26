//! Sorts all rotations of a block.

/// Sorts one block after the other, in the same memory.
#[derive(Default)]
pub struct Rotations {
    /// What rotations are sorted by, in the high half, and where they start in the low one.
    keys: Vec<u64>,
    spare: Vec<u64>,
    order: Vec<u32>,
    /// The place in `order` of the rotation that starts at each byte. Those that are the same so far have the first of
    /// their places.
    ranks: Vec<u32>,
    /// Rotations that are the same so far, as ranges of `order`.
    same: Vec<(u32, u32)>,
    next_same: Vec<(u32, u32)>,
}

/// So many bytes are sorted by first.
const START: usize = 4;

impl Rotations {
    /// Where the rotations start, the smallest one first.
    pub fn sort(&mut self, block: &[u8]) -> &[u32] {
        self.sort_by_start(block);
        self.order.resize(block.len(), 0);
        self.ranks.resize(block.len(), 0);
        self.next_same.clear();
        self.split(0);
        // The rotation that starts `depth` bytes later says how two of them go on. That doubles the depth. If they are
        // still the same after the whole block, their order does not matter.
        let mut depth = START;
        while !self.next_same.is_empty() && depth < block.len() {
            self.sort_by_later(depth);
            depth *= 2;
        }
        &self.order
    }

    /// Sort by the first bytes, the last of them first. Each time, those that are the same stay in their order.
    fn sort_by_start(&mut self, block: &[u8]) {
        let mut four = (0..START).fold(0, |four, at| four << 8 | u32::from(block[at % block.len()]));
        self.keys.clear();
        let more = block.iter().cycle().skip(START % block.len());
        self.keys
            .extend((0..block.len() as u64).zip(more).map(|(start, &next)| {
                let key = u64::from(four) << 32 | start;
                four = four << 8 | u32::from(next);
                key
            }));
        self.spare.resize(block.len(), 0);
        let mut counts = [0u32; 256];
        block.iter().for_each(|&byte| counts[usize::from(byte)] += 1);
        let mut next = 0;
        let starts = counts.map(|count| (next, next += count).0);
        // Each byte is once the first one of a rotation, once the second one and so on, so the counts stay the same.
        for shift in [32, 40, 48, 56] {
            let mut places = starts;
            for &key in &self.keys {
                let place = &mut places[usize::from((key >> shift) as u8)];
                self.spare[*place as usize] = key;
                *place += 1;
            }
            std::mem::swap(&mut self.keys, &mut self.spare);
        }
    }

    /// Write down the places and the ranks of the rotations in `keys`, which are sorted and begin at a place, and which
    /// of them are still the same.
    #[inline(always)]
    fn split(&mut self, first: u32) {
        let mut at = first;
        for same in self.keys.chunk_by(|a, b| a >> 32 == b >> 32) {
            let end = at + same.len() as u32;
            for (order, &key) in self.order[at as usize..end as usize].iter_mut().zip(same) {
                *order = key as u32;
                self.ranks[key as u32 as usize] = at;
            }
            if same.len() > 1 {
                self.next_same.push((at, end));
            }
            at = end;
        }
    }

    /// Sort those that are the same up to `depth` by the ranks of those that start so much later.
    fn sort_by_later(&mut self, depth: usize) {
        std::mem::swap(&mut self.same, &mut self.next_same);
        self.next_same.clear();
        let n = self.ranks.len();
        for i in 0..self.same.len() {
            let (from, to) = self.same[i];
            self.keys.clear();
            self.keys
                .extend(self.order[from as usize..to as usize].iter().map(|&start| {
                    let later = start as usize + depth;
                    let rank = self.ranks[if later < n { later } else { later - n }];
                    u64::from(rank) << 32 | u64::from(start)
                }));
            self.keys.sort_unstable();
            self.split(from);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_come_in_their_order() {
        let mut state = 1u32;
        let mut random = |most: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) % most
        };
        let mut rotations = Rotations::default();
        for round in 0..600 {
            let (n, values, period) = (1 + random(80) as usize, 1 + random(4), 1 + random(9) as usize);
            let mut block: Vec<u8> = (0..n).map(|_| random(values) as u8 * 85).collect();
            if round % 2 == 0 {
                (period..n).for_each(|i| block[i] = block[i - period]);
            }
            let rotation = |start: u32| [&block[start as usize..], &block[..start as usize]].concat();
            let order = rotations.sort(&block).to_vec();
            assert!(order.is_sorted_by_key(|&start| rotation(start)), "{block:?}");
            let mut starts = order;
            starts.sort_unstable();
            assert!(starts.iter().copied().eq(0..n as u32));
        }
    }
}
