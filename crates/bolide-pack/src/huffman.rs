//! Codes in which a symbol takes fewer bits the more often it is there.

/// The most symbols of any code.
pub const MOST: usize = 288;
/// The most bits that a symbol can have in any code.
const LONGEST: usize = 17;

/// Find the lengths of the codes for symbols that are there so often, with no more than `most` bits for any of them.
/// Symbols that are never there get none.
pub fn find_lengths(counts: &[u32], most: usize, lengths: &mut [u8; MOST]) {
    let (mut used, mut n) = ([(0, 0); MOST], 0);
    for (symbol, &count) in counts.iter().enumerate() {
        used[n] = (count, symbol as u16);
        n += usize::from(count > 0);
    }
    if n < 2 {
        // Some programs do not accept a code of less than two symbols.
        let one = if n == 1 { usize::from(used[0].1) } else { 1 };
        (lengths[one], lengths[usize::from(one == 0)]) = (1, 1);
        return;
    }
    let used = &mut used[..n];
    used.sort_unstable();

    // Join the two rarest ones again and again. What was joined comes in the order of its counts as well, so the
    // rarest ones are always the next symbol or the next node. A node only has to know the one above it.
    let (mut weights, mut above) = ([u32::MAX; MOST], [0u16; MOST]);
    let (mut symbol, mut node) = (0, 0);
    for new in 0..n - 1 {
        let mut weight = 0;
        for _ in 0..2 {
            let count = used.get(symbol).map_or(u32::MAX, |one| one.0);
            if count <= weights[node] {
                weight += count;
                symbol += 1;
            } else {
                weight += weights[node];
                above[node] = new as u16;
                node += 1;
            }
        }
        weights[new] = weight;
    }

    // Take each node, from the root down, off the leaves of its depth, and put two leaves one step deeper. When that
    // is too deep, a leaf from further up goes down instead.
    let (mut depths, mut leaves) = ([0u8; MOST], [0usize; LONGEST + 1]);
    leaves[1] = 2;
    for node in (0..n - 2).rev() {
        let mut depth = depths[usize::from(above[node])] + 1;
        depths[node] = depth;
        if usize::from(depth) >= most {
            depth = most as u8 - 1;
            while leaves[usize::from(depth)] == 0 {
                depth -= 1;
            }
        }
        leaves[usize::from(depth)] -= 1;
        leaves[usize::from(depth) + 1] += 2;
    }
    let mut used = used.iter();
    for depth in (1..=most).rev() {
        for &(_, symbol) in used.by_ref().take(leaves[depth]) {
            lengths[usize::from(symbol)] = depth as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All codes of a complete code together use up all sequences of bits.
    fn is_complete(lengths: &[u8]) -> bool {
        lengths
            .iter()
            .filter(|&&length| length > 0)
            .map(|&length| 1u32 << (15 - length))
            .sum::<u32>()
            == 1 << 15
    }

    #[test]
    fn codes_are_complete_and_no_longer_than_allowed() {
        let mut fibonacci = [0u32; 30];
        (fibonacci[0], fibonacci[1]) = (1, 1);
        (2..30).for_each(|i| fibonacci[i] = fibonacci[i - 1] + fibonacci[i - 2]);
        for most in [5, 7, 15] {
            let mut lengths = [0; MOST];
            find_lengths(&fibonacci, most, &mut lengths);
            assert!(is_complete(&lengths) && lengths.iter().all(|&length| usize::from(length) <= most));
            assert!(
                lengths[..30].is_sorted_by(|a, b| a >= b),
                "what is there more often is shorter"
            );
        }
        for counts in [&[0u32, 0, 0][..], &[5, 0, 0], &[0, 5, 0], &[1, 1, 0]] {
            let mut lengths = [0; MOST];
            find_lengths(counts, 15, &mut lengths);
            assert!(is_complete(&lengths), "{counts:?}");
        }
    }

    #[test]
    fn a_code_takes_as_few_bits_as_any() {
        // From the definition: join the two rarest, and count how often each count is taken into a sum.
        let best = |counts: &[u32]| {
            let mut all: Vec<u32> = counts.iter().copied().filter(|&count| count > 0).collect();
            let mut bits = 0;
            while all.len() > 1 {
                all.sort_unstable_by(|a, b| b.cmp(a));
                let sum = all.pop().unwrap() + all.pop().unwrap();
                bits += u64::from(sum);
                all.push(sum);
            }
            bits
        };
        let mut state = 1u32;
        for n in 2..60 {
            let counts: [u32; 60] = std::array::from_fn(|i| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if i < n { state >> 16 & 63 } else { 0 }
            });
            if counts.iter().filter(|&&count| count > 0).count() > 1 {
                let mut lengths = [0; MOST];
                find_lengths(&counts, 15, &mut lengths);
                let bits: u64 = counts
                    .iter()
                    .zip(lengths)
                    .map(|(&count, bits)| u64::from(count) * u64::from(bits))
                    .sum();
                assert_eq!(bits, best(&counts));
            }
        }
    }
}
