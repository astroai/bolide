//! Matches: bytes that came out before come again.

/// They are copied in such pieces, and the last one can write behind the end of the match.
pub const PIECE: usize = 32;

/// Copy `length` bytes from `distance` bytes before to `to`. They can overlap, and then what is there comes again.
///
/// # Safety
/// So many bytes before `to` are `written`, and at least `distance`. Behind it there is room for `length + PIECE` ones.
#[inline(always)]
pub unsafe fn copy_match(mut to: *mut u8, distance: usize, length: usize, written: usize) {
    const WORD: usize = size_of::<u64>();
    const WORDS: usize = PIECE / WORD;
    // Most matches fit into the first piece, which is written without a look at the length. A branch that nobody can
    // predict takes longer.
    //
    // SAFETY: what is read was written before, because no step is longer than the distance. The last piece begins
    // before the end of the match.
    unsafe {
        let end = to.add(length);
        let copy_word = |to: *mut u8| {
            to.cast::<[u8; WORD]>()
                .write(to.sub(distance).cast::<[u8; WORD]>().read())
        };
        if distance >= WORD {
            for i in 0..WORDS {
                copy_word(to.add(i * WORD));
            }
            if length > PIECE {
                to = to.add(PIECE);
                while distance >= PIECE && to < end {
                    to.cast::<[u8; PIECE]>()
                        .write(to.sub(distance).cast::<[u8; PIECE]>().read());
                    to = to.add(PIECE);
                }
                while to < end {
                    copy_word(to);
                    to = to.add(WORD);
                }
            }
        } else if written >= WORD {
            // Fill a word with the last `distance` bytes, again and again. Such a factor moves them by one, two and
            // more times their length, and adds that up.
            const REPEAT: [u64; WORD] = {
                let mut factors = [0; WORD];
                let mut i = WORD;
                while i < WORD * WORD {
                    let (distance, byte) = (i / WORD, i % WORD);
                    if byte % distance == 0 {
                        factors[distance] |= 1 << (8 * byte);
                    }
                    i += 1;
                }
                factors
            };
            let last = u64::from_le_bytes(to.sub(WORD).cast::<[u8; WORD]>().read());
            let word = (last >> (64 - 8 * distance))
                .wrapping_mul(REPEAT[distance])
                .to_le_bytes();
            // Whole repetitions, so that the next word can begin with the same byte.
            const STEPS: [usize; WORD] = [0, 8, 8, 6, 8, 5, 6, 7];
            let step = STEPS[distance];
            for i in 0..WORDS {
                to.add(i * step).cast::<[u8; WORD]>().write(word);
            }
            to = to.add(WORDS * step);
            while to < end {
                if step == WORD {
                    to.cast::<[[u8; WORD]; WORDS]>().write([word; WORDS]);
                    to = to.add(PIECE);
                } else {
                    to.cast::<[u8; WORD]>().write(word);
                    to = to.add(step);
                }
            }
        } else {
            while to < end {
                to.write(to.sub(distance).read());
                to = to.add(1);
            }
        }
    }
}
