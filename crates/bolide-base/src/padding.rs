//! Things of different sizes that all get as much room as the largest one needs.

/// Put something with these sides into the first corner of its `room`. `put` writes each run that has no gap in it, one after
/// the other in C order, and `fill` everything behind it. Both sizes have the same number of axes.
pub fn place(
    out: &mut [u8],
    room: &[usize],
    sides: &[usize],
    put: &mut impl FnMut(&mut [u8]),
    fill: &mut impl FnMut(&mut [u8]),
) {
    if out.is_empty() {
        return;
    }
    if room == sides {
        return put(out);
    }
    let of_each = out.len() / room[0];
    let (inside, behind) = out.split_at_mut(of_each * sides[0]);
    if room[1..] == sides[1..] {
        put(inside);
    } else {
        for out in inside.chunks_exact_mut(of_each) {
            place(out, &room[1..], &sides[1..], put, fill);
        }
    }
    fill(behind);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thing_lies_in_the_first_corner_of_its_room() {
        let placed = |room: &[usize], sides: &[usize]| {
            let mut out = vec![9; room.iter().product()];
            let mut next = 1;
            let mut put = |out: &mut [u8]| {
                for one in out {
                    *one = next;
                    next += 1;
                }
            };
            place(&mut out, room, sides, &mut put, &mut |out| out.fill(0));
            out
        };
        assert_eq!(placed(&[2, 2], &[2, 2]), [1, 2, 3, 4]);
        assert_eq!(placed(&[3, 2], &[2, 2]), [1, 2, 3, 4, 0, 0]);
        assert_eq!(placed(&[2, 3], &[2, 2]), [1, 2, 0, 3, 4, 0]);
        assert_eq!(placed(&[3, 3], &[1, 2]), [1, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(placed(&[2, 2, 2], &[2, 1, 2]), [1, 2, 0, 0, 3, 4, 0, 0]);
        assert_eq!(placed(&[2, 2, 2], &[1, 2, 1]), [1, 0, 2, 0, 0, 0, 0, 0]);
        assert_eq!(placed(&[4], &[3]), [1, 2, 3, 0]);
        assert_eq!(placed(&[3], &[0]), [0, 0, 0]);
        assert_eq!(placed(&[2, 2], &[2, 0]), [0, 0, 0, 0]);
        assert!(placed(&[0, 5], &[0, 3]).is_empty());
        assert_eq!(placed(&[], &[]), [1]);
    }
}
