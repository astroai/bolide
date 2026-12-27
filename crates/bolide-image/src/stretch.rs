//! Curves that make faint things visible next to bright ones.
//!
//! They are computed in 64 bits, because a factor can make a number of 32 bits too large, and then rounded once.

use bolide_pack::wide::{Work, with_wide_vectors, with_widest_vectors};

use crate::each;
use crate::statistics::{PIECE, Partial, Real};

/// What becomes of a pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    /// `arcsinh(x * factor) / norm`
    Arcsinh { factor: f64, norm: f64 },
    /// `log10(1 + x * factor) / norm`, where `x` and the number in the brackets are no less than 0 and `least`.
    Log { factor: f64, least: f64, norm: f64 },
    /// The square root, or 0 for a number below 0.
    Root,
}

/// Put what becomes of these numbers in the other slice, which has the same length, and NaN for those that are missing.
///
/// # Panics
/// If the lengths differ.
pub fn stretch(numbers: Partial<'_, f32>, out: &mut [f32], curve: Curve) {
    assert_eq!(numbers.len(), out.len());
    each(numbers.pieces().zip(out.chunks_mut(PIECE)), |(numbers, out)| {
        with_widest_vectors(Piece { numbers, out, curve });
    });
}

/// A straight line: `(x - offset) / scale`, where `x` is brought between the limits first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line<T> {
    pub limits: [T; 2],
    pub offset: T,
    pub scale: T,
}

/// The same as [`stretch`] with a straight line, computed in the type of the numbers.
///
/// # Panics
/// If the lengths differ.
pub fn scale<T: Real>(numbers: Partial<'_, T>, out: &mut [T], line: Line<T>) {
    assert_eq!(numbers.len(), out.len());
    each(numbers.pieces().zip(out.chunks_mut(PIECE)), |(numbers, out)| {
        with_wide_vectors(Scaled { numbers, out, line });
    });
}

struct Scaled<'a, T> {
    numbers: Partial<'a, T>,
    out: &'a mut [T],
    line: Line<T>,
}

impl<T: Real> Work for Scaled<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Line { limits, offset, scale } = self.line;
        self.numbers.put(
            self.out,
            #[inline(always)]
            |x| {
                let x = not_below(x, limits[0]);
                let x = if x > limits[1] { limits[1] } else { x };
                (x - offset) / scale
            },
        );
    }
}

struct Piece<'a> {
    numbers: Partial<'a, f32>,
    out: &'a mut [f32],
    curve: Curve,
}

impl Work for Piece<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        match self.curve {
            Curve::Arcsinh { factor, norm } => self.map(|x| (arcsinh(f64::from(x) * factor) / norm) as f32),
            Curve::Log { factor, least, norm } => {
                let norm = norm * std::f64::consts::LN_10;
                self.map(|x| {
                    let inner = 1.0 + factor * not_below(f64::from(x), 0.0);
                    (ln(not_below(inner, least)) / norm) as f32
                });
            }
            Curve::Root => self.map(|x| not_below(x, 0.0).sqrt()),
        }
    }
}

impl Piece<'_> {
    #[inline(always)]
    fn map(self, f: impl Fn(f32) -> f32) {
        self.numbers.put(self.out, f);
    }
}

/// The larger one of both, without the care that `f64::max` takes of NaN.
#[inline(always)]
fn not_below<T: PartialOrd>(x: T, least: T) -> T {
    if x < least { least } else { x }
}

/// Of a number that is not so large that there is none for its square.
#[inline(always)]
fn arcsinh(x: f64) -> f64 {
    let size = x.abs();
    let square = size * size;
    // arcsinh(x) = ln(1 + rest), without the loss that the usual formula has near 0.
    let rest = size + square / (1.0 + (1.0 + square).sqrt());
    let sum = 1.0 + rest;
    // The digits of a small number that the sum has no room for. Those of a large one do not matter for the logarithm.
    let lost = if rest < 1.0 { rest - (sum - 1.0) } else { 0.0 };
    let answer = ln(sum) + lost;
    answer.copysign(x)
}

/// The natural logarithm of a number that is greater than 0, finite, and not so small that it has fewer digits than
/// others. It is wrong by no more than one in the last place.
///
/// It has no branches and no tables, so the compiler can do several at a time. The constants are those of fdlibm.
#[inline(always)]
fn ln(x: f64) -> f64 {
    const LN_2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
    const ODD: [f64; 7] = [
        6.666_666_666_666_735e-1,
        3.999_999_999_940_942e-1,
        2.857_142_874_366_239e-1,
        2.222_219_843_214_978_4e-1,
        1.818_357_216_161_805e-1,
        1.531_383_769_920_937_3e-1,
        1.479_819_860_511_658_6e-1,
    ];
    // The bits of sqrt(1/2), and of an exponent that keeps the difference above 0.
    const LEAST: u64 = 0x3fe6_a09e_667f_3bcd;
    const ABOVE: u64 = 1024;
    // x = 2^exponent * (1 + f), with 1 + f between sqrt(1/2) and sqrt(2)
    let turns = x.to_bits().wrapping_sub(LEAST).wrapping_add(ABOVE << 52) >> 52;
    let f = f64::from_bits(x.to_bits().wrapping_sub(turns.wrapping_sub(ABOVE) << 52)) - 1.0;
    // An integer below 2^52 as a float, by its bits: there is no instruction for that before AVX-512.
    let shifted = f64::from_bits(turns | 0x4330_0000_0000_0000);
    let exponent = shifted - (4_503_599_627_370_496.0 + ABOVE as f64);

    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let one = w * (ODD[1] + w * (ODD[3] + w * ODD[5]));
    let other = z * (ODD[0] + w * (ODD[2] + w * (ODD[4] + w * ODD[6])));
    let half = 0.5 * f * f;
    exponent * LN_2[0] - ((half - (s * (half + (one + other)) + exponent * LN_2[1])) - f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of all sizes, and both signs.
    fn many() -> Vec<f32> {
        let mut state = 5_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(state ^ state >> 15)
        };
        let special = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            f32::MIN_POSITIVE,
        ];
        (0..300_000).map(|_| next()).chain(special).collect()
    }

    fn compare(curve: Curve, expected: impl Fn(f64) -> f64) {
        let numbers = many();
        let mut out = vec![0.0; numbers.len()];
        stretch(Partial::new(&numbers, None), &mut out, curve);
        for (&x, &found) in numbers.iter().zip(&out) {
            let expected = expected(f64::from(x)) as f32;
            assert!(
                found == expected || found.is_nan() && !x.is_finite(),
                "{curve:?} of {x:e}: {found:e}, not {expected:e}"
            );
        }
    }

    #[test]
    fn curves_are_those_of_the_standard_library() {
        for factor in [1.0, 0.1, 1e3] {
            // With a simple number here, many results would be right between two numbers of 32 bits.
            let norm = 7.0_f64.asinh();
            compare(Curve::Arcsinh { factor, norm }, |x| (x * factor).asinh() / norm);
            let least = 1e-9;
            compare(Curve::Log { factor, least, norm }, |x| {
                (1.0 + factor * x.max(0.0)).max(least).log10() / norm
            });
        }
        compare(Curve::Root, |x| x.max(0.0).sqrt());
    }

    #[test]
    fn a_line_brings_numbers_between_limits() {
        let numbers = [f64::NAN, -9.0, 1.0, 5.0, 40.0, f64::INFINITY, 2.0];
        let line = Line {
            limits: [0.0, 10.0],
            offset: 1.0,
            scale: 4.0,
        };
        let mut out = [7.0; 7];
        scale(Partial::new(&numbers, Some(&[1, 1, 1, 1, 1, 1, 0])), &mut out, line);
        assert_eq!(out[1..5], [-0.25, 0.0, 1.0, 2.25]);
        assert!(out[0].is_nan() && out[5].is_nan() && out[6].is_nan());
    }

    #[test]
    fn a_logarithm_is_wrong_by_one_in_the_last_place_at_most() {
        for i in 1..200_000 {
            for x in [
                f64::from(i) * 1e-5,
                1.0 + f64::from(i) * 1e-12,
                f64::from(i) * 1e300,
                f64::from(i) * 1e-300,
            ] {
                let (found, expected) = (ln(x), x.ln());
                let places = (found.to_bits() as i64 - expected.to_bits() as i64).abs();
                assert!(places <= 1, "{x:e}: {found:e}, not {expected:e}");
            }
        }
    }
}
