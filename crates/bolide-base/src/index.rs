//! What somebody wants of each axis of an array.

/// Places on an axis that are all as far from each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    /// The first place.
    pub start: u64,
    /// How many there are.
    pub count: usize,
    /// From each to the next one, which is at least 1.
    pub step: u64,
}

impl Span {
    /// All places on an axis of this length.
    pub fn all(len: u64) -> Span {
        Span {
            start: 0,
            count: len as usize,
            step: 1,
        }
    }

    /// The places, one after the other.
    pub fn places(self) -> impl DoubleEndedIterator<Item = u64> + ExactSizeIterator {
        (0..self.count).map(move |i| self.start + i as u64 * self.step)
    }

    fn one(place: u64) -> Span {
        Span {
            start: place,
            count: 1,
            step: 1,
        }
    }

    /// One place behind the last one, or None if there is no such number.
    fn end(&self) -> Option<u64> {
        let Some(way) = self.count.checked_sub(1) else {
            return Some(self.start);
        };
        self.step
            .checked_mul(way as u64)?
            .checked_add(self.start)?
            .checked_add(1)
    }
}

/// What is wanted of one axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// A single place. The result does not have this axis any more.
    Number(u64),
    /// Places that a slice stands for.
    Span(Span),
    /// Places in any order, and some of them maybe more than once.
    List(Vec<u64>),
}

/// Parts of an array, whose numbers follow each other in the result: each box is a [`Span`] for every axis, and the
/// boxes lie behind each other along the first axis of `shape`, if there can be several.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// The parts of the array.
    pub boxes: Vec<Vec<Span>>,
    /// The sides of the result, without the axes of which somebody wants a single place.
    pub shape: Vec<usize>,
}

impl Selection {
    /// This part of an array. It is None if there are two lists, or if there is an axis in front of a list that the
    /// result has as well: then what is behind one place of the list does not lie side by side in the result.
    pub fn new(picks: Vec<Pick>) -> Option<Selection> {
        let (mut axes, mut shape) = (Vec::with_capacity(picks.len()), vec![]);
        let mut listed = None;
        for (axis, pick) in picks.into_iter().enumerate() {
            axes.push(match pick {
                Pick::Number(place) => Span::one(place),
                Pick::Span(span) => {
                    shape.push(span.count);
                    span
                }
                Pick::List(_) if !shape.is_empty() => return None,
                Pick::List(places) => {
                    shape.push(places.len());
                    listed = Some((axis, places));
                    Span::one(0)
                }
            });
        }
        let Some((axis, places)) = listed else {
            return Some(Selection {
                boxes: vec![axes],
                shape,
            });
        };
        let mut boxes: Vec<Vec<Span>> = vec![];
        for place in places {
            // Places that follow each other are one box.
            match boxes.last_mut().map(|last| &mut last[axis]) {
                Some(last) if last.start + last.count as u64 == place => last.count += 1,
                _ => {
                    axes[axis].start = place;
                    boxes.push(axes.clone());
                }
            }
        }
        Some(Selection { boxes, shape })
    }

    /// The same with all of some more axes, which come behind the others. The elements of an array can be arrays.
    #[must_use]
    pub fn with_axes(mut self, lens: &[u64]) -> Selection {
        let more = || lens.iter().map(|&len| Span::all(len));
        self.boxes.iter_mut().for_each(|spans| spans.extend(more()));
        self.shape.extend(more().map(|span| span.count));
        self
    }
}

/// Where a box lies in an array that is repeated until it is as large as the one that the box is from. NumPy does so
/// with a mask that has fewer axes in front, or a single place on some of them. It is None if the box is not all in it.
pub fn repeated(spans: &[Span], lens: &[u64]) -> Option<Vec<Span>> {
    let behind = &spans[spans.len().checked_sub(lens.len())?..];
    let on_axis = |(span, &len): (&Span, &u64)| match len {
        1 => Some(Span::one(0)),
        _ => span.end().is_some_and(|end| end <= len).then_some(*span),
    };
    behind.iter().zip(lens).map(on_axis).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u64, count: usize, step: u64) -> Span {
        Span { start, count, step }
    }

    #[test]
    fn places_of_a_slice() {
        assert!(span(3, 4, 5).places().eq([3, 8, 13, 18]) && Span::all(3).places().rev().eq([2, 1, 0]));
        assert_eq!(span(7, 0, 5).places().len(), 0);
    }

    #[test]
    fn a_list_becomes_boxes() {
        let list = |places: &[u64]| Pick::List(places.to_vec());
        let some = Selection::new(vec![
            Pick::Number(7),
            list(&[3, 4, 5, 1, 1, 2]),
            Pick::Span(span(2, 5, 3)),
        ]);
        let on_first = |start, count| vec![span(7, 1, 1), span(start, count, 1), span(2, 5, 3)];
        let boxes = vec![on_first(3, 3), on_first(1, 1), on_first(1, 2)];
        assert_eq!(
            some,
            Some(Selection {
                boxes,
                shape: vec![6, 5]
            })
        );
        let none = Selection::new(vec![list(&[]), Pick::Span(Span::all(4))]).unwrap();
        assert_eq!((none.boxes.len(), none.shape), (0, vec![0, 4]));
        for picks in [
            vec![list(&[1]), list(&[2])],
            vec![Pick::Span(span(0, 1, 1)), list(&[2])],
        ] {
            assert_eq!(Selection::new(picks), None);
        }
    }

    #[test]
    fn an_array_without_axes_has_one_box() {
        let one = Selection::new(vec![]).unwrap();
        assert_eq!((&one.boxes, &one.shape), (&vec![vec![]], &vec![]));
        let more = one.with_axes(&[3, 0]);
        assert_eq!(
            (more.boxes, more.shape),
            (vec![vec![Span::all(3), Span::all(0)]], vec![3, 0])
        );
    }

    #[test]
    fn a_mask_is_repeated() {
        let spans = [span(3, 2, 1), span(1, 4, 3), span(0, 0, 1)];
        assert_eq!(repeated(&spans, &[5, 11, 0]), Some(spans.to_vec()));
        assert_eq!(repeated(&spans, &[11, 1]), Some(vec![spans[1], Span::one(0)]));
        assert_eq!(repeated(&spans, &[]), Some(vec![]));
        assert_eq!(repeated(&spans, &[1, 5, 11, 0]), None);
        assert_eq!(repeated(&spans, &[10, 0]), None);
        assert_eq!(repeated(&[span(u64::MAX, 2, u64::MAX)], &[u64::MAX]), None);
    }
}
