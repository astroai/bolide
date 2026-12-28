//! Parts of files: what a damaged file says about places can be any number, and what comes is what was asked for, or an
//! error.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::file::Bytes;
use bolide_base::{Error, Result, Source};
use bolide_far::{Answer, Far, FarFile, Part, Store, Wanted};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, Plan};

use crate::Choices;
use crate::limits::{USUAL, within};

/// A file in which bytes that are not far from each other differ.
fn file(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i * 7 + i / 256) as u8).collect()
}

/// A small number, or now and then any other one.
fn place(choices: &mut Choices, n: usize) -> u64 {
    match choices.byte() {
        255 => choices.number(),
        254 => (choices.below(n) as u64).wrapping_neg(),
        253 => 1 << choices.below(64),
        _ => choices.below(n) as u64,
    }
}

/// Blocks of values, which `bolide-gather` reads together. A slow and simple reader goes through all of their values.
pub fn pieces(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let file = file(choices.below(1 << 16));
    let encoding = match choices.below(4) {
        0 => Encoding::Bits,
        1 => Encoding::Plain {
            size: 1 + choices.below(20),
            swapped: None,
        },
        _ => {
            let (word, words) = (choices.pick(&[2, 4, 8]), 1 + choices.below(2));
            Encoding::Plain {
                size: word * words,
                swapped: Some(word),
            }
        }
    };
    // Each block has its own part of the memory.
    let (mut blocks, mut len) = (Vec::new(), 0);
    let mut values: Vec<Option<(u128, u128)>> = Vec::new();
    for _ in 0..1 + choices.below(8) {
        let run = 1 + choices.below(100);
        let mut block = Block::run(place(choices, file.len()), place(choices, 1000), len, run);
        let mut starts: Vec<u128> = vec![block.from.into()];
        let mut step = run;
        for _ in 0..choices.below(4) {
            let count = choices.below(8);
            // Often it goes on where the last one ends, and then the block takes both together.
            let from = if choices.yes() {
                step as u64
            } else {
                place(choices, 5000)
            };
            block.repeat(count, from, step);
            let again = |i| starts.iter().map(move |start| start + i as u128 * u128::from(from));
            starts = (0..count).flat_map(again).collect();
            step *= count;
        }
        for start in starts {
            for value in start..start + run as u128 {
                let base = u128::from(block.base);
                values.push(match encoding {
                    Encoding::Bits => Some((base + value / 8, value % 8)),
                    Encoding::Plain { size, .. } => Some((base + value * size as u128, 0)),
                });
            }
        }
        len = values.len();
        blocks.push(block);
    }
    let width = match encoding {
        Encoding::Bits => 1,
        Encoding::Plain { size, .. } => size,
    };
    let is_there = |&(at, _): &(u128, u128)| at + width as u128 <= file.len() as u128;
    let is_right = values.iter().flatten().all(is_there);

    let source: Arc<dyn Origin> = Arc::new(Bytes(Arc::new(file.clone())));
    let mut out = vec![0xee; len * encoding.size()];
    let mut plan = Plan::default();
    for goal in [Goal::Plan(&mut plan, 0), Goal::Ask, Goal::Read(&mut out)] {
        let is_read = matches!(goal, Goal::Read(_));
        let done = within(USUAL, || {
            let mut gather = Gather::new(&source, encoding, goal);
            for block in &blocks {
                gather.add(block.clone())?;
            }
            gather.finish()
        });
        assert!(
            !is_read || done.is_ok() == is_right,
            "{done:?} for {blocks:?} of {} bytes",
            file.len()
        );
    }
    if !is_right {
        return;
    }
    for (value, (at, bit)) in out.chunks(encoding.size()).zip(values.into_iter().flatten()) {
        let mut expected = file[at as usize..][..width].to_vec();
        match encoding {
            Encoding::Bits => expected[0] = expected[0] >> bit & 1,
            Encoding::Plain { swapped, .. } => expected.chunks_mut(swapped.unwrap_or(1)).for_each(<[u8]>::reverse),
        }
        assert!(value == expected, "{value:?} is not {expected:?} from byte {at} on");
    }
}

/// A server with one file, which makes mistakes.
struct Server {
    bytes: Vec<u8>,
    /// What is wrong with the first answers each time that somebody asks.
    faults: Vec<u8>,
}

struct Ready(Result<Option<Vec<u8>>>);

impl Answer for Ready {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        self.0.map(|bytes| bytes.map(|bytes| Arc::new(bytes) as Shared))
    }
}

impl Store for Server {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let faults = self.faults.iter().copied().chain([0].into_iter().cycle());
        let answer = |(wanted, fault): (&Wanted, u8)| -> Box<dyn Answer> {
            let size = self.bytes.len() as u64;
            let range = match wanted.part {
                Part::Whole(most) => 0..size.min(most.saturating_add(1)),
                Part::Last(count) => size.saturating_sub(count)..size,
                Part::Between(start, end) => start.min(size)..end.min(size),
            };
            let bytes = &self.bytes[range.start as usize..range.end.max(range.start) as usize];
            Box::new(Ready(match fault {
                1 => Ok(None),
                2 => Err(Error::File("the server is busy".into())),
                3 => Ok(Some(self.bytes.clone())),
                // Nobody can see whether a whole file is one.
                4 if !matches!(wanted.part, Part::Whole(_)) => Ok(Some(bytes[..bytes.len() / 2].to_vec())),
                _ => Ok(Some(bytes.to_vec())),
            }))
        };
        Ok(wanted.iter().zip(faults).map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.bytes.len() as u64)
    }
}

/// Parts of a file on a server, together and one after the other.
pub fn parts(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let size = choices.below(1 << 18);
    let faults = choices.below(4);
    let faults = choices.bytes(faults).iter().map(|fault| fault % 8).collect();
    let server = Arc::new(Server {
        bytes: file(size),
        faults,
    });
    let bytes = &server.bytes;
    let mut wanted = Vec::new();
    for _ in 0..1 + choices.below(16) {
        let part = match choices.below(8) {
            0 => Part::Whole(place(choices, size + 2)),
            1 => Part::Last(place(choices, size + 2)),
            _ => {
                let start = place(choices, size + 2);
                Part::Between(start, start.saturating_add(place(choices, 5000)))
            }
        };
        let path = String::new();
        wanted.push(Wanted { path, part });
    }
    // What there is of the file, if the answer can be right.
    let right = |part: Part| -> Option<Range<usize>> {
        let (size, whole) = (size as u64, 0..size);
        let range = match part {
            Part::Whole(most) => (size <= most).then_some(whole)?,
            Part::Last(count) => size.checked_sub(count)? as usize..size as usize,
            Part::Between(start, end) if start >= end => 0..0,
            Part::Between(start, end) => start as usize..(end <= size).then_some(end)? as usize,
        };
        Some(range)
    };
    // Parts that come together fail together, if one of them goes on behind the end.
    let can_fail = !server.faults.is_empty() || wanted.iter().any(|wanted| right(wanted.part).is_none());
    within(USUAL, || {
        let far = Far::new(server.clone());
        let asked = far.ask(&wanted).expect("nobody waits for an answer here");
        assert_eq!(asked.len(), wanted.len());
        for (asked, wanted) in asked.iter().zip(&wanted) {
            match (asked.wait(), right(wanted.part)) {
                (Ok(Some(piece)), Some(range)) => assert!(piece.get() == &bytes[range], "{wanted:?}"),
                (Ok(Some(_)), None) => panic!("nobody has {wanted:?} of {size} bytes"),
                (Ok(None) | Err(_), None) => {}
                (Ok(None) | Err(_), Some(_)) => assert!(can_fail, "{wanted:?} of {size} bytes"),
            }
        }

        let file = FarFile::open(server.clone()).expect("it says its size");
        for (i, wanted) in wanted.iter().enumerate() {
            let Part::Between(start, end) = wanted.part else {
                continue;
            };
            if i % 3 == 0 {
                file.prepare(start..end);
            }
            // A file has no place behind its end, also not for no bytes at all.
            let end = end.max(start);
            let range = right(Part::Between(start, end)).filter(|_| end <= size as u64);
            match (file.read_range(start..end), range) {
                (Ok(found), Some(range)) => assert!(found == bytes[range], "{start}..{end}"),
                (Ok(found), None) => panic!("nobody has {start}..{end} of {size} bytes, but {} came", found.len()),
                (Err(_), None) => {}
                (Err(error), Some(_)) => assert!(!server.faults.is_empty(), "{start}..{end} of {size} bytes: {error}"),
            }
        }
    });
}
