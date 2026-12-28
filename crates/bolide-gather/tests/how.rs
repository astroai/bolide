//! How the pieces come: with which reads, and with which questions. The numbers are right in any case, so only this
//! notices if a file is read in a slow way.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use bolide_base::{Result, Source};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

const PLAIN: Encoding = Encoding::Plain { size: 1, swapped: None };
const KB: u64 = 1 << 10;
const MB: u64 = 1 << 20;

/// A long file that remembers what it was asked for. Each byte depends on its place.
#[derive(Default)]
struct Watched {
    /// Which bytes, and where in memory they went.
    reads: Mutex<Vec<(Range<u64>, usize)>>,
    questions: Mutex<Vec<Range<u64>>>,
    /// The range, the reads and the parts of whoever could have looked at the file instead.
    looks: Mutex<Vec<(Range<u64>, u64, u64)>>,
}

fn byte(at: u64) -> u8 {
    (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

impl Source for Watched {
    fn size(&self) -> u64 {
        1 << 40
    }
    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        out.iter_mut().zip(at..).for_each(|(out, at)| *out = byte(at));
        let read = (at..at + out.len() as u64, out.as_ptr() as usize);
        self.reads.lock().unwrap().push(read);
        Ok(())
    }
    fn prepare(&self, range: Range<u64>) {
        self.questions.lock().unwrap().push(range);
    }
}

impl Origin for Watched {
    fn pays_to_look(&self, range: &Range<u64>, reads: u64, parts: u64) -> bool {
        self.looks.lock().unwrap().push((range.clone(), reads, parts));
        false
    }
}

/// Reads runs of bytes, which are next to each other in memory. The result has the reads, and which of them went
/// straight to their place.
fn reads(runs: &[Range<u64>]) -> (Vec<Range<u64>>, Vec<bool>) {
    let file = Arc::new(Watched::default());
    let source: Arc<dyn Origin> = file.clone();
    let mut out = vec![0; runs.iter().map(|run| (run.end - run.start) as usize).sum()];
    let place = out.as_ptr_range();
    let mut gather = Gather::new(&source, PLAIN, Goal::Read(&mut out));
    let mut to = 0;
    for run in runs {
        let len = (run.end - run.start) as usize;
        gather.add(Block::run(0, run.start, to, len)).unwrap();
        to += len;
    }
    gather.finish().unwrap();
    assert!(out.iter().copied().eq(runs.iter().cloned().flatten().map(byte)));
    let is_straight = |&(_, at): &(_, usize)| (place.start as usize..place.end as usize).contains(&at);
    let reads = file.reads.lock().unwrap();
    (
        reads.iter().map(|read| read.0.clone()).collect(),
        reads.iter().map(is_straight).collect(),
    )
}

#[test]
fn short_gaps_are_read_as_well() {
    let two = |gap: u64| reads(&[1000..1100, 1100 + gap..1200 + gap]).0;
    assert_eq!(two(16 * KB), [1000..1200 + 16 * KB]);
    assert_eq!(two(16 * KB + 1), [1000..1100, 1101 + 16 * KB..1201 + 16 * KB]);
    // The order in which they come makes no difference.
    assert_eq!(reads(&[5000..5100, 100..200, 2000..2100]).0, [100..5100]);
}

#[test]
fn many_short_pieces_come_with_reads_of_half_a_megabyte() {
    let runs: Vec<_> = (0..10_000).map(|i| i * 900..i * 900 + 100 + i % 7).collect();
    let (reads, straight) = reads(&runs);
    let long = reads.iter().filter(|read| read.end - read.start > 512 * KB).count();
    assert!(long == 0 && (18..=20).contains(&reads.len()), "{} reads", reads.len());
    assert!(!straight.contains(&true));
}

#[test]
fn long_pieces_go_straight_to_their_place() {
    let (found, straight) = reads(&[0..100 * KB, 101 * KB..201 * KB]);
    assert_eq!(
        (found.as_slice(), straight.as_slice()),
        (&[0..100 * KB, 101 * KB..201 * KB][..], &[true; 2][..])
    );
    let (found, straight) = reads(&[0..KB, 2 * KB..3 * KB]);
    assert_eq!(
        (found.as_slice(), straight.as_slice()),
        (&[0..3 * KB][..], &[false][..])
    );
    // What follows directly, in the file and in memory, is one piece, wherever that is.
    for at in [0, 5 * MB, 700 * MB] {
        let runs = [0..1, 1..3, 3..30, 30..31].map(|run| at + run.start * KB..at + run.end * KB);
        let (found, straight) = reads(&runs);
        assert_eq!(
            (found.as_slice(), straight.as_slice()),
            (&[at..at + 31 * KB][..], &[true][..])
        );
    }
}

/// The rows of a box in an array with two axes, as one block with a repeat.
fn box_of(rows: u64, columns: u64, width: u64, goal: Goal) -> Watched {
    let file = Arc::new(Watched::default());
    let source: Arc<dyn Origin> = file.clone();
    let mut gather = Gather::new(&source, PLAIN, goal);
    let mut block = Block::run(0, 77, 0, columns as usize);
    block.repeat(rows as usize, width, columns as usize);
    gather.add(block).unwrap();
    gather.finish().unwrap();
    drop(source);
    Arc::into_inner(file).unwrap()
}

#[test]
fn a_box_is_read_row_by_row_only_where_its_rows_are_far_apart() {
    let mut out = vec![0; 100_000];
    // The gap is what is between two rows, not the width of the array.
    for (width, is_together) in [(1000, true), (100 + 16 * KB, true), (101 + 16 * KB, false), (MB, false)] {
        let file = box_of(1000, 100, width, Goal::Read(&mut out));
        let right = (0..1000).flat_map(|row| 77 + row * width..177 + row * width);
        assert!(out.iter().copied().eq(right.map(byte)), "{width}");
        let reads = file.reads.into_inner().unwrap();
        // As many rows as half a megabyte has.
        let most = if is_together {
            1000_u64.div_ceil(512 * KB / width)
        } else {
            1000
        };
        assert_eq!(reads.len() as u64, most, "{width}");
        assert!(
            reads.iter().all(|read| read.0.end - read.0.start <= 512 * KB),
            "{width}"
        );
    }
}

#[test]
fn questions_name_all_bytes_once_and_read_none() {
    let asked = |rows, columns, width| {
        let file = box_of(rows, columns, width, Goal::Ask);
        assert!(file.reads.into_inner().unwrap().is_empty());
        file.questions.into_inner().unwrap()
    };
    // Together, as far as the gaps are short for a slow disk.
    assert_eq!(asked(3, 100, 200_000), [77..400_177]);
    assert_eq!(asked(3, 100, 300_000), [77..177, 300_077..300_177, 600_077..600_177]);
    // A few questions for many rows, which leave nothing out.
    let questions = asked(10_000, 100, 5000);
    assert!(questions.len() <= 200, "{} questions", questions.len());
    for row in 0..10_000 {
        let place = 77 + row * 5000..177 + row * 5000;
        let mut at = place.start;
        for question in &questions {
            if question.contains(&at) {
                at = question.end.min(place.end);
            }
        }
        assert_eq!(at, place.end, "row {row}");
    }
}

#[test]
fn questions_do_not_go_further_ahead_than_a_window() {
    let file = box_of(1000, MB, 4 * MB, Goal::Ask);
    let bytes: u64 = file
        .questions
        .into_inner()
        .unwrap()
        .iter()
        .map(|one| one.end - one.start)
        .sum();
    assert!((64 * MB..=256 * MB).contains(&bytes), "{} MB", bytes / MB);
}

#[test]
fn very_long_pieces_come_in_parts() {
    let of = |encoding, run: usize, goal: Goal| {
        let file = Arc::new(Watched::default());
        let source: Arc<dyn Origin> = file.clone();
        let mut gather = Gather::new(&source, encoding, goal);
        gather.add(Block::run(5, 11, 0, run)).unwrap();
        gather.finish().unwrap();
        drop(source);
        Arc::into_inner(file).unwrap()
    };
    let words = Encoding::Plain {
        size: 4,
        swapped: Some(4),
    };
    let count = 5 * MB as usize + 3;
    let asked = of(words, count, Goal::Ask).questions.into_inner().unwrap();
    assert_eq!(
        asked,
        [49..49 + 4 * count as u64],
        "whoever gets the question can cut it"
    );
    let mut out = vec![0; 4 * count];
    let reads = of(words, count, Goal::Read(&mut out)).reads.into_inner().unwrap();
    assert!(reads.iter().all(|(read, _)| read.end - read.start <= 512 * KB));
    out.chunks_mut(4).for_each(<[u8]>::reverse);
    assert!(out.iter().copied().eq((49..49 + 4 * count as u64).map(byte)));

    // Bits come with other bits of the same byte, and the same is true for the parts of a long row of them.
    let mut out = vec![0; 10 * MB as usize];
    let reads = of(Encoding::Bits, out.len(), Goal::Read(&mut out))
        .reads
        .into_inner()
        .unwrap();
    let longest = reads.iter().map(|(read, _)| read.end - read.start).max().unwrap();
    assert!(
        reads.len() == 3 && (512 * KB - 1..=512 * KB).contains(&longest),
        "{reads:?}"
    );
    let bit = |at: u64| byte(5 + at / 8) >> (at % 8) & 1;
    assert!(out.iter().copied().eq((11..11 + 10 * MB).map(bit)));
}

/// Rows can go to memory in another order than the one that they have in the file. They can also touch each other there.
#[test]
fn rows_in_any_order() {
    let file: Arc<dyn Origin> = Arc::new(Watched::default());
    let orders: [fn(u64) -> u64; 3] = [|row| 99 - row, |row| row ^ 1, |row| row * 37 % 100];
    for (order, step) in orders.into_iter().flat_map(|order| [(order, 30), (order, 10)]) {
        let mut out = [vec![0; 1000], vec![0; 1000]];
        let [by_file, by_memory] = &mut out;
        let mut gather = Gather::new(&file, PLAIN, Goal::Read(by_file));
        (0..100).for_each(|row| {
            gather
                .add(Block::run(0, row * step, order(row) as usize * 10, 10))
                .unwrap()
        });
        gather.finish().unwrap();
        let mut gather = Gather::new(&file, PLAIN, Goal::Read(by_memory));
        (0..100).for_each(|row| {
            gather
                .add(Block::run(0, order(row) * step, row as usize * 10, 10))
                .unwrap()
        });
        gather.finish().unwrap();
        for row in 0..100 {
            let (there, right) = (order(row) as usize * 10, (row * step..row * step + 10).map(byte));
            assert!(out[0][there..there + 10].iter().copied().eq(right));
            let first = order(row) * step;
            let (here, right) = (row as usize * 10, (first..first + 10).map(byte));
            assert!(out[1][here..here + 10].iter().copied().eq(right));
        }
    }
}

/// A run and a block that repeats can touch each other in the file and in memory. They are still two things.
#[test]
fn runs_next_to_blocks_that_repeat() {
    let file: Arc<dyn Origin> = Arc::new(Watched::default());
    for order in [[0, 1, 2], [1, 0, 2], [2, 1, 0]] {
        // Bytes 0 to 9, then three times 5 bytes with a hole of 2 behind each, and what comes behind the last 5.
        let mut middle = Block::run(0, 10, 10, 5);
        middle.repeat(3, 7, 5);
        let blocks = [Block::run(0, 0, 0, 10), middle, Block::run(0, 29, 25, 8)];
        let mut out = vec![0; 33];
        let mut gather = Gather::new(&file, PLAIN, Goal::Read(&mut out));
        order
            .iter()
            .for_each(|&i: &usize| gather.add(blocks[i].clone()).unwrap());
        gather.finish().unwrap();
        let right = (0..15).chain(17..22).chain(24..37).map(byte);
        assert!(out.iter().copied().eq(right), "{order:?}");
    }
    // What repeats leaves a hole in memory, and the next run belongs there.
    let mut outside = Block::run(0, 0, 0, 5);
    outside.repeat(2, 5, 10);
    let mut out = vec![0; 15];
    let mut gather = Gather::new(&file, PLAIN, Goal::Read(&mut out));
    gather.add(outside).unwrap();
    gather.add(Block::run(0, 10, 5, 5)).unwrap();
    gather.finish().unwrap();
    assert!(out.iter().copied().eq((0..5).chain(10..15).chain(5..10).map(byte)));
}

#[test]
fn bits_take_no_more_bytes_than_they_are_in() {
    let file = Arc::new(Watched::default());
    let source: Arc<dyn Origin> = file.clone();
    let mut out = [0; 100];
    let mut gather = Gather::new(&source, Encoding::Bits, Goal::Read(&mut out));
    gather.add(Block::run(7, 80_000_003, 0, 100)).unwrap();
    gather.finish().unwrap();
    assert_eq!(file.reads.lock().unwrap()[0].0, 10_000_007..10_000_020);
    let bit = |at: u64| byte(7 + at / 8) >> (at % 8) & 1;
    assert!(out.iter().copied().eq((80_000_003..80_000_103).map(bit)));
}

/// Of nothing, nobody has to know where it is.
#[test]
fn nothing_can_be_anywhere() {
    let file = Arc::new(Watched::default());
    let source: Arc<dyn Origin> = file.clone();
    let mut gather = Gather::new(&source, PLAIN, Goal::Read(&mut []));
    gather.add(Block::run(0, u64::MAX, usize::MAX, 0)).unwrap();
    let mut block = Block::run(0, u64::MAX, usize::MAX, 5);
    block.repeat(0, u64::MAX, usize::MAX);
    gather.add(block).unwrap();
    gather.finish().unwrap();
    assert!(file.reads.lock().unwrap().is_empty());
}

/// Blocks that anybody can look at: what is in a row stays one run, and even steps stay one repeat.
#[test]
fn a_box_that_is_a_whole_array_is_one_run() {
    let block = |axes: &[(usize, u64, usize)]| {
        let mut block = Block::run(0, 0, 0, 1);
        axes.iter().for_each(|&(count, from, to)| block.repeat(count, from, to));
        (
            block.run,
            block
                .repeats
                .iter()
                .map(|one| (one.count, one.from, one.to))
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(block(&[(5, 1, 1), (4, 5, 5), (3, 20, 20)]), (60, vec![]));
    // Two of five columns: the rows go on in even steps from one plane to the next.
    assert_eq!(block(&[(2, 1, 1), (4, 5, 2), (3, 20, 8)]), (2, vec![(12, 5, 2)]));
    assert_eq!(
        block(&[(2, 1, 1), (4, 5, 2), (3, 21, 8)]),
        (2, vec![(4, 5, 2), (3, 21, 8)])
    );
    assert_eq!(
        block(&[(2, 1, 1), (4, 5, 2), (3, 20, 9)]),
        (2, vec![(4, 5, 2), (3, 20, 9)])
    );
    // The numbers are next to each other in the file only, or in memory only.
    assert_eq!(block(&[(5, 1, 2)]), (1, vec![(5, 1, 2)]));
    assert_eq!(block(&[(5, 2, 1)]), (1, vec![(5, 2, 1)]));
    assert_eq!(block(&[(1, 9, 9), (5, 1, 1), (1, 7, 7)]), (5, vec![]));
}

/// What a file is told about blocks before it says whether they are to be read or shown.
fn costs(encoding: Encoding, blocks: &[Block]) -> Vec<(Range<u64>, u64, u64)> {
    let file = Arc::new(Watched::default());
    let source: Arc<dyn Origin> = file.clone();
    let mut out = vec![0; 1 << 20];
    let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
    blocks.iter().for_each(|block| gather.add(block.clone()).unwrap());
    gather.finish().unwrap();
    file.looks.lock().unwrap().clone()
}

#[test]
fn a_file_knows_how_much_there_is_to_read() {
    let run = |at: u64, len: usize| Block::run(at, 0, 0, len);
    let rows = |at: u64, count: usize, step: u64, len: usize| {
        let mut block = run(at, len);
        block.repeat(count, step, len);
        block
    };
    // One read for each short run, though two of them come together.
    let short = [run(0, 100), run(200, 100), run(MB, 8000)];
    assert_eq!(costs(PLAIN, &short), [(0..MB + 8000, 3, 3)]);
    // What is between the rows is read as well, 63 times 3 KB.
    assert_eq!(
        costs(PLAIN, &[rows(0, 64, 4 * KB, 1024)]),
        [(0..253 * KB, 1 + 63 * 3 / 4, 4)]
    );
    // Long runs are read in any case.
    let long = [run(0, 100_000), run(MB, 200), run(2 * MB, 100_000)];
    assert_eq!(costs(PLAIN, &long), [(0..2 * MB + 100_000, 1, 1)]);
    assert_eq!(costs(PLAIN, &long[..1]), []);
    // Nobody asks for a short range.
    assert_eq!(costs(PLAIN, &short[..2]), []);
    // Eight bits are a byte.
    let mut bits = run(0, 8 << 10);
    bits.repeat(16, 64 << 10, 8 << 10);
    assert_eq!(costs(Encoding::Bits, &[bits]), [(0..121 * KB, 1 + 15 * 7 / 4, 2)]);
}
