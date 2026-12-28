//! What a fresh reader has found, as somebody uses the crate who has not written it.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use bolide_base::file::Bytes;
use bolide_base::{Result, Source};
use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Kept, Origin, Plan, repeat, swap};

const PLAIN: Encoding = Encoding::Plain { size: 1, swapped: None };

#[test]
fn words_of_any_length_are_turned_around() {
    for word in [2, 3, 4, 8, 16] {
        let from: Vec<u8> = (0..48).collect();
        let source: Arc<dyn Origin> = Arc::new(Bytes(Arc::new(from.clone())));
        let mut out = vec![0; 48];
        let encoding = Encoding::Plain {
            size: word,
            swapped: Some(word),
        };
        let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
        gather.add(Block::run(0, 0, 0, 48 / word)).unwrap();
        gather.finish().unwrap();
        let mut right = from.clone();
        right.chunks_mut(word).for_each(<[u8]>::reverse);
        assert_eq!(out, right, "words of {word} bytes");
        let mut same = from;
        swap(&mut same, Some(word));
        assert_eq!(same, right);
    }
}

#[test]
fn nothing_can_be_repeated_zero_times() {
    repeat(&[1, 2, 3, 4], 4, 0, &mut []);
}

/// A long file of zeros that remembers its longest read.
struct Zeros(u64, AtomicU64);

impl Source for Zeros {
    fn size(&self) -> u64 {
        self.0
    }
    fn read_at(&self, out: &mut [u8], _at: u64) -> Result<()> {
        self.1.fetch_max(out.len() as u64, Relaxed);
        Ok(())
    }
}

impl Origin for Zeros {}

/// Pixels that go next to each other, and lie in planes far from each other in the file: the other order of axes.
#[test]
fn the_order_of_repeats_does_not_matter() {
    let file = Arc::new(Zeros(3 << 30, AtomicU64::new(0)));
    let source: Arc<dyn Origin> = file.clone();
    let mut out = [0; 3 * 100];
    let mut gather = Gather::new(&source, PLAIN, Goal::Read(&mut out));
    let mut block = Block::run(0, 0, 0, 1);
    block.repeat(3, 1 << 28, 1);
    block.repeat(100, 1, 3);
    gather.add(block).unwrap();
    gather.finish().unwrap();
    let longest = file.1.load(Relaxed);
    assert!(longest <= 1 << 19, "one read of {} MB for 300 bytes", longest >> 20);
}

/// A header can say anything, and only a read finds out that the file ends before that.
#[test]
fn a_damaged_file_is_found_out_before_somebody_plans_or_asks_for_ever() {
    static STEPS: AtomicUsize = AtomicUsize::new(0);
    for is_plan in [true, false] {
        let (tell, done) = mpsc::channel();
        std::thread::spawn(move || {
            let source: Arc<dyn Origin> = Arc::new(Bytes(Arc::new(vec![0; 1000])));
            let mut plan = Plan::default();
            let goal = if is_plan { Goal::Plan(&mut plan, 0) } else { Goal::Ask };
            let mut gather = Gather::new(&source, PLAIN, goal);
            let mut block = Block::run(0, 0, 0, 1);
            // The plan would have gigabytes after a while, so this is only enough for some seconds.
            block.repeat(if is_plan { 20_000_000 } else { 1 << 40 }, 1 << 16, 1);
            let _ = gather.add(block);
            STEPS.fetch_add(1, Relaxed);
            let _ = tell.send(());
        });
        let is_done = done.recv_timeout(Duration::from_millis(500)).is_ok();
        assert!(is_done, "plan: {is_plan}");
    }
}

/// A program that writes a new file and gives it the old name is the one that does it right. This fails only where files
/// can be fresh: on Linux before 6.13, and on an overlay, such as in a container.
#[test]
fn a_new_file_with_the_old_name_is_seen_though_the_old_one_was_fresh() {
    let path = std::env::temp_dir().join(format!("gather-renamed-{}", std::process::id()));
    let other = path.with_extension("new");
    let (mut fresh, mut old) = (0, 0);
    for _ in 0..50 {
        std::fs::write(&path, [1; 100]).unwrap();
        std::fs::write(&other, [2; 100]).unwrap();
        let disk = Disk::open(&path).unwrap();
        fresh += usize::from(disk.file().is_fresh());
        let file = Kept::new(disk);
        std::fs::rename(&other, &path).unwrap();
        for _ in 0..3 {
            // Long after anything is fresh.
            std::thread::sleep(Duration::from_millis(20));
            let found = file.steady(|disk| disk.read_range(0..100)).unwrap();
            old += usize::from(found[0] == 1);
        }
    }
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        old, 0,
        "of 150 requests, though the name leads to the new file. {fresh} of 50 files were fresh"
    );
}
