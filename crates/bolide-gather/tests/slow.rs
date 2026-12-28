//! How pieces come while a disk is slow. That is one answer for the whole process, so there is one test here.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use bolide_base::slow::{expect_very_slow, is_slow, timed};
use bolide_base::{Result, Source};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

/// A file that counts its reads.
#[derive(Default)]
struct Counted(AtomicUsize);

impl Source for Counted {
    fn size(&self) -> u64 {
        1 << 30
    }
    fn read_at(&self, out: &mut [u8], _: u64) -> Result<()> {
        self.0.fetch_add(1, Ordering::Relaxed);
        out.fill(7);
        Ok(())
    }
}

impl Origin for Counted {}

/// The first read comes when there are many pieces. While a disk is slow, there are many more of them, so that all
/// questions about them come before it.
#[test]
fn pieces_wait_for_each_other_while_a_disk_is_slow() {
    for (is_expected_slow, first) in [(true, 1 << 15), (false, 1 << 12)] {
        while !is_expected_slow && is_slow() {
            thread::sleep(Duration::from_millis(10));
            timed(0, || Ok(())).unwrap();
        }
        let count = 40_000;
        let (file, mut out) = (Arc::new(Counted::default()), vec![0; count / 2 * 5]);
        let source: Arc<dyn Origin> = file.clone();
        let plain = Encoding::Plain { size: 1, swapped: None };
        let mut gather = Gather::new(&source, plain, Goal::Read(&mut out));
        let mut start = None;
        for i in 0..count {
            if is_expected_slow && i % 1000 == 0 {
                expect_very_slow();
            }
            // Two and three bytes in turn, because pieces with the same length are one block.
            let (to, len) = (i / 2 * 5 + i % 2 * 2, 2 + i % 2);
            gather.add(Block::run(0, 25 * i as u64, to, len)).unwrap();
            if start.is_none() && file.0.load(Ordering::Relaxed) > 0 {
                start = Some(i);
            }
        }
        assert_eq!(start, Some(first - 1), "the last piece before the first read");
        gather.finish().unwrap();
        assert!(out.iter().all(|&byte| byte == 7));
    }
}
