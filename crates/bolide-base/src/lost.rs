//! Files of which a [map](bolide_map::Map) has lost a page.
//!
//! A disk or a server can fail to give a page to somebody who looks at it in a map. They see zeros then, and nothing says
//! what was wrong. Often that was over a moment later. So whoever finds out says it [here](Since::note), and everybody opens
//! this file once more, because what they know about it can come from the zeros. For some time, nobody maps it again. Reads
//! bring the bytes instead, and if the disk still fails, they tell where in the file, and what the system says about it. The
//! rest of the file works as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::Version;
use crate::lock::Lock;

/// Nobody maps a file again for so long. If its disk still fails then, each map costs little more than some reads.
const REST: Duration = Duration::from_secs(1);
/// So many files are remembered.
const MOST: usize = 64;

/// How often a map has lost a page. It is 0 in nearly all processes, and then nobody has to look any further.
static TIMES: AtomicU64 = AtomicU64::new(0);

struct Lost {
    /// Device and inode.
    file: (u64, u64),
    /// Its last loss was this one of all.
    number: u64,
    when: Instant,
}

#[derive(Default)]
struct All {
    files: Vec<Lost>,
    /// Up to this one, losses may have left the list.
    forgotten: u64,
}

static ALL: Lock<All> = Lock::new(All {
    files: Vec::new(),
    forgotten: 0,
});

/// A moment, in the order of the losses. Whoever opens a file keeps it, to know later whether a map of it has lost a page
/// since then.
#[derive(Clone, Copy, Debug)]
pub struct Since(u64);

impl Since {
    /// From this moment on.
    pub fn now() -> Since {
        Since(TIMES.load(Relaxed))
    }

    /// Whether any map of this file has lost a page since then. This takes no time as long as there is no loss at all.
    pub fn is_lost(self, file: &Version) -> bool {
        TIMES.load(Relaxed) != self.0 && ALL.lock().has(file, self)
    }

    /// Say that a map has lost a page which somebody has made after this moment. If others have said so since then, this is
    /// no news, and they do not have to begin once more.
    #[cold]
    pub fn note(self, file: &Version) {
        let mut all = ALL.lock();
        if all.has(file, self) {
            return;
        }
        let place = (file.device, file.inode);
        all.files.retain(|lost| lost.file != place);
        if all.files.len() == MOST {
            all.forgotten = all.files.remove(0).number;
        }
        let number = TIMES.load(Relaxed) + 1;
        all.files.push(Lost {
            file: place,
            number,
            when: Instant::now(),
        });
        TIMES.store(number, Relaxed);
    }
}

impl All {
    fn has(&self, file: &Version, since: Since) -> bool {
        let is_it = |lost: &Lost| lost.file == (file.device, file.inode) && lost.number > since.0;
        self.forgotten > since.0 || self.files.iter().any(is_it)
    }
}

/// Whether nobody should map this file now, because a map of it has just lost a page.
pub fn is_recent(file: &Version) -> bool {
    let is_it = |lost: &Lost| lost.file == (file.device, file.inode) && lost.when.elapsed() < REST;
    TIMES.load(Relaxed) > 0 && ALL.lock().files.iter().any(is_it)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loss_counts_for_those_who_were_there_before() {
        let file = |inode| Version {
            device: u64::MAX,
            inode,
            size: 1,
            modified_ns: 0,
            changed_ns: 0,
        };
        let before = Since::now();
        assert!(!before.is_lost(&file(1)) && !is_recent(&file(1)));
        before.note(&file(1));
        let after = Since::now();
        assert!(before.is_lost(&file(1)) && is_recent(&file(1)) && !after.is_lost(&file(1)));
        assert!(!before.is_lost(&file(2)) && !is_recent(&file(2)));
        // Somebody else had the same loss.
        before.note(&file(1));
        assert!(!after.is_lost(&file(1)));
        after.note(&file(1));
        assert!(after.is_lost(&file(1)) && !Since::now().is_lost(&file(1)));
        // Too many to remember all of them.
        let after = Since::now();
        (0..=MOST as u64).for_each(|inode| after.note(&file(10 + inode)));
        assert!(before.is_lost(&file(1)) && after.is_lost(&file(10)) && ALL.lock().files.len() == MOST);
    }
}
