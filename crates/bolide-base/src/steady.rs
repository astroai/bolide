//! Results that are right although another program writes to a file at the same time.
//!
//! While a program cuts a file off, the system can give zeros for its last bytes, and no error. While one writes over old
//! bytes, others can get some of the old and some of the new ones. Only the times of the file tell, and only if somebody
//! looks at them once more when everything is read. [`File::check`](crate::File::check) does that, and [says here](note)
//! if the file is not the version any more that was opened. Whoever makes something of a file does all of it within
//! [`steady`], from opening the file to this last look, and that does it again then.

use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::thread;
use std::time::{Duration, Instant};

use crate::hash::Mixer;
use crate::{Error, Result, clock};

/// The same has to come out so often, one time after the other, to be right although the file has changed each time. Nobody
/// waits for a moment without a change if a program writes to another part of the file all the time.
const AFTER_CHANGE: usize = 3;
/// The same if there may have been a change.
const IN_DOUBT: usize = 2;
/// How long to wait for a moment without a change or for the same result.
const PATIENCE: Duration = Duration::from_secs(2);
/// Before the next try, wait for this part of the time that all have taken. So a program that is about to write a file has
/// time to do it.
const PAUSE: u32 = 8;

thread_local! {
    /// How often the same has to come out, after what this thread has found out in this try. 0 means that the first result
    /// is right.
    static NEEDED: Cell<usize> = const { Cell::new(0) };
}

/// Wait until the call is complete with which another program writes to this file now, if there is one. The time of the file
/// only tells when that began. [`File::open`](crate::File::open) does this if the last change was not long ago, and
/// [`File::check`](crate::File::check) before somebody reads the file again. Whoever reads a file that stays open has to do it
/// before they [say](note) that it has changed, because two quick tries would see the same half of a long write.
///
/// It takes less than a microsecond if nobody writes to the file. Files on other machines may not tell.
pub fn wait_for_write(file: &std::fs::File) {
    clock::wait_for_write(file);
}

/// Say that a file is not the version any more that was opened. This counts for the thread that says it, so each request has
/// to look at its file at its end.
pub fn note() {
    NEEDED.set(AFTER_CHANGE);
}

/// Say that nobody can know whether it is.
pub fn doubt() {
    NEEDED.set(NEEDED.get().max(IN_DOUBT));
}

/// Make something of files, and make it again for as long as another program writes to one of them meanwhile. The result is
/// right if no file has changed until the end, or if the same comes out some times in a row.
///
/// `work` has to open the files itself, because the next try needs their new versions. Without a change, there is one try,
/// also if it fails.
pub fn steady<T: Hash>(work: impl FnMut() -> Result<T>) -> Result<T> {
    steady_by(work, print)
}

/// The same for something that has no [`Hash`]. `print` gives a number that two different results hardly ever share.
pub fn steady_by<T>(mut work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
    let before = NEEDED.replace(0);
    let mut made = work();
    if NEEDED.get() > 0 {
        made = again(made, &mut work, &print);
    }
    // Whoever does this as a part of something larger has a result that is right.
    NEEDED.set(before);
    made
}

#[cold]
fn again<T>(mut made: Result<T>, work: &mut dyn FnMut() -> Result<T>, print_of: &dyn Fn(&T) -> u64) -> Result<T> {
    let start = Instant::now();
    let (mut last, mut same, mut tries, mut needed) = (None, 0, 0, 0);
    loop {
        let now = match &made {
            Ok(made) => Ok(print_of(made)),
            Err(error) => Err(print(error.text())),
        };
        same = if last == Some(now) { same + 1 } else { 1 };
        (last, tries) = (Some(now), tries + 1);
        let found = NEEDED.replace(0);
        needed = found.max(needed);
        if same >= needed {
            return made;
        }
        let time = start.elapsed();
        if tries >= AFTER_CHANGE {
            if time >= PATIENCE {
                let text = "another program changes the file all the time, so nobody can say what is in it";
                return made.and_then(|_| Err(Error::File(text.into())));
            }
            // If only a doubt is left, the next result tells whether this one is right, and the sooner it comes, the better.
            if found == AFTER_CHANGE {
                thread::sleep(time / PAUSE);
            }
        }
        // The next result needs the memory.
        drop(made);
        made = work();
        if NEEDED.get() == 0 {
            return made;
        }
    }
}

/// What a try returns that has filled memory of somebody else, after its last look at the file. Then [`steady`] knows
/// whether it was the same as before.
pub fn filled(out: &[u8]) -> Option<u64> {
    (NEEDED.get() > 0).then(|| print(out))
}

/// A number that two different things hardly ever share.
pub fn print<T: Hash + ?Sized>(made: &T) -> u64 {
    let mut hasher = Mixer::default();
    made.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{File, Source};
    use std::fs;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    /// Tries that give these numbers, one after the other. For negative ones, the file has changed, and for large ones, there
    /// is a doubt.
    fn results(numbers: &[i32]) -> (Result<i32>, usize) {
        let mut tries = 0;
        let made = steady(|| {
            let number = numbers[tries];
            tries += 1;
            match number {
                ..0 => note(),
                100.. => doubt(),
                _ => {}
            }
            if number == -100 {
                return Err(Error::File("no number".into()));
            }
            Ok(number)
        });
        (made, tries)
    }

    #[test]
    fn work_is_done_until_nothing_changes_or_the_same_comes_out() {
        assert!(matches!(results(&[1, 2]), (Ok(1), 1)));
        assert!(matches!(results(&[-1, 2, 3]), (Ok(2), 2)));
        assert!(matches!(results(&[-1, -1, -2, -1, 5, 6]), (Ok(5), 5)));
        assert!(matches!(results(&[-1, -2, -2, -2, 5]), (Ok(-2), 4)));
        assert!(matches!(results(&[100, 100, 1]), (Ok(100), 2)));
        assert!(matches!(results(&[100, 101, 7, 1]), (Ok(7), 3)));
        assert!(matches!(results(&[100, -1, 100, 100, 100, 1]), (Ok(100), 5)));
        // The same with errors.
        assert!(matches!(results(&[-100, 3]), (Ok(3), 2)));
        assert!(matches!(
            results(&[-100, -100, -1, -100, -100, -100, 1]),
            (Err(Error::File(_)), 6)
        ));
        let mut tries = 0;
        let failed: Result<()> = steady(|| {
            tries += 1;
            Err(Error::Argument("this is wrong in every version".into()))
        });
        assert!(failed.is_err() && tries == 1);
    }

    #[test]
    fn a_file_that_never_rests_is_an_error() {
        let (mut tries, start) = (0, Instant::now());
        let made = steady(|| {
            tries += 1;
            note();
            Ok(tries)
        });
        assert!(matches!(made, Err(Error::File(text)) if text.contains("all the time")));
        assert!(start.elapsed() >= PATIENCE && (10..300).contains(&tries), "{tries}");
    }

    /// Another thread writes to the file all the time, and all that comes out has to be one of its versions.
    fn numbers_are_right_while(change: impl Fn(&fs::File, u8) + Sync, size: usize, is_right: impl Fn(&[u8]) -> bool) {
        let name = format!("bolide-steady-{}-{size}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, vec![7; size]).unwrap();
        // Otherwise it is a new one, which nobody changes.
        thread::sleep(Duration::from_millis(70));
        let file = fs::File::options().write(true).open(&path).unwrap();
        let (is_done, mut answers, mut again) = (AtomicBool::new(false), 0, 0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for i in (0..=250).cycle() {
                    if is_done.load(Relaxed) {
                        break;
                    }
                    change(&file, i);
                    // Now and then, a reader has time to finish.
                    thread::sleep(Duration::from_micros(u64::from(i)));
                }
            });
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(700) {
                let mut tries = 0;
                let read = steady(|| {
                    tries += 1;
                    let file = File::open(&path)?;
                    let mut out = vec![0; size];
                    if tries % 2 == 0
                        && let Some(look) = file.look().filter(|look| look.bytes().len() == size)
                    {
                        out.copy_from_slice(look.bytes());
                        look.check()?;
                    } else {
                        file.read_at(&mut out, 0)?;
                    }
                    file.check().map(|()| out)
                });
                if let Ok(read) = read {
                    let wrong = read.iter().position(|&byte| byte != read[0]);
                    assert!(is_right(&read), "after {answers} answers, from {wrong:?} on");
                    (answers, again) = (answers + 1, again + usize::from(tries > 1));
                }
            }
            is_done.store(true, Relaxed);
        });
        fs::remove_file(path).unwrap();
        assert!(answers > 100 && again > 10, "{answers} {again}");
    }

    #[test]
    fn a_file_that_is_cut_off_and_whole_again_gives_no_zeros() {
        let size = 60_000;
        let change = |file: &fs::File, i: u8| {
            let left = size as u64 - 1000 - 37 * u64::from(i);
            file.set_len(left).unwrap();
            file.write_all_at(&vec![7; size - left as usize], left).unwrap();
        };
        numbers_are_right_while(change, size, |read| read.iter().all(|&byte| byte == 7));
    }

    #[test]
    fn nothing_is_partly_old_and_partly_new() {
        // The first and the last part belong together, and other bytes come between the two that write them.
        let size = 100_000;
        let change = |file: &fs::File, i: u8| {
            file.write_all_at(&[i], 0).unwrap();
            file.write_all_at(&[i ^ 1; 100], 50_000).unwrap();
            file.write_all_at(&[i], size as u64 - 1).unwrap();
        };
        numbers_are_right_while(change, size, |read| read[0].abs_diff(read[size - 1]) <= 1);
    }

    #[test]
    fn a_part_that_was_done_again_is_right() {
        let mut tries = 0;
        let made = steady(|| {
            tries += 1;
            steady(|| Ok(results(&[-1, 2]).0? + 1))
        });
        assert!(matches!(made, Ok(3)) && tries == 1);
        // What was noted before the part counts even so.
        let mut tries = 0;
        let made = steady(|| {
            tries += 1;
            if tries == 1 {
                note();
            }
            results(&[7]).0
        });
        assert!(matches!(made, Ok(7)) && tries == 2);
        assert_eq!(NEEDED.get(), 0);
    }

    #[test]
    fn memory_of_somebody_else_counts() {
        let (mut out, mut tries) = ([0; 100], 0);
        steady(|| {
            tries += 1;
            out[70] = [1, 2, 3, 3, 3][tries - 1];
            note();
            Ok(filled(&out))
        })
        .unwrap();
        assert_eq!((out[70], tries), (3, 5));
        assert!(filled(&out).is_none());
    }
}
