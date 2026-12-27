//! Results that are right although another program writes to a file at the same time.
//!
//! While a program cuts a file off, the system can give zeros for its last bytes, and no error. While one writes over old
//! bytes, others can get some of the old and some of the new ones. Only the times of the file tell, and only if somebody
//! looks at them once more when everything is read. [`File::check`](crate::File::check) does that, and [says here](note)
//! if the file is not the version any more that was opened. Whoever makes something of a file does all of it within
//! [`steady`], from opening the file to this last look, and that does it again then.
//!
//! Two ways to change a file do not always show in its times, and nobody can wait for them: writes to the memory in which a
//! program has mapped the file, as astropy does with `mode="update"`, and writes to old bytes that go around the memory of the
//! system (`O_DIRECT`). Readers can get some of the old and some of the new bytes then, and nobody notices. So a program
//! that changes files in such a way while others read them has to write a new file and give it the old name.

use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::thread;
use std::time::{Duration, Instant};

use crate::hash::Mixer;
use crate::{Error, Result, Version, clock, file};

/// The same has to come out so often, one time after the other, to be right although the file has changed each time. Nobody
/// waits for a moment without a change if a program writes to another part of the file all the time.
const TIMES: usize = 3;
/// And for so long. If a program writes over the same bytes again and again, its writes and these reads wait for each other,
/// and then many quick tries in a row see the same half of a write.
const SPAN: Duration = Duration::from_millis(20);
/// How long to wait for a moment without a change or for the same result.
const PATIENCE: Duration = Duration::from_secs(2);
/// Before the next try, wait for this part of the time that all have taken. So a program that is about to write a file has
/// time to do it.
const PAUSE: u32 = 8;
/// And wait for any time up to this, so that the tries do not keep step with the writes.
const STEP: Duration = Duration::from_millis(2);

thread_local! {
    /// Whether this thread has found out in this try that a file has changed, or may have.
    static NOTED: Cell<bool> = const { Cell::new(false) };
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

/// Say that a file is not the version any more that was opened, or that nobody can know whether it is. This counts for the
/// thread that says it, so each request has to look at its file at its end.
pub fn note() {
    NOTED.set(true);
}

/// The version of an open file when nobody writes to it, after a write that is under way. None if another program could change
/// it now and leave it with the same version, or if one writes to it all the time.
///
/// What somebody reads then is of this version if the file still has it afterwards. This is for whoever keeps something of a
/// file that stays open. [`watch`] is simpler for a single answer.
pub fn version_at_rest(file: &std::fs::File) -> Option<Version> {
    file::version_at_rest(file)
}

/// Do something with files that stay open, and [say](note) if another program may have written to one of them meanwhile.
/// First, this waits for writes that are under way. It belongs into the work of [`steady`], and is for whoever cannot open
/// the files for each try.
pub fn watch<T>(files: &[&std::fs::File], work: impl FnOnce() -> T) -> T {
    // None if the next change could go unnoticed.
    let before: Vec<_> = files.iter().map(|file| version_at_rest(file)).collect();
    let made = work();
    let is_same = |(file, before): (&&std::fs::File, Option<Version>)| {
        before.is_some_and(|before| Version::now(file).is_ok_and(|now| now == before))
    };
    if !files.iter().zip(before).all(is_same) {
        note();
    }
    made
}

/// Make something of files, and make it again for as long as another program writes to one of them meanwhile. The result is
/// right if no file has changed until the end, or if the same comes out for a while. If other results come in between, that
/// has to be twice as long after each of them.
///
/// `work` has to open the files itself, because the next try needs their new versions. Without a change, there is one try,
/// also if it fails.
pub fn steady<T: Hash>(work: impl FnMut() -> Result<T>) -> Result<T> {
    steady_by(work, print)
}

/// The same for something that has no [`Hash`]. `print` gives a number that two different results hardly ever share.
pub fn steady_by<T>(mut work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
    let before = NOTED.replace(false);
    let mut made = work();
    if NOTED.get() {
        made = again(made, &mut work, &print);
    }
    // Whoever does this as a part of something larger has a result that is right.
    NOTED.set(before);
    made
}

#[cold]
fn again<T>(mut made: Result<T>, work: &mut dyn FnMut() -> Result<T>, print_of: &dyn Fn(&T) -> u64) -> Result<T> {
    let start = Instant::now();
    let (mut last, mut same, mut since, mut span, mut tries) = (None, 0, start, SPAN, 0);
    loop {
        let now = match &made {
            Ok(made) => Ok(print_of(made)),
            Err(error) => Err(print(error.text())),
        };
        if last == Some(now) {
            same += 1;
        } else {
            // What changes here is what this is about, and not another part of the file.
            if last.is_some() {
                span = span.saturating_mul(2);
            }
            (last, same, since) = (Some(now), 1, Instant::now());
        }
        tries += 1;
        if same >= TIMES && since.elapsed() >= span {
            return made;
        }
        // The first tries come at once, because mostly the file has changed only once.
        if tries >= TIMES {
            let time = start.elapsed();
            if time >= PATIENCE {
                let text = "another program changes the file all the time, so nobody can say what is in it";
                return made.and_then(|_| Err(Error::File(text.into())));
            }
            let any = print(&time.subsec_nanos()) % STEP.as_nanos() as u64;
            thread::sleep(time / PAUSE + Duration::from_nanos(any));
        }
        // The next result needs the memory.
        drop(made);
        NOTED.set(false);
        made = work();
        if !NOTED.get() {
            return made;
        }
    }
}

/// What a try returns that has filled memory of somebody else, after its last look at the file. Then [`steady`] knows
/// whether it was the same as before.
pub fn filled(out: &[u8]) -> Option<u64> {
    NOTED.get().then(|| print(out))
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

    /// Tries that give these numbers, one after the other, and the last one again and again. For negative ones, the file has
    /// changed.
    fn results(numbers: &[i32]) -> (Result<i32>, usize) {
        let mut tries = 0;
        let made = steady(|| {
            let number = numbers[tries.min(numbers.len() - 1)];
            tries += 1;
            if number < 0 {
                note();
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
        // The same with errors.
        assert!(matches!(results(&[-100, 3]), (Ok(3), 2)));
        // Without a moment of rest, the same has to come out for a while, and longer if there was something else.
        for (numbers, least) in [(&[-1][..], SPAN), (&[-1, -2], 2 * SPAN), (&[-1, -2, -1], 4 * SPAN)] {
            let start = Instant::now();
            let (made, tries) = results(numbers);
            assert_eq!(made.unwrap(), numbers[numbers.len() - 1]);
            assert!((least..least + PATIENCE / 2).contains(&start.elapsed()) && tries >= numbers.len() + 2);
        }
        assert!(matches!(results(&[-100]), (Err(Error::File(_)), 3..)));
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
        assert!(!NOTED.get());
    }

    #[test]
    fn memory_of_somebody_else_counts() {
        let (mut out, mut tries) = ([0; 100], 0);
        steady(|| {
            tries += 1;
            out[70] = [1, 2, 3][tries.min(3) - 1];
            note();
            Ok(filled(&out))
        })
        .unwrap();
        assert!(out[70] == 3 && tries >= 5);
        assert!(filled(&out).is_none());
    }
}
