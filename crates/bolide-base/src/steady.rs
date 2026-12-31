//! Results that are right although another program writes to a file at the same time.
//!
//! While a program cuts a file off, the system can give zeros for its last bytes, and no error. While one writes over
//! old bytes, others can get some of the old and some of the new ones. Only the times of the file tell, and only if
//! somebody looks at them once more when everything is read. [`File::check`](crate::File::check) does that, and [says
//! here](note) if the file is not the version any more that was opened. Whoever makes something of a file does all of
//! it within [`steady`], from opening the file to this last look, and that does it again then.
//!
//! Two ways to change a file do not always show in its times, and nobody can wait for them: writes to the memory in
//! which a program has mapped the file, as `numpy.memmap` does with `mode="r+"`, and writes to old bytes that go around
//! the memory of the system (`O_DIRECT`). Readers can get some of the old and some of the new bytes then, and nobody
//! notices. On macOS, this is so for every write over old bytes until it ends, because the file only gets its new
//! times then, and nobody can wait for that. So a program that changes files in such a way while others read them has
//! to write a new file and give it the old name.
//!
//! Windows gives a file its new times when somebody who writes to it closes it. There, [`File`](crate::File) and
//! [`watch`] ask the system to tell of every write.

use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::thread;
use std::time::{Duration, Instant};

pub use crate::clock::Rest;
use crate::hash::Mixer;
use crate::system::Watch;
use crate::{Error, Result, Version, clock, file};

/// The same has to come out so often, one time after the other, to be right although the file has changed each time.
/// Nobody waits for a moment without a change if a program writes to another part of the file all the time.
///
/// A program can also write over the same bytes again and again. Then its writes and these reads can wait for each
/// other, so that several tries in a row see the same half of a write.
const TIMES: usize = 12;
/// And for so long.
const SPAN: Duration = Duration::from_millis(20);
/// If a try takes long, so many are enough after such a time.
const FEWEST: usize = 3;
const LONG: Duration = Duration::from_secs(1);
/// How long to wait for a moment without a change or for the same result.
const PATIENCE: Duration = Duration::from_secs(2);
/// Before the next try, wait for this part of the time that all have taken. So a program that is about to write a file
/// has time to do it.
const PAUSE: u32 = 16;
/// And wait for any time up to this, so that the tries do not keep step with the writes.
const STEP: Duration = Duration::from_millis(2);
/// Whoever waits for a write that is under way needs more time than this.
const NO_WAIT: Duration = Duration::from_micros(10);

thread_local! {
    /// Whether this thread has found out in this try that a file has changed, or may have.
    static NOTED: Cell<bool> = const { Cell::new(false) };
    /// See [`lose_step`]. It is 0 in the first try.
    static OUT_OF_STEP: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// Wait until the call is complete with which another program writes to this file now, if there is one. The time of the
/// file only tells when that began. [`File::open`](crate::File::open) does this if the last change was not long ago,
/// and [`File::check`](crate::File::check) before somebody reads the file again. Whoever reads a file that stays open
/// has to do it before they [say](note) that it has changed, because two quick tries would see the same half of a long
/// write.
///
/// It takes about a microsecond if nobody writes to the file. Files on other machines may not tell, and macOS never
/// does.
pub fn wait_for_write(file: &std::fs::File) {
    clock::wait_for_write(file);
}

/// Say that a file is not the version any more that was opened, or that nobody can know whether it is. This counts for
/// the thread that says it. If that works for another one, in the [pool](crate::pool) or in
/// [`wait_for_all`](crate::slow::wait_for_all), it counts for the one that waits.
pub fn note() {
    NOTED.set(true);
}

/// Whether this thread has [said so](note) since the last time. Whoever does a part of the work of another thread asks
/// this after each part, and then the other one has to say it.
pub(crate) fn take_note() -> bool {
    NOTED.replace(false)
}

/// Do something that waits until a write to a file is complete. If this is not the first try, and if there was such a
/// write, wait for some more time then. A program that writes all the time begins with the next one at once, and
/// otherwise each try would see the same part of it.
pub(crate) fn lose_step<T>(wait: impl FnOnce() -> T) -> T {
    let most = OUT_OF_STEP.get();
    if most.is_zero() {
        return wait();
    }
    let start = Instant::now();
    let waited = wait();
    let time = start.elapsed();
    if time > NO_WAIT {
        thread::sleep(any(time, most));
    }
    waited
}

/// Any time up to `most`. The last digits of how long something `took` say which.
fn any(took: Duration, most: Duration) -> Duration {
    Duration::from_nanos(print(&took.subsec_nanos()) % most.as_nanos().max(1) as u64)
}

/// The version of an open file when nobody writes to it, after a write or a [change](crate::changing::Changing) that is
/// under way. None if the next change could leave it with the same version, because the last one was just now, or if
/// somebody writes to it all the time.
///
/// What somebody reads then is of this version if the file still has it afterwards. This is for whoever keeps something
/// of a file that stays open. [`watch`] is simpler for a single answer.
pub fn version_at_rest(file: &std::fs::File) -> Option<Version> {
    at_rest(file).filter(|rest| !rest.is_fresh).map(|rest| rest.version)
}

/// The same for somebody who reads the file again later, and wants to know whether it can be
/// [fresh](crate::File::is_fresh) or [young](crate::File::is_young). None if one change follows the other, or if one
/// takes too long.
pub fn at_rest(file: &std::fs::File) -> Option<Rest> {
    file::at_rest(file)
}

/// Do something with files that stay open, and [say](note) if another program may have written to one of them
/// meanwhile. First, this waits for writes that are under way. It belongs into the work of [`steady`], and is for
/// whoever cannot open the files for each try. On Windows, the files have to be open for several requests at the same
/// time (`FILE_FLAG_OVERLAPPED`), as those of [`File`](crate::File) are.
pub fn watch<T>(files: &[&std::fs::File], work: impl FnOnce() -> T) -> T {
    // None if a change could go unnoticed now. Somebody who has just made a file is not about to do that, and what is
    // read here has to be right only now.
    fn quiet<'a>(file: &&'a std::fs::File) -> Option<(Version, Watch<&'a std::fs::File>)> {
        let watch = Watch::begin(file);
        let rest = at_rest(file).filter(|rest| !rest.is_young || watch.is_sure())?;
        Some((rest.version, watch))
    }
    let before: Vec<_> = files.iter().map(quiet).collect();
    let made = work();
    let is_same = |(file, before): (&&std::fs::File, Option<(Version, Watch<_>)>)| {
        before.is_some_and(|(before, watch)| {
            !watch.has_seen_a_write() && Version::now(file).is_ok_and(|now| now == before)
        })
    };
    if !files.iter().zip(before).all(is_same) {
        note();
    }
    made
}

/// Make something of files that stay open, once. None if another program may have written to one of them meanwhile.
/// This is for a quick way, and whoever gets None goes a longer one.
pub fn once<T>(work: impl FnOnce() -> T) -> Option<T> {
    let before = NOTED.replace(false);
    let made = work();
    (!NOTED.replace(before)).then_some(made)
}

/// Make something of files, and make it again for as long as another program writes to one of them meanwhile. The
/// result is right if no file has changed until the end, or if the same comes out many times. If other results come in
/// between, that has to be twice as often and for twice as long after each of them.
///
/// `work` has to open the files itself, because the next try needs their new versions. Without a change, there is one
/// try, also if it fails.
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
    let (mut last, mut same, mut since, mut tries, mut doubt, mut took) = (None, 0, start, 0, 1, STEP);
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
                doubt = (doubt * 2).min(1 << 20);
            }
            (last, same, since) = (Some(now), 1, Instant::now());
        }
        tries += 1;
        let (time, lasts) = (start.elapsed(), since.elapsed());
        let is_often = same >= TIMES * doubt as usize && lasts >= SPAN * doubt;
        if is_often || same >= FEWEST && lasts >= LONG * doubt {
            return made;
        }
        // The first tries come at once, because mostly the file has changed only once.
        if tries >= FEWEST {
            if time >= PATIENCE {
                // An error of the last try would tell of a damage that nobody would find a moment later.
                let text = "another program changes the file all the time, so nobody can say what is in it";
                return Err(Error::File(text.into()));
            }
            thread::sleep(time / PAUSE + any(time, STEP));
        }
        // The next result needs the memory.
        drop(made);
        NOTED.set(false);
        let before = OUT_OF_STEP.replace(took.max(STEP));
        let begin = Instant::now();
        made = work();
        took = begin.elapsed();
        OUT_OF_STEP.set(before);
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
    use crate::system::FileExt;
    use crate::{File, Source, pool, slow};
    use std::fs;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    #[test]
    fn work_that_is_done_once_says_whether_a_file_changed() {
        assert_eq!(once(|| 1), Some(1));
        assert_eq!(once(note), None);
        // Neither this nor what came before gets lost.
        assert!(!take_note());
        note();
        assert_eq!(once(|| 1), Some(1));
        assert!(take_note());
    }

    /// Tries that give these numbers, one after the other, and the last one again and again. For negative ones, the
    /// file has changed.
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
        // Without a moment of rest, the same has to come out many times, and more often if there was something else.
        for (numbers, doubt) in [(&[-1][..], 1), (&[-1, -2], 2), (&[-1, -2, -1], 4)] {
            let start = Instant::now();
            let (made, tries) = results(numbers);
            let took = start.elapsed();
            let is_often = took >= SPAN * doubt && tries >= numbers.len() - 1 + TIMES * doubt as usize;
            // Windows and macOS can make pauses that are a lot longer than they should be. Then fewer tries are enough
            // as well, or there is no time for so many of them.
            let is_slow = !cfg!(target_os = "linux") && !is_often;
            match made {
                Ok(made) => {
                    let is_enough = took >= LONG * doubt && tries >= numbers.len() - 1 + FEWEST;
                    assert!(is_often || is_slow && is_enough, "{tries} tries in {took:?}");
                    assert_eq!(made, numbers[numbers.len() - 1]);
                }
                Err(error) => assert!(is_slow && took >= PATIENCE, "{error:?} after {tries} tries in {took:?}"),
            }
        }
        assert!(matches!(results(&[-100]), (Err(Error::File(_)), 3..)));
        let mut tries = 0;
        let failed: Result<()> = steady(|| {
            tries += 1;
            Err(Error::Argument("this is wrong in every version".into()))
        });
        assert!(failed.is_err() && tries == 1);
        // If each try takes long, fewer are enough.
        let mut tries = 0;
        let made = steady(|| {
            tries += 1;
            note();
            thread::sleep(Duration::from_millis(400));
            Ok(7)
        });
        assert!(matches!(made, Ok(7)) && (FEWEST..TIMES).contains(&tries));
    }

    #[test]
    fn whoever_waits_for_a_write_waits_for_any_time_more() {
        let took = |work: &dyn Fn()| {
            let start = Instant::now();
            work();
            start.elapsed()
        };
        let wait = || thread::sleep(Duration::from_millis(1));
        // Not in the first try, and later only if there was a write.
        let times: Vec<_> = (0..20).map(|_| took(&|| lose_step(wait))).collect();
        assert!(times.iter().min().unwrap() < &Duration::from_millis(3));
        OUT_OF_STEP.set(Duration::from_millis(20));
        let times: Vec<_> = (0..20).map(|_| took(&|| lose_step(wait))).collect();
        let no_write = (0..20).map(|_| took(&|| lose_step(|| ()))).min().unwrap();
        OUT_OF_STEP.set(Duration::ZERO);
        assert!(times.iter().max().unwrap().saturating_sub(*times.iter().min().unwrap()) > Duration::from_millis(8));
        assert!(no_write < Duration::from_micros(100));
        // Whoever does something again gets this by itself.
        let (mut tries, mut seen) = (0, Vec::new());
        steady(|| {
            tries += 1;
            if tries < 4 {
                note();
            }
            seen.push(OUT_OF_STEP.get() >= STEP);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [false, true, true, true]);
        assert!(OUT_OF_STEP.get().is_zero());
    }

    #[test]
    fn a_file_that_never_rests_is_an_error() {
        let (mut tries, start) = (0, Instant::now());
        let made = steady(|| {
            tries += 1;
            note();
            if tries % 2 == 0 {
                Ok(tries)
            } else {
                Err(Error::File(format!("this is damaged: {tries}")))
            }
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
        let (is_done, mut answers, mut again, mut wrong) = (AtomicBool::new(false), 0, 0, None);
        // On a server, one waits for the other much longer, and sees fewer versions.
        let (many, some) = if file::comes_from_afar(&file).unwrap() {
            (5, 0)
        } else {
            (100, 10)
        };
        thread::scope(|scope| {
            scope.spawn(|| {
                // There are only 7 in the file, so that is where this begins.
                for i in (0..=u8::MAX).cycle().skip(7) {
                    if is_done.load(Relaxed) {
                        break;
                    }
                    change(&file, i);
                    // Now and then, a reader has time to finish, also where the times of files go on in steps of 10 ms.
                    let pause = if i % 64 == 0 { 15_000 } else { u64::from(i) };
                    thread::sleep(Duration::from_micros(pause));
                }
            });
            let start = Instant::now();
            // On a machine that is busy, it takes longer to see enough.
            while wrong.is_none()
                && start.elapsed().as_millis() < if answers > many && again >= some { 700 } else { 10_000 }
            {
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
                    (answers, again) = (answers + 1, again + usize::from(tries > 1));
                    if !is_right(&read) {
                        wrong = Some(
                            read.chunk_by(|a, b| a == b)
                                .map(|part| (part[0], part.len()))
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }
            is_done.store(true, Relaxed);
        });
        fs::remove_file(path).unwrap();
        assert!(
            wrong.is_none(),
            "answer {answers} has these bytes, and so many of each: {wrong:?}"
        );
        assert!(
            answers > many && again >= some,
            "{answers} answers, and {again} of them not at once"
        );
    }

    /// One call writes all of a version over the one before, and readers come in the middle of it. The times of the
    /// file do not tell, because the last change that they know of was long ago.
    #[cfg(windows)]
    #[test]
    fn nobody_gets_a_half_of_a_long_write() {
        let path = std::env::temp_dir().join(format!("bolide-steady-long-{}", std::process::id()));
        let versions = [vec![1_u8; 3_000_000], vec![2; 3_000_000]];
        fs::write(&path, &versions[1]).unwrap();
        let (is_done, mut tries) = (AtomicBool::new(false), 0);
        let mut found = vec![0; versions[0].len()];
        thread::scope(|scope| {
            scope.spawn(|| {
                let file = fs::File::options().write(true).open(&path).unwrap();
                while !is_done.load(Relaxed) {
                    for version in &versions {
                        file.write_all_at(version, 0).unwrap();
                        thread::sleep(Duration::from_millis(3));
                    }
                }
            });
            clock::SKEW.set(100_000_000_000);
            let is_right = (0..300).all(|_| {
                steady(|| {
                    tries += 1;
                    let file = File::open(&path)?;
                    file.read_at(&mut found, 0)?;
                    file.check()?;
                    Ok(filled(&found))
                })
                .unwrap();
                versions.contains(&found)
            });
            is_done.store(true, Relaxed);
            assert!(is_right && tries > 310, "{tries}");
        });
        fs::remove_file(path).unwrap();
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
        // The program can be on its way from the first one to the last one, and after 255 comes 0.
        numbers_are_right_while(change, size, |read| read[0].wrapping_sub(read[size - 1]) <= 1);
    }

    #[test]
    fn what_a_helping_thread_has_seen_counts_for_the_one_that_waits() {
        let with = |all: &dyn Fn(&(dyn Fn() + Sync))| {
            let caller = thread::current().id();
            let (mut tries, helped) = (0, AtomicBool::new(false));
            steady(|| {
                tries += 1;
                all(&|| {
                    // On a machine that is busy, nobody may come.
                    if thread::current().id() != caller && tries == 1 {
                        note();
                        helped.store(true, Relaxed);
                    }
                    thread::sleep(Duration::from_millis(1));
                });
                Ok(())
            })
            .unwrap();
            assert_eq!(tries, 1 + i32::from(helped.into_inner()));
            assert!(!NOTED.get());
        };
        with(&|part| pool::run(50, 2, |_| part()));
        with(&|part| {
            let answers = slow::wait_for_all(50, |i| {
                part();
                Ok(i)
            });
            assert_eq!(answers.unwrap().len(), 50);
        });
        // Nothing is left for the next one who needs the threads.
        pool::run(1000, 8, |_| assert!(!NOTED.get()));
        // What the caller has seen before stays.
        note();
        pool::run(8, 8, |_| ());
        assert!(take_note());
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
            out[70] = [1, 2][tries.min(2) - 1];
            note();
            Ok(filled(&out))
        })
        .unwrap();
        assert!(out[70] == 2 && tries >= 4);
        assert!(filled(&out).is_none());
    }
}
