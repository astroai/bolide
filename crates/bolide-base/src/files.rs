//! Files that stay open, together with what is known about them.
//!
//! It takes longer to open a file and to find out where everything is in it than to read a small part of it. So the
//! files that were used last stay open. Each use looks at the file on disk first, and after a change of any kind, also
//! by another program, it gets the new version.
//!
//! The system keeps the bytes of a file that somebody deletes for as long as it is open, and it does not unmount a file
//! system with open files. So a file leaves this list as soon as somebody finds its name gone, or leading to another
//! file, and now and then this looks for one that has lost its last name. [`forget`] and [`clear`] close the others.
//!
//! Somebody who goes through thousands of small files uses each of them once. To sort out those before them takes
//! longer than to read them. So when many files are open, the next small ones only stay for a moment, each until some
//! others have come, unless somebody uses them again.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::hash::BuildHasher;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::hash::Quick;
use crate::lock::{Lock, Locked, process};
use crate::memory::Buffer;
use crate::room::{Room, descriptor};
use crate::{File, Result, Version, clock};

const MOST_FILES: usize = 256;
const MOST_MEMORY: usize = 128 << 20;
/// To find the files that were not used for longest takes a while, so this part of the most makes room at once. As many
/// small files stay for a moment.
const PART: usize = 8;
const MOST_FRESH: usize = 32;
/// After so many uses, look again how much memory each file takes, because that grows meanwhile.
const USES: u64 = 64;
/// The same when a file comes that was not open, but only for the files that were used since then.
const NEW_USES: u64 = 8;

/// A file of this size stays open in any case, and one that took so long to open. That is little to what it takes to
/// open it again. In the tests, no file takes too long.
const LARGE: u64 = 1 << 20;
const SLOW: Duration = Duration::from_micros(if cfg!(test) { 60_000_000 } else { 50 });
/// One of so many small files stays open too, so that others make place that nobody uses any more.
const SOME: u64 = 1024;
/// In this time, no more than one of the open files is asked whether it still has a name. Each question takes a quarter
/// of a microsecond.
const NEXT_LOOK_NS: i64 = 4_000_000;
/// The table for small files that did not stay has so many places.
const PLACES: usize = 1024;

/// A file that is open.
struct One {
    file: Arc<File>,
    /// Whoever wants it later than this has to open it again. See [`clock::stays_until`].
    until: i64,
    /// The number of its last use.
    used: u64,
    /// So many bytes it took when somebody looked last.
    memory: usize,
}

struct Open {
    /// By the name that somebody used, so that nobody has to resolve it.
    files: HashMap<Arc<OsStr>, One, Quick>,
    /// The process that opened them.
    process: u32,
    uses: u64,
    /// Small files that stay for a moment, with the number of the use that opened them, and the place of the oldest
    /// one.
    fresh: [Option<(Arc<OsStr>, u64)>; MOST_FRESH],
    next: usize,
    /// The last small files that came: a part of a hash of the name, and the last bits of the number of the use.
    passed: [(u32, u32); PLACES],
    /// The number of the use when somebody looked last how much memory they take, and what all of them took.
    looked: u64,
    memory: usize,
    /// When somebody asked last whether a file still has a name, in units of [`NEXT_LOOK_NS`], and the place of that
    /// one.
    asked: (i64, usize),
    most_files: usize,
    most_memory: usize,
    room: Room,
}

impl Default for Open {
    fn default() -> Open {
        Open::new()
    }
}

impl Open {
    const fn new() -> Open {
        Open {
            files: HashMap::with_hasher(Quick::new()),
            process: 0,
            uses: 0,
            fresh: [const { None }; MOST_FRESH],
            next: 0,
            passed: [(0, 0); PLACES],
            looked: 0,
            memory: 0,
            asked: (0, 0),
            most_files: MOST_FILES,
            most_memory: MOST_MEMORY,
            room: Room::Unknown,
        }
    }

    /// Let a file stay open. Whoever calls this drops those without the lock that do not stay any more.
    fn add(&mut self, name: Arc<OsStr>, one: One, is_small: bool) -> Vec<One> {
        let fresh = (self.most_files / PART).min(MOST_FRESH);
        let mut gone = Vec::new();
        if !is_small || self.files.len() < self.most_files - fresh || self.is_back(&name) {
            if self.uses >= self.looked + NEW_USES {
                self.look(self.looked);
            }
        } else if fresh == 0 {
            return vec![one];
        } else {
            let place = &mut self.fresh[self.next % fresh];
            let before = place.replace((name.clone(), one.used));
            self.next = (self.next + 1) % fresh;
            // Nobody has used it again if it still has the number of its first use.
            if let Some((name, used)) = before
                && self.files.get(&name).is_some_and(|one| one.used == used)
            {
                gone.extend(self.files.remove(&name));
            }
        }
        gone.extend(self.files.insert(name, one));
        gone.extend(self.limit());
        gone
    }

    /// Whether this small file has come before not long ago. Some of the others count as well.
    fn is_back(&mut self, name: &OsStr) -> bool {
        let hash = Quick::new().hash_one(name);
        let (part, now) = ((hash >> 32) as u32, self.uses as u32);
        let place = &mut self.passed[hash as usize % PLACES];
        let (other, before) = std::mem::replace(place, (part, now));
        other == part && now.wrapping_sub(before) as usize <= self.most_files || self.uses.is_multiple_of(SOME)
    }

    /// See how much memory the files take that were used since this use.
    fn look(&mut self, since: u64) {
        let used = self.files.values_mut().filter(|one| one.used >= since);
        used.for_each(|one| one.memory = one.file.known.memory());
        self.memory = self.files.values().map(|one| one.memory).sum();
        self.looked = self.uses;
    }

    /// The next one of the files, if it is time to look whether somebody has deleted it. That could take a while for
    /// those of another machine.
    fn next_to_ask(&mut self, now: Option<i64>) -> Option<(Arc<OsStr>, Arc<File>)> {
        let now = now? / NEXT_LOOK_NS;
        if now == self.asked.0 {
            return None;
        }
        let place = (self.asked.1 + 1) % self.files.len().max(1);
        self.asked = (now, place);
        let (name, one) = self.files.iter().nth(place)?;
        (!one.file.is_far()).then(|| (name.clone(), one.file.clone()))
    }

    /// Take out the files that were not used for longest, if there are too many or if they take too much memory.
    /// Whoever calls this drops them without the lock.
    fn limit(&mut self) -> Vec<One> {
        if self.files.len() <= self.most_files && self.memory <= self.most_memory {
            return Vec::new();
        }
        let mut all: Vec<_> = self.files.values().map(|one| (one.used, one.memory)).collect();
        all.sort_unstable();
        let (mut count, mut last) = (all.len(), 0);
        self.memory = all.iter().map(|(_, memory)| memory).sum();
        let stay = if count > self.most_files {
            self.most_files - self.most_files / PART
        } else {
            count
        };
        for (used, memory) in all {
            if count <= stay && self.memory <= self.most_memory {
                break;
            }
            (count, last) = (count - 1, used);
            self.memory -= memory;
        }
        self.files
            .extract_if(|_, one| one.used <= last)
            .map(|(_, one)| one)
            .collect()
    }
}

static OPEN: Lock<Open> = Lock::new(Open::new());

fn list() -> Locked<'static, Open> {
    let mut open = OPEN.lock();
    if open.process != process() {
        // A child begins with an empty list. It does not touch what is in the old one, not even to close it.
        std::mem::forget((std::mem::take(&mut open.files), std::mem::take(&mut open.fresh)));
        open.process = process();
        open.most_files = open.most_files.min(share());
        open.room = Room::Unknown;
    }
    open
}

/// How many files may stay open here. A process often has no more than 256 or 1024, and others in it need most of them.
fn share() -> usize {
    limit().map_or(MOST_FILES / 4, |limit| usize::try_from(limit / 4).unwrap_or(MOST_FILES))
}

/// How many files this process may have open, if the system tells.
#[cfg(windows)]
pub(crate) fn limit() -> Option<u64> {
    None
}

/// How many files this process may have open, if the system tells.
#[cfg(unix)]
pub(crate) fn limit() -> Option<libc::rlim_t> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: this writes to `limit` and to nothing else.
    let is_known = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0;
    is_known.then_some(limit.rlim_cur)
}

/// The version of a file that `path` leads to now. It is open already if somebody has used it not long ago.
///
/// A file whose last change is less than some seconds old does not stay open, because another change could go unnoticed
/// there. Where another machine may give it its times, that is a minute, so that the clocks of the two can differ by
/// nearly as much. No file stays open on a file system whose times say too little. On the usual file systems of Linux,
/// it takes only some hundredths of a second, and this opens the file once more after some seconds.
pub fn open(path: impl AsRef<Path>) -> Result<Arc<File>> {
    open_with(path, &[], 0, |_| Vec::new()).map(|(file, _)| file)
}

/// The same for somebody who needs the ranges `first` of the file next. If it was not open yet, a disk
/// [begins](crate::file::begin) with them at once. If they have to come from a disk or through a network, `more` is
/// asked what else will be needed, and all of it comes at the same time.
///
/// If the file was not open yet and is in memory, its first `start` bytes come along, or all if there are fewer. Two
/// questions to the system are only one then.
pub fn open_with(
    path: impl AsRef<Path>,
    first: &[Range<u64>],
    start: usize,
    more: impl FnOnce(&File) -> Vec<Range<u64>>,
) -> Result<(Arc<File>, Option<Buffer>)> {
    let path = path.as_ref();
    let now = clock::now();
    let (known, other, gone) = {
        let mut open = list();
        open.uses += 1;
        let uses = open.uses;
        let known = open.files.get_mut(path.as_os_str()).map(|one| {
            one.used = uses;
            let is_over = one.until < i64::MAX && now.is_none_or(|now| now >= one.until);
            (one.file.clone(), is_over)
        });
        let is_time = known.is_some() && uses.is_multiple_of(USES);
        let gone = is_time.then(|| {
            open.look(0);
            open.limit()
        });
        (known, open.next_to_ask(now), gone)
    };
    drop(gone);
    if let Some((name, file)) = other
        && has_no_name(&file.file)
    {
        let_go(&name, &file);
    }
    let was_open = known.is_some();
    if let Some((file, is_over)) = known {
        let now = Version::at(path);
        if now.as_ref().is_ok_and(|now| *now == file.version) && !file.is_lost() && !is_over {
            return Ok((file, None));
        }
        let_go(path.as_os_str(), &file);
        now?;
    }
    let begin = Instant::now();
    let (file, start) = File::open_with(path.into(), first, start, more)?;
    let is_small = begin.elapsed() < SLOW && file.version.size < LARGE && !was_open;
    let file = Arc::new(file);
    let until = clock::stays_until(&file.version, now, &file.file);
    if let Some(until) = until.filter(|_| !file.is_fresh()) {
        let name = Arc::from(path.as_os_str());
        let mut one = One {
            file: file.clone(),
            until,
            used: 0,
            memory: 0,
        };
        let mut open = list();
        if !open.room.has_place(descriptor(&file.file)) {
            return Ok((file, start));
        }
        one.used = open.uses;
        let gone = open.add(name, one, is_small);
        let files = open.files.len();
        let step = open.room.step(files);
        drop(open);
        drop(gone);
        if let Some(step) = step {
            step.take(|| list().room = Room::Large);
        }
    }
    Ok((file, start))
}

/// Whether somebody has deleted a file that is open.
fn has_no_name(file: &std::fs::File) -> bool {
    #[cfg(unix)]
    let links = file
        .metadata()
        .map(|about| std::os::unix::fs::MetadataExt::nlink(&about));
    #[cfg(windows)]
    let links = crate::system::about(file).map(|about| about.links);
    links.is_ok_and(|links| links == 0)
}

/// Close a file as soon as nobody uses it any more, if it is still the one with this name here.
fn let_go(name: &OsStr, file: &Arc<File>) {
    let mut open = list();
    let is_it = open.files.get(name).is_some_and(|one| Arc::ptr_eq(&one.file, file));
    let gone = is_it.then(|| open.files.remove(name));
    drop(open);
    drop(gone);
}

/// Close a file as soon as nobody uses it any more, under all its names. Call it before you change or replace a file,
/// because some file systems do not show every change at once.
pub fn forget(path: impl AsRef<Path>) {
    let path = path.as_ref();
    // To ask which file that is takes longer than all the rest.
    if count() > 0 {
        forget_version(path, Version::at(path).ok());
    }
}

fn forget_version(path: &Path, version: Option<Version>) {
    let is_it = |name: &OsStr, file: &File| {
        let same = |version: Version| (version.device, version.inode) == (file.version.device, file.version.inode);
        name == path.as_os_str() || version.is_some_and(same)
    };
    let gone: Vec<_> = list().files.extract_if(|name, one| is_it(name, &one.file)).collect();
    drop(gone);
}

/// The same when this process has changed a file and is done with that. Whoever opens it next does not have to wonder
/// whether another program is [still at work](File::is_young) on it.
pub fn changed(path: impl AsRef<Path>) {
    let path = path.as_ref();
    let version = Version::at(path).ok();
    forget_version(path, version);
    if version.is_some() {
        let mut ours = ours();
        let next = ours.next;
        ours.versions[next] = version;
        ours.next = (next + 1) % ours.versions.len();
    }
}

/// The last versions of files that this process has made.
#[derive(Default)]
struct Ours {
    versions: [Option<Version>; 16],
    /// The place of the oldest one.
    next: usize,
    /// The process that has made them.
    process: u32,
}

static OURS: Lock<Ours> = Lock::new(Ours {
    versions: [None; 16],
    next: 0,
    process: 0,
});

/// A child begins with an empty list. For a child, its parent is another program, which can already be at work on the
/// next change, and that can have the same time as the last one.
fn ours() -> Locked<'static, Ours> {
    let mut ours = OURS.lock();
    if ours.process != process() {
        *ours = Ours {
            process: process(),
            ..Ours::default()
        };
    }
    ours
}

pub(crate) fn is_ours(version: &Version) -> bool {
    ours().versions.contains(&Some(*version))
}

/// Close all files as soon as nobody uses them any more.
pub fn clear() {
    let gone = std::mem::take(&mut list().files);
    drop(gone);
}

/// How many files are open here.
pub fn count() -> usize {
    list().files.len()
}

/// Keep no more files open than this, and with them so many bytes of what is known about them, or as many as before.
pub fn keep(most_files: usize, most_memory: Option<usize>) {
    let mut open = list();
    open.most_files = most_files;
    open.most_memory = most_memory.unwrap_or(open.most_memory);
    open.look(0);
    let gone = open.limit();
    drop(open);
    drop(gone);
}

/// Something that somebody has found out about one version of a file.
pub trait Fact: Any + Send + Sync + Default {
    /// Bytes that it takes, if they are many.
    fn memory(&self) -> usize {
        0
    }
}

struct Entry {
    kind: TypeId,
    fact: Arc<dyn Any + Send + Sync>,
    memory: fn(&(dyn Any + Send + Sync)) -> usize,
}

/// What is known about one version of a file, with one entry for each type of [`Fact`].
#[derive(Default)]
pub(crate) struct Known(Lock<Vec<Entry>>);

impl Known {
    pub(crate) fn get<T: Fact>(&self) -> Arc<T> {
        let mut entries = self.0.lock();
        if let Some(entry) = entries.iter().find(|entry| entry.kind == TypeId::of::<T>()) {
            return entry.fact.clone().downcast().expect("the entry has this type");
        }
        let fact = Arc::<T>::default();
        entries.push(Entry {
            kind: TypeId::of::<T>(),
            fact: fact.clone(),
            memory: |fact| fact.downcast_ref::<T>().map_or(0, T::memory),
        });
        fact
    }

    fn memory(&self) -> usize {
        self.0.lock().iter().map(|entry| (entry.memory)(&*entry.fact)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::Error;
    use crate::Source;
    #[cfg(unix)]
    use crate::mounts;
    use std::fs;
    #[cfg(unix)]
    use std::sync::Weak;
    #[cfg(unix)]
    use std::time::Duration;

    #[derive(Default)]
    struct First(Lock<Option<u8>>);

    impl Fact for First {
        fn memory(&self) -> usize {
            1000
        }
    }

    fn first(file: &File) -> u8 {
        let known = file.known::<First>();
        let mut first = known.0.lock();
        *first.get_or_insert_with(|| file.read_range(0..1).unwrap()[0])
    }

    #[cfg(unix)]
    #[test]
    fn a_child_has_not_changed_what_its_parent_has() {
        use crate::lock::tests::holds_in_a_child;

        let path = std::env::temp_dir().join(format!("bolide-ours-{}", std::process::id()));
        fs::write(&path, b"a").unwrap();
        changed(&path);
        let version = Version::at(&path).unwrap();
        assert!(is_ours(&version));
        assert!(holds_in_a_child(|| !is_ours(&version)));
        assert!(holds_in_a_child(|| {
            changed(&path);
            is_ours(&version)
        }));
        assert!(is_ours(&version), "the child has a list of its own");
        fs::remove_file(path).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn no_file_stays_open() {
        let path = std::env::temp_dir().join(format!("bolide-files-{}", std::process::id()));
        fs::write(&path, b"a").unwrap();
        clock::SKEW.set(10_000_000_000);
        assert!(first(&open(&path).unwrap()) == b'a' && count() == 0);
        fs::remove_file(&path).unwrap();
        assert!(open(&path).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn files_stay_open_until_they_change() {
        let folder = std::env::temp_dir().join(format!("bolide-files-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = |i: usize| folder.join(format!("{i}"));
        fs::write(path(0), b"a").unwrap();

        // It is too young, as if it were from this moment.
        clock::SKEW.set(-1_000_000_000);
        let young = open(path(0)).unwrap();
        assert!(first(&young) == b'a' && !young.is_settled());
        assert_eq!(count(), 0);
        // After a while, it stays open if the times of files are known well. But this ends when it has settled.
        clock::SKEW.set(500_000_000);
        let young = open(path(0)).unwrap();
        let is_known = mounts::times(young.version.device) != mounts::Times::Unknown;
        assert_eq!((young.is_settled(), count()), (false, usize::from(is_known)));
        assert_eq!(Arc::ptr_eq(&young, &open(path(0)).unwrap()), is_known);

        // While another thread makes room for more of them, a file with a high number does not stay.
        list().room = Room::Large;
        // Nobody can set the time of the last change, so the clock of this process goes on instead, also for longer
        // than the files of a server need.
        clock::SKEW.set(100_000_000_000);
        let one = open(path(0)).unwrap();
        assert!(!Arc::ptr_eq(&young, &one));
        assert!(one.is_settled() && Arc::ptr_eq(&one, &open(path(0)).unwrap()));
        assert!(Arc::ptr_eq(
            &one.known::<First>(),
            &open(path(0)).unwrap().known::<First>()
        ));

        // A change that leaves the size and the time of the last write as they were.
        let time = fs::metadata(path(0)).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        fs::write(path(0), b"b").unwrap();
        fs::File::options()
            .write(true)
            .open(path(0))
            .unwrap()
            .set_modified(time)
            .unwrap();
        let two = open(path(0)).unwrap();
        assert!(!Arc::ptr_eq(&one, &two));
        assert_eq!(first(&two), b'b');

        // Another name of the same file.
        fs::hard_link(path(0), path(1)).unwrap();
        let _ = (open(path(0)).unwrap(), open(path(1)).unwrap());
        assert_eq!(count(), 2);
        forget(path(1));
        assert_eq!(count(), 0);
        assert!(matches!(open(path(7)), Err(Error::Missing(_))));

        // Small files stay as long as there is place, and after that those that come twice.
        (2..8).for_each(|i| fs::write(path(i), [i as u8]).unwrap());
        let is_open = |i: usize| list().files.contains_key(path(i).as_os_str());
        let which = || (0..99).filter(|&i| is_open(i)).collect::<Vec<_>>();
        let read = |i: usize| assert_eq!(first(&open(path(i)).unwrap()), i as u8);
        list().uses = 1;
        keep(4, Some(1 << 20));
        (2..8).for_each(read);
        assert_eq!(which(), [2, 3, 4, 5]);
        read(6);
        assert_eq!(which(), [3, 4, 5, 6]);
        // One that comes back after a long time is as good as new.
        read(7);
        [3, 4, 5, 6, 3].into_iter().for_each(read);
        read(7);
        assert_eq!(which(), [3, 4, 5, 6]);
        // Large ones stay at once, and so does a new version of one that is open. This one has another length, because
        // its time can be the same where the clock for files goes on in steps.
        fs::write(path(8), vec![8; LARGE as usize]).unwrap();
        read(8);
        assert_eq!(which(), [3, 5, 6, 8]);
        fs::write(path(5), [50, 0]).unwrap();
        assert!(first(&open(path(5)).unwrap()) == 50 && first(&open(path(5)).unwrap()) == 50);
        assert_eq!(which(), [3, 5, 6, 8]);
        // A service of macOS can have touched it meanwhile. Then it is open anew, and nothing is known about it yet.
        let six = open(path(6)).unwrap();
        assert_eq!(first(&six), 6);
        keep(4, Some(1500));
        assert_eq!(count(), 1);
        assert!(Arc::ptr_eq(&six, &open(path(6)).unwrap()));
        // With place for more, the last small ones stay for a moment, and for longer if somebody uses them.
        clear();
        keep(16, Some(1 << 20));
        (10..40).for_each(|i| fs::write(path(i), [i as u8]).unwrap());
        let and = |first: Range<usize>, others: &[usize]| [&first.collect::<Vec<_>>()[..], others].concat();
        (10..30).for_each(read);
        assert_eq!(which(), and(10..24, &[28, 29]));
        // The place for 31 comes from those that were not used for longest, because 29 stays now.
        [29, 30, 31].into_iter().for_each(read);
        assert_eq!(which(), and(13..24, &[29, 30, 31]));
        read(32);
        assert_eq!(which(), and(13..24, &[29, 31, 32]));
        // One of many stays anyway, so that those go that nobody uses any more.
        clear();
        [3, 5, 6, 8].into_iter().for_each(|i| drop(open(path(i)).unwrap()));
        keep(4, Some(1 << 20));
        [3, 5, 8].into_iter().for_each(|i| drop(open(path(i)).unwrap()));
        // Not every system takes a name with more than 1000 letters.
        let slashes = |i: usize| "/".repeat(i + 1);
        let other_name = |i: usize| format!("{}{}.{}2", folder.display(), slashes(i % 32), slashes(i / 32));
        (0..SOME as usize).for_each(|i| drop(open(other_name(i)).unwrap()));
        assert_eq!((which().len(), count()), (3, 4));
        clear();
        assert_eq!(count(), 0);
        keep(MOST_FILES, Some(MOST_MEMORY));
        deleted_files_are_closed(&folder);
        fs::remove_dir_all(folder).unwrap();
    }

    /// This is a part of the test above, because there is only one list of open files.
    #[cfg(unix)]
    fn deleted_files_are_closed(folder: &Path) {
        let is_closed = |file: &Weak<File>| file.upgrade().is_none();
        let make = |name: &str| {
            let path = folder.join(name);
            fs::write(&path, name).unwrap();
            let file = Arc::downgrade(&open(&path).unwrap());
            assert!(!is_closed(&file), "it stays open");
            (path, file)
        };
        // Somebody finds the name gone.
        let (path, file) = make("gone");
        fs::remove_file(&path).unwrap();
        assert!(matches!(open(&path), Err(Error::Missing(_))) && is_closed(&file));
        // It leads to another file, which is too young to stay open.
        let (path, file) = make("replaced");
        fs::write(folder.join("new"), "new").unwrap();
        fs::rename(folder.join("new"), &path).unwrap();
        clock::SKEW.set(0);
        assert!(first(&open(&path).unwrap()) == b'n' && is_closed(&file) && count() == 0);
        clock::SKEW.set(100_000_000_000);
        if crate::file::is_folder_far(folder) {
            return; // Nobody asks a server whether a file still has a name.
        }
        // Nobody asks for it any more, but somebody uses others. One of them still has another name.
        let (path, file) = make("forgotten");
        let (linked, other) = make("linked");
        fs::hard_link(&linked, folder.join("link")).unwrap();
        fs::remove_file(path).unwrap();
        fs::remove_file(linked).unwrap();
        let (used, start) = (make("used").0, Instant::now());
        while !is_closed(&file) {
            assert!(start.elapsed() < Duration::from_secs(10));
            open(&used).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(count() == 2 && !is_closed(&other));
        clear();
    }
}
