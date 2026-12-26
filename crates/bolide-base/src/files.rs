//! Files that stay open, together with what is known about them.
//!
//! It takes longer to open a file and to find out where everything is in it than to read a small part of it. So the
//! files that were used last stay open. Each use looks at the file on disk first, and after a change of any kind, also
//! by another program, it gets the new version.

use std::any::{Any, TypeId};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use crate::lock::{Lock, Locked, process};
use crate::memory::Buffer;
use crate::{File, Result, Version, clock};

const MOST_FILES: usize = 256;
const MOST_MEMORY: usize = 128 << 20;
/// After so many uses, look again how much memory all of it takes, because that grows meanwhile.
const USES: u64 = 64;
/// The same when a file comes that was not open.
const NEW_USES: u64 = 8;

struct Open {
    /// By the name that somebody used, so that nobody has to resolve it.
    files: BTreeMap<OsString, (u64, Arc<File>)>,
    /// The process that opened them.
    process: u32,
    uses: u64,
    most_files: usize,
    most_memory: usize,
}

impl Default for Open {
    fn default() -> Open {
        Open::new()
    }
}

impl Open {
    const fn new() -> Open {
        Open {
            files: BTreeMap::new(),
            process: 0,
            uses: 0,
            most_files: MOST_FILES,
            most_memory: MOST_MEMORY,
        }
    }

    /// Take out the files that were not used for longest. Whoever calls this drops them without the lock.
    fn limit(&mut self, looks_at_memory: bool) -> Vec<Arc<File>> {
        let files = self.files.values().filter(|_| looks_at_memory);
        let mut memory: usize = files.map(|(_, file)| file.known.memory()).sum();
        let mut gone = Vec::new();
        while self.files.len() > self.most_files || memory > self.most_memory {
            let Some((name, _)) = self.files.iter().min_by_key(|(_, (used, _))| *used) else {
                break;
            };
            let name = name.clone();
            if let Some((_, file)) = self.files.remove(&name) {
                memory = memory.saturating_sub(file.known.memory());
                gone.push(file);
            }
        }
        gone
    }
}

static OPEN: Lock<Open> = Lock::new(Open::new());

fn list() -> Locked<'static, Open> {
    let mut open = OPEN.lock();
    if open.process != process() {
        // A child begins with an empty list. It does not touch what is in the old one, not even to close it.
        std::mem::forget(std::mem::take(&mut open.files));
        open.process = process();
        open.most_files = open.most_files.min(share());
    }
    open
}

/// How many files may stay open here. A process often has no more than 256 or 1024, and others in it need most of them.
fn share() -> usize {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: this writes to `limit` and to nothing else.
    let is_known = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0;
    if is_known {
        usize::try_from(limit.rlim_cur / 4).unwrap_or(MOST_FILES)
    } else {
        MOST_FILES / 4
    }
}

/// The version of a file that `path` leads to now. It is open already if somebody has used it not long ago.
///
/// A file whose last change is less than some seconds old does not stay open, and neither does one on a file system
/// whose times say too little. There another change could go unnoticed.
pub fn open(path: impl AsRef<Path>) -> Result<Arc<File>> {
    open_with(path, &[], 0, |_| Vec::new()).map(|(file, _)| file)
}

/// The same for somebody who needs the ranges `first` of the file next. If it was not open yet, a disk
/// [begins](crate::file::begin) with them at once. If they have to come from a disk or through a network, `more` is asked
/// what else will be needed, and all of it comes at the same time.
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
    let (known, gone) = {
        let mut open = list();
        open.uses += 1;
        let uses = open.uses;
        let known = open.files.get_mut(path.as_os_str()).map(|(used, file)| {
            *used = uses;
            file.clone()
        });
        let is_time = known.is_some() && uses.is_multiple_of(USES);
        let gone = if is_time { open.limit(true) } else { Vec::new() };
        (known, gone)
    };
    drop(gone);
    if let Some(file) = known
        && Version::at(path)? == file.version
    {
        return Ok((file, None));
    }
    let (file, start) = File::open_with(path.into(), first, start, more)?;
    let file = Arc::new(file);
    if clock::is_settled(&file.version, now, &file.file) {
        let mut open = list();
        let used = open.uses;
        let old = open.files.insert(path.into(), (used, file.clone()));
        let gone = open.limit(used.is_multiple_of(NEW_USES));
        drop(open);
        drop((old, gone));
    }
    Ok((file, start))
}

/// Close a file as soon as nobody uses it any more, under all its names. Call it before you change or replace a file,
/// because some file systems do not show every change at once.
pub fn forget(path: impl AsRef<Path>) {
    let path = path.as_ref();
    let version = Version::at(path).ok();
    let is_it = |name: &OsStr, file: &File| {
        let same = |version: Version| (version.device, version.inode) == (file.version.device, file.version.inode);
        name == path.as_os_str() || version.is_some_and(same)
    };
    let mut gone = Vec::new();
    list().files.retain(|name, (_, file)| {
        let goes = is_it(name, file);
        if goes {
            gone.push(file.clone());
        }
        !goes
    });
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
    let gone = open.limit(true);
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
    use crate::{Error, Source};
    use std::fs;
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

    #[test]
    fn files_stay_open_until_they_change() {
        let folder = std::env::temp_dir().join(format!("bolide-files-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = |i: usize| folder.join(format!("{i}"));
        fs::write(path(0), b"a").unwrap();

        // It is too young.
        let young = open(path(0)).unwrap();
        assert!(first(&young) == b'a' && !young.is_settled());
        assert_eq!(count(), 0);

        // Nobody can set the time of the last change, so the clock of this process goes on instead.
        clock::SKEW.store(10_000_000_000, std::sync::atomic::Ordering::Relaxed);
        let one = open(path(0)).unwrap();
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

        // The files that were used last stay.
        (2..8).for_each(|i| fs::write(path(i), [i as u8]).unwrap());
        keep(4, Some(1 << 20));
        (2..8).for_each(|i| assert_eq!(first(&open(path(i)).unwrap()), i as u8));
        assert_eq!(count(), 4);
        let six = open(path(6)).unwrap();
        keep(4, Some(1500));
        assert_eq!(count(), 1);
        assert!(Arc::ptr_eq(&six, &open(path(6)).unwrap()));
        clear();
        assert_eq!(count(), 0);
        keep(MOST_FILES, Some(MOST_MEMORY));
        fs::remove_dir_all(folder).unwrap();
    }
}
