//! Files that are read at an offset, from any number of threads.

use std::fs::Metadata;
use std::io;
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use bolide_map::Map;

use crate::array::Shared;
use crate::clock::Rest;
use crate::files::{self, Fact, Known};
use crate::lock::{Lock, Once};
use crate::lost::{self, Since};
use crate::memory::{self, Buffer};
use crate::mounts::{self, Kind};
use crate::system::{self, FileExt, Watch};
use crate::{Error, Result, changing, clock, direct, pool, steady};

/// Bytes for each hint, if the disk [takes as many at once](at_once). Most do, and nearly all take a quarter of them.
const AT_ONCE: usize = 512 << 10;
/// The same for storage at the other end of a network, where each of them is a request, and for a system with larger
/// ones.
const AT_ONCE_FAR: usize = 1 << 20;
const AT_ONCE_FROM_CEPH: usize = 4 << 20;
/// If a program is the file system (FUSE), Linux asks it for no more than so many bytes at once, and forgets the rest
/// of a longer hint.
const AT_ONCE_FROM_PROGRAM: usize = 128 << 10;
/// So many bytes may be on their way from the other end of a network.
const KNOWN_FROM_AFAR: u64 = 128 << 20;
const KNOWN_FROM_CEPH: u64 = 512 << 20;
/// How often to look again at a symbolic link that leads nowhere because somebody replaces it at this moment.
const TRIES: usize = 10;

/// One version of one file. Every write to a file and every change of its name or of its rights sets the last of these
/// times, and no program can set it back. So two versions that are equal have the same bytes, as exactly as the file
/// system tells the time, and unless somebody has changed the file in one of the two ways that [`steady`] cannot see.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    /// The file system that has the file.
    pub device: u64,
    /// The number of the file there.
    pub inode: u64,
    /// Its size in bytes.
    pub size: u64,
    /// When somebody has written to it last, in nanoseconds since 1970. A program can set this time.
    pub modified_ns: i64,
    /// When anything about it has changed last, in nanoseconds since 1970. Only the system sets this time.
    pub changed_ns: i64,
}

impl Version {
    /// The version that the system describes with this.
    #[cfg(unix)]
    pub fn of(about: &Metadata) -> Version {
        let ns = |seconds: i64, rest: i64| seconds.wrapping_mul(1_000_000_000).wrapping_add(rest);
        Version {
            device: about.dev(),
            inode: about.ino(),
            size: about.size(),
            modified_ns: ns(about.mtime(), about.mtime_nsec()),
            changed_ns: ns(about.ctime(), about.ctime_nsec()),
        }
    }

    #[cfg(windows)]
    fn of(about: &system::About) -> Version {
        Version {
            device: about.device,
            inode: about.inode,
            size: about.size,
            modified_ns: about.modified_ns,
            changed_ns: about.changed_ns,
        }
    }

    /// The version of an open file now. Small requests ask for it each time.
    pub fn now(file: &std::fs::File) -> io::Result<Version> {
        #[cfg(windows)]
        return system::about(file).map(|about| Version::of(&about));
        #[cfg(unix)]
        About::now(file).map(|about| about.version)
    }

    /// The version that a path leads to now.
    pub fn at(path: &Path) -> Result<Version> {
        Version::at_path(path).map_err(|error| Error::io(path, &error))
    }

    /// The same with the error of the system.
    pub(crate) fn at_path(path: &Path) -> io::Result<Version> {
        #[cfg(windows)]
        let about = system::patiently(|| system::about_at(path))?;
        #[cfg(unix)]
        let about = look_up(path)?;
        Ok(Version::of(&about))
    }
}

/// See [`steady::at_rest`].
pub(crate) fn at_rest(file: &std::fs::File) -> Option<Rest> {
    let now = clock::now();
    About::now(file).ok()?.at_rest(file, now)
}

/// What the system says about an open file.
struct About {
    version: Version,
    is_file: bool,
    is_folder: bool,
    /// The size of its blocks, or rather of the requests that its file system likes best.
    block: u64,
}

impl About {
    /// The file once no change is under way that somebody could know of. None if that takes too long. Only a file that
    /// has just changed needs a closer look. `now` is from the moment before it was opened.
    fn at_rest(&self, file: &std::fs::File, now: Option<i64>) -> Option<Rest> {
        let version = self.version;
        if !clock::is_recent(&version, now) && !changing::was_in_vain([version.device, version.inode]) {
            return Some(Rest::sure(version));
        }
        // Most servers do not tell what others do with a file, and some take long to say so.
        if is_far_away(self.block, version.device) && mounts::kind(version.device) != Kind::Ceph {
            return Some(clock::on_server(file, version));
        }
        clock::after_change(file, version)
    }

    /// This is the quickest question to the system that tells all of it.
    fn now(file: &std::fs::File) -> io::Result<About> {
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            use std::os::fd::AsRawFd;
            let mut about = std::mem::MaybeUninit::<libc::stat>::uninit();
            // SAFETY: the file is open, and the system fills this struct, which has the same layout there on these
            // machines.
            let failed = unsafe { libc::syscall(libc::SYS_fstat, file.as_raw_fd(), about.as_mut_ptr()) } != 0;
            if failed {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: it did.
            let about = unsafe { about.assume_init() };
            let ns = |seconds: i64, rest: i64| seconds.wrapping_mul(1_000_000_000).wrapping_add(rest);
            let kind = about.st_mode & libc::S_IFMT;
            Ok(About {
                version: Version {
                    device: about.st_dev,
                    inode: about.st_ino,
                    size: about.st_size as u64,
                    modified_ns: ns(about.st_mtime, about.st_mtime_nsec),
                    changed_ns: ns(about.st_ctime, about.st_ctime_nsec),
                },
                is_file: kind == libc::S_IFREG,
                is_folder: kind == libc::S_IFDIR,
                block: about.st_blksize as u64,
            })
        }
        #[cfg(windows)]
        return system::about(file).map(|about| About {
            version: Version::of(&about),
            is_file: about.is_file,
            is_folder: about.is_folder,
            block: if system::is_remote(file) { LARGE_BLOCKS } else { 0 },
        });
        #[cfg(all(
            unix,
            not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))
        ))]
        file.metadata().map(|about| About {
            version: Version::of(&about),
            is_file: about.is_file(),
            is_folder: about.is_dir(),
            block: about.blksize(),
        })
    }
}

/// What a path leads to.
pub fn look_up(path: &Path) -> io::Result<Metadata> {
    let is_link = || path.symlink_metadata().is_ok_and(|about| about.is_symlink());
    let mut about = system::patiently(|| std::fs::metadata(path))?;
    // With some versions of Linux, such as 5.14, a link leads to its own folder while another program replaces it.
    for _ in 0..TRIES {
        if !about.is_dir() || !is_link() {
            break;
        }
        std::thread::yield_now();
        about = std::fs::metadata(path)?;
    }
    Ok(about)
}

/// Open a file and ask nothing before that, because where it comes from a server, each question is a round trip. The
/// result is None if there is no ordinary file, or if anything else goes wrong.
#[cfg(unix)]
fn open_at_once(path: &Path) -> Option<(About, std::fs::File)> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    // To open a device can have an effect.
    if path.starts_with("/dev") {
        return None;
    }
    // Without the flag, opening a pipe would wait for its other end.
    let file = std::fs::File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .ok()?;
    let about = About::now(&file).ok().filter(|about| about.is_file)?;
    // Some file systems, such as Lustre, would also refuse to wait in each read.
    // SAFETY: this changes nothing but the flags of a file that is ours.
    let is_usual = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, 0) } == 0;
    is_usual.then_some((about, file))
}

/// The same, with a handle for which the system does not let one thread wait for another.
#[cfg(windows)]
fn open_at_once(path: &Path) -> Option<(About, std::fs::File)> {
    use std::os::windows::fs::OpenOptionsExt;
    let mut options = std::fs::File::options();
    let file = options.read(true).custom_flags(system::MANY_AT_ONCE).open(path).ok()?;
    let about = About::now(&file).ok().filter(|about| about.is_file)?;
    Some((about, file))
}

/// Open a file after a look at what is there, and find out what is wrong if something is.
fn open_with_care(path: &Path) -> io::Result<(About, std::fs::File)> {
    let no_file = || io::Error::other("this is not a file");
    // Opening a pipe would wait for its other end.
    if !look_up(path)?.is_file() {
        return Err(no_file());
    }
    let mut options = std::fs::File::options();
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(&mut options, system::MANY_AT_ONCE);
    let options = options.read(true);
    let mut tries = 0;
    loop {
        let opened = system::patiently(|| options.open(path)).and_then(|file| Ok((About::now(&file)?, file)));
        match &opened {
            // [`look_up`] says how a file can be a folder now.
            Ok((about, _)) if about.is_folder && tries < TRIES => std::thread::yield_now(),
            Ok((about, _)) if !about.is_file => return Err(no_file()),
            Err(error) => match error.raw_os_error() {
                // This process has as many open files as it may.
                Some(libc::EMFILE) if tries == 0 => files::clear(),
                // macOS says so when somebody replaces a symbolic link at this moment.
                Some(libc::EINVAL) if cfg!(target_os = "macos") && tries < TRIES => std::thread::yield_now(),
                _ => return opened,
            },
            _ => return opened,
        }
        tries += 1;
    }
}

/// Where the bytes of a file come from: a disk, memory, or a server that sends parts of a file.
pub trait Source: Send + Sync {
    /// How many bytes there are.
    fn size(&self) -> u64;

    /// Fill `out` with the bytes from `at` on. It is an error if there are fewer.
    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()>;

    /// Bytes that are in memory already, if it takes no copy to get them.
    fn view(&self, _range: Range<u64>) -> Option<&[u8]> {
        None
    }

    /// Say that these bytes are needed soon, so that they can come while something else happens.
    fn prepare(&self, _range: Range<u64>) {}

    /// Say the same about some ranges that somebody reads now, one after the other. It takes hardly any time if the
    /// first of them is in memory, because then they all count as if they were.
    fn begin(&self, _ranges: &[Range<u64>]) {}

    /// Which version of a file this is, if it is one.
    fn version(&self) -> Option<Version> {
        None
    }

    /// Whether each read is a round trip through a network, as far as anybody knows.
    fn is_far(&self) -> bool {
        true
    }

    /// All bytes, if they are in memory.
    fn whole(&self) -> Option<Shared> {
        None
    }

    /// The bytes of a range, in memory of their own. A small file can claim to be larger than the memory.
    fn read_range(&self, range: Range<u64>) -> Result<Vec<u8>> {
        let size = check(&range, self.size())?;
        let mut bytes = Vec::new();
        let no_room = |_| Error::Memory(format!("there is no room for {size} bytes of the file"));
        bytes.try_reserve_exact(size).map_err(no_room)?;
        bytes.resize(size, 0);
        self.read_at(&mut bytes, range.start)?;
        Ok(bytes)
    }

    /// All bytes, which the threads of the pool read.
    fn read_all(&self) -> Result<Buffer> {
        /// So much at once.
        const PIECE: usize = 1 << 20;
        let size = self.size();
        let mut bytes = Buffer::new(check(&(0..size), size)?)?;
        let pieces = (0..).step_by(PIECE).zip(bytes.chunks_mut(PIECE)).collect();
        pool::run_each(pieces, pool::available(), |(at, piece)| self.read_at(piece, at))?;
        Ok(bytes)
    }
}

/// The length of a range that lies within so many bytes.
pub fn check(range: &Range<u64>, size: u64) -> Result<usize> {
    let length = range.end.checked_sub(range.start).filter(|_| range.end <= size);
    let length = length.and_then(|length| usize::try_from(length).ok());
    length.ok_or_else(|| {
        let Range { start, end } = range;
        Error::File(format!(
            "the file has {size} bytes, and none for {start} to {end}: is it complete?"
        ))
    })
}

/// A file that is open for reading.
pub struct File {
    pub(crate) file: Arc<std::fs::File>,
    path: PathBuf,
    /// If each read is a round trip through a network, what the system knows about the next ones.
    ahead: Option<Lock<Ahead>>,
    /// See [`File::begun`].
    begun: u64,
    pub(crate) version: Version,
    /// When it was opened, by [`clock::now`].
    opened: Option<i64>,
    /// See [`File::is_fresh`].
    is_fresh: bool,
    /// Whether it was [young](File::is_young) as far as its times say.
    is_young: bool,
    /// Before the times of the file do, this tells of a write.
    watch: Option<Watch<Arc<std::fs::File>>>,
    since: Since,
    pub(crate) known: Known,
    /// All of it, or None if the system has no place for that.
    map: Once<Option<Map>>,
    /// How many wanted to look at it.
    looks: AtomicU32,
}

/// A look at a file where the system has it.
pub struct Look<'a> {
    file: &'a File,
    map: &'a Map,
}

impl File {
    /// Open a file for this caller alone. [`files::open`] keeps it open for the next one.
    pub fn open(path: impl Into<PathBuf>) -> Result<File> {
        File::open_with(path.into(), &[], 0, |_| Vec::new()).map(|(file, _)| file)
    }

    /// Open a file for somebody who needs some ranges of it next. They can come while that thread goes on, and so can
    /// `more`, which is only asked for if they are not in memory. If they are, the first `start` bytes of the file come
    /// along.
    pub(crate) fn open_with(
        path: PathBuf,
        first: &[Range<u64>],
        start: usize,
        more: impl FnOnce(&File) -> Vec<Range<u64>>,
    ) -> Result<(File, Option<Buffer>)> {
        let now = clock::now();
        let opened = open_at_once(&path).map_or_else(|| open_with_care(&path), Ok);
        let (about, file) = opened.map_err(|error| Error::io(&path, &error))?;
        let mut file = File::with(file, &about, path, now)?;
        let start = file.begin_with(first, start, more);
        file.begun = first
            .iter()
            .fold(0, |end, next| if next.start <= end { end.max(next.end) } else { end });
        Ok((file, start))
    }

    fn begin_with(
        &self,
        first: &[Range<u64>],
        count: usize,
        more: impl FnOnce(&File) -> Vec<Range<u64>>,
    ) -> Option<Buffer> {
        let start = first.first()?.start;
        let count = usize::try_from(self.version.size).unwrap_or(count).min(count);
        let mut bytes = if count > 0 { Buffer::new(count).ok() } else { None };
        let is_here = match &mut bytes {
            Some(bytes) => direct::read_if_cached(&self.file, bytes, 0),
            None => direct::is_cached(&self.file, start),
        };
        // Some file systems do not tell what is in memory. A few questions too many are nothing for those far away.
        if is_here.unwrap_or(!self.is_far()) {
            return bytes.filter(|_| is_here.is_some());
        }
        let more = more(self);
        if !self.is_far() {
            first.iter().for_each(|range| self.prepare(range.clone()));
        } else if !more.is_empty() {
            // This is what the first read will take. It should not wait for the rest.
            self.prepare(start..start.saturating_add(AROUND));
        }
        more.into_iter().for_each(|range| self.prepare(range));
        None
    }

    /// Read from a file that is open already.
    pub fn new(file: std::fs::File, path: impl Into<PathBuf>) -> Result<File> {
        let (path, now) = (path.into(), clock::now());
        let about = About::now(&file).map_err(|error| Error::io(&path, &error))?;
        File::with(file, &about, path, now)
    }

    fn with(file: std::fs::File, about: &About, path: PathBuf, now: Option<i64>) -> Result<File> {
        let is_far = is_far_away(about.block, about.version.device);
        if is_far {
            read_nothing_else(&file);
        }
        let file = Arc::new(file);
        let watch = (!is_far).then(|| Watch::begin(&file));
        let at_rest = about.at_rest(&file, now);
        let Rest {
            version,
            is_fresh,
            is_young,
        } = at_rest.ok_or_else(|| Error::File(format!("{}: {}", path.display(), changing::UNDER_WAY)))?;
        Ok(File {
            is_fresh,
            is_young,
            watch,
            since: Since::now(),
            file,
            path,
            ahead: is_far.then(Lock::default),
            begun: 0,
            version,
            opened: now,
            known: Known::default(),
            map: Once::new(),
            looks: AtomicU32::new(0),
        })
    }

    /// The path under which it was opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file of the standard library, for what this one does not have.
    pub fn file(&self) -> &Arc<std::fs::File> {
        &self.file
    }

    /// The version that was opened.
    pub fn opened(&self) -> Version {
        self.version
    }

    /// Whether every change since then gives the file another version, so that [`Version::at`] is enough to know that
    /// something from this file is still right. That is not so if the last change was less than some seconds before, or
    /// less than a minute on storage whose clock may be another one than ours, or on a file system whose times say too
    /// little.
    pub fn is_settled(&self) -> bool {
        clock::is_settled(&self.version, self.opened, &self.file)
    }

    /// Whether each read is a round trip through a network.
    pub fn is_far(&self) -> bool {
        self.ahead.is_some()
    }

    /// So many bytes from the start on were in memory when this was opened, or on their way there, because somebody
    /// wanted them [first](files::open_with).
    pub fn begun(&self) -> u64 {
        self.begun
    }

    /// What somebody has found out about this version of the file, for as long as it is open. It begins as
    /// `T::default()`.
    pub fn known<T: Fact>(&self) -> Arc<T> {
        self.known.get()
    }

    /// Whether its path still leads to the version that was opened. This is for whoever keeps the file for the next
    /// request. It is always false for a [fresh](File::is_fresh) one, and for one that was [lost](File::is_lost).
    pub fn is_current(&self) -> bool {
        !self.is_fresh
            && !self.is_lost()
            && !self.is_written()
            && Version::at(&self.path).is_ok_and(|version| version == self.version)
    }

    /// Whether the next change could leave the file with the same version, because its last change came just before it
    /// was opened, and the clock from which it has its times has not gone on since then. What somebody reads now is
    /// right. But whoever keeps something of the file for a later request has to open it [again](File::again) then,
    /// because nobody knows what has happened in between. Some milliseconds after the change, it is not fresh any more.
    /// It never is on recent versions of Linux with their usual file systems. If another machine has the file, this
    /// trusts its clock.
    pub fn is_fresh(&self) -> bool {
        self.is_fresh
    }

    /// Whether another program could be at work on a [fresh](File::is_fresh) file at this moment. Then not even what
    /// somebody reads now has to be right. It is false for what this process has written, and for a file that somebody
    /// has made just before.
    ///
    /// If the last change was still under way, [`File::open`] has waited for it.
    pub fn is_young(&self) -> bool {
        self.is_young && !self.watch.as_ref().is_some_and(Watch::is_sure)
    }

    /// Whether nobody has written to the file since it was opened, whatever its path leads to now. It is always false
    /// for a [young](File::is_young) one, and for one that was [lost](File::is_lost). This is for the end of the request
    /// that has opened the file. Whoever keeps it for the next one also asks whether it was [fresh](File::is_fresh).
    pub fn is_unchanged(&self) -> bool {
        !self.is_young() && !self.is_lost() && self.has_its_version()
    }

    /// Whether the system says nothing of a change since this was opened.
    fn has_its_version(&self) -> bool {
        !self.is_written() && Version::now(&self.file).is_ok_and(|now| now == self.version)
    }

    /// Whether somebody has written to it, on a system where the version does not tell at once.
    fn is_written(&self) -> bool {
        self.watch.as_ref().is_some_and(Watch::has_seen_a_write)
    }

    /// Whether a [map of this file has lost a page](lost) since it was opened, because a disk or a server did not give
    /// it. What is known about the file can come from the zeros that somebody saw there, so open it
    /// [again](File::again).
    pub fn is_lost(&self) -> bool {
        self.since.is_lost(&self.version)
    }

    /// Ask this at the end of each request, when all bytes have been read, and before the numbers go anywhere. Another
    /// program can write to the file at any moment. If it cuts the file off, the system can give zeros for its last
    /// bytes, without an error. This takes a tenth of a microsecond.
    ///
    /// It is an error if the file is shorter now than it was. [`steady`](steady::steady) gets to know of every change,
    /// so that whoever does all of this within it gets the right numbers.
    pub fn check(&self) -> Result<()> {
        let now = Version::now(&self.file).ok();
        if self.is_young() || now != Some(self.version) || self.is_written() {
            self.wait_for_write();
            steady::note();
        }
        if now.is_none_or(|now| now.size < self.version.size) {
            return Err(self.is_gone());
        }
        Ok(())
    }

    /// Whoever reads the file again must not see the same half of a long write.
    fn wait_for_write(&self) {
        if !self.is_far() {
            steady::wait_for_write(&self.file);
        }
    }

    /// The same for somebody who has made another file of this one, and cannot do that again. Any change is an error.
    pub fn check_all(&self) -> Result<()> {
        if self.has_its_version() {
            return Ok(());
        }
        Err(Error::File(format!(
            "{}: another program has written to the file while it was read",
            self.path.display()
        )))
    }

    fn is_gone(&self) -> Error {
        Error::File(format!(
            "{}: a part of the file is gone since it was opened, or cannot be read",
            self.path.display()
        ))
    }

    /// Show the whole file without a copy, for one request. That pays for many small parts, or for a few bytes of each
    /// row. The first look at a page takes about a quarter of a microsecond, and the next ones take nothing, because
    /// the file stays in this place as long as it is open. That needs addresses and no memory, but some systems have
    /// none left. Then the result is None. It is also None at first for a file from far away, because there the system
    /// shows only one page at a time, and that takes three times as long as to copy it. And it is None for some time
    /// after a disk or a server has [failed to show a page](lost), because only a read tells what is wrong with it.
    pub fn look(&self) -> Option<Look<'_>> {
        if self.is_far() && self.looks.fetch_add(1, Relaxed) < FIRST_COPIES {
            return None;
        }
        if lost::is_recent(&self.version) {
            return None;
        }
        // SAFETY: the comment at `Look::bytes` says what the caller has to know.
        let map = || unsafe { Map::new(self.file.clone(), 0..self.version.size) }.ok();
        let map = self.map.get_or_init(map).as_ref()?;
        map.prepare();
        Some(Look { file: self, map })
    }

    /// The same file as it is now, with nothing known about it.
    pub fn again(&self) -> Result<File> {
        let file = self.file.try_clone().map_err(|error| Error::io(&self.path, &error))?;
        File::new(file, &self.path)
    }
}

impl<'a> Look<'a> {
    /// The bytes of the file. Another program can change them at any time, so make numbers of them, and take nothing
    /// from them that has to stay as it is, such as a place that was checked.
    pub fn bytes(&self) -> &'a [u8] {
        self.map.bytes()
    }

    /// Ask this before the numbers go anywhere, as [`File::check`]. What is not in the file any more, or could not be
    /// read, is 0. [`steady`](steady::steady) gets to know of it, so that the next try opens the file again, and reads
    /// it.
    pub fn check(&self) -> Result<()> {
        if self.map.is_lost() {
            self.file.since.note(&self.file.version);
            steady::note();
            return Err(self.file.is_gone());
        }
        self.file.check()
    }
}

impl Source for File {
    fn size(&self) -> u64 {
        self.version.size
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        if let Some(ahead) = &self.ahead {
            let wanted = at..at.saturating_add(out.len() as u64);
            let next = ahead.lock().next(wanted, self.version.size);
            let is_here = |last| direct::is_cached(&self.file, last) == Some(true);
            if !next.is_empty() && !is_here(next.end - 1) {
                self.prepare(next);
            }
        }
        let done = if self.is_far() {
            read_from_afar(&self.file, out, at)
        } else {
            fill(&self.file, out, at)
        };
        done.map_err(|error| match error.kind() {
            io::ErrorKind::UnexpectedEof => {
                let (path, size, end) = (
                    self.path.display(),
                    self.version.size,
                    at.saturating_add(out.len() as u64),
                );
                Error::File(format!(
                    "{path}: the file ends before byte {end}. It had {size} bytes when it was opened"
                ))
            }
            _ => Error::io(&self.path, &error),
        })
    }

    fn prepare(&self, range: Range<u64>) {
        let range = range.start..range.end.min(self.version.size);
        if self.is_far() {
            will_need_from_afar(&self.file, range);
        } else {
            will_need(&self.file, range);
        }
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        // From far away, `read_at` takes what is around a range along.
        if !self.is_far() {
            begin(&self.file, self.version.size, ranges);
        }
    }

    fn version(&self) -> Option<Version> {
        Some(self.version)
    }

    fn is_far(&self) -> bool {
        File::is_far(self)
    }
}

/// A file that somebody has in memory.
pub struct Bytes(pub Shared);

impl Source for Bytes {
    fn size(&self) -> u64 {
        (*self.0).as_ref().len() as u64
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let range = at..at.saturating_add(out.len() as u64);
        check(&range, self.size())?;
        out.copy_from_slice(&(*self.0).as_ref()[at as usize..][..out.len()]);
        Ok(())
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        check(&range, self.size()).ok()?;
        Some(&(*self.0).as_ref()[range.start as usize..range.end as usize])
    }

    fn is_far(&self) -> bool {
        false
    }

    fn whole(&self) -> Option<Shared> {
        Some(self.0.clone())
    }
}

impl<T: Source + ?Sized> Source for Arc<T> {
    fn size(&self) -> u64 {
        (**self).size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        (**self).read_at(out, at)
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        (**self).view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        (**self).prepare(range);
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        (**self).begin(ranges);
    }

    fn version(&self) -> Option<Version> {
        (**self).version()
    }

    fn is_far(&self) -> bool {
        (**self).is_far()
    }

    fn whole(&self) -> Option<Shared> {
        (**self).whole()
    }
}

/// So many times, a file from far away is copied, before anybody looks at it in place.
const FIRST_COPIES: u32 = 3;
/// Storage that keeps files in blocks of this size is at the other end of a network, unless it [is
/// near](mounts::is_near). ZFS on a disk and memory with large pages can have such blocks as well.
const LARGE_BLOCKS: u64 = 1 << 20;
/// A read from there also takes what is around it, so many bytes together, because that takes hardly longer.
pub const AROUND: u64 = 256 << 10;
/// The most that comes ahead of time for somebody who reads one thing after the other.
const MOST_AHEAD: u64 = 8 << 20;

/// Whether each read of a file is a round trip through a network, as far as the size of its blocks and its file system
/// tell.
#[cfg(unix)]
pub fn is_far(about: &Metadata) -> bool {
    is_far_away(about.blksize(), about.dev())
}

/// The same for an open file.
pub fn comes_from_afar(file: &std::fs::File) -> io::Result<bool> {
    place_of(file).map(|(_, is_far)| is_far)
}

/// Close a file, and hear whether everything that was written to it has a place now. A server can take bytes later than
/// the call that writes them, and tell only whoever closes the file that it had no room for them.
pub fn close(file: std::fs::File) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::fd::IntoRawFd;
        // SAFETY: the descriptor is valid, and nobody else has it.
        if unsafe { libc::close(file.into_raw_fd()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(unix))]
    drop(file);
    Ok(())
}

/// The same for a file that stays open. With files of this machine, this takes less than a microsecond, and with those
/// of a server as long as it needs to take what it does not have yet. If this process has a lock on the file that is
/// not one of a handle (`fcntl.lockf`), that is gone then.
pub fn hand_over(file: &std::fs::File) -> io::Result<()> {
    match file.try_clone() {
        Ok(copy) => close(copy),
        // There are too many open files. This tells the same, and can take a lot longer.
        Err(_) => file.sync_data(),
    }
}

/// The numbers of the file system and of a file there, and whether [it is far away](is_far).
pub(crate) fn place_of(file: &std::fs::File) -> io::Result<([u64; 2], bool)> {
    let About { version, block, .. } = About::now(file)?;
    Ok(([version.device, version.inode], is_far_away(block, version.device)))
}

/// Whether a path leads to this file, and not to one that has taken its name since then.
pub(crate) fn is_at(file: &std::fs::File, path: &Path) -> bool {
    place_of(file).is_ok_and(|(place, _)| place_at(path).is_ok_and(|there| there == place))
}

/// The first part of [`place_of`] for a path.
pub(crate) fn place_at(path: &Path) -> io::Result<[u64; 2]> {
    Version::at_path(path).map(|version| [version.device, version.inode])
}

fn is_far_away(block: u64, device: u64) -> bool {
    mounts::kind(device) == Kind::Program || block >= LARGE_BLOCKS && !mounts::is_near(device)
}

/// The same for the files of a folder, without a question to a server.
pub fn is_folder_far(folder: &Path) -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let device = {
        use std::os::unix::ffi::OsStrExt;
        let Ok(folder) = std::ffi::CString::new(folder.as_os_str().as_bytes()) else {
            return false;
        };
        let mut about = std::mem::MaybeUninit::<libc::statx>::uninit();
        let flags = libc::AT_STATX_DONT_SYNC;
        // SAFETY: the path is a string with an end, and the system fills this struct.
        if unsafe { libc::statx(libc::AT_FDCWD, folder.as_ptr(), flags, 0, about.as_mut_ptr()) } != 0 {
            return false;
        }
        // SAFETY: it did.
        let about = unsafe { about.assume_init() };
        libc::makedev(about.stx_dev_major, about.stx_dev_minor)
    };
    #[cfg(all(target_os = "linux", not(target_env = "gnu")))]
    let Ok(device) = std::fs::metadata(folder).map(|about| about.dev()) else {
        return false;
    };
    // The files of a container lie on an overlay, which is no disk for Linux. Whoever knows how such a file system
    // counts the time knows that it is in this machine.
    #[cfg(target_os = "linux")]
    return mounts::kind(device) == Kind::Program
        || !mounts::is_near(device) && mounts::times(device) == mounts::Times::Unknown;
    #[cfg(all(unix, not(target_os = "linux")))]
    return std::fs::metadata(folder).is_ok_and(|about| is_far(&about));
    #[cfg(not(unix))]
    {
        let _ = folder;
        false
    }
}

/// Tell the system to read only what somebody asks for. From storage that [is far away](is_far), it would bring a whole
/// block of some megabytes for every small read, which takes several times as long as the read alone.
pub fn read_nothing_else(file: &std::fs::File) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = file;
}

/// What the system reads ahead, now that it does not decide that itself any more.
#[derive(Default)]
struct Ahead {
    /// What it knows about.
    known: Range<u64>,
    /// So much more it gets to know next time.
    more: u64,
}

impl Ahead {
    /// What the system should begin to read when somebody wants this range of a file with so many bytes.
    fn next(&mut self, wanted: Range<u64>, size: u64) -> Range<u64> {
        let known = &mut self.known;
        if !(known.start..=known.end).contains(&wanted.start) || known.is_empty() {
            *known = wanted.start / AROUND * AROUND..wanted.end.min(size).next_multiple_of(AROUND).min(size);
            self.more = AROUND;
            return known.clone();
        }
        // Whoever comes that far reads one thing after the other.
        let end = wanted.end.saturating_add(self.more / 2);
        if end <= known.end || known.end >= size {
            return 0..0;
        }
        self.more = (4 * self.more).min(MOST_AHEAD);
        let start = std::mem::replace(&mut known.end, end.saturating_add(self.more).min(size));
        start..known.end
    }
}

/// Tell the system that somebody needs these bytes soon. A disk reads them into the page cache while this thread does
/// something else, and whoever comes for them later waits less or not at all. It is only a hint.
pub fn will_need(file: &std::fs::File, range: Range<u64>) {
    let at_once = at_once(file, range.end.saturating_sub(range.start));
    hint(file, range, at_once);
}

/// How long each hint can be for so many bytes from a disk in this machine.
fn at_once(file: &std::fs::File, bytes: u64) -> usize {
    #[cfg(target_os = "linux")]
    if bytes > AT_ONCE as u64 / 4 {
        let device = Version::now(file).map(|version| version.device);
        if let Some(most) = device.ok().and_then(mounts::at_once) {
            return (most / direct::PAGE * direct::PAGE).clamp(direct::PAGE, AT_ONCE);
        }
    }
    let _ = (file, bytes);
    AT_ONCE
}

/// Let a disk in this machine bring these ranges of a file with so many bytes, one after the other, if the page cache
/// does not have the first of them. When a thread waits for a small range, a disk that is told of a longer one behind
/// it brings both, and the thread can go on as soon as the small one is there.
pub fn begin(file: &std::fs::File, size: u64, ranges: &[Range<u64>]) {
    let is_cold = |first: &Range<u64>| direct::is_cached(file, first.start) == Some(false);
    if ranges.first().is_some_and(is_cold) {
        let ranges = ranges.iter().map(|range| range.start..range.end.min(size));
        ranges
            .filter(|range| !range.is_empty())
            .for_each(|range| will_need(file, range));
    }
}

/// The same for a file that [is far away](is_far).
pub fn will_need_from_afar(file: &std::fs::File, range: Range<u64>) {
    let at_once = match kind_of(file) {
        Kind::Program => AT_ONCE_FROM_PROGRAM,
        Kind::Ceph => AT_ONCE_FROM_CEPH,
        Kind::Other => AT_ONCE_FAR,
    };
    // No request needs two pieces of what the servers keep.
    let piece = range.start / at_once as u64 * at_once as u64;
    let first = range.start..range.end.min(piece.saturating_add(at_once as u64));
    hint(file, first.clone(), at_once);
    hint(file, first.end..range.end, at_once);
}

/// How many bytes such storage may have to bring at the same time for somebody who reads one part after the other.
pub fn known_from_afar(file: &std::fs::File) -> u64 {
    match kind_of(file) {
        // These servers bring more, the more they are asked for, but all of it takes some of the memory meanwhile.
        Kind::Ceph => KNOWN_FROM_CEPH.min(memory::roughly_available() / 8),
        _ => KNOWN_FROM_AFAR,
    }
}

/// Fill `out` with the bytes of a file from `at` on. An error says at which byte it happened, because a disk can fail
/// to give a small part of a file only.
#[inline]
pub fn fill(file: &std::fs::File, out: &mut [u8], at: u64) -> io::Result<()> {
    let mut done = 0;
    while done < out.len() {
        let here = at + done as u64;
        // The standard library reads no more at once than macOS allows. Every read can bring less than it should.
        match file.read_at(&mut out[done..], here) {
            Ok(0) => return Err(at_byte(here, &io::ErrorKind::UnexpectedEof.into())),
            Ok(count) => done += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(error) => return Err(at_byte(here, &error)),
        }
    }
    Ok(())
}

#[cold]
fn at_byte(at: u64, error: &io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("reading byte {at}: {error}"))
}

/// The same for a file that [is far away](is_far). If a program brings them, the system asks for one part after the
/// other during a read, but for all of them at the same time when it knows about them before.
pub fn read_from_afar(file: &std::fs::File, out: &mut [u8], at: u64) -> io::Result<()> {
    if out.len() > AT_ONCE_FROM_PROGRAM && is_from_program(file) {
        hint(file, at..at.saturating_add(out.len() as u64), AT_ONCE_FROM_PROGRAM);
    }
    fill(file, out, at)
}

fn is_from_program(file: &std::fs::File) -> bool {
    kind_of(file) == Kind::Program
}

fn kind_of(file: &std::fs::File) -> Kind {
    Version::now(file).map_or(Kind::Other, |version| mounts::kind(version.device))
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn hint(_file: &std::fs::File, _range: Range<u64>, _at_once: usize) {}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn hint(file: &std::fs::File, range: Range<u64>, at_once: usize) {
    use std::os::fd::AsRawFd;
    // Linux reads no more for each call than the device takes at once, and forgets the rest.
    for at in range.clone().step_by(at_once) {
        let length = (range.end - at).min(at_once as u64);
        // SAFETY: this only gives advice about a file that is open.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                at as libc::off_t,
                length as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            )
        };
        // SAFETY: as above.
        #[cfg(target_vendor = "apple")]
        unsafe {
            let hint = libc::radvisory {
                ra_offset: at as libc::off_t,
                ra_count: length as libc::c_int,
            };
            libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &hint)
        };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn temporary(name: &str, bytes: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("bolide-base-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn bytes_come_from_everywhere() {
        let bytes: Vec<u8> = (0..=255).cycle().take(10_000).collect();
        let path = temporary("read", &bytes);
        let file = File::open(&path).unwrap();
        let sources: [&dyn Source; 2] = [&file, &Bytes(Arc::new(bytes.clone()))];
        for source in sources {
            assert_eq!(source.size(), 10_000);
            assert_eq!(source.read_range(4000..9000).unwrap(), bytes[4000..9000]);
            assert!(matches!(source.read_range(9999..10_001), Err(Error::File(_))));
            let backwards = Range { start: 5, end: 4 };
            assert!(matches!(source.read_range(backwards), Err(Error::File(_))));
            assert!(source.read_at(&mut [0; 2], 9_999).is_err());
            assert!(source.read_at(&mut [0; 2], u64::MAX).is_err());
        }
        std::fs::write(&path, &bytes[..9_999]).unwrap();
        assert!(matches!(file.read_range(0..10_000), Err(Error::File(_))));
        std::fs::remove_file(path).unwrap();
    }

    /// The rest of its last page is zeros then, and a read that is at work can bring them.
    #[test]
    fn what_is_cut_off_during_a_read_does_not_look_like_zeros() {
        const ROUNDS: usize = if cfg!(miri) { 3 } else { 3000 };
        const LEFT: u64 = 50_001;
        let bytes = vec![7; 60_000];
        let path = temporary("cut", &bytes);
        let file = File::open(&path).unwrap();
        let other = std::fs::File::options().write(true).open(&path).unwrap();
        let (begun, cut) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let wait = |for_what: &AtomicUsize, round| {
            while for_what.load(Relaxed) < round {
                std::thread::yield_now();
            }
        };
        let mut wrong = Vec::new();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for round in 1..=ROUNDS {
                    wait(&begun, round);
                    // It comes a little later each time, so that it meets all parts of the read.
                    (0..round % 300).for_each(|_| std::hint::spin_loop());
                    other.set_len(LEFT).unwrap();
                    cut.store(round, Relaxed);
                }
            });
            let mut room = vec![0; bytes.len()];
            for round in 1..=ROUNDS {
                begun.store(round, Relaxed);
                let done = file.read_at(&mut room, 0).and_then(|()| file.check());
                let is_right = done.is_err() || room == bytes;
                wait(&cut, round);
                let is_noticed = file.check().is_err();
                other.write_all_at(&bytes[LEFT as usize..], LEFT).unwrap();
                if !(is_right && is_noticed && file.check().is_ok()) {
                    wrong.push(round);
                }
            }
        });
        assert!(wrong.is_empty(), "{wrong:?}");
        std::fs::remove_file(path).unwrap();
    }

    /// Offsets come from files, which can say anything.
    #[test]
    fn nothing_comes_ahead_of_time_from_behind_the_end_of_a_file() {
        let path = temporary("behind", b"some");
        let mut file = File::open(&path).unwrap();
        file.ahead = Some(Lock::default());
        for start in [AROUND, 1 << 63, u64::MAX - 1, u64::MAX] {
            let next = Ahead::default().next(start..u64::MAX, 4);
            assert!(next.is_empty(), "{next:?}");
            file.prepare(start..u64::MAX);
            will_need_from_afar(file.file(), start..start);
            assert!(file.read_at(&mut [0; 2], start).is_err());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn large_blocks_in_this_machine_are_not_far_away() {
        use std::os::unix::fs::MetadataExt;
        let device = |path: &str| std::fs::metadata(path).unwrap().dev();
        // These two have no disk, and only the first one is known to be memory.
        let (memory, other) = (device("/dev/shm"), device("/proc"));
        // The files of Lustre have a number like this one, which looks as if it were that of a disk.
        let lustre = libc::makedev(0x2c5, 0x4f966);
        for (block, device, is_far) in [
            (LARGE_BLOCKS, memory, false),
            (LARGE_BLOCKS, other, true),
            (LARGE_BLOCKS - 1, other, false),
            (LARGE_BLOCKS, lustre, true),
        ] {
            assert_eq!(is_far_away(block, device), is_far, "{block} {device}");
        }
        // One of the disks of this machine, if it shows them.
        let mut disks = std::fs::read_dir("/sys/dev/block").into_iter().flatten().flatten();
        let numbers = disks.next().and_then(|disk| {
            let name = disk.file_name().into_string().ok()?;
            let (major, minor) = name.split_once(':')?;
            Some((major.parse().ok()?, minor.parse().ok()?))
        });
        if let Some((major, minor)) = numbers {
            assert!(!is_far_away(LARGE_BLOCKS, libc::makedev(major, minor)));
        }
    }

    #[test]
    fn all_ways_to_a_version_agree() {
        let path = temporary("ways", b"some");
        let file = std::fs::File::options().append(true).open(&path).unwrap();
        let version = Version::now(&file).unwrap();
        #[cfg(unix)]
        assert_eq!(version, Version::of(&file.metadata().unwrap()));
        assert_eq!(version, Version::at(&path).unwrap());
        std::io::Write::write_all(&mut &file, b" more").unwrap();
        let later = Version::now(&file).unwrap();
        assert_eq!((later.size, later.inode), (9, version.inode));
        assert_eq!(later, Version::at(&path).unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn small_reads_bring_what_is_around_them() {
        let (mut ahead, block, size) = (Ahead::default(), AROUND, 100 * AROUND + 5);
        assert_eq!(ahead.next(10..20, size), 0..block);
        assert!(ahead.next(20..5000, size).is_empty());
        // Somewhere else, and at the end.
        assert_eq!(ahead.next(7 * block + 9..8 * block + 9, size), 7 * block..9 * block);
        assert_eq!(ahead.next(100 * block..size, size), 100 * block..size);
        assert!(ahead.next(100 * block..size, size).is_empty());
        // One read after the other. The next bytes are always on their way.
        let mut known = ahead.next(0..1000, size);
        for i in 0..1000 {
            let wanted = i * 9999..(i + 1) * 9999;
            let next = ahead.next(wanted.clone(), size);
            assert!(next.is_empty() || next.start == known.end);
            known.end = known.end.max(next.end);
            assert!(known.end >= wanted.end + block / 2);
            assert!(known.end <= wanted.end + 3 * MOST_AHEAD);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_changed_file_has_another_version() {
        let path = temporary("version", b"one");
        // Until the clock goes on, nobody can know this on some systems.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let file = File::open(&path).unwrap();
        assert!(file.is_current());
        let new = temporary("version-new", b"two");
        std::fs::rename(new, &path).unwrap();
        assert!(!file.is_current());
        assert_eq!(file.read_range(0..3).unwrap(), b"one");
        std::fs::remove_file(path).unwrap();
        assert!(!file.is_current());
    }

    #[cfg(unix)]
    #[test]
    fn nobody_keeps_what_the_next_change_could_leave_with_the_same_version() {
        let path = temporary("kept", b"one");
        for i in 0..200 {
            std::fs::write(&path, [i; 3]).unwrap();
            let file = File::open(&path).unwrap();
            // On recent versions of Linux, it never is.
            let is_kept = [
                file.is_current(),
                crate::steady::version_at_rest(file.file()) == Some(file.opened()),
            ];
            if file.is_fresh() {
                assert!(!is_kept[0]);
            } else {
                assert_eq!(is_kept, [true; 2]);
            }
            // As for whoever has a new file in the same moment, a change of its bytes shows or was not ruled out.
            let version = crate::steady::version_at_rest(file.file());
            std::fs::write(&path, [i + 1; 3]).unwrap();
            assert!(version.is_none() || version != Version::now(file.file()).ok());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn what_is_no_file_does_not_open() {
        assert!(matches!(File::open("/no/such/file"), Err(Error::Missing(_))));
        let pipe = std::env::temp_dir().join(format!("bolide-base-{}-pipe", std::process::id()));
        let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
        // SAFETY: the name ends with a 0.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        // Nobody has the other end of the pipe, so whoever waits for it waits forever.
        for path in [std::env::temp_dir(), "/dev/null".into(), pipe.clone()] {
            let error = File::open(&path).err().unwrap();
            assert!(
                matches!(&error, Error::File(text) if text.contains("not a file")),
                "{error}"
            );
        }
        std::fs::remove_file(pipe).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn what_is_no_file_does_not_open() {
        assert!(matches!(File::open("C:/no/such/file"), Err(Error::Missing(_))));
        let error = File::open(std::env::temp_dir()).err().unwrap();
        assert!(
            matches!(&error, Error::File(text) if text.contains("not a file")),
            "{error}"
        );
        assert!(File::open("NUL").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn an_open_file_waits_as_usual() {
        use std::os::fd::AsRawFd;
        let path = temporary("flags", b"some");
        let link = path.with_extension("link");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        for path in [&path, &link] {
            let (about, file) = open_at_once(path).unwrap();
            assert_eq!(about.version, Version::at(path).unwrap());
            // SAFETY: this only asks for the flags of an open file.
            let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
            assert_eq!(flags & (libc::O_NONBLOCK | libc::O_ACCMODE), libc::O_RDONLY);
        }
        std::fs::remove_file(link).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_first_bytes_come_along() {
        let _alone = crate::memory::tests::ALONE.lock();
        let bytes: Vec<u8> = (0..=250).cycle().take(20_000).collect();
        let path = temporary("start", &bytes);
        let open = |start| {
            File::open_with(path.clone(), &[0..30_000], start, |_| Vec::new())
                .unwrap()
                .1
        };
        // A file that was just written is in memory, and Linux says so for most file systems.
        for start in [2, 5760, 20_000, 70_000] {
            if let Some(there) = open(start) {
                assert_eq!(there[..], bytes[..start.min(20_000)]);
            }
        }
        assert!(open(0).is_none());
        std::fs::write(&path, b"").unwrap();
        assert!(open(10).is_none());
        std::fs::remove_file(path).unwrap();
    }
}
