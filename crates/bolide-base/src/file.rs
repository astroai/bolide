//! Files that are read at an offset, from any number of threads.

use std::fs::Metadata;
use std::io;
use std::ops::{Deref, Range};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapOptions};

use crate::array::Shared;
use crate::files::{self, Fact, Known};
use crate::{Error, Result};

/// One version of one file. Every change of a file, of its name or of its rights sets the last of these times, and no
/// program can set it back. So two versions that are equal have the same bytes, as exactly as the file system tells the
/// time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    pub device: u64,
    pub inode: u64,
    pub size: u64,
    pub modified_ns: i64,
    pub changed_ns: i64,
}

impl Version {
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

    /// The version that a path leads to now.
    pub fn at(path: &Path) -> Result<Version> {
        let about = std::fs::metadata(path).map_err(|error| Error::io(path, &error))?;
        Ok(Version::of(&about))
    }
}

/// Where the bytes of a file come from: a disk, memory, or a server that sends parts of a file.
pub trait Source: Send + Sync {
    fn size(&self) -> u64;

    /// Fill `out` with the bytes from `at` on. It is an error if there are fewer.
    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()>;

    /// Bytes that are in memory already, if it takes no copy to get them.
    fn view(&self, _range: Range<u64>) -> Option<&[u8]> {
        None
    }

    /// Say that these bytes are needed soon, so that they can come while something else happens.
    fn prepare(&self, _range: Range<u64>) {}

    /// Which version of a file this is, if it is one.
    fn version(&self) -> Option<Version> {
        None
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
    pub(crate) version: Version,
    pub(crate) known: Known,
    whole: OnceLock<Map>,
}

impl File {
    pub fn open(path: impl Into<PathBuf>) -> Result<File> {
        let path = path.into();
        let open = || {
            // Opening a pipe would wait for its other end.
            if !std::fs::metadata(&path)?.is_file() {
                return Err(io::Error::other("this is not a file"));
            }
            for tries in 0.. {
                let file = std::fs::File::open(&path);
                match file.as_ref().err().and_then(io::Error::raw_os_error) {
                    // This process has as many open files as it may.
                    Some(libc::EMFILE) if tries == 0 => files::clear(),
                    // macOS says so when somebody replaces a symbolic link at this moment.
                    Some(libc::EINVAL) if cfg!(target_os = "macos") && tries < 10 => std::thread::yield_now(),
                    _ => return file,
                }
            }
            unreachable!()
        };
        let file = open().map_err(|error| Error::io(&path, &error))?;
        File::new(file, path)
    }

    /// Read from a file that is open already.
    pub fn new(file: std::fs::File, path: impl Into<PathBuf>) -> Result<File> {
        let path = path.into();
        let about = file.metadata().map_err(|error| Error::io(&path, &error))?;
        let version = Version::of(&about);
        Ok(File {
            file: Arc::new(file),
            path,
            version,
            known: Known::default(),
            whole: OnceLock::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file(&self) -> &Arc<std::fs::File> {
        &self.file
    }

    /// What somebody has found out about this version of the file, for as long as it is open. It begins as
    /// `T::default()`.
    pub fn known<T: Fact>(&self) -> Arc<T> {
        self.known.get()
    }

    /// Whether its path still leads to the version that was opened.
    pub fn is_current(&self) -> bool {
        Version::at(&self.path).is_ok_and(|version| version == self.version)
    }

    /// Whether nobody has written to the file since it was opened, whatever its path leads to now.
    pub fn is_unchanged(&self) -> bool {
        self.file
            .metadata()
            .is_ok_and(|about| Version::of(&about) == self.version)
    }

    /// The same file as it is now, with nothing known about it.
    pub fn again(&self) -> Result<File> {
        let file = self.file.try_clone().map_err(|error| Error::io(&self.path, &error))?;
        File::new(file, &self.path)
    }

    /// A part of the file where the system has it, without a copy. A page that is not in memory is read when somebody
    /// looks at it.
    ///
    /// Nobody may change the file as long as the map exists. If another program makes it shorter, the system ends this
    /// process when it looks at the part that is gone. So use this for files that are complete, and [`Source::read_at`]
    /// for all others.
    pub fn map(&self, range: Range<u64>) -> Result<Map> {
        let size = check(&range, self.version.size)?;
        if size == 0 {
            return Ok(Map(None));
        }
        // SAFETY: the comment above says what the caller has to know.
        let map = unsafe { MmapOptions::new().offset(range.start).len(size).map(&self.file) };
        Ok(Map(Some(map.map_err(|error| Error::io(&self.path, &error))?)))
    }

    /// The whole file in the way of [`File::map`]. The map stays as long as this file is open, so the second look at a
    /// page costs nothing. It takes addresses and no memory, but some systems have few of them left, or none.
    ///
    /// Ask for it again before every request: it is an error when the file has become shorter since it was opened. So
    /// the system can only end this process when another program cuts the file off during a request.
    pub fn mapped(&self) -> Result<&[u8]> {
        let size = self.file.metadata().map_err(|error| Error::io(&self.path, &error))?.len();
        check(&(0..self.version.size), size)?;
        if let Some(map) = self.whole.get() {
            return Ok(map);
        }
        let map = self.map(0..self.version.size)?;
        Ok(self.whole.get_or_init(|| map))
    }
}

impl Source for File {
    fn size(&self) -> u64 {
        self.version.size
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        // It tries again after a signal and after a short read. The standard library reads no more at once than macOS
        // allows.
        self.file.read_exact_at(out, at).map_err(|error| match error.kind() {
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
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // Linux reads no more for each call than a disk reads ahead, and forgets the rest. That is 128 KB on most.
            const AT_ONCE: usize = 128 << 10;
            let end = range.end.min(self.version.size);
            for at in (range.start..end).step_by(AT_ONCE) {
                let length = (end - at).min(AT_ONCE as u64);
                // SAFETY: this only gives advice about a file that is open.
                unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        at as libc::off_t,
                        length as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    )
                };
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = range;
    }

    fn version(&self) -> Option<Version> {
        Some(self.version)
    }
}

/// A part of a file in memory, from [`File::map`].
pub struct Map(Option<Mmap>);

impl Deref for Map {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.0.as_deref().unwrap_or(&[])
    }
}

impl AsRef<[u8]> for Map {
    fn as_ref(&self) -> &[u8] {
        self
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

    fn version(&self) -> Option<Version> {
        (**self).version()
    }

    fn whole(&self) -> Option<Shared> {
        (**self).whole()
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(file.map(5000..5010).unwrap()[..], bytes[5000..5010]);
        assert_eq!(file.mapped().unwrap(), bytes);
        assert!(file.map(7..7).unwrap().is_empty() && file.map(0..10_001).is_err());
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(9_999).unwrap();
        assert!(file.mapped().is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_changed_file_has_another_version() {
        let path = temporary("version", b"one");
        let file = File::open(&path).unwrap();
        assert!(file.is_current());
        let new = temporary("version-new", b"two");
        std::fs::rename(new, &path).unwrap();
        assert!(!file.is_current());
        assert_eq!(file.read_range(0..3).unwrap(), b"one");
        std::fs::remove_file(path).unwrap();
        assert!(!file.is_current());
    }

    #[test]
    fn what_is_no_file_does_not_open() {
        assert!(matches!(File::open("/no/such/file"), Err(Error::Missing(_))));
        assert!(matches!(File::open(std::env::temp_dir()), Err(Error::File(_))));
    }
}
