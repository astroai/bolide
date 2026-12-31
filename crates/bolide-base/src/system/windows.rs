//! Files on Windows.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    ERROR_HANDLE_EOF, ERROR_IO_PENDING, ERROR_LOCK_VIOLATION, ERROR_MORE_DATA, FILETIME, STATUS_CANCELLED,
    STATUS_PENDING, STATUS_SUCCESS,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_DIRECTORY, FILE_BASIC_INFO, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OVERLAPPED, FILE_REMOTE_PROTOCOL_INFO, FILE_TYPE_DISK, FileBasicInfo, FileRemoteProtocolInfo,
    GetFileInformationByHandle, GetFileInformationByHandleEx, GetFileType, LOCKFILE_EXCLUSIVE_LOCK,
    LOCKFILE_FAIL_IMMEDIATELY, LockFileEx, MoveFileExW, ReadFile, UnlockFileEx, WriteFile,
};
use windows_sys::Win32::System::IO::{CancelIoEx, DeviceIoControl, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Ioctl::{
    FILE_ALLOCATED_RANGE_BUFFER, FSCTL_QUERY_ALLOCATED_RANGES, FSCTL_REQUEST_OPLOCK, OPLOCK_LEVEL_CACHE_READ,
    REQUEST_OPLOCK_CURRENT_VERSION, REQUEST_OPLOCK_INPUT_BUFFER, REQUEST_OPLOCK_INPUT_FLAG_REQUEST,
    REQUEST_OPLOCK_OUTPUT_BUFFER,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentThread, GetThreadTimes};

/// Reads and writes at an offset, with the names that they have on other systems. The place where the next ordinary
/// read begins is another one afterwards.
pub trait FileExt {
    /// Read some bytes from `at` on. There are 0 behind the end of the file.
    fn read_at(&self, out: &mut [u8], at: u64) -> io::Result<usize>;

    /// Write some bytes from `at` on.
    fn write_at(&self, bytes: &[u8], at: u64) -> io::Result<usize>;

    /// Fill all of `out`, or give an error.
    fn read_exact_at(&self, mut out: &mut [u8], mut at: u64) -> io::Result<()> {
        while !out.is_empty() {
            match self.read_at(out, at)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                count => (out, at) = (&mut out[count..], at + count as u64),
            }
        }
        Ok(())
    }

    /// Write all of the bytes, or give an error.
    fn write_all_at(&self, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
        while !bytes.is_empty() {
            match self.write_at(bytes, at)? {
                0 => return Err(io::ErrorKind::WriteZero.into()),
                count => (bytes, at) = (&bytes[count..], at + count as u64),
            }
        }
        Ok(())
    }
}

/// Files that are opened with this flag do one thing for each thread at the same time. Only this trait knows how to
/// wait for them, and not the standard library.
pub(crate) const MANY_AT_ONCE: u32 = FILE_FLAG_OVERLAPPED;

/// One call can read or write no more than this, and a multiple of a page is quicker.
const MOST_AT_ONCE: usize = 1 << 30;

impl FileExt for File {
    fn read_at(&self, out: &mut [u8], at: u64) -> io::Result<usize> {
        let size = out.len().min(MOST_AT_ONCE) as u32;
        let done = at_offset(self, at, |file, way| {
            // SAFETY: `at_offset` comes back when the system is done with these bytes, and there are so many.
            unsafe { ReadFile(file, out.as_mut_ptr(), size, std::ptr::null_mut(), way) }
        });
        match done {
            Err(error) if error.raw_os_error() == Some(ERROR_HANDLE_EOF as i32) => Ok(0),
            done => done,
        }
    }

    fn write_at(&self, bytes: &[u8], at: u64) -> io::Result<usize> {
        let size = bytes.len().min(MOST_AT_ONCE) as u32;
        at_offset(self, at, |file, way| {
            // SAFETY: as above.
            unsafe { WriteFile(file, bytes.as_ptr(), size, std::ptr::null_mut(), way) }
        })
    }
}

/// Begin to read or write with `begin` at this place of a file, and wait until that is complete. The result is the
/// number of bytes.
///
/// With an ordinary handle, the system does one thing after the other, also for several threads. One that is made with
/// [`MANY_AT_ONCE`] works on all of them at once. Then each thread waits for an event of its own, because the handle
/// only tells that something is complete.
fn at_offset(
    file: &File,
    at: u64,
    begin: impl FnOnce(*mut std::ffi::c_void, *mut OVERLAPPED) -> i32,
) -> io::Result<usize> {
    thread_local! {
        static EVENT: Option<OwnedHandle> = {
            // SAFETY: there is nothing to it but numbers, and the handle is new, so that nobody else has it.
            unsafe {
                let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
                (!event.is_null()).then(|| OwnedHandle::from_raw_handle(event))
            }
        };
    }
    EVENT.with(|event| {
        let event = event.as_ref().ok_or(io::ErrorKind::OutOfMemory)?;
        let mut way = place(at);
        way.hEvent = event.as_raw_handle();
        let mut done = 0;
        if begin(file.as_raw_handle(), &mut way) == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(ERROR_IO_PENDING as i32) {
                return Err(error);
            }
        }
        // SAFETY: `way` belongs to what has just begun, and stays until this comes back. It waits for as long as that
        // takes.
        if unsafe { GetOverlappedResult(file.as_raw_handle(), &way, &mut done, 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(done as usize)
    })
}

/// What the system says about a file.
#[derive(Clone, Copy, Debug)]
pub struct About {
    /// The number of the file system.
    pub device: u64,
    /// The number of the file there.
    pub inode: u64,
    /// How many names it has.
    pub links: u64,
    /// So many bytes are in it.
    pub size: u64,
    /// When somebody has written to it last, in nanoseconds since 1970.
    pub modified_ns: i64,
    /// When anything about it has changed last. That is the same time where the file system does not tell.
    pub changed_ns: i64,
    /// Whether it is an ordinary file.
    pub is_file: bool,
    /// Whether it is a folder.
    pub is_folder: bool,
}

/// What the system says about an open file.
pub fn about(file: &File) -> io::Result<About> {
    let handle = file.as_raw_handle();
    let mut about = MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // SAFETY: the file is open, and the struct is there to be filled.
    if unsafe { GetFileInformationByHandle(handle, about.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the system has filled it.
    let about = unsafe { about.assume_init() };
    let mut times = MaybeUninit::<FILE_BASIC_INFO>::uninit();
    let size = size_of::<FILE_BASIC_INFO>() as u32;
    // SAFETY: the file is open, and this kind of answer is this struct with this size.
    let times = unsafe {
        let done = GetFileInformationByHandleEx(handle, FileBasicInfo, times.as_mut_ptr().cast(), size);
        (done != 0).then(|| times.assume_init())
    };
    let long = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
    let written = long(
        about.ftLastWriteTime.dwHighDateTime,
        about.ftLastWriteTime.dwLowDateTime,
    );
    let changed = times
        .map(|times| times.ChangeTime as u64)
        .filter(|&changed| changed != 0);
    let is_folder = about.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0;
    Ok(About {
        device: about.dwVolumeSerialNumber.into(),
        inode: long(about.nFileIndexHigh, about.nFileIndexLow),
        links: about.nNumberOfLinks.into(),
        size: long(about.nFileSizeHigh, about.nFileSizeLow),
        modified_ns: since_1970(written),
        changed_ns: since_1970(changed.unwrap_or(written)),
        // SAFETY: the file is open.
        is_file: !is_folder && unsafe { GetFileType(handle) } == FILE_TYPE_DISK,
        is_folder,
    })
}

/// The same for the file or folder that a path leads to.
pub fn about_at(path: &Path) -> io::Result<About> {
    // Without the flag, there are no folders. Whoever wants no rights can also ask about a file that nobody may read
    // now.
    let mut options = OpenOptions::new();
    let file = options
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    about(&file)
}

/// Windows counts from the year 1601 on, in steps of 100 ns.
fn since_1970(time: u64) -> i64 {
    const BETWEEN: i64 = 11_644_473_600 * 10_000_000;
    (time as i64).wrapping_sub(BETWEEN).wrapping_mul(100)
}

/// Whether a file comes from another machine.
pub fn is_remote(file: &File) -> bool {
    let mut about = MaybeUninit::<FILE_REMOTE_PROTOCOL_INFO>::uninit();
    let size = size_of::<FILE_REMOTE_PROTOCOL_INFO>() as u32;
    let handle = file.as_raw_handle();
    // SAFETY: the file is open, and this kind of answer is this struct with this size. It is an error for all other
    // files.
    unsafe { GetFileInformationByHandleEx(handle, FileRemoteProtocolInfo, about.as_mut_ptr().cast(), size) != 0 }
}

/// What gets locked. On Windows, nobody can read or write what somebody else has locked. So this is a byte where no
/// file has one, and whoever does not ask for the lock sees nothing of it, as on other systems.
const LOCKED: u64 = i64::MAX as u64 - 1;

/// Lock a file as [`File::try_lock`] or [`File::try_lock_shared`] do on other systems: nobody else gets the lock, but
/// everybody can still read and write.
pub fn try_lock(file: &File, is_shared: bool) -> std::result::Result<(), TryLockError> {
    let how = LOCKFILE_FAIL_IMMEDIATELY | if is_shared { 0 } else { LOCKFILE_EXCLUSIVE_LOCK };
    let done = at_offset(file, LOCKED, |file, way| {
        // SAFETY: the file is open, and `way` stays until this is done.
        unsafe { LockFileEx(file, how, 0, 1, 0, way) }
    });
    done.map(|_| ()).map_err(|error| match error.raw_os_error() {
        Some(number) if number == ERROR_LOCK_VIOLATION as i32 => TryLockError::WouldBlock,
        _ => TryLockError::Error(error),
    })
}

/// Let others share a lock that this file alone has. If somebody else has it, that is an error.
pub fn share_lock(file: &File) -> std::result::Result<(), TryLockError> {
    // The same handle can have both. To open one of them opens the one that others cannot share.
    try_lock(file, true)?;
    unlock(file).map_err(TryLockError::Error)
}

/// Let others get the lock.
pub fn unlock(file: &File) -> io::Result<()> {
    let mut way = place(LOCKED);
    // SAFETY: the file is open, and this is complete when it comes back.
    if unsafe { UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut way) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Wait until all writes to a file are complete that have begun, and say whether this file system lets anybody wait.
/// Otherwise this takes about a microsecond.
///
/// NTFS lets nobody write while it looks up where a file has its bytes. It also waits for writes when somebody makes a
/// map of the file, but then others could not cut it off meanwhile.
pub(crate) fn wait_for_write(file: &File) -> bool {
    let all = FILE_ALLOCATED_RANGE_BUFFER {
        FileOffset: 0,
        Length: i64::MAX,
    };
    let mut first = FILE_ALLOCATED_RANGE_BUFFER::default();
    let size = size_of_val(&all) as u32;
    let done = at_offset(file, 0, |file, way| {
        // SAFETY: `at_offset` comes back when the system is done with all of these.
        unsafe {
            DeviceIoControl(
                file,
                FSCTL_QUERY_ALLOCATED_RANGES,
                (&raw const all).cast(),
                size,
                (&raw mut first).cast(),
                size,
                std::ptr::null_mut(),
                way,
            )
        }
    });
    // One range is enough.
    done.map_or_else(|error| error.raw_os_error() == Some(ERROR_MORE_DATA as i32), |_| true)
}

/// This hears of every write to a file, before it begins. The times of the file only tell of it when somebody who
/// writes to it closes it.
///
/// It is a question to the system that has no answer until then (an oplock). Nobody else has to wait because of it.
/// Whoever writes to the memory in which they have mapped the file goes unnoticed. When the thread ends that has asked,
/// so does the question.
pub(crate) struct Watch<F: Deref<Target = File>> {
    file: F,
    asked: *mut Asked,
    /// See [`Watch::is_sure`].
    is_sure: bool,
}

/// What belongs to the system while there is no answer.
#[derive(Default)]
struct Asked {
    way: OVERLAPPED,
    answer: REQUEST_OPLOCK_OUTPUT_BUFFER,
}

// SAFETY: nobody here changes what the pointer leads to, and what the system changes is read as one number.
unsafe impl<F: Deref<Target = File> + Send> Send for Watch<F> {}
// SAFETY: as above.
unsafe impl<F: Deref<Target = File> + Sync> Sync for Watch<F> {}

impl<F: Deref<Target = File> + Clone> Watch<F> {
    /// Listen from now on. When this comes back, no other write is under way any more.
    pub(crate) fn begin(file: &F) -> Watch<F> {
        let question = REQUEST_OPLOCK_INPUT_BUFFER {
            StructureVersion: REQUEST_OPLOCK_CURRENT_VERSION as u16,
            StructureLength: size_of::<REQUEST_OPLOCK_INPUT_BUFFER>() as u16,
            RequestedOplockLevel: OPLOCK_LEVEL_CACHE_READ,
            Flags: REQUEST_OPLOCK_INPUT_FLAG_REQUEST,
        };
        let mut watch = Watch {
            file: file.clone(),
            asked: Box::into_raw(Box::default()),
            is_sure: false,
        };
        // SAFETY: `drop` waits until the system is done with what `asked` leads to.
        let done = unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_REQUEST_OPLOCK,
                (&raw const question).cast(),
                size_of_val(&question) as u32,
                (&raw mut (*watch.asked).answer).cast(),
                size_of::<REQUEST_OPLOCK_OUTPUT_BUFFER>() as u32,
                std::ptr::null_mut(),
                &raw mut (*watch.asked).way,
            )
        };
        if done == 0 && io::Error::last_os_error().raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            watch.is_sure = wait_for_write(file);
        } else {
            // SAFETY: the system has nothing to do with it any more, whatever it has written there.
            unsafe { (&raw mut (*watch.asked).way.Internal).write(STATUS_CANCELLED as u32 as usize) };
        }
        watch
    }
}

impl<F: Deref<Target = File>> Watch<F> {
    /// Whether nothing goes unnoticed. That is false for a file that is not opened with [`MANY_AT_ONCE`], on file systems
    /// without this, and once there is a second question about the same handle.
    pub(crate) fn is_sure(&self) -> bool {
        self.is_sure && [STATUS_PENDING, STATUS_SUCCESS].contains(&self.state())
    }

    /// Whether somebody has written to the file.
    pub(crate) fn has_seen_a_write(&self) -> bool {
        self.state() == STATUS_SUCCESS
    }

    fn state(&self) -> i32 {
        // SAFETY: the memory is there until `drop`, and the system writes this number at once.
        unsafe { (&raw const (*self.asked).way.Internal).read_volatile() as i32 }
    }
}

impl<F: Deref<Target = File>> Drop for Watch<F> {
    fn drop(&mut self) {
        if self.state() == STATUS_PENDING {
            // SAFETY: the file is open, and this is a question about it.
            unsafe { CancelIoEx(self.file.as_raw_handle(), &raw const (*self.asked).way) };
        }
        // The answer goes through the thread that has asked, which can take a moment.
        while self.state() == STATUS_PENDING {
            std::thread::yield_now();
        }
        // SAFETY: it comes from a box, and the system is done with it.
        drop(unsafe { Box::from_raw(self.asked) });
    }
}

/// How the system wants to know a place in a file.
fn place(at: u64) -> OVERLAPPED {
    let mut place = OVERLAPPED::default();
    place.Anonymous.Anonymous.Offset = at as u32;
    place.Anonymous.Anonymous.OffsetHigh = (at >> 32) as u32;
    place
}

/// Give a file another name in the same file system, if nothing has that name.
pub(crate) fn rename_if_new(from: &Path, to: &Path) -> io::Result<()> {
    let name = |path: &Path| path.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
    let (from, to) = (name(from), name(to));
    // SAFETY: both are strings with an end, and stay until the call returns.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// For how long processors have worked for this thread.
pub(crate) fn busy() -> Option<Duration> {
    let mut times = [FILETIME::default(); 4];
    let [made, ended, system, own] = &mut times;
    // SAFETY: the four are there to be filled.
    let done = unsafe { GetThreadTimes(GetCurrentThread(), made, ended, system, own) } != 0;
    let long = |time: FILETIME| u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime);
    done.then(|| Duration::from_nanos((long(times[2]) + long(times[3])) * 100))
}

/// How many bytes this process can still use.
pub(crate) fn available_memory() -> Option<u64> {
    let mut about = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: the struct says how long it is, and is there to be filled.
    (unsafe { GlobalMemoryStatusEx(&mut about) } != 0).then_some(about.ullAvailPhys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_threads_read_and_write_at_their_places() {
        let path = std::env::temp_dir().join(format!("bolide-windows-{}", std::process::id()));
        for flag in [0, MANY_AT_ONCE] {
            let mut options = OpenOptions::new();
            let options = options
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(flag);
            let file = &options.open(&path).unwrap();
            let place = |i: usize| (i * 100_000 + 7, vec![i as u8 + 1; 100_000]);
            std::thread::scope(|scope| {
                (0..16).for_each(|i| {
                    scope.spawn(move || {
                        let (at, bytes) = place(i);
                        file.write_all_at(&bytes, at as u64).unwrap();
                    });
                });
            });
            std::thread::scope(|scope| {
                (0..16).for_each(|i| {
                    scope.spawn(move || {
                        let (at, bytes) = place(i);
                        for _ in 0..20 {
                            let mut found = vec![0; bytes.len()];
                            file.read_exact_at(&mut found, at as u64).unwrap();
                            assert!(found == bytes);
                        }
                    });
                });
            });
            let end = 16 * 100_000 + 7;
            let mut more = [9; 10];
            assert_eq!(file.read_at(&mut more, end - 4).unwrap(), 4);
            assert_eq!(file.read_at(&mut more, end).unwrap(), 0);
            let error = file.read_exact_at(&mut more, end - 4).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            assert_eq!(about(file).unwrap().size, end);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_file_is_the_same_by_its_path_and_open() {
        let path = std::env::temp_dir().join(format!("bolide-about-{}", std::process::id()));
        std::fs::write(&path, b"some").unwrap();
        let before = about_at(&path).unwrap();
        assert!(before.is_file && !before.is_folder && before.size == 4 && before.links == 1);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        assert!((now.as_nanos() as i64 - before.modified_ns).abs() < 60_000_000_000);
        let file = File::open(&path).unwrap();
        let same = about(&file).unwrap();
        assert_eq!((same.device, same.inode), (before.device, before.inode));
        assert!(!is_remote(&file) && about_at(&std::env::temp_dir()).unwrap().is_folder);
        drop(file);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(about_at(&path).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn a_watch_hears_of_every_write_and_of_nothing_else() {
        let path = std::env::temp_dir().join(format!("bolide-watch-{}", std::process::id()));
        std::fs::write(&path, b"some").unwrap();
        assert!(!Watch::begin(&&File::open(&path).unwrap()).is_sure());
        let mut options = OpenOptions::new();
        let options = options.read(true).custom_flags(MANY_AT_ONCE);
        let file = options.open(&path).unwrap();
        let watch = || Watch::begin(&&file);

        let quiet = watch();
        let writer = File::options().read(true).write(true).open(&path).unwrap();
        assert!(wait_for_write(&file) && wait_for_write(&writer));
        try_lock(&writer, false).unwrap();
        unlock(&writer).unwrap();
        writer.read_exact_at(&mut [0; 4], 0).unwrap();
        assert!(quiet.is_sure() && !quiet.has_seen_a_write());
        writer.write_all_at(b"m", 0).unwrap();
        assert!(quiet.has_seen_a_write());
        // It is the same for the second one of somebody who has the file open.
        let second = watch();
        assert!(!second.has_seen_a_write());
        writer.write_all_at(b"o", 1).unwrap();
        assert!(second.has_seen_a_write());
        let shorter = watch();
        writer.set_len(2).unwrap();
        assert!(shorter.has_seen_a_write());
        // Two questions of one handle: either both have an answer, or the first one says that it has none.
        let (one, other) = (watch(), watch());
        assert!(!one.has_seen_a_write() && other.is_sure() && !other.has_seen_a_write());
        writer.write_all_at(b"o", 1).unwrap();
        assert!(other.has_seen_a_write() && (one.has_seen_a_write() || !one.is_sure()));
        let closed = watch();
        drop(writer);
        assert!(!closed.has_seen_a_write());
        // Its thread is gone, and nobody can know anything any more.
        let left = std::thread::scope(|scope| scope.spawn(watch).join().unwrap());
        std::fs::write(&path, b"other").unwrap();
        assert!(!left.has_seen_a_write() && !left.is_sure());
        drop((quiet, second, shorter, one, other, closed, left));
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn whoever_locks_a_file_does_not_keep_others_from_it() {
        let path = std::env::temp_dir().join(format!("bolide-lock-{}", std::process::id()));
        std::fs::write(&path, b"some").unwrap();
        let open = || File::options().read(true).write(true).open(&path).unwrap();
        let (one, other) = (open(), open());
        try_lock(&one, false).unwrap();
        for is_shared in [false, true] {
            assert!(matches!(try_lock(&other, is_shared), Err(TryLockError::WouldBlock)));
        }
        other.write_all_at(b"more", 0).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"more");
        share_lock(&one).unwrap();
        assert!(try_lock(&other, false).is_err());
        try_lock(&other, true).unwrap();
        unlock(&other).unwrap();
        unlock(&one).unwrap();
        try_lock(&other, true).unwrap();
        try_lock(&one, true).unwrap();
        drop((one, other));
        try_lock(&open(), false).unwrap();
        std::fs::remove_file(path).unwrap();
    }
}
