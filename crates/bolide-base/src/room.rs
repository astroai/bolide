//! Room for many open files in a process.
//!
//! Linux begins with room for 64 of them, and makes twice as much whenever a process needs more. If it has several
//! threads then, whoever opens the next file waits until every processor knows about that: 15 to 30 ms each time, for
//! the files with the numbers 64, 128, 256 and 512. In that time, a loader reads a thousand small images. A process
//! with one thread does not wait at all. So room for all of them is best made early, and otherwise in the background,
//! while few files stay open.

use std::fs::File;
use std::thread;

/// Files get smaller numbers than this. A process seldom has more.
#[cfg(target_os = "linux")]
const FILES: libc::rlim_t = 1024;

/// What this process has done about it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum Room {
    /// Nothing so far.
    #[default]
    Unknown,
    /// It had several threads when it opened the first file here, and few files since then.
    Small,
    /// Another thread is at it.
    Growing,
    Large,
}

impl Room {
    /// Files that are open here when it is time for more room, although that takes a while.
    const MANY: usize = 8;
    /// Files with these descriptors can stay open meanwhile. The other half of 64 is for what many threads read then.
    const FIRST: i32 = 32;

    /// Whether a file with this descriptor can stay open.
    pub(crate) fn has_place(self, descriptor: i32) -> bool {
        self != Room::Growing || descriptor < Room::FIRST
    }

    /// What to do now that so many files are open here.
    pub(crate) fn step(&mut self, files: usize) -> Option<Step> {
        let (next, step) = match self {
            Room::Unknown => (Room::Small, Step::IfAlone),
            Room::Small if files >= Room::MANY => (Room::Growing, Step::Aside),
            _ => return None,
        };
        *self = next;
        Some(step)
    }
}

/// The descriptor of a file. Where there is none, nobody has to wait.
pub(crate) fn descriptor(file: &File) -> i32 {
    #[cfg(unix)]
    return std::os::fd::AsRawFd::as_raw_fd(file);
    #[cfg(not(unix))]
    {
        let _ = file;
        0
    }
}

/// Somebody has to do this without a lock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// Make room at once if this is the only thread.
    IfAlone,
    /// Leave it to another thread, which waits meanwhile.
    Aside,
}

impl Step {
    /// Take it, and call `done` as soon as there is room.
    pub(crate) fn take(self, done: fn()) {
        let make = move || {
            make();
            done();
        };
        match self {
            Step::IfAlone if has_one_thread() => make(),
            Step::IfAlone => {}
            Step::Aside => {
                let other = thread::Builder::new().name("bolide-files".into()).stack_size(1 << 16);
                if other.spawn(make).is_err() {
                    done(); // so everybody has to wait, as without this
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn has_one_thread() -> bool {
    use std::os::unix::fs::MetadataExt;

    // It has a folder for each thread, and a folder counts those in it as links.
    std::fs::metadata("/proc/self/task").is_ok_and(|tasks| tasks.nlink() == 3)
}

#[cfg(target_os = "linux")]
fn make() {
    let most = crate::files::limit().map_or(FILES, |limit| limit.min(FILES));
    // SAFETY: both descriptors are new, so nobody else uses them, and this closes them again.
    unsafe {
        let any = libc::eventfd(0, libc::EFD_CLOEXEC);
        if any >= 0 {
            let last = libc::fcntl(any, libc::F_DUPFD_CLOEXEC, most.saturating_sub(1) as libc::c_int);
            if last >= 0 {
                libc::close(last);
            }
            libc::close(any);
        }
    }
}

/// Other systems do not make anybody wait.
#[cfg(not(target_os = "linux"))]
fn has_one_thread() -> bool {
    true
}

#[cfg(not(target_os = "linux"))]
fn make() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_is_made_with_the_first_file_or_with_many() {
        let mut room = Room::default();
        assert_eq!(room.step(1), Some(Step::IfAlone));
        assert_eq!([room.step(1), room.step(Room::MANY - 1)], [None; 2]);
        assert!(room.has_place(200));
        assert_eq!(room.step(Room::MANY), Some(Step::Aside));
        assert_eq!((room.step(500), room), (None, Room::Growing));
        assert!(room.has_place(31) && !room.has_place(32) && Room::Large.has_place(32));
    }

    /// For how many files this process has room, as Linux tells.
    #[cfg(target_os = "linux")]
    fn room() -> usize {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let of_files = status.lines().find_map(|line| line.strip_prefix("FDSize:"));
        of_files.unwrap().trim().parse().unwrap()
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_child_has_room_after_its_first_file() {
        let _others = crate::lock::tests::FORKS.read();
        // SAFETY: the child only opens a file and ends.
        unsafe {
            let child = libc::fork();
            if child == 0 {
                let before = room();
                let is_open = crate::files::open("/bin/sh").is_ok();
                libc::_exit(i32::from(before >= 1024 || !is_open || room() < 1024));
            }
            let mut status = -1;
            libc::waitpid(child, &mut status, 0);
            assert_eq!(status, 0);
        }
    }
}
