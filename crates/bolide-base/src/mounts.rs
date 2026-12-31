//! What brings the bytes of a file. With FUSE, a program is the file system, and most of those on clusters and in
//! clouds bring the bytes through a network, although nothing about their files says so.
//!
//! The system gives a file system a number, and once it is gone, the next one can get the same. So what somebody has
//! found out about a number is only right as long as the mounts are the same.

use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

use crate::clock;
use crate::lock::Lock;
#[cfg(target_os = "linux")]
use crate::lock::process;

/// All mounts, as Linux shows them to this process.
const LIST: &str = "/proc/self/mountinfo";

/// These programs only show what a disk in the same machine has in another way.
const LOCAL: [&str; 7] = [
    "fuse.bindfs",
    "fuse.fuse-overlayfs",
    "fuse.fuse2fs",
    "fuse.gocryptfs",
    "fuse.mergerfs",
    "fuse.squashfuse",
    "fuse.squashfuse_ll",
];

/// These have no disk of their own for Linux, and still keep their files in this machine.
const NEAR: [&str; 4] = ["tmpfs", "ramfs", "btrfs", "zfs"];

/// File systems that need something else than others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    /// A program that may be far away from its bytes.
    Program,
    /// Servers that keep every file in objects of 4 MB, and answer each request for one of them.
    Ceph,
    Other,
}

/// Something about each device that takes a while to find out. It is forgotten when the mounts have changed.
pub(crate) struct OfDevices<T> {
    /// After so many [changes], this is known.
    known: Lock<(u64, Vec<(u64, T)>)>,
}

impl<T: Copy> OfDevices<T> {
    pub(crate) const fn new() -> OfDevices<T> {
        OfDevices {
            known: Lock::new((0, Vec::new())),
        }
    }

    /// What `find_out` has said about the device, now or before.
    pub(crate) fn get(&self, device: u64, find_out: impl FnOnce() -> T) -> T {
        let now = changes();
        let known = {
            let mut known = self.known.lock();
            if known.0 != now {
                *known = (now, Vec::new());
            }
            known.1.iter().find(|(known, _)| *known == device).copied()
        };
        if let Some((_, known)) = known {
            return known;
        }
        let new = find_out();
        let mut known = self.known.lock();
        // The mounts can have changed while it looked.
        if known.0 == now {
            known.1.push((device, new));
        }
        new
    }
}

/// How often the mounts have changed, or may have, as far as this process has seen. It looks once in a few
/// milliseconds, because it takes longer than that to replace a file system and to put files there. So this costs some
/// nanoseconds.
fn changes() -> u64 {
    static LOOKED: AtomicI64 = AtomicI64::new(i64::MIN);
    static CHANGES: AtomicU64 = AtomicU64::new(0);
    let now = clock::tick();
    if LOOKED.load(Relaxed) != now {
        if have_changed() {
            CHANGES.fetch_add(1, Relaxed);
        }
        LOOKED.store(now, Relaxed);
    }
    CHANGES.load(Relaxed)
}

/// Whether the mounts may have changed since the last call.
#[cfg(target_os = "linux")]
fn have_changed() -> bool {
    use std::os::fd::AsRawFd;
    /// The list of all mounts, and the process that has opened it. The system says there once after each change that
    /// there was one.
    static WATCHED: Lock<Option<(std::fs::File, u32)>> = Lock::new(None);
    let mut watched = WATCHED.lock();
    if let Some((list, owner)) = &*watched
        && *owner == process()
    {
        let mut question = libc::pollfd {
            fd: list.as_raw_fd(),
            events: libc::POLLPRI,
            revents: 0,
        };
        // SAFETY: there is one question, and nobody waits for an answer.
        return unsafe { libc::poll(&mut question, 1, 0) } != 0;
    }
    // If a child process asked with what it has from its parent, only one of the two would hear of each change.
    *watched = std::fs::File::open(LIST).ok().map(|list| (list, process()));
    true
}

/// Other systems do not tell.
#[cfg(not(target_os = "linux"))]
fn have_changed() -> bool {
    true
}

/// The file system of this device.
pub(crate) fn kind(device: u64) -> Kind {
    static KNOWN: OfDevices<Kind> = OfDevices::new();
    if !has_no_disk(device) {
        return Kind::Other;
    }
    // To ask the file system itself would be a round trip where it is a server.
    KNOWN.get(device, || kind_in(&list(), &number(device)))
}

/// Whether the files of this device are on a disk or in the memory of this machine. False if nobody can tell.
pub(crate) fn is_near(device: u64) -> bool {
    static KNOWN: OfDevices<bool> = OfDevices::new();
    KNOWN.get(device, || {
        let number = number(device);
        // The system has a folder for each of its disks. The number alone does not say that there is one, because
        // Lustre makes its number from the name of a server, and it looks like that of a disk.
        cfg!(target_os = "linux")
            && (Path::new("/sys/dev/block").join(&number).exists()
                || names_in(&list(), &number).any(|name| NEAR.contains(&name)))
    })
}

/// The list of all mounts now.
fn list() -> String {
    let list = std::fs::read(LIST).unwrap_or_default();
    String::from_utf8_lossy(&list).into_owned()
}

/// What a file system takes as the time of a change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Times {
    /// Each change after somebody has asked for the time of the last one gets another time.
    Fine,
    /// The clock of the system for such times, which goes on in steps of some milliseconds.
    Steps,
    /// Nobody knows. It could be the clock of another machine or of a program.
    Unknown,
}

/// The same for the file system of this device.
pub(crate) fn times(device: u64) -> Times {
    static KNOWN: OfDevices<Times> = OfDevices::new();
    KNOWN.get(device, || {
        if !cfg!(target_os = "linux") {
            return Times::Unknown;
        }
        let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
        times_in(&list(), &number(device), &release)
    })
}

/// The same for this list of all mounts and this release of Linux.
fn times_in(mounts: &str, number: &str, release: &str) -> Times {
    /// From this version on, some file systems look at a finer clock if they have to.
    const FINER: [u32; 2] = [6, 13];
    let mut parts = release
        .split(|c: char| !c.is_ascii_digit())
        .map(|part| part.parse().unwrap_or(0));
    let version = [parts.next().unwrap_or(0), parts.next().unwrap_or(0)];
    match names_in(mounts, number).next() {
        Some("ext4" | "xfs" | "btrfs" | "tmpfs") if version >= FINER => Times::Fine,
        Some("ext4" | "xfs" | "btrfs" | "tmpfs" | "ext3" | "ext2") => Times::Steps,
        // The files of a container lie on the disk of this machine, and take their times from there. They can be finer,
        // but nobody inside of the container sees on what kind of file system.
        Some("overlay") => Times::Steps,
        _ => Times::Unknown,
    }
}

/// How many bytes the disk of this device takes at once, if the system tells.
#[cfg(target_os = "linux")]
pub(crate) fn at_once(device: u64) -> Option<usize> {
    static KNOWN: OfDevices<Option<usize>> = OfDevices::new();
    KNOWN.get(device, || at_once_in("/sys/dev/block".as_ref(), &number(device)))
}

/// The same for the disk with this number, or with this part, in a folder with one for each of them.
#[cfg(target_os = "linux")]
fn at_once_in(disks: &Path, number: &str) -> Option<usize> {
    let of_disk = |name: &str| {
        // A part of a disk lies in the folder of the disk.
        let queues = [disks.join(number).join("queue"), disks.join(number).join("../queue")];
        let said = queues
            .iter()
            .find_map(|queue| std::fs::read_to_string(queue.join(name)).ok())?;
        said.trim().parse::<usize>().ok()
    };
    // Linux takes the larger one of what the disk can do and of what it brings ahead of somebody who reads.
    Some(of_disk("max_sectors_kb")?.max(of_disk("read_ahead_kb")?) << 10)
}

/// Whether this is the number of no disk. File systems on a disk have its number, and those of programs and memory, and
/// of most servers, have one of their own, whose first part is 0. Other systems do not tell.
fn has_no_disk(device: u64) -> bool {
    #[cfg(target_os = "linux")]
    return libc::major(device as libc::dev_t) == 0;
    #[cfg(not(target_os = "linux"))]
    {
        let _ = device;
        false
    }
}

/// The number of a device, as Linux writes it.
fn number(device: u64) -> String {
    #[cfg(target_os = "linux")]
    let device = {
        let device = device as libc::dev_t;
        format!("{}:{}", libc::major(device), libc::minor(device))
    };
    #[cfg(not(target_os = "linux"))]
    let device = device.to_string();
    device
}

/// The names of the file systems on the device with this number in a list of all mounts. Its lines look like
/// `36 35 0:42 / /mnt/data rw,noatime master:1 - fuse.sshfs name rw`, and paths there have no spaces.
fn names_in<'a>(mounts: &'a str, number: &'a str) -> impl Iterator<Item = &'a str> {
    let lines = mounts
        .lines()
        .filter(move |line| line.split(' ').nth(2) == Some(number));
    lines.filter_map(|line| line.split_once(" - ")?.1.split(' ').next())
}

/// The kind of the file system with this number in the list.
fn kind_in(mounts: &str, number: &str) -> Kind {
    let kind = names_in(mounts, number).find_map(|name| match name {
        "ceph" => Some(Kind::Ceph),
        _ if LOCAL.contains(&name) => None,
        _ => (name == "fuse" || name.starts_with("fuse.")).then_some(Kind::Program),
    });
    kind.unwrap_or(Kind::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn a_disk_says_how_many_bytes_it_takes_at_once() {
        use std::fs::{create_dir_all, remove_dir_all, write};
        let system = std::env::temp_dir().join(format!("bolide-disks-{}", std::process::id()));
        let disks = system.join("dev/block");
        create_dir_all(&disks).unwrap();
        for (name, number, most, ahead) in [("sda", "8:0", "128\n", "64\n"), ("sdb", "8:16", "1280\n", "8192\n")] {
            let queue = system.join(name).join("queue");
            create_dir_all(&queue).unwrap();
            write(queue.join("max_sectors_kb"), most).unwrap();
            write(queue.join("read_ahead_kb"), ahead).unwrap();
            std::os::unix::fs::symlink(system.join(name), disks.join(number)).unwrap();
        }
        create_dir_all(system.join("sda/sda1")).unwrap();
        std::os::unix::fs::symlink(system.join("sda/sda1"), disks.join("8:1")).unwrap();
        let known = ["8:0", "8:1", "8:16", "0:21"].map(|number| at_once_in(&disks, number));
        assert_eq!(known, [Some(128 << 10), Some(128 << 10), Some(8 << 20), None]);
        remove_dir_all(system).unwrap();
    }

    #[test]
    fn file_systems_are_found_in_the_list_of_mounts() {
        let mounts = "\
            22 29 0:21 / /proc rw,relatime - proc proc rw\n\
            24 29 0:6 / /dev rw,relatime shared:2 master:1 - devtmpfs devtmpfs rw,size=8225776k\n\
            61 29 0:42 / /mnt/some\\040files rw,nosuid,nodev - fuse.rclone name:/a\\040folder rw,user_id=0\n\
            62 29 0:43 /part /home rw,relatime shared:9 - fuse name rw\n\
            63 29 0:4 / /arc rw,noatime - ceph 10.0.0.1:/ rw,name=user\n\
            64 29 0:44 / / rw,relatime - fuse.fuse-overlayfs fuse-overlayfs rw\n\
            65 29 8:1 / /usb rw,relatime - fuseblk /dev/sda1 rw\n\
            a line that ends early 0:45\n\
            66 29 0:46 / /no/kind rw";
        for number in ["0:42", "0:43"] {
            assert_eq!(kind_in(mounts, number), Kind::Program, "{number}");
        }
        assert_eq!(kind_in(mounts, "0:4"), Kind::Ceph);
        for number in ["0:21", "0:6", "0:44", "8:1", "0:45", "0:46", "0:47", ""] {
            assert_eq!(kind_in(mounts, number), Kind::Other, "{number}");
        }
    }

    #[test]
    fn some_file_systems_have_finer_times() {
        let mounts = "\
            22 29 8:1 / / rw,relatime - ext4 /dev/sda1 rw\n\
            23 29 0:21 / /dev/shm rw - tmpfs tmpfs rw\n\
            24 29 8:2 / /old rw - ext2 /dev/sda2 rw\n\
            25 29 0:42 / /far rw - nfs4 server:/ rw\n\
            26 29 0:44 / /inside rw - overlay overlay rw,lowerdir=/a:/b,upperdir=/c,workdir=/d";
        for (number, old, new) in [
            ("8:1", Times::Steps, Times::Fine),
            ("0:21", Times::Steps, Times::Fine),
            ("8:2", Times::Steps, Times::Steps),
            ("0:44", Times::Steps, Times::Steps),
            ("0:42", Times::Unknown, Times::Unknown),
            ("0:43", Times::Unknown, Times::Unknown),
        ] {
            for release in ["5.14.0-741.el9.x86_64", "6.12.9", "6.9-rc1"] {
                assert_eq!(times_in(mounts, number, release), old, "{number} {release}");
            }
            for release in ["6.13.0-1-generic", "6.13", "6.18.44-fc-v5796", "7.0-rc1"] {
                assert_eq!(times_in(mounts, number, release), new, "{number} {release}");
            }
        }
        assert_eq!(times_in(mounts, "8:1", ""), Times::Steps);
    }

    /// Somebody who may do this works in a child process, whose mounts nobody else sees.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_number_of_a_device_can_mean_another_file_system_later() {
        use crate::lock::tests::holds_in_a_child;
        use std::os::unix::fs::MetadataExt;
        let place = std::env::temp_dir().join(format!("bolide-mounts-{}", std::process::id()));
        std::fs::create_dir_all(&place).unwrap();
        let name = std::ffi::CString::new(place.to_str().unwrap()).unwrap();
        let mount = |kind: &std::ffi::CStr| {
            let nothing = std::ptr::null();
            // SAFETY: the names end with a 0, and the call has no other conditions.
            let done = unsafe { libc::mount(kind.as_ptr(), name.as_ptr(), kind.as_ptr(), 0, nothing) };
            (done == 0).then(|| place.metadata().unwrap().dev())
        };
        let is_right = || {
            let root = c"/".as_ptr();
            // SAFETY: as above.
            let is_alone = unsafe {
                libc::unshare(libc::CLONE_NEWNS) == 0
                    && libc::mount(root, root, root, libc::MS_REC | libc::MS_PRIVATE, std::ptr::null()) == 0
            };
            let Some(first) = is_alone.then(|| mount(c"tmpfs")).flatten() else {
                return true; // this process may not do it
            };
            let before = times(first);
            // SAFETY: as above.
            assert_eq!(unsafe { libc::umount(name.as_ptr()) }, 0);
            let second = mount(c"ramfs").unwrap();
            // Files get there later than this.
            std::thread::sleep(std::time::Duration::from_millis(20));
            before != Times::Unknown && times(second) == Times::Unknown
        };
        assert!(holds_in_a_child(is_right));
        std::fs::remove_dir_all(place).unwrap();
    }

    #[test]
    fn no_program_brings_the_folder_for_temporary_files() {
        let folder = crate::Version::at(&std::env::temp_dir()).unwrap();
        assert_ne!(kind(folder.device), Kind::Program);
        assert_eq!(kind(0x801), Kind::Other);
    }
}
