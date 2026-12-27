//! What brings the bytes of a file. With FUSE, a program is the file system, and most of those on clusters and in clouds
//! bring the bytes through a network, although nothing about their files says so.

use crate::lock::Lock;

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

/// File systems that need something else than others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    /// A program that may be far away from its bytes.
    Program,
    /// Servers that keep every file in objects of 4 MB, and answer each request for one of them.
    Ceph,
    Other,
}

/// The file system of this device.
pub(crate) fn kind(device: u64) -> Kind {
    static KNOWN: Lock<Vec<(u64, Kind)>> = Lock::new(Vec::new());
    let Some(number) = number_without_disk(device) else {
        return Kind::Other;
    };
    let known = KNOWN.lock().iter().find(|(known, _)| *known == device).copied();
    if let Some((_, kind)) = known {
        return kind;
    }
    // Once for each device. To ask the file system itself would be a round trip where it is a server.
    let mounts = std::fs::read("/proc/self/mountinfo").unwrap_or_default();
    let kind = kind_in(&String::from_utf8_lossy(&mounts), &number);
    KNOWN.lock().push((device, kind));
    kind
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
    static KNOWN: Lock<Vec<(u64, Times)>> = Lock::new(Vec::new());
    let known = KNOWN.lock().iter().find(|(known, _)| *known == device).copied();
    if let Some((_, times)) = known {
        return times;
    }
    #[cfg(target_os = "linux")]
    let times = {
        let number = format!("{}:{}", libc::major(device), libc::minor(device));
        let mounts = std::fs::read("/proc/self/mountinfo").unwrap_or_default();
        let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
        times_in(&String::from_utf8_lossy(&mounts), &number, &release)
    };
    #[cfg(not(target_os = "linux"))]
    let times = Times::Unknown;
    KNOWN.lock().push((device, times));
    times
}

/// The same for this list of all mounts and this release of Linux.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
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
        _ => Times::Unknown,
    }
}

/// The number of a device that is no disk, as Linux writes it. File systems on a disk have its number, and those of
/// programs, servers and memory have one of their own, whose first part is 0.
fn number_without_disk(device: u64) -> Option<String> {
    #[cfg(target_os = "linux")]
    if libc::major(device) == 0 {
        return Some(format!("0:{}", libc::minor(device)));
    }
    let _ = device;
    None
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
            25 29 0:42 / /far rw - nfs4 server:/ rw";
        for (number, old, new) in [
            ("8:1", Times::Steps, Times::Fine),
            ("0:21", Times::Steps, Times::Fine),
            ("8:2", Times::Steps, Times::Steps),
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

    #[test]
    fn no_program_brings_the_folder_for_temporary_files() {
        use std::os::unix::fs::MetadataExt;
        let device = std::env::temp_dir().metadata().unwrap().dev();
        assert_ne!(kind(device), Kind::Program);
        assert_eq!(kind(0x801), Kind::Other);
    }
}
