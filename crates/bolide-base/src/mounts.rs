//! Which files come from a program. With FUSE, a program is the file system, and most of those on clusters and in clouds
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

/// Whether a program that may be far away from its bytes is the file system of this device.
pub(crate) fn is_program(device: u64) -> bool {
    static KNOWN: Lock<Vec<(u64, bool)>> = Lock::new(Vec::new());
    let Some(number) = number_without_disk(device) else {
        return false;
    };
    let known = KNOWN.lock().iter().find(|(known, _)| *known == device).copied();
    if let Some((_, is_program)) = known {
        return is_program;
    }
    // Once for each device. To ask the file system itself would be a round trip where it is a server.
    let mounts = std::fs::read("/proc/self/mountinfo").unwrap_or_default();
    let is_program = is_program_in(&String::from_utf8_lossy(&mounts), &number);
    KNOWN.lock().push((device, is_program));
    is_program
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

/// The same for the device with this number in a list of all mounts. Its lines look like
/// `36 35 0:42 / /mnt/data rw,noatime master:1 - fuse.sshfs name rw`, and paths there have no spaces.
fn is_program_in(mounts: &str, number: &str) -> bool {
    let mut lines = mounts
        .lines()
        .filter(|line| line.split(' ').nth(2) == Some(number))
        .filter_map(|line| line.split_once(" - ")?.1.split(' ').next());
    lines.any(|kind| (kind == "fuse" || kind.starts_with("fuse.")) && !LOCAL.contains(&kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_are_found_in_the_list_of_mounts() {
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
            assert!(is_program_in(mounts, number), "{number}");
        }
        for number in ["0:21", "0:6", "0:4", "0:44", "8:1", "0:45", "0:46", "0:47", ""] {
            assert!(!is_program_in(mounts, number), "{number}");
        }
    }

    #[test]
    fn no_program_brings_the_folder_for_temporary_files() {
        use std::os::unix::fs::MetadataExt;
        let device = std::env::temp_dir().metadata().unwrap().dev();
        assert_eq!(is_program(device), is_program(device));
        assert!(!is_program(0x801));
    }
}
