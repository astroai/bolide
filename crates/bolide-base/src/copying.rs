//! Parts of files that go to other files as they are.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;

use crate::{direct, file};

/// Bytes that are copied at once where the system does not do it.
const PIECE: usize = 256 << 10;

/// Copy a range of one file to another place in another file, which has nothing there yet, on up to `threads` threads.
///
/// If the file system knows how, the files share the blocks on the disk. What comes from the other end of a network or
/// goes there is left to the system, because a server can do that alone. Everything else is written as
/// [other new bytes](direct::write_new) are.
pub fn copy(from: &File, range: Range<u64>, to: &File, at: u64, threads: usize) -> io::Result<()> {
    if file::is_far(&from.metadata()?) || file::is_far(&to.metadata()?) {
        return copy_by_system(from, range, to, at);
    }
    let shared = share(from, &range, to, at).unwrap_or(range.start..range.start);
    for part in [range.start..shared.start, shared.end..range.end] {
        direct::write_new_from(to, at + (part.start - range.start), from, part, threads)?;
    }
    Ok(())
}

/// Let both files have the same blocks on the disk, and return the part of this range for which they do. That is None if
/// the file system cannot do that, or if the blocks of the other file would have to begin at other bytes.
#[cfg(target_os = "linux")]
fn share(from: &File, range: &Range<u64>, to: &File, at: u64) -> Option<Range<u64>> {
    use std::os::fd::AsRawFd;
    /// A file system with larger blocks refuses, and so do those that cannot share any.
    const BLOCK: u64 = 4096;
    /// To copy less takes no longer, and leaves the files in fewer parts.
    const LEAST: u64 = 1 << 20;
    let shared = range.start.checked_next_multiple_of(BLOCK)?..range.end / BLOCK * BLOCK;
    if range.start % BLOCK != at % BLOCK || shared.end.saturating_sub(shared.start) < LEAST {
        return None;
    }
    let request = libc::file_clone_range {
        src_fd: from.as_raw_fd().into(),
        src_offset: shared.start,
        src_length: shared.end - shared.start,
        dest_offset: at + (shared.start - range.start),
    };
    // SAFETY: both files are open, and the system only reads the request.
    let done = unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONERANGE, &request) };
    (done == 0).then_some(shared)
}

#[cfg(not(target_os = "linux"))]
fn share(_: &File, _: &Range<u64>, _: &File, _: u64) -> Option<Range<u64>> {
    None
}

/// The same where the bytes do not pass through this program, as far as the system can do that.
fn copy_by_system(from: &File, mut range: Range<u64>, to: &File, mut at: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    while !range.is_empty() {
        use std::os::fd::AsRawFd;
        let (Ok(mut start), Ok(mut place)) = (i64::try_from(range.start), i64::try_from(at)) else {
            break;
        };
        let count = usize::try_from(range.end - range.start).unwrap_or(usize::MAX);
        // SAFETY: both files are open, and the two numbers stay until the call returns.
        let done = unsafe { libc::copy_file_range(from.as_raw_fd(), &mut start, to.as_raw_fd(), &mut place, count, 0) };
        // The other way knows what the error is, or that the file has ended.
        let Some(done) = u64::try_from(done).ok().filter(|&done| done > 0) else {
            break;
        };
        range.start += done;
        at += done;
    }
    let length = |range: &Range<u64>| range.end.saturating_sub(range.start).min(PIECE as u64) as usize;
    let mut room = vec![0; length(&range)];
    while !range.is_empty() {
        let piece = &mut room[..length(&range)];
        from.read_exact_at(piece, range.start)?;
        to.write_all_at(piece, at)?;
        range.start += piece.len() as u64;
        at += piece.len() as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_goes_to_another_place() {
        let folder = std::env::temp_dir();
        let name = |name: &str| folder.join(format!("bolide-copying-{}-{name}", std::process::id()));
        let bytes: Vec<u8> = (0..=250).cycle().take(9_000_000).collect();
        let (path, other) = (name("from"), name("to"));
        std::fs::write(&path, &bytes).unwrap();
        let from = File::open(&path).unwrap();
        let open = || File::options().read(true).write(true).open(&other).unwrap();
        type Copy = fn(&File, Range<u64>, &File, u64) -> io::Result<()>;
        let ways: [Copy; 2] = [|from, range, to, at| copy(from, range, to, at, 2), copy_by_system];
        for way in ways {
            // Few bytes, and many. In the second range, the blocks lie in the same way in both files.
            for range in [1000..699_000, 4101..8_999_990, 0..9_000_000, 3..8_500_000] {
                std::fs::write(&other, b"start").unwrap();
                way(&from, range.clone(), &open(), 5).unwrap();
                way(&from, 7..7, &open(), 0).unwrap();
                let copied = std::fs::read(&other).unwrap();
                let wanted = &bytes[range.start as usize..range.end as usize];
                assert!(copied.starts_with(b"start") && &copied[5..] == wanted, "{range:?}");
            }
            for end in [9_000_001, 30_000_000] {
                let error = way(&from, 0..end, &open(), 0).unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            }
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(other).unwrap();
    }

    /// Where the file system can do it, both files have the same blocks. Here it says that it cannot, or the bytes are right.
    #[cfg(target_os = "linux")]
    #[test]
    fn whole_blocks_are_shared_only_where_they_fit() {
        let path = std::env::temp_dir().join(format!("bolide-sharing-{}", std::process::id()));
        std::fs::write(&path, vec![7; 5_000_000]).unwrap();
        let (from, to) = (
            File::open(&path).unwrap(),
            File::options().write(true).open(&path).unwrap(),
        );
        assert_eq!(share(&from, &(0..5_000_000), &to, 5_000_001), None);
        assert_eq!(share(&from, &(4096..900_000), &to, 8_192_000), None);
        let shared = share(&from, &(4000..4_999_000), &to, 8_192_000 - 96);
        assert!(shared.is_none_or(|shared| shared == (4096..4_997_120)));
        std::fs::remove_file(path).unwrap();
    }
}
