//! What a change to a file needs before the first of its old bytes becomes another one.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;

/// To write so few zeros takes less time than to ask the file system for room.
const FEW: u64 = 16 << 10;
/// So many zeros are written at once.
const PIECE: u64 = 1 << 20;

/// Take room on the disk for these bytes, which begin where a file ends. They are zero from then on. Unless there is
/// room for all of them, the file ends where it did.
pub fn take_room(file: &File, range: Range<u64>) -> io::Result<()> {
    let done = if range.end.saturating_sub(range.start) < FEW {
        write_zeros(file, range.clone())
    } else {
        ask_for_room(file, range.clone())
    };
    if done.is_err() {
        let _ = file.set_len(range.start);
    }
    done
}

#[cfg(target_os = "linux")]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let number = |bytes: u64| libc::off_t::try_from(bytes).map_err(|_| io::ErrorKind::FileTooLarge);
    let (at, length) = (number(range.start)?, number(range.end - range.start)?);
    // SAFETY: this only changes the file.
    if unsafe { libc::fallocate(file.as_raw_fd(), 0, at, length) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ENOSPC | libc::EDQUOT | libc::EFBIG) => Err(error),
        // The file system does not know this call, or a signal came in between.
        _ => write_zeros(file, range),
    }
}

#[cfg(not(target_os = "linux"))]
fn ask_for_room(file: &File, range: Range<u64>) -> io::Result<()> {
    write_zeros(file, range)
}

fn write_zeros(file: &File, range: Range<u64>) -> io::Result<()> {
    let zeros = vec![0; range.end.saturating_sub(range.start).min(PIECE) as usize];
    for at in range.clone().step_by(PIECE as usize) {
        file.write_all_at(&zeros[..(range.end - at).min(PIECE) as usize], at)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_is_zero_and_nothing_stays_of_too_little() {
        let path = std::env::temp_dir().join(format!("bolide-changing-room-{}", std::process::id()));
        for asks in [true, false] {
            std::fs::write(&path, b"old").unwrap();
            let file = File::options().read(true).write(true).open(&path).unwrap();
            for end in [3, 100, 5 * FEW, 5 * FEW + 2 * PIECE + 1] {
                let range = file.metadata().unwrap().len()..end;
                let done = if asks {
                    take_room(&file, range)
                } else {
                    write_zeros(&file, range)
                };
                done.unwrap();
                let bytes = std::fs::read(&path).unwrap();
                assert!(bytes.len() as u64 == end && bytes.starts_with(b"old"));
                assert!(bytes[3..].iter().all(|&byte| byte == 0));
            }
        }
        // No file can be as long as that.
        let file = File::options().write(true).open(&path).unwrap();
        let size = file.metadata().unwrap().len();
        assert!(take_room(&file, size..u64::MAX).is_err());
        assert!(take_room(&file, size..i64::MAX as u64).is_err());
        assert_eq!(file.metadata().unwrap().len(), size);
        std::fs::remove_file(path).unwrap();
    }
}
