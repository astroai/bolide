//! Who may read and write a file, and what somebody has noted about it. A file that takes the place of another one has
//! all of that from it, as if somebody had written other bytes into the old one.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

/// Let a file that is about to be made be for nobody but its owner.
pub(crate) fn only_mine(options: &mut OpenOptions) {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(options, 0o600);
    #[cfg(not(unix))]
    let _ = options;
}

/// Whether somebody may have said since `then` who can do what with a file, or whether it is another one.
pub(crate) fn has_changed(then: &fs::Metadata, now: &fs::Metadata) -> bool {
    #[cfg(unix)]
    let about = |file: &fs::Metadata| {
        use std::os::unix::fs::MetadataExt;
        // The time alone does not tell of two changes within one step of the clock.
        let who = (file.uid(), file.gid(), file.mode());
        (file.dev(), file.ino(), file.ctime(), file.ctime_nsec(), who)
    };
    #[cfg(not(unix))]
    let about = fs::Metadata::permissions;
    about(then) != about(now)
}

/// Give a new file the owner, the notes, the access list and the permissions of the one at `path`, which is `old`. The
/// system may refuse the first three.
pub(crate) fn take_over(file: &File, path: &Path, old: &fs::Metadata) -> io::Result<()> {
    #[cfg(unix)]
    take_owner(file, old)?;
    // Before the permissions, because a list changes some of them, and only somebody who may write can make a note.
    #[cfg(target_os = "linux")]
    attributes::copy(path, file);
    #[cfg(not(target_os = "linux"))]
    let _ = path;
    if file.metadata()?.permissions() != old.permissions() {
        file.set_permissions(old.permissions())?;
    }
    Ok(())
}

/// Let a file belong to whom another one belongs, as far as the system allows that.
#[cfg(unix)]
fn take_owner(file: &File, old: &fs::Metadata) -> io::Result<()> {
    use std::os::unix::fs::{MetadataExt, fchown};
    let new = file.metadata()?;
    if (new.uid(), new.gid()) != (old.uid(), old.gid()) && fchown(file, Some(old.uid()), Some(old.gid())).is_err() {
        // Only root can give a file to somebody else, but everybody can choose among the own groups.
        let _ = fchown(file, None, Some(old.gid()));
    }
    Ok(())
}

/// What Linux keeps with a file under a name.
#[cfg(target_os = "linux")]
mod attributes {
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    /// Who else may do what with the file. A new file can have such a list from its folder.
    pub const LIST: &CStr = c"system.posix_acl_access";
    /// The same on a server that speaks the fourth version of NFS.
    const LIST_OF_SERVER: &CStr = c"system.nfs4_acl";
    /// The names of what everybody may note begin with this. The others are for the system.
    const NOTES: &[u8] = b"user.";

    /// Give a new file the notes and the access list of another one, and no list if that has none.
    pub fn copy(from: &Path, to: &File) {
        let Ok(from) = CString::new(from.as_os_str().as_bytes()) else {
            return;
        };
        // SAFETY: the name has an end, and the system writes no more than this into the room.
        let names = answer(|room| unsafe { libc::llistxattr(from.as_ptr(), room.as_mut_ptr().cast(), room.len()) });
        let names = names.unwrap_or_default();
        let names = names.split_inclusive(|&byte| byte == 0);
        let names: Vec<&CStr> = names.filter_map(|name| CStr::from_bytes_with_nul(name).ok()).collect();
        let notes = names.iter().filter(|name| name.to_bytes().starts_with(NOTES));
        // The file may be one that nobody can write to when it has its list.
        let lists = names.iter().filter(|&&name| name == LIST || name == LIST_OF_SERVER);
        for name in notes.chain(lists) {
            // SAFETY: both names have an end, and the system writes no more than this into the room.
            let value = answer(|room| unsafe {
                libc::lgetxattr(from.as_ptr(), name.as_ptr(), room.as_mut_ptr().cast(), room.len())
            });
            if let Some(value) = value {
                // SAFETY: the file is open, the name has an end, and the system only reads the value.
                unsafe { libc::fsetxattr(to.as_raw_fd(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
            }
        }
        if !names.contains(&LIST) && has(to, LIST) {
            // SAFETY: the file is open, and the name has an end.
            unsafe { libc::fremovexattr(to.as_raw_fd(), LIST.as_ptr()) };
        }
    }

    fn has(file: &File, name: &CStr) -> bool {
        // SAFETY: the file is open, the name has an end, and without room the system only tells how much there is.
        unsafe { libc::fgetxattr(file.as_raw_fd(), name.as_ptr(), ptr::null_mut(), 0) >= 0 }
    }

    /// What the system writes into the room that it gets, or None if there is nothing.
    fn answer(ask: impl Fn(&mut [u8]) -> isize) -> Option<Vec<u8>> {
        /// Enough for almost everybody.
        const USUAL: usize = 256;
        /// Linux allows no longer list of names, and no longer value.
        const MOST: usize = 1 << 16;
        for room in [USUAL, MOST] {
            let mut room = vec![0; room];
            if let Ok(length) = usize::try_from(ask(&mut room)) {
                room.truncate(length);
                return Some(room);
            }
            if io::Error::last_os_error().raw_os_error() != Some(libc::ERANGE) {
                break;
            }
        }
        None
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::PathBuf;

    use super::attributes::LIST;
    use super::*;
    use crate::publish::{Draft, publish};

    /// What new files in a folder get.
    const LIST_FOR_NEW: &CStr = c"system.posix_acl_default";
    const NOTES: [&CStr; 2] = [c"user.note", c"user.long"];

    /// A list for the owner, somebody else, the group, and all others. Each of them may read (4) and write (2).
    fn list([owner, friend, group, others]: [u16; 4]) -> Vec<u8> {
        let nobody = u32::MAX;
        let entries = [
            (1, owner, nobody),
            (2, friend, 12345),
            (4, group, nobody),
            (16, friend | group, nobody),
            (32, others, nobody),
        ];
        let entries = entries.map(|(kind, may, who): (u16, u16, u32)| {
            [&kind.to_le_bytes()[..], &may.to_le_bytes(), &who.to_le_bytes()].concat()
        });
        [&2u32.to_le_bytes()[..], &entries.concat()].concat()
    }

    fn set(path: &Path, name: &CStr, value: &[u8]) -> bool {
        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: both names have an end, and the system only reads the value.
        unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) == 0 }
    }

    fn get(path: &Path, name: &CStr) -> Option<Vec<u8>> {
        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        let mut room = vec![0; 1 << 16];
        // SAFETY: both names have an end, and the system writes no more than this into the room.
        let length = unsafe { libc::getxattr(path.as_ptr(), name.as_ptr(), room.as_mut_ptr().cast(), room.len()) };
        room.truncate(usize::try_from(length).ok()?);
        Some(room)
    }

    /// Who can do what with a file, and what is noted about it.
    fn about(path: &Path) -> (u32, u32, u32, Vec<Option<Vec<u8>>>) {
        let file = fs::metadata(path).unwrap();
        let named = [LIST, NOTES[0], NOTES[1]].map(|name| get(path, name));
        (file.mode(), file.uid(), file.gid(), named.into())
    }

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let folder = std::env::temp_dir().join(format!("bolide-access-{}-{name}", std::process::id()));
            fs::create_dir(&folder).unwrap();
            Folder(folder)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    type Way = fn(&Path) -> io::Result<()>;

    /// All ways to put a file in the place of another one.
    const WAYS: [(&str, Way); 3] = [
        ("draft", |path| {
            let (draft, file) = Draft::new(path, true, ".tmp")?;
            // Nobody else could open it before.
            assert_eq!(about(draft.path()), about(path));
            fill(draft, file)
        }),
        ("once", |path| {
            let (draft, file) = Draft::at_once(path, true, ".tmp")?;
            fill(draft, file)
        }),
        ("path", |path| {
            let new = path.with_extension("new");
            fs::write(&new, "new")?;
            publish(&new, path, true, false)
        }),
    ];

    fn fill(mut draft: Draft, file: File) -> io::Result<()> {
        draft.fill(&file, b"new")?;
        draft.publish(file, false)
    }

    fn remove(path: &Path, name: &CStr) {
        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: both names have an end.
        unsafe { libc::removexattr(path.as_ptr(), name.as_ptr()) };
    }

    #[test]
    fn a_file_in_the_place_of_another_one_is_for_the_same_people() {
        let folder = Folder::new("same");
        let from_folder = list([6, 6, 6, 4]);
        // The owner can write to the first of these, and only read the other one.
        let own = [list([6, 4, 0, 0]), list([4, 6, 4, 0])];
        let long = vec![b'x'; 2000];
        // Not every file system has lists and notes.
        let has_lists = set(&folder.0, LIST_FOR_NEW, &from_folder);
        remove(&folder.0, LIST_FOR_NEW);
        for (way, write) in WAYS {
            for is_shared in [false, true] {
                let folder = folder.0.join(format!("{way}-{is_shared}"));
                fs::create_dir(&folder).unwrap();
                if is_shared {
                    set(&folder, LIST_FOR_NEW, &from_folder);
                }
                let path = folder.join("a");
                let check = |notes: usize, change: &dyn Fn()| {
                    fs::write(&path, "old").unwrap();
                    for (name, value) in NOTES.iter().zip([b"mine", &long[..]]).take(notes) {
                        set(&path, name, value);
                    }
                    change();
                    let old = about(&path);
                    write(&path).unwrap();
                    assert_eq!(about(&path), old, "{way} {is_shared} {notes}");
                    assert_eq!(fs::read(&path).unwrap(), b"new");
                    fs::remove_file(&path).unwrap();
                };
                let allow = |mode| fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
                for notes in 0..=2 {
                    check(notes, &|| ());
                    own.iter()
                        .for_each(|own| check(notes, &|| assert_eq!(set(&path, LIST, own), has_lists)));
                    for mode in [0o666, 0o640, 0o600, 0o444] {
                        check(notes, &|| allow(mode));
                        check(notes, &|| {
                            remove(&path, LIST);
                            allow(mode);
                        });
                    }
                }
            }
        }
    }

    /// A stream can take hours, and all of that can change meanwhile.
    #[test]
    fn what_changes_while_a_file_is_written_counts() {
        let folder = Folder::new("later");
        let path = folder.0.join("a");
        let allow = |mode| fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        let changes: [&dyn Fn(); 4] = [
            &|| allow(0o600),
            &|| {
                set(&path, LIST, &list([6, 4, 0, 0]));
                set(&path, NOTES[0], b"later");
            },
            // Another file has the name now.
            &|| {
                fs::remove_file(&path).unwrap();
                fs::write(&path, "other").unwrap();
                allow(0o604);
            },
            &|| (),
        ];
        for has_old in [true, false] {
            for change in changes {
                if has_old {
                    fs::write(&path, "old").unwrap();
                    allow(0o644);
                }
                let (draft, file) = Draft::new(&path, true, ".tmp").unwrap();
                if !has_old {
                    fs::write(&path, "old").unwrap();
                    allow(0o640);
                }
                change();
                let old = about(&path);
                fill(draft, file).unwrap();
                assert_eq!(about(&path), old);
                assert_eq!(fs::read(&path).unwrap(), b"new");
                fs::remove_file(&path).unwrap();
            }
        }
        // Whoever removes the file has not said that others may read the new one.
        fs::write(&path, "old").unwrap();
        allow(0o600);
        let (draft, file) = Draft::new(&path, true, ".tmp").unwrap();
        fs::remove_file(&path).unwrap();
        fill(draft, file).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
    }
}
