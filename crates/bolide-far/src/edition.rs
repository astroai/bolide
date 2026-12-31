//! What a server says about the version of a file.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use bolide_base::lock::Lock;
use bolide_base::{Error, Result, steady};

/// Which version of a file an answer is from, as far as the server says that with each answer. Whoever reads a file in
/// parts can so notice that somebody has replaced it in between, and it takes no question of its own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Edition {
    /// How many bytes all of the file has.
    pub size: Option<u64>,
    /// A name for these bytes that no other version has: the `ETag` of HTTP and S3.
    pub tag: Option<String>,
    /// When the file was changed last, in the words of the server.
    pub time: Option<String>,
}

impl Edition {
    /// Whether these are two versions of a file. If the server does not say enough to know that, they are not.
    ///
    /// Several machines can stand behind one address, and some web servers make another tag on each of them for the
    /// same file. The time of the file is the same there, and so is its size.
    pub fn is_other(&self, other: &Edition) -> bool {
        fn differ<T: PartialEq>(one: &Option<T>, other: &Option<T>) -> Option<bool> {
            one.as_ref().zip(other.as_ref()).map(|(one, other)| one != other)
        }
        let time = differ(&self.time, &other.time);
        differ(&self.size, &other.size) == Some(true)
            || match differ(&self.tag, &other.tag) {
                Some(is_other) => is_other && time != Some(false),
                None => time == Some(true),
            }
    }
}

/// The version of which somebody reads all parts.
pub struct Pinned {
    edition: Lock<Edition>,
    /// Whether the server has another one now.
    is_gone: AtomicBool,
}

impl Pinned {
    pub fn new(edition: Edition) -> Pinned {
        Pinned {
            edition: Lock::new(edition),
            is_gone: AtomicBool::new(false),
        }
    }

    /// What is known about it.
    pub fn edition(&self) -> Edition {
        self.edition.lock().clone()
    }

    /// Whether an answer is from this version. What nobody knew about it before is what this answer says.
    pub fn check(&self, answer: &Edition) -> Result<()> {
        let mut edition = self.edition.lock();
        if edition.is_other(answer) {
            self.is_gone.store(true, Relaxed);
            return self.check_whether_it_is_there();
        }
        edition.size = edition.size.or(answer.size);
        if edition.tag.is_none() && edition.time.is_none() {
            (edition.tag, edition.time) = (answer.tag.clone(), answer.time.clone());
        }
        Ok(())
    }

    /// Nobody has to ask for more of a version that the server does not have any more.
    pub fn check_whether_it_is_there(&self) -> Result<()> {
        if !self.is_gone.load(Relaxed) {
            return Ok(());
        }
        // Whoever opens the file within `steady` gets the new version.
        steady::note();
        let text = "somebody has replaced this file on the server since it was opened. Open it again";
        Err(Error::File(text.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_said_of_two_versions() {
        let edition = |size: u64, tag: &str, time: &str| {
            let text = |text: &str| Some(text.to_string()).filter(|text| !text.is_empty());
            Edition {
                size: Some(size).filter(|&size| size > 0),
                tag: text(tag),
                time: text(time),
            }
        };
        let first = edition(5, "a", "Monday");
        for (other, is_other) in [
            (edition(5, "a", "Monday"), false),
            (edition(6, "a", "Monday"), true),
            (edition(5, "b", "Tuesday"), true),
            // Another machine, or the same bytes once more.
            (edition(5, "b", "Monday"), false),
            (edition(5, "a", "Tuesday"), false),
            // Without a time, the tag has to say it, and without a tag, the time.
            (edition(5, "b", ""), true),
            (edition(5, "", "Tuesday"), true),
            (edition(0, "", "Monday"), false),
            (edition(0, "", ""), false),
        ] {
            assert_eq!(first.is_other(&other), is_other, "{other:?}");
            assert_eq!(other.is_other(&first), is_other, "{other:?}");
        }
    }
}
