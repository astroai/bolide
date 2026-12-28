//! One answer that is on its way, for all who want it.
#![expect(
    clippy::disallowed_types,
    reason = "a child process does not touch what its parent has asked for"
)]

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use bolide_base::array::Shared;
use bolide_base::lock::process;
use bolide_base::{Error, Result};

use crate::{Answer, Part};

pub struct Coming {
    /// What the question was about.
    part: Part,
    answer: Mutex<Option<Box<dyn Answer>>>,
    bytes: OnceLock<Result<Option<Shared>>>,
    /// Nobody brings a child process the answers to questions of its parent.
    process: u32,
}

impl Coming {
    pub fn new(part: Part, answer: Box<dyn Answer>) -> Coming {
        Coming {
            part,
            answer: Mutex::new(Some(answer)),
            bytes: OnceLock::new(),
            process: process(),
        }
    }

    /// The answer to a question about no bytes.
    pub fn nothing() -> Coming {
        Coming {
            part: Part::Between(0, 0),
            answer: Mutex::default(),
            bytes: OnceLock::from(Ok(Some(Arc::new([]) as Shared))),
            process: process(),
        }
    }

    /// Whether the bytes are here, or on their way to this process.
    pub fn is_of_use(&self) -> bool {
        self.bytes.get().is_some() || self.process == process()
    }

    /// Wait for the bytes, or take them if they are here. There are none if there is no such file.
    pub fn wait(&self) -> Result<Option<Shared>> {
        if !self.is_of_use() {
            let text = "another process has asked for this, and only that one gets an answer";
            return Err(Error::Internal(text.into()));
        }
        let wait = || {
            let answer = self.answer.lock().unwrap_or_else(PoisonError::into_inner).take();
            let bytes = answer
                .ok_or_else(|| Error::Internal("an answer got lost".into()))?
                .wait()?;
            if let Some(bytes) = &bytes {
                self.check((**bytes).as_ref().len() as u64)?;
            }
            Ok(bytes)
        };
        self.bytes.get_or_init(wait).clone()
    }

    /// Whether this can be the answer. A server that does not know parts sends the whole file, whose bytes at the same
    /// places are others.
    fn check(&self, size: u64) -> Result<()> {
        let should_be = match self.part {
            Part::Whole(most) if size <= most => return Ok(()),
            Part::Whole(most) => {
                let text = format!("this file is damaged: it has more than {most} bytes");
                return Err(Error::File(text));
            }
            Part::Last(count) => count,
            Part::Between(start, end) => end.saturating_sub(start),
        };
        if size != should_be {
            let text = format!("the server has sent {size} bytes, and not the {should_be} that somebody asked for");
            return Err(Error::File(text));
        }
        Ok(())
    }
}
