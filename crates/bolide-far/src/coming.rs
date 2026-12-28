//! One answer that is on its way, for all who want it.
#![expect(
    clippy::disallowed_types,
    reason = "a child process does not touch what its parent has asked for"
)]

use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use bolide_base::array::Shared;
use bolide_base::lock::process;
use bolide_base::{Error, Result};

use crate::{Answer, Part};

/// The answer to a question, or why nobody could ask it.
type Sent = Result<Box<dyn Answer>>;

pub struct Coming {
    /// What the question is about.
    part: Part,
    /// Nothing before the store has sent the question, and nothing any more once somebody waits for the bytes.
    answer: OnceLock<Mutex<Option<Sent>>>,
    bytes: OnceLock<Result<Option<Shared>>>,
    /// Nobody brings a child process the answers to questions of its parent.
    process: u32,
}

impl Coming {
    /// A question that is about to go out. Whoever wants the same waits for its answer from now on, so this has to
    /// [`get`](Coming::get) one, whatever happens.
    pub fn new(part: Part) -> Coming {
        Coming {
            part,
            answer: OnceLock::new(),
            bytes: OnceLock::new(),
            process: process(),
        }
    }

    /// The question is on its way, or nobody can send it. Only the first call counts.
    pub fn get(&self, answer: Sent) {
        // If there is one already, this one is let go of here.
        let _ = self.answer.set(Mutex::new(Some(answer)));
    }

    /// The answer to a question about no bytes.
    pub fn nothing() -> Coming {
        Coming {
            part: Part::Between(0, 0),
            answer: OnceLock::new(),
            bytes: OnceLock::from(Ok(Some(Arc::new([]) as Shared))),
            process: process(),
        }
    }

    /// A range of a file whose bytes are here.
    pub fn here(range: Range<u64>, bytes: Shared) -> Coming {
        Coming {
            part: Part::Between(range.start, range.end),
            answer: OnceLock::new(),
            bytes: OnceLock::from(Ok(Some(bytes))),
            process: process(),
        }
    }

    /// Where in the file these bytes are, if somebody has said that.
    pub fn range(&self) -> Range<u64> {
        match self.part {
            Part::Between(start, end) => start..end,
            Part::Whole(_) | Part::Last(_) => 0..0,
        }
    }

    /// Whether the bytes are here, or on their way to this process. What has gone wrong is of no use to anybody who did
    /// not wait for it.
    pub fn is_of_use(&self) -> bool {
        match self.bytes.get() {
            Some(bytes) => bytes.is_ok(),
            None => self.process == process(),
        }
    }

    /// Wait for the bytes, or take them if they are here. There are none if there is no such file.
    pub fn wait(&self) -> Result<Option<Shared>> {
        if self.bytes.get().is_none() && self.process != process() {
            let text = "another process has asked for this, and only that one gets an answer";
            return Err(Error::Internal(text.into()));
        }
        let wait = || {
            let answer = self.answer.wait().lock().unwrap_or_else(PoisonError::into_inner).take();
            let lost = || Error::Internal("an answer got lost".into());
            let bytes = answer.ok_or_else(lost)??.wait()?;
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
