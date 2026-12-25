//! What went wrong: a status, which is a number that CFITSIO defined, and a stack of messages for people.
//!
//! Messages are bytes, because they quote cards, and some cards hold bytes that are not ASCII.

use std::cell::RefCell;

/// Why a function could not do its work. Its messages are on the stack already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fail(pub i32);

pub type Done<T = ()> = Result<T, Fail>;

/// The most messages that the stack holds. After that, the oldest one makes room.
const MOST: usize = 25;
/// The longest message. A longer one becomes several.
const LONGEST: usize = 80;

thread_local! {
    /// The oldest message first. `None` is a mark, up to which the stack can be cleared.
    static MESSAGES: RefCell<Vec<Option<Vec<u8>>>> = const { RefCell::new(Vec::new()) };
}

/// Give up, with a message that says what is wrong.
pub fn fail<T>(status: i32, text: impl AsRef<[u8]>) -> Done<T> {
    push(text);
    Err(Fail(status))
}

/// The same with a message of one line, see [`push_line`].
pub fn fail_line<T>(status: i32, text: impl AsRef<[u8]>) -> Done<T> {
    push_line(text);
    Err(Fail(status))
}

/// Add a message that ends where the line does. CFITSIO writes most messages with a value in them into a buffer that
/// has just this size.
pub fn push_line(text: impl AsRef<[u8]>) {
    let text = text.as_ref();
    push(&text[..text.len().min(LONGEST)]);
}

/// Work with the stack of this thread. When the thread ends, a file can be closed after the stack is gone, and nobody can
/// ask for the messages then.
fn messages<T: Default>(work: impl FnOnce(&mut Vec<Option<Vec<u8>>>) -> T) -> T {
    let done = MESSAGES.try_with(|messages| work(&mut messages.borrow_mut()));
    done.unwrap_or_default()
}

/// Add a message to the stack.
pub fn push(text: impl AsRef<[u8]>) {
    messages(|messages| {
        for part in text.as_ref().chunks(LONGEST) {
            add(messages, Some(part.to_vec()));
        }
    });
}

/// Set a mark. [`clear_to_mark`] removes it with everything that came after it.
pub fn mark() {
    messages(|messages| add(messages, None));
}

fn add(messages: &mut Vec<Option<Vec<u8>>>, message: Option<Vec<u8>>) {
    if messages.len() == MOST {
        messages.remove(0);
    }
    messages.push(message);
}

pub fn clear_to_mark() {
    messages(|messages| while let Some(Some(_)) = messages.pop() {});
}

pub fn clear() {
    messages(Vec::clear);
}

/// Take the oldest message off the stack.
pub fn pop() -> Option<Vec<u8>> {
    messages(|messages| {
        while !messages.is_empty() {
            if let Some(text) = messages.remove(0) {
                return Some(text);
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torchfits keeps handles for each thread, and closes them when the thread ends.
    #[test]
    fn messages_can_come_when_the_thread_ends() {
        struct Late;
        impl Drop for Late {
            fn drop(&mut self) {
                push("nobody hears this");
                assert_eq!(pop(), None);
            }
        }
        thread_local!(static LATE: Late = const { Late });
        let thread = std::thread::spawn(|| {
            LATE.with(|_| ());
            push("heard");
            assert!(pop().is_some());
        });
        thread.join().unwrap();
    }
}
