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

/// Add a message to the stack.
pub fn push(text: impl AsRef<[u8]>) {
    MESSAGES.with_borrow_mut(|messages| {
        for part in text.as_ref().chunks(LONGEST) {
            add(messages, Some(part.to_vec()));
        }
    });
}

/// Set a mark. [`clear_to_mark`] removes it with everything that came after it.
pub fn mark() {
    MESSAGES.with_borrow_mut(|messages| add(messages, None));
}

fn add(messages: &mut Vec<Option<Vec<u8>>>, message: Option<Vec<u8>>) {
    if messages.len() == MOST {
        messages.remove(0);
    }
    messages.push(message);
}

pub fn clear_to_mark() {
    MESSAGES.with_borrow_mut(|messages| while let Some(Some(_)) = messages.pop() {});
}

pub fn clear() {
    MESSAGES.with_borrow_mut(Vec::clear);
}

/// Take the oldest message off the stack.
pub fn pop() -> Option<Vec<u8>> {
    MESSAGES.with_borrow_mut(|messages| {
        while !messages.is_empty() {
            if let Some(text) = messages.remove(0) {
                return Some(text);
            }
        }
        None
    })
}
