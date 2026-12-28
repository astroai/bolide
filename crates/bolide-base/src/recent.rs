//! What was unpacked last.
//!
//! Whoever wants a part of a compressed tile or chunk has to unpack all of it. A reader that keeps it for a while
//! answers the next question about the same one at once. All [`Recent`]s of a process share one limit. When they have
//! reached it, what nobody has used for the longest time makes room, whichever of them has it.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use crate::hash::Quick;
use crate::lock::{Lock, process};

/// All values together take no more bytes than this, unless somebody sets another limit.
const MOST: usize = 256 << 20;
/// So many keys of one [`Recent`] can be known as seen. Then it forgets them.
const MOST_SEEN: usize = 64 << 10;
/// So many can be in [`ALL`] before anybody looks which ones are gone.
const FEW: usize = 64;
/// To find what is oldest takes a while, so this part of the limit becomes free at once.
const PART: usize = 8;

static LIMIT: AtomicUsize = AtomicUsize::new(MOST);
/// So many bytes all values take now, and maybe one that comes or goes at this moment.
static TAKEN: AtomicUsize = AtomicUsize::new(0);
/// The [`process`] in which that is right. A child can have lost what a thread of its parent had locked.
static COUNTED: AtomicU32 = AtomicU32::new(1);
/// Counts the uses of all values, so that they have an order.
static USES: AtomicU64 = AtomicU64::new(1);
/// Everybody who has kept something.
static ALL: Lock<Vec<Weak<dyn Keeper>>> = Lock::new(Vec::new());

/// The unpacked parts of one array, or of anything else that has parts with keys.
pub struct Recent<K, V>(Arc<Shelf<K, V>>);

struct Shelf<K, V> {
    values: Lock<Values<K, V>>,
    /// So many are there. Whoever finds none does not need the lock.
    count: AtomicUsize,
}

struct Values<K, V> {
    kept: HashMap<K, Kept<V>, Quick>,
    /// How often somebody has asked for each key.
    seen: HashMap<K, u32, Quick>,
    /// Whether [`ALL`] has this one.
    is_listed: bool,
}

struct Kept<V> {
    value: V,
    bytes: usize,
    /// The number of its last use.
    used: u64,
}

impl<K, V> Default for Values<K, V> {
    fn default() -> Values<K, V> {
        Values {
            kept: HashMap::default(),
            seen: HashMap::default(),
            is_listed: false,
        }
    }
}

impl<K, V> Default for Recent<K, V> {
    fn default() -> Recent<K, V> {
        Recent(Arc::new(Shelf {
            values: Lock::default(),
            count: AtomicUsize::new(0),
        }))
    }
}

impl<K, V> Recent<K, V>
where
    K: Copy + Eq + Hash + Send + 'static,
    V: Clone + Send + 'static,
{
    /// Whether nothing is there.
    pub fn is_empty(&self) -> bool {
        self.0.count.load(Relaxed) == 0
    }

    /// What was kept under this key. It counts as used then, and stays for longer.
    pub fn get(&self, key: K) -> Option<V> {
        if self.is_empty() {
            return None;
        }
        let used = USES.fetch_add(1, Relaxed);
        self.0.values.lock().get(key, used)
    }

    /// The same for several of them. They count as used at the same time.
    pub fn get_each(&self, keys: impl IntoIterator<Item = K>) -> Vec<Option<V>> {
        if self.is_empty() {
            return keys.into_iter().map(|_| None).collect();
        }
        let used = USES.fetch_add(1, Relaxed);
        let mut values = self.0.values.lock();
        keys.into_iter().map(|key| values.get(key, used)).collect()
    }

    /// Whether somebody has asked this about the same key before. Then it may pay off to keep its value: whoever keeps
    /// it at its second use never unpacks more than twice as much as necessary, and nothing is kept for those who come
    /// once.
    pub fn was_seen(&self, key: K) -> bool {
        self.times(key) > 0
    }

    /// How often somebody has asked this or [`was_seen`](Recent::was_seen) about the same key before, for values that
    /// take a while to keep.
    pub fn times(&self, key: K) -> u32 {
        let mut times = 0;
        self.times_of_each([(key, &mut times)]);
        times
    }

    /// The same for several keys, which is written behind each of them. Threads that ask for one key after the other
    /// would mostly wait for each other.
    pub fn times_of_each<'a>(&self, keys: impl IntoIterator<Item = (K, &'a mut u32)>) {
        let mut values = self.0.values.lock();
        if values.seen.len() >= MOST_SEEN {
            values.seen.clear();
        }
        for (key, before) in keys {
            let times = values.seen.entry(key).or_default();
            *before = *times;
            *times = times.saturating_add(1);
        }
    }

    /// Keep a value that takes so many bytes. When there is no room for it, older ones have to go, but only if it
    /// `drives_out` others. Somebody who reads everything from the begin to the end, again and again, would never find
    /// anything that has made room for what came later.
    pub fn keep(&self, key: K, value: V, bytes: usize, drives_out: bool) {
        let limit = LIMIT.load(Relaxed);
        if bytes > limit {
            return;
        }
        if !has_room(bytes) {
            if !drives_out {
                return;
            }
            make_room(limit - bytes.max(limit / PART), u64::MAX);
        }
        let used = USES.fetch_add(1, Relaxed);
        // As soon as it is there, another thread can let it go again.
        TAKEN.fetch_add(bytes, Relaxed);
        let mut values = self.0.values.lock();
        let is_listed = std::mem::replace(&mut values.is_listed, true);
        let old = values.kept.insert(key, Kept { value, bytes, used });
        self.0.count.store(values.kept.len(), Relaxed);
        drop(values);
        if let Some(old) = &old {
            give_back(old.bytes);
        }
        if !is_listed {
            let us: Arc<dyn Keeper> = self.0.clone();
            list(Arc::downgrade(&us));
        }
    }

    /// Let the values with these keys go, because something else takes their place.
    pub fn let_go(&self, keys: impl IntoIterator<Item = K>) {
        if self.is_empty() {
            return;
        }
        let mut values = self.0.values.lock();
        let old: Vec<_> = keys.into_iter().filter_map(|key| values.kept.remove(&key)).collect();
        self.0.count.store(values.kept.len(), Relaxed);
        drop(values);
        give_back(old.iter().map(|kept| kept.bytes).sum());
    }

    /// About how many bytes the values with these keys take.
    pub fn memory_of(&self, keys: impl IntoIterator<Item = K>) -> usize {
        if self.is_empty() {
            return 0;
        }
        let values = self.0.values.lock();
        let kept = keys.into_iter().filter_map(|key| values.kept.get(&key));
        kept.map(|kept| kept.bytes).sum()
    }

    /// About how many bytes the values take that are here.
    pub fn memory(&self) -> usize {
        self.0.values.lock().kept.values().map(|kept| kept.bytes).sum()
    }
}

impl<K: Eq + Hash, V: Clone> Values<K, V> {
    fn get(&mut self, key: K, used: u64) -> Option<V> {
        let kept = self.kept.get_mut(&key)?;
        kept.used = used;
        Some(kept.value.clone())
    }
}

/// Whether [`Recent::keep`] has room for so many bytes more, and nobody has to go for them. Whoever does not want to
/// drive out others asks this before anything is copied or unpacked for later.
pub fn has_room(bytes: usize) -> bool {
    TAKEN.load(Relaxed).saturating_add(bytes) <= LIMIT.load(Relaxed)
}

/// The number of the next use of anything, for [`make_room_for`].
pub fn now() -> u64 {
    USES.load(Relaxed)
}

/// Make room for so many bytes more, but only with values that nobody has used since [then](now). Says whether there is
/// room.
///
/// This is for values that are worth their memory only if they stay for a while. Somebody has asked for one of them
/// several times since then. If all others were used meanwhile, they are worth as much, and would come back soon.
pub fn make_room_for(bytes: usize, since: u64) -> bool {
    let limit = LIMIT.load(Relaxed);
    if bytes <= limit && !has_room(bytes) {
        make_room(limit - bytes, since);
    }
    has_room(bytes)
}

/// Let all values together take no more bytes than this from now on.
pub fn limit(most: usize) {
    LIMIT.store(most, Relaxed);
    if TAKEN.load(Relaxed) > most {
        make_room(most, u64::MAX);
    }
}

/// Let everything go.
pub fn clear() {
    make_room(0, u64::MAX);
}

/// Add one to [`ALL`]. When there is no more room in it, those that are gone make some, so a program that opens a
/// million files has only a list of those that it has at the same time.
fn list(us: Weak<dyn Keeper>) {
    let mut all = ALL.lock();
    if all.len() == all.capacity() {
        all.retain(|keeper| keeper.strong_count() > 0);
        // As many can come before somebody has to look at all of them again.
        let count = all.len().max(FEW);
        all.reserve(count);
    }
    all.push(us);
}

// The newest Rust calls it `try_update`, which older ones do not know.
#[allow(deprecated)]
fn give_back(bytes: usize) {
    let less = |taken: usize| Some(taken.saturating_sub(bytes));
    TAKEN.fetch_update(Relaxed, Relaxed, less).ok();
}

/// Let what was not used for longest go, until all others take no more bytes than this. If that is not possible without
/// something that was used `since` then, everything stays.
fn make_room(most: usize, since: u64) {
    let all: Vec<Arc<dyn Keeper>> = {
        let mut all = ALL.lock();
        all.retain(|keeper| keeper.strong_count() > 0);
        all.iter().filter_map(Weak::upgrade).collect()
    };
    let mut uses = Vec::new();
    all.iter().for_each(|keeper| keeper.uses(&mut uses));
    let sum = |uses: &[(u64, usize)]| uses.iter().map(|(_, bytes)| bytes).sum::<usize>();
    let mut taken = sum(&uses);
    if COUNTED.swap(process(), Relaxed) != process() {
        TAKEN.store(taken, Relaxed);
    }
    uses.retain(|(used, _)| *used < since);
    if taken - sum(&uses) > most {
        return;
    }
    uses.sort_unstable();
    let mut last = None;
    for (used, bytes) in uses {
        // Those that were used at the same time go together.
        if taken <= most && last != Some(used) {
            break;
        }
        (last, taken) = (Some(used), taken - bytes);
    }
    if let Some(last) = last {
        // Others may have used some of these meanwhile, or let them go.
        give_back(all.iter().map(|keeper| keeper.forget(last)).sum());
    }
}

/// Any [`Recent`], for those that do not know its types.
trait Keeper: Send + Sync {
    /// Add the number of the last use and the bytes of every value.
    fn uses(&self, uses: &mut Vec<(u64, usize)>);
    /// Let everything go that nobody has used after this one, and say how many bytes that took.
    fn forget(&self, last: u64) -> usize;
}

impl<K: Copy + Eq + Hash + Send, V: Send> Keeper for Shelf<K, V> {
    fn uses(&self, uses: &mut Vec<(u64, usize)>) {
        uses.extend(self.values.lock().kept.values().map(|kept| (kept.used, kept.bytes)));
    }

    fn forget(&self, last: u64) -> usize {
        let mut values = self.values.lock();
        let old: Vec<_> = values.kept.extract_if(|_, kept| kept.used <= last).collect();
        self.count.store(values.kept.len(), Relaxed);
        drop(values);
        old.iter().map(|(_, kept)| kept.bytes).sum()
    }
}

impl<K, V> Drop for Shelf<K, V> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut *self.values.lock());
        give_back(values.kept.values().map(|kept| kept.bytes).sum());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All in one, because there is only one limit.
    #[test]
    fn what_was_used_last_stays() {
        limit(1000);
        let (one, other) = (Recent::<usize, &str>::default(), Recent::<(u8, u8), String>::default());
        assert!(one.is_empty() && one.get(1).is_none());
        assert_eq!(
            (one.was_seen(1), one.was_seen(1), one.was_seen(2), one.times(1)),
            (false, true, false, 2)
        );
        for key in 0..4 {
            one.keep(key, "a", 200, true);
        }
        other.keep((0, 0), "b".into(), 200, true);
        assert_eq!((one.memory(), other.memory(), TAKEN.load(Relaxed)), (800, 200, 1000));

        // There is no room, and nobody has to go for this.
        assert!(has_room(0) && !has_room(1));
        other.keep((1, 1), "c".into(), 100, false);
        assert!(other.get((1, 1)).is_none());
        // These were used last.
        assert_eq!(one.get_each([0, 1, 7]), [Some("a"), Some("a"), None]);
        assert_eq!(other.get((0, 0)).as_deref(), Some("b"));
        other.keep((1, 1), "c".into(), 300, true);
        assert_eq!(one.get_each(0..4), [Some("a"), Some("a"), None, None]);
        assert_eq!((one.memory(), other.memory(), TAKEN.load(Relaxed)), (400, 500, 900));
        // Those that were used together go together.
        other.keep((2, 2), "d".into(), 700, true);
        assert_eq!((one.memory(), one.is_empty(), other.memory()), (0, true, 700));

        // The same key again, and one that is too large.
        other.keep((2, 2), "e".into(), 10, true);
        other.keep((3, 3), "f".into(), 1001, true);
        assert_eq!((other.memory(), TAKEN.load(Relaxed)), (10, 10));
        other.keep((4, 4), "g".into(), 295, true);
        assert_eq!(other.get((2, 2)).as_deref(), Some("e"));
        limit(300);
        assert_eq!((other.memory(), TAKEN.load(Relaxed)), (10, 10));

        // Room for more, but only where nobody has used anything since then.
        one.keep(5, "h", 100, false);
        let then = now();
        one.keep(6, "i", 100, false);
        assert!(make_room_for(90, then) && !make_room_for(301, u64::MAX));
        assert_eq!((one.memory(), other.memory()), (200, 10));
        assert!(!make_room_for(201, then));
        assert_eq!((one.memory(), other.memory()), (200, 10));
        assert!(make_room_for(200, then));
        assert_eq!((one.get_each([5, 6]), other.memory()), (vec![None, Some("i")], 0));

        one.keep(7, "j", 50, false);
        assert_eq!((one.memory_of([5, 6, 7]), one.memory_of([7, 8])), (150, 50));
        one.let_go([8, 6, 5]);
        assert_eq!(
            (one.memory(), one.memory_of([5, 6, 7]), TAKEN.load(Relaxed)),
            (50, 50, 50)
        );
        one.let_go([7]);
        assert!(one.is_empty() && one.memory_of([7]) == 0);
        drop(other);
        assert_eq!(TAKEN.load(Relaxed), 0);

        limit(100_000);
        let many: Vec<Recent<usize, usize>> = (0..3).map(|_| Recent::default()).collect();
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let many = &many;
                scope.spawn(move || {
                    for i in 0..20_000 {
                        let (recent, key) = (&many[i % 3], (i * (thread + 1)) % 500);
                        assert!(recent.get(key).is_none_or(|value| value == key));
                        if recent.was_seen(key) {
                            recent.keep(key, key, 1000, thread < 2);
                        }
                    }
                });
            }
        });
        let all: usize = many.iter().map(Recent::memory).sum();
        // Threads that keep something at the same moment can be a little over the limit.
        assert!((20_000..=104_000).contains(&all), "{all}");
        clear();
        assert!(many.iter().all(|recent| recent.is_empty() && recent.memory() == 0));

        // Those that are gone leave nothing behind.
        for _ in 0..10 * FEW {
            Recent::default().keep(1, 1, 1, false);
        }
        let all = ALL.lock();
        assert!(all.capacity() < 4 * FEW);
        assert_eq!(
            all.iter().filter(|keeper| keeper.strong_count() > 0).count(),
            many.len() + 1
        );
        drop(all);
        limit(MOST);
    }
}
