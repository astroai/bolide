//! Which cores of a machine share a processor and its memory. What one of them has written comes to another one there far
//! sooner than through the connection between two processors.

use std::ops::RangeInclusive;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

/// Cores that are close to each other: those of a processor, or of a part of it with memory of its own.
#[derive(Debug, Default, PartialEq)]
pub struct Group {
    /// The numbers of those that this process may use.
    cores: Vec<usize>,
    /// So many threads have a core for themselves there. The system often counts each core twice.
    pub threads: usize,
}

/// The group of the core that this thread runs on now, with its number, if the machine has several groups.
#[cfg(target_os = "linux")]
pub fn here() -> Option<(usize, &'static Group)> {
    static GROUPS: OnceLock<Vec<Group>> = OnceLock::new();
    let groups = GROUPS.get_or_init(|| {
        let read = |path: &str| std::fs::read_to_string(format!("/sys/devices/system/{path}")).ok();
        groups(read, &allowed().unwrap_or_default())
    });
    if groups.is_empty() {
        return None;
    }
    // SAFETY: this only asks for a number.
    let core = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
    groups
        .iter()
        .enumerate()
        .find(|(_, group)| group.cores.binary_search(&core).is_ok())
}

#[cfg(not(target_os = "linux"))]
pub fn here() -> Option<(usize, &'static Group)> {
    None
}

/// All groups of a machine, or none if it has only one. `read` has the text of a file in `/sys/devices/system`.
#[cfg_attr(not(target_os = "linux"), expect(dead_code, reason = "only Linux says so"))]
fn groups(read: impl Fn(&str) -> Option<String>, allowed: &[usize]) -> Vec<Group> {
    let list = |path: &str| read(path).map(|text| numbers(&text)).unwrap_or_default();
    let nodes = list("node/online");
    if nodes.len() < 2 {
        return Vec::new();
    }
    let group = |node: usize| {
        let mut cores = list(&format!("node/node{node}/cpulist"));
        cores.retain(|core| allowed.contains(core));
        let mut twins = cores.first().map_or(Vec::new(), |core| {
            list(&format!("cpu/cpu{core}/topology/thread_siblings_list"))
        });
        twins.retain(|core| allowed.contains(core));
        let threads = cores.len() / twins.len().max(1);
        Group { cores, threads }
    };
    nodes.into_iter().map(group).collect()
}

/// The numbers in a list such as `0-3,8`, or none if it is something else.
fn numbers(list: &str) -> Vec<usize> {
    let range = |part: &str| -> Option<RangeInclusive<usize>> {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        Some(first.parse().ok()?..=last.parse().ok()?)
    };
    let ranges: Option<Vec<_>> = list.trim().split(',').map(range).collect();
    ranges.unwrap_or_default().into_iter().flatten().collect()
}

/// The numbers of the cores that this thread may use.
#[cfg(target_os = "linux")]
fn allowed() -> Option<Vec<usize>> {
    let mut cores = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
    // SAFETY: the system fills no more than the size that it gets, and all of it is 0 already.
    let cores = unsafe {
        let is_told = libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), cores.as_mut_ptr()) == 0;
        is_told.then(|| cores.assume_init())?
    };
    // SAFETY: the set has so many places.
    let is_in = |core: &usize| unsafe { libc::CPU_ISSET(*core, &cores) };
    Some((0..libc::CPU_SETSIZE as usize).filter(is_in).collect())
}

impl Group {
    /// Let this thread run only there.
    pub fn stay(&self) {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: a set without cores is all zeros. Each core has a place in it, because the system has told its number
            // in such a set. Then the system only reads it.
            unsafe {
                let mut cores: libc::cpu_set_t = std::mem::zeroed();
                self.cores.iter().for_each(|&core| libc::CPU_SET(core, &mut cores));
                // If this is not allowed, the thread runs anywhere.
                libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &cores);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_have_numbers_and_ranges() {
        assert_eq!(numbers("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(numbers("7"), [7]);
        for list in ["", "\n", "a", "1-", "3,,4", "0-3 5"] {
            assert_eq!(numbers(list), [0; 0], "{list}");
        }
    }

    #[test]
    fn groups_have_the_cores_of_a_node() {
        // Two processors with four cores each, which the system counts twice, and a node that is only memory.
        let read = |path: &str| {
            let text = match path {
                "node/online" => "0-2",
                "node/node0/cpulist" => "0-3,8-11",
                "node/node1/cpulist" => "4-7,12-15",
                "node/node2/cpulist" => "\n",
                "cpu/cpu0/topology/thread_siblings_list" => "0,8",
                "cpu/cpu5/topology/thread_siblings_list" => "5,13",
                _ => return None,
            };
            Some(text.to_string())
        };
        let group = |cores: &[usize], threads| Group {
            cores: cores.to_vec(),
            threads,
        };
        let allowed = [0, 1, 2, 3, 5, 6, 8, 9, 10, 11];
        assert_eq!(
            groups(read, &allowed),
            [group(&[0, 1, 2, 3, 8, 9, 10, 11], 4), group(&[5, 6], 2), group(&[], 0)]
        );
        assert_eq!(groups(|path| (path == "node/online").then(|| "0".into()), &allowed), []);
        assert_eq!(groups(|_| None, &allowed), []);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_stays_in_its_group() {
        let all = allowed().unwrap();
        let cores = all[..all.len().div_ceil(2)].to_vec();
        let group = Group {
            threads: cores.len(),
            cores,
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                group.stay();
                assert_eq!(allowed().unwrap(), group.cores);
            });
        });
        assert_eq!(allowed().unwrap(), all);
        // It is always the same machine.
        assert_eq!(here().is_some(), here().is_some());
    }
}
