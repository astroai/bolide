//! Loops that are compiled a second time, for processors with wider vectors.

/// Work for [`with_wide_vectors`].
pub trait Work {
    /// What comes out of it.
    type Result;
    /// This has to be `#[inline(always)]`, and so do the functions that it calls. The compiler can use other
    /// instructions only in code that it copies into the function that has them.
    fn run(self) -> Self::Result;
}

/// Do some work with AVX2 and the instructions for bits that came with it, when the processor has them. There are no
/// fused multiplications, so all results stay the same.
pub fn with_wide_vectors<W: Work>(work: W) -> W::Result {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn with_avx2<W: Work>(work: W) -> W::Result {
            work.run()
        }
        if has_avx2() {
            // SAFETY: the processor has all of it.
            return unsafe { with_avx2(work) };
        }
    }
    work.run()
}

/// The same with AVX-512, for loops that calculate more than they read and write. It takes a processor where such
/// vectors do not slow the clock down much: those from Ice Lake and Zen 4 on, which have VBMI.
pub fn with_widest_vectors<W: Work>(work: W) -> W::Result {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn with_avx512<W: Work>(work: W) -> W::Result {
            work.run()
        }
        if has_avx512() {
            // SAFETY: the processor has all of it.
            return unsafe { with_avx512(work) };
        }
    }
    with_wide_vectors(work)
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi")
}

/// Whether the processor has AVX2 and all that comes with it.
#[cfg(target_arch = "x86_64")]
pub fn has_avx2() -> bool {
    #[cfg(test)]
    if IS_PLAIN.get() {
        return false;
    }
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("popcnt")
}

#[cfg(test)]
thread_local! {
    /// Whether this thread does as if the processor had nothing but what all of them have.
    pub static IS_PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
