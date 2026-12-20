//! Which x87 precision the C runtime's maths functions see, so results don't depend on
//! which thread computed them
//!
//! On x86-64 Windows the main thread starts with the x87 FPU's precision control at 64
//! bits (control word 0x37F) and every thread a program starts at 53 bits (0x27F). Rust's
//! `f64` arithmetic uses SSE and doesn't care, but the C runtime's `exp`, `powf`, `exp_m1`
//! and `ln_1p` (which `f64::exp` and the rest call) do: they give a result one unit in the
//! last place apart on a large share of inputs (for `exp`, about one in six), depending on
//! the thread's setting. `ln`, `sqrt`, `sin`, `cos`, `tanh`, `exp2`, `log10` and the
//! others checked don't. (Measured with the toolchain in rust-toolchain.toml; other
//! platforms keep one setting on every thread.)
//!
//! So a computation that calls those functions gives one answer on the main thread and
//! another on a worker. The lab fixes the setting by phase, matching what each phase used
//! in the results recorded before this was found:
//!
//! - building a game (parsing and generating its rules, transforms, and the tree's walk
//!   through [`crate::best_response::Tree::build_parallel`]): [`building`], 64 bits, the
//!   main thread's setting, which `lab run --jobs 1` built every tree with;
//! - solving and evaluating: [`solving`], 53 bits, the setting of the job threads every
//!   `lab run` solved on.
//!
//! Elsewhere these are no-ops.

/// The precision-control bits of the x87 control word
#[cfg(all(windows, target_arch = "x86_64"))]
const PRECISION: u16 = 0x300;
/// 64-bit significands: the main thread's setting
#[cfg(all(windows, target_arch = "x86_64"))]
const EXTENDED: u16 = 0x300;
/// 53-bit significands: the setting of every other thread
#[cfg(all(windows, target_arch = "x86_64"))]
const DOUBLE: u16 = 0x200;

#[cfg(all(windows, target_arch = "x86_64"))]
fn control_word() -> u16 {
    let mut word: u16 = 0;
    // Safety: stores the control word in a local; changes no state
    unsafe { std::arch::asm!("fnstcw [{}]", in(reg) &mut word as *mut u16, options(nostack, preserves_flags)) };
    word
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn set_control_word(word: u16) {
    // Safety: loads a control word that differs from a valid one only in precision control;
    // the exception masks are kept, so no x87 exception can be unmasked
    unsafe { std::arch::asm!("fldcw [{}]", in(reg) &word as *const u16, options(nostack, preserves_flags)) };
}

/// Puts the thread's x87 control word back when dropped (also on a panic)
#[cfg(all(windows, target_arch = "x86_64"))]
struct Restore(u16);

#[cfg(all(windows, target_arch = "x86_64"))]
impl Drop for Restore {
    fn drop(&mut self) {
        set_control_word(self.0);
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn with_precision<R>(bits: u16, f: impl FnOnce() -> R) -> R {
    let old = control_word();
    let _restore = Restore(old);
    set_control_word((old & !PRECISION) | bits);
    f()
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn with_precision<R>(_bits: u16, f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
const EXTENDED: u16 = 0;
#[cfg(not(all(windows, target_arch = "x86_64")))]
const DOUBLE: u16 = 0;

/// `f` with the precision games are built with (the main thread's), on any thread
pub fn building<R>(f: impl FnOnce() -> R) -> R {
    with_precision(EXTENDED, f)
}

/// `f` with the precision runs are solved with (a started thread's), on any thread
pub fn solving<R>(f: impl FnOnce() -> R) -> R {
    with_precision(DOUBLE, f)
}

/// For tests: `f` as if on the main thread (64 bits), not as a phase. Without the phases'
/// own settings, the lab's results would change under it.
#[cfg(test)]
pub(crate) fn as_main_thread<R>(f: impl FnOnce() -> R) -> R {
    with_precision(EXTENDED, f)
}

/// For tests: `f` as if on a started thread (53 bits)
#[cfg(test)]
pub(crate) fn as_worker_thread<R>(f: impl FnOnce() -> R) -> R {
    with_precision(DOUBLE, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `exp` over a range where the two settings give different answers (about one in six)
    fn exps() -> Vec<u64> {
        (0..4000).map(|i| (std::hint::black_box(i as f64) * 0.00731 - 14.62).exp().to_bits()).collect()
    }

    #[test]
    fn each_phase_gets_one_answer_on_any_thread() {
        let built = building(exps);
        let solved = solving(exps);
        // a nested call gets its own setting, and the outer one comes back after it
        assert_eq!(solving(|| (building(exps), exps())), (built.clone(), solved.clone()));
        assert_eq!(std::thread::spawn(|| building(exps)).join().unwrap(), built);
        assert_eq!(std::thread::spawn(|| solving(exps)).join().unwrap(), solved);
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            // the guard puts the control word back
            let before = control_word();
            building(|| ());
            solving(|| ());
            assert_eq!(control_word(), before);
            // a started thread is at 53 bits, so solving there changes nothing
            assert_eq!(std::thread::spawn(control_word).join().unwrap() & PRECISION, DOUBLE);
        }
    }
}
