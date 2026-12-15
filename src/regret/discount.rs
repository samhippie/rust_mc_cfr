//! Discounted CFR's factors over a run of iterations, in constant time
//!
//! After iteration t, DCFR (Brown & Sandholm 2019) multiplies accumulated regret by
//! d(t) = t^e / (t^e + 1). Under sampling an infoset goes many iterations between updates,
//! and when it's next touched it owes the product of the factors it missed. `product`
//! gives that for any gap. (Catching up on only the latest few, as the stores once did,
//! leaves rarely visited infosets with regrets from early iterations at nearly full weight:
//! on Leduc that cost Linear CFR, discounting every traversal, a third of its accuracy.)

use std::sync::OnceLock;

/// Iterations whose running sums are kept in a table; later ones use an integral
const TABLE: u64 = 1 << 20;

/// d(t)
pub fn factor(exponent: f64, t: u64) -> f64 {
    let w = (t as f64).powf(exponent);
    w / (w + 1.0)
}

/// d(from) · d(from + 1) ··· d(to - 1): what regrets last brought up to date at iteration
/// `from` (counted from 1) owe at iteration `to`. 1 if `to <= from`.
pub fn product(exponent: f64, from: u64, to: u64) -> f64 {
    let from = from.max(1);
    if to <= from {
        return 1.0;
    }
    if to == from + 1 {
        return factor(exponent, from);
    }
    let e = exponent;
    if e == 1.0 {
        // t / (t + 1) telescopes
        return from as f64 / to as f64;
    }
    if e == 0.0 {
        return 0.5f64.powf((to - from) as f64);
    }
    if e < 0.0 {
        // every factor is under a half, so a long run is 0 in an f64
        if to - from > 1100 {
            return 0.0;
        }
        return (from..to).map(|t| factor(e, t)).product();
    }
    // minus the sum of ln(1 + t^-e) over from..to, split at the table's end
    let mut log = 0.0;
    let table_end = to.min(TABLE + 1);
    if from < table_end {
        log += match table(e) {
            Some(prefix) => prefix[table_end as usize - 1] - prefix[from as usize - 1],
            None => -(from..table_end).map(|t| (t as f64).powf(-e).ln_1p()).sum::<f64>(),
        };
    }
    let tail_start = from.max(TABLE + 1);
    if tail_start < to {
        log -= tail(e, tail_start, to);
    }
    log.exp()
}

/// The sum of ln(1 + t^-e) for t in from..to, past the table, by the midpoint rule. There
/// the summand is so flat that the rule's error is far below anything a regret can show.
fn tail(e: f64, from: u64, to: u64) -> f64 {
    let (a, b) = (from as f64 - 0.5, to as f64 - 0.5);
    if (b - a) * 1000.0 < a {
        // a short run: one rectangle
        return (b - a) * ((a + b) / 2.0).powf(-e).ln_1p();
    }
    integral(e, b) - integral(e, a)
}

/// An antiderivative of ln(1 + x^-e), from the series ln(1 + u) = u - u²/2 + u³/3 - ...
/// integrated term by term (u = x^-e is small here)
fn integral(e: f64, x: f64) -> f64 {
    let mut sum = 0.0;
    let mut sign = 1.0;
    for k in 1..200 {
        let power = 1.0 - k as f64 * e;
        let term = if power.abs() < 1e-12 { x.ln() } else { x.powf(power) / power };
        sum += sign * term / k as f64;
        // over an interval the terms shrink like x^(-k e); stop when they're gone
        if x.powf(-(k as f64) * e) < 1e-18 {
            break;
        }
        sign = -sign;
    }
    sum
}

/// `prefix[k]` = ln d(1) + ... + ln d(k) for one exponent, shared by every thread and
/// built on first use (8 MB). None once `SLOTS` exponents have tables; `product` then adds
/// the terms up itself.
fn table(exponent: f64) -> Option<&'static [f64]> {
    const SLOTS: usize = 64;
    static TABLES: [OnceLock<(u64, Vec<f64>)>; SLOTS] = [const { OnceLock::new() }; SLOTS];
    let bits = exponent.to_bits();
    for slot in TABLES.iter() {
        let (owner, prefix) = slot.get_or_init(|| {
            let mut prefix = Vec::with_capacity(TABLE as usize + 1);
            let mut sum = 0.0;
            prefix.push(sum);
            for t in 1..=TABLE {
                // ln d(t) = -ln(1 + t^-e)
                sum -= (t as f64).powf(-exponent).ln_1p();
                prefix.push(sum);
            }
            (bits, prefix)
        });
        if *owner == bits {
            return Some(prefix);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(e: f64, from: u64, to: u64) -> f64 {
        let mut log = 0.0;
        for t in from..to {
            log -= (t as f64).powf(-e).ln_1p();
        }
        log.exp()
    }

    #[test]
    fn products_match_multiplying_the_factors() {
        for &e in &[0.5, 1.0, 1.5, 2.0, 3.0, 0.0, -1.0] {
            for &(from, to) in &[(1u64, 1u64), (1, 2), (1, 5), (3, 4), (7, 1000), (0, 10), (900, 50_000)] {
                let want = direct(e, from.max(1), to);
                let got = product(e, from, to);
                assert!((got - want).abs() <= 1e-10 * want.max(1e-300), "e {} {}..{}: {} vs {}", e, from, to, got, want);
            }
        }
    }

    #[test]
    fn products_past_the_table_match_too() {
        for &e in &[0.5, 1.5, 2.0] {
            for &(from, to) in &[(TABLE - 10, TABLE + 3000), (TABLE + 1, TABLE + 200), (TABLE + 500, TABLE + 200_000), (5, TABLE + 100), (3 * TABLE, 3 * TABLE + 40)] {
                let want = direct(e, from, to);
                let got = product(e, from, to);
                assert!((got - want).abs() <= 1e-9 * want, "e {} {}..{}: {} vs {}", e, from, to, got, want);
            }
        }
    }

    #[test]
    fn linear_is_the_ratio() {
        assert_eq!(product(1.0, 2, 4), 0.5);
        assert_eq!(product(1.0, 1_000_000, 4_000_000), 0.25);
    }
}
