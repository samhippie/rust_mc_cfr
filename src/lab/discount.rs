//! Discounted CFR's factors over a run of iterations, in constant time
//!
//! After iteration t, DCFR (Brown & Sandholm 2019) multiplies accumulated regret by
//! d(t) = t^e / (t^e + 1). Under sampling an infoset goes many iterations between updates,
//! and when it's next touched it owes the product of the factors it missed. `Discount`
//! gives that product exactly enough for any gap, where the sampled solver in `cfr` stops
//! catching up after 64 iterations.

/// Iterations whose running sums are kept in a table; later ones use an integral
const TABLE: u64 = 1 << 20;

pub struct Discount {
    exponent: f64,
    /// `prefix[k]` = ln d(1) + ... + ln d(k), grown as needed up to `TABLE`
    prefix: Vec<f64>,
}

impl Discount {
    pub fn new(exponent: f64) -> Discount {
        Discount { exponent, prefix: vec![0.0] }
    }

    /// d(t)
    pub fn factor(&self, t: u64) -> f64 {
        let w = (t as f64).powf(self.exponent);
        w / (w + 1.0)
    }

    /// d(from) · d(from + 1) ··· d(to - 1): what regrets last brought up to date at
    /// iteration `from` (counted from 1) owe at iteration `to`. 1 if `to <= from`.
    pub fn product(&mut self, from: u64, to: u64) -> f64 {
        let from = from.max(1);
        if to <= from {
            return 1.0;
        }
        if to == from + 1 {
            return self.factor(from);
        }
        let e = self.exponent;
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
            return (from..to).map(|t| self.factor(t)).product();
        }
        let mut log = 0.0;
        // sum of ln d over from..to, split at the table's end
        let table_end = to.min(TABLE + 1);
        if from < table_end {
            self.grow(table_end - 1);
            log += self.prefix[table_end as usize - 1] - self.prefix[from as usize - 1];
        }
        let tail_start = from.max(TABLE + 1);
        if tail_start < to {
            log -= self.tail(tail_start, to);
        }
        log.exp()
    }

    fn grow(&mut self, upto: u64) {
        while (self.prefix.len() as u64) <= upto {
            let t = self.prefix.len() as u64;
            let last = *self.prefix.last().unwrap();
            // ln d(t) = -ln(1 + t^-e)
            self.prefix.push(last - (t as f64).powf(-self.exponent).ln_1p());
        }
    }

    /// The sum of ln(1 + t^-e) for t in from..to, by the midpoint rule: the integral from
    /// `from - 1/2` to `to - 1/2`. Past the table the summand is so flat that the rule's
    /// error is far below anything a regret can show.
    fn tail(&self, from: u64, to: u64) -> f64 {
        self.integral(to as f64 - 0.5) - self.integral(from as f64 - 0.5)
    }

    /// An antiderivative of ln(1 + x^-e), from the series ln(1 + u) = u - u²/2 + u³/3 - ...
    /// integrated term by term (u = x^-e is small here)
    fn integral(&self, x: f64) -> f64 {
        let e = self.exponent;
        let mut sum = 0.0;
        let mut sign = 1.0;
        for k in 1..200 {
            let power = 1.0 - k as f64 * e;
            let term = if power.abs() < 1e-12 { x.ln() } else { x.powf(power) / power };
            let term = sign * term / k as f64;
            sum += term;
            // terms of the sum over an interval shrink like x^(-k e); stop when they're gone
            if x.powf(-(k as f64) * e) < 1e-18 {
                break;
            }
            sign = -sign;
        }
        sum
    }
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
            let mut d = Discount::new(e);
            for &(from, to) in &[(1u64, 1u64), (1, 2), (1, 5), (3, 4), (7, 1000), (0, 10), (900, 50_000)] {
                let want = direct(e, from.max(1), to);
                let got = d.product(from, to);
                assert!((got - want).abs() <= 1e-10 * want.max(1e-300), "e {} {}..{}: {} vs {}", e, from, to, got, want);
            }
        }
    }

    #[test]
    fn products_past_the_table_match_too() {
        for &e in &[0.5, 1.5, 2.0] {
            let mut d = Discount::new(e);
            for &(from, to) in &[(TABLE - 10, TABLE + 3000), (TABLE + 1, TABLE + 2000), (TABLE + 500, TABLE + 200_000), (5, TABLE + 100)] {
                let want = direct(e, from, to);
                let got = d.product(from, to);
                assert!((got - want).abs() <= 1e-9 * want, "e {} {}..{}: {} vs {}", e, from, to, got, want);
            }
        }
    }

    #[test]
    fn linear_is_the_ratio() {
        let mut d = Discount::new(1.0);
        assert_eq!(d.product(2, 4), 0.5);
        assert_eq!(d.product(1_000_000, 4_000_000), 0.25);
    }
}
