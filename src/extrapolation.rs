//! Extrapolating a sequence of vectors to where it is heading
//!
//! Reduced rank extrapolation (a form of Anderson acceleration): from snapshots z_0..z_m of
//! an iteration, the affine combination whose combined step is smallest. It is exact when
//! the iteration is linear with fewer modes than snapshots, and a good guess when it is
//! nearly so. `full_width::FullWidth` and the lab's solver use it to propose strategies to
//! restart from; both check a proposal's exact exploitability before using it. `trend_point`
//! is the other proposal they can make: a step along a drift to where it leaves the simplex.

use std::collections::VecDeque;

/// E12's trend restart, for a sequence drifting towards where it ends rather than
/// converging: `now` + s (`now` - `then`) for the largest s that keeps every entry at
/// least 0, None when nothing falls
pub fn trend_point(then: &[f64], now: &[f64]) -> Option<Vec<f64>> {
    let mut s = f64::INFINITY;
    for (&x, &y) in then.iter().zip(now) {
        let d = y - x;
        if d < -1e-300 {
            s = s.min(y / -d);
        }
    }
    s.is_finite().then(|| then.iter().zip(now).map(|(&x, &y)| (y + s * (y - x)).max(0.0)).collect())
}

/// The latest snapshot, the steps between the snapshots kept, and the steps' inner products
#[derive(Default)]
pub struct Snapshots {
    last: Vec<f64>,
    diffs: VecDeque<Vec<f64>>,
    gram: Vec<Vec<f64>>,
}

impl Snapshots {
    pub fn new() -> Snapshots {
        Snapshots::default()
    }

    /// Steps kept (one fewer than the snapshots they are between)
    pub fn steps(&self) -> usize {
        self.diffs.len()
    }

    pub fn clear(&mut self) {
        self.last.clear();
        self.diffs.clear();
        self.gram.clear();
    }

    /// Keeps a snapshot, and the steps between the last `memory` + 1 of them
    pub fn push(&mut self, snapshot: Vec<f64>, memory: usize) {
        if !self.last.is_empty() {
            let step: Vec<f64> = snapshot.iter().zip(&self.last).map(|(new, old)| new - old).collect();
            if self.diffs.len() == memory {
                self.diffs.pop_front();
                self.gram.remove(0);
                for row in &mut self.gram {
                    row.remove(0);
                }
            }
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let mut row: Vec<f64> = self.diffs.iter().map(|d| dot(d, &step)).collect();
            for (old, &product) in self.gram.iter_mut().zip(&row) {
                old.push(product);
            }
            row.push(dot(&step, &step));
            self.gram.push(row);
            self.diffs.push_back(step);
        }
        self.last = snapshot;
    }

    /// The extrapolation from the snapshots, with negative entries set to 0, if there are
    /// at least three: with steps d_j between snapshots z_0..z_m, the weights c (summing to
    /// 1) that make the combined step sum c_i d_i smallest, applied to z_1..z_m
    pub fn extrapolated(&self) -> Option<Vec<f64>> {
        self.extrapolated_with_spread().map(|(point, _)| point)
    }

    /// `extrapolated`, with the sum of the weights' absolute values: 1 when the point is
    /// within the snapshots' hull, more the further it reaches beyond them
    pub fn extrapolated_with_spread(&self) -> Option<(Vec<f64>, f64)> {
        self.extrapolated_with_weights().map(|(point, weights, _)| (point, weights.iter().map(|c| c.abs()).sum()))
    }

    /// `extrapolated`, with the weights of z_1..z_m, and whether no entry was negative, so
    /// that the point is that combination of the snapshots exactly
    pub fn extrapolated_with_weights(&self) -> Option<(Vec<f64>, Vec<f64>, bool)> {
        let weights = weights(&self.gram)?;
        // sum c_i z_(i+1) = z_m - sum_j d_j (c_0 + .. + c_(j-1))
        let mut point = self.last.clone();
        let mut before = 0.0;
        for (step, &c) in self.diffs.iter().zip(&weights) {
            for (x, &d) in point.iter_mut().zip(step) {
                *x -= before * d;
            }
            before += c;
        }
        let inside = point.iter().all(|&x| x >= 0.0);
        for x in &mut point {
            *x = x.max(0.0);
        }
        Some((point, weights, inside))
    }
}

/// Reduced rank extrapolation's weights from the inner products of the steps between
/// snapshots: the c summing to 1 that minimises |sum c_i d_i|, by solving G c = 1 (with a
/// small ridge) and scaling. None with fewer than two steps or when there is nothing to
/// solve.
pub fn weights(gram: &[Vec<f64>]) -> Option<Vec<f64>> {
    let m = gram.len();
    if m < 2 {
        return None;
    }
    let trace: f64 = (0..m).map(|i| gram[i][i]).sum();
    if !(trace > 0.0) {
        return None;
    }
    let mut a: Vec<Vec<f64>> = gram.iter().map(|row| row.to_vec()).collect();
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += 1e-10 * trace / m as f64;
        row.push(1.0);
    }
    // Gaussian elimination with partial pivoting on [G | 1]
    for col in 0..m {
        let pivot = (col..m).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if !(a[pivot][col].abs() > 0.0) {
            return None;
        }
        a.swap(col, pivot);
        for row in col + 1..m {
            let factor = a[row][col] / a[col][col];
            for k in col..=m {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    let mut c = vec![0.0; m];
    for row in (0..m).rev() {
        let rest: f64 = (row + 1..m).map(|k| a[row][k] * c[k]).sum();
        c[row] = (a[row][m] - rest) / a[row][row];
    }
    let total: f64 = c.iter().sum();
    if !(total.abs() > 1e-300) || !total.is_finite() {
        return None;
    }
    for x in &mut c {
        *x /= total;
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Extrapolation is exact on a linear iteration with fewer modes than snapshots: here
    /// z -> M z + b in three dimensions, from five snapshots
    #[test]
    fn extrapolation_finds_a_linear_iteration_s_fixed_point() {
        let m = [[0.5, 0.3, 0.0], [-0.3, 0.5, 0.1], [0.0, 0.2, 0.7]];
        let b = [1.0, 2.0, 0.5];
        let step = |z: &[f64]| -> Vec<f64> { (0..3).map(|i| b[i] + (0..3).map(|j| m[i][j] * z[j]).sum::<f64>()).collect() };
        let mut snapshots = Snapshots::new();
        let mut z = vec![3.0, 1.0, 2.0];
        for _ in 0..5 {
            snapshots.push(z.clone(), 10);
            z = step(&z);
        }
        let point = snapshots.extrapolated().unwrap();
        let after = step(&point);
        for (x, y) in point.iter().zip(&after) {
            assert!((x - y).abs() < 1e-6, "{:?} -> {:?}", point, after);
        }
        // and the iteration itself is nowhere near after five steps
        assert!(z.iter().zip(&step(&z)).any(|(x, y)| (x - y).abs() > 1e-3));
        // only the last `memory` steps are kept
        for _ in 0..20 {
            snapshots.push(z.clone(), 4);
            z = step(&z);
        }
        assert_eq!((snapshots.steps(), snapshots.gram.len(), snapshots.gram[0].len()), (4, 4, 4));
        snapshots.clear();
        assert!(snapshots.extrapolated().is_none());
    }
}
