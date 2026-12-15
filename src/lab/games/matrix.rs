//! Random matrix games, as two-level trees: P1 picks a row, P2 a column without seeing it
//!
//! Payoffs to P1 are drawn from `seed`: normal, uniform on [-1, 1], or a random sign;
//! with `rank=K` (below the size) the matrix is a product of K normal factors, scaled
//! to unit variance. Without `rows` and `cols` the size is drawn too, from 2 to 6 each.

use super::Params;
use crate::lab::tree::{gaussian, mix, uniform, Builder, GameTree};

pub fn generate(name: &str, params: &Params) -> Result<GameTree, String> {
    let seed: u64 = params.number("seed", 1)?;
    let rows: usize = params.number("rows", 2 + (mix(&[seed, 1, 0x3a7]) % 5) as usize)?;
    let cols: usize = params.number("cols", 2 + (mix(&[seed, 2, 0x3a7]) % 5) as usize)?;
    let rank: usize = params.number("rank", 0)?;
    let dist = params.text("dist").unwrap_or("normal");
    if rows == 0 || cols == 0 || rows * cols > 1_000_000 {
        return Err(String::from("matrix: rows and cols must be at least 1, and at most a million cells"));
    }
    let entry = |i: usize, j: usize| -> Result<f64, String> {
        let words = [seed, i as u64, j as u64, 0x3a7];
        if rank > 0 && rank < rows.min(cols) {
            let sum: f64 = (0..rank).map(|k| gaussian(&[seed, i as u64, k as u64, 0xa]) * gaussian(&[seed, j as u64, k as u64, 0xb])).sum();
            return Ok(sum / (rank as f64).sqrt());
        }
        Ok(match dist {
            "normal" => gaussian(&words),
            "uniform" => 2.0 * uniform(&words) - 1.0,
            "sign" => if mix(&words) >> 63 == 1 { 1.0 } else { -1.0 },
            other => return Err(format!("matrix: unknown dist {} (normal, uniform or sign)", other)),
        })
    };
    let mut b = Builder::new(usize::MAX);
    let root = b.decision(0, 1, rows)?;
    for i in 0..rows {
        let column = b.decision(1, 2, cols)?;
        b.link(root, i, column);
        for j in 0..cols {
            let leaf = b.terminal(entry(i, j)?)?;
            b.link(column, j, leaf);
        }
    }
    Ok(b.finish(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::tree::Kind;

    #[test]
    fn shapes_and_rank() {
        let tree = generate("", &Params::parse("rows=3:cols=5:seed=2").unwrap()).unwrap();
        assert_eq!((tree.infosets(), tree.num_actions(), tree.nodes.len()), (2, 8, 1 + 3 + 15));
        // a rank-1 matrix: every 2x2 minor vanishes
        let tree = generate("", &Params::parse("rows=4:cols=4:rank=1:seed=3").unwrap()).unwrap();
        let m: Vec<f64> = tree.nodes.iter().filter(|n| n.kind == Kind::Terminal).map(|n| n.value).collect();
        let at = |i: usize, j: usize| m[i * 4 + j];
        assert!((at(0, 0) * at(1, 1) - at(0, 1) * at(1, 0)).abs() < 1e-9);
        assert!(generate("", &Params::parse("dist=sign").unwrap()).unwrap().nodes.iter().all(|n| n.kind != Kind::Terminal || n.value.abs() == 1.0));
    }
}
