//! A workbench for comparing CFR variants: every algorithm runs on a game's flat tree
//! (`tree::GameTree`), one thread per run and fixed by its seed, so many runs go side by
//! side and repeat exactly.
//!
//! An algorithm is one choice for each of four parts (after Farina, Kroer and Sandholm 2020,
//! "Stochastic Regret Minimization in Extensive-Form Games"): how an infoset turns regrets
//! into a strategy, how the regrets are estimated (a full pass, or sampling), how the
//! average strategy is weighted, and when the discounts' clock ticks.
//!
//! The games must fit in memory as a tree, which the exact exploitability every run
//! reports needs anyway. `cfr` and the regret stores remain the way to train on bigger ones.

pub mod tree;
pub mod solver;
pub mod games;
pub mod transform;
pub mod runner;
pub mod features;
pub mod cli;
