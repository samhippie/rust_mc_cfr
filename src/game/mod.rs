// the trait lives in game/game.rs and is re-exported below
#[allow(clippy::module_inception)]
mod game;
mod tictactoe;
mod ocp;
mod skulls;
mod matrix_game;
mod double_matrix_game;
mod kuhn;
mod leduc;
mod liars_dice;

pub use game::{Game, Infoset, InfosetHasher, Player};
pub use tictactoe::TicTacToe;
pub use matrix_game::MatrixGame;
pub use ocp::OneCardPoker;
pub use ocp::Action as OneCardPokerAction;
pub use skulls::Skulls as Skulls;
pub use double_matrix_game::DoubleMatrixGame;
pub use kuhn::KuhnPoker;
pub use kuhn::Action as KuhnAction;
pub use leduc::Leduc;
pub use liars_dice::LiarsDice;
