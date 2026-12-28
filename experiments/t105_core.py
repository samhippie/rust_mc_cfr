"""Topic 105, "Does sparring with a look-ahead make a player safe?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_16/105-does-sparring-with-a-look-ahead-make-a-player-safe.md in claude-scratch. The reading is the coordinator's. The player is topic 103's (t103_core.py: thin poker with 20 ranks and an empty move at the showdown, lambda 0.6, share 5%, rate 0.001 falling to a tenth,
2,000 games a pass, 1,000 passes, new weights, seeds 1 and 2 side by side, no coin), but with pull 0.045. The arms differ in a share of the games, in which a foe holds one seat and only the player's seat learns:
  U     none                                   B     25% against the perfect answer
  L25   25% against the player itself that takes the move its own values rate best at one decision          L5    the same, 5%          O     as L25 with a random lawful move there
What the three foes are and how their games are dealt: SPARRING in t105_trainer.py, which is topic 94's trainer with the keys `spar`, `spar_by` and `spar_every`.
GAMES: ten bets of topics 96 and 101, never trained on without a fee on raises; b12_f18_games.py adds the empty moves and checks the files. No exact play is needed: no error is worked out, the trainer's .csv says nan (and `off_others` there is the distance from even play).

FOLDERS in HOME (t105): bin/T/bin (t103's pinned files, t105_learn.py, t105_trainer.py; hashes in bin/sha256.txt), games, games.json, tests, parts, work-20 and work-22, cpu.jsonl, GO-t105 (made by the coordinator alone), STOP.
A PART'S FILES, parts/thin-1_5-L25 and so on, are t103's with the same kept passes; `at` in .pt holds weights after 300, 800, 900 and 1,000. In .json `settings` has the three keys, `rival` is the bet's U without the ending (null in U itself). The .json is moved to its place last and marks a finished part.
"""

import sys

sys.dont_write_bytecode = True
import t103_core as K103

M, C94, F, text, with_end, read = K103.M, K103.C94, K103.F, K103.text, K103.with_end, K103.read
HOME, MOST, TESTS, DEAR = M.DATA / "t105", 5_760, 500, 105                  # core-seconds: everything; games, tests and checks; a special part that takes more ends the training
M.BUDGET["t105"] = MOST
M.use("t105")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
T96, T101 = M.DATA / "t96", M.DATA / "t101"
BETS = {"1-5": T96, "4-5": T101, "5-2": T96, "5-3": T101, "3-6": T101, "4-3": T96, "6-2": T101, "4-2": T96, "2-6": T96, "4-4": T101}      # in the order of the lot; where a bet's plain game is
SAVED, KEPT = [300, 800, 900, 1000], K103.KEPT
USUAL = "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"
#        more settings, what differs
SPAR = {"U": ("", None), "B": (",spar:0.25,spar_by:best,spar_every:10", "25% of the games against the perfect answer"), "L25": (",spar:0.25,spar_by:look,spar_every:10", "25% of the games against its own look-ahead"),
        "L5": (",spar:0.05,spar_by:look,spar_every:10", "5% of the games against its own look-ahead"), "O": (",spar:0.25,spar_by:odd,spar_every:10", "25% of the games against itself with one random move")}
FAMILY, ARMS, PRICE = {"t105": "T"}, {"t105": tuple(SPAR)}, 90              # t103's parts took 75 to 85 core-seconds
SOURCES = {"T": (K103.HOME / "bin/T/bin", None, ("t105_learn.py", "t105_trainer.py"))}
file = K103.file


def bin_of(family):
    return HOME / "bin" / family / "bin"


def plain(bet):
    """The game without empty moves"""
    return BETS[bet] / "games" / f"{file(bet)}.json"


def game(bet):
    return HOME / "games" / f"{file(bet)}.json"


def stem(bet, arm):
    return HOME / "parts" / f"thin-{bet.replace('-', '_')}-{arm}"


def job(bet, arm):
    more, differs = SPAR[arm]
    return {"arm": arm, "game": text(game(bet)), "exact": None, "variant": USUAL + more, "lambda": 0.6, "lambda_value": 0.6, "seeds": [1, 2], "passes": 1000, "keep": KEPT, "save": SAVED, "extra": None, "step": None,
            "rival": None if arm == "U" else text(stem(bet, "U")), "differs": differs or "topic 103's S-l60 with pull 0.045 instead of 0.1"}


def parts(what="t105"):
    """Bet by bet, all five arms of one before the next"""
    return [dict(stem=stem(b, a), job=job(b, a), price=PRICE) for b in BETS for a in ARMS[what]]


def last_file(family):
    return ".json"


def there(stem, family="T"):
    return with_end(stem, ".json").exists()
