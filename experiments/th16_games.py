"""Topic T16: Fresh stages=8 bounded-branching private-type stopping/escalation ladders.

Reuses th14_games.py's exact generator (K=4 private types, stages=8, nodes=785, NI=64, L=400,
exact range=2.0 normalization, deterministic LP screen rot>=1, free=(0,0), reach_last>=0.10)
on the fresh T16 seed block 975,000-976,999:
  - trial calibration: 1 game starting at 976,900 -> F:/claude-hdd-scratch/theory/T16/trial
  - fresh test games:  8 games starting at 975,000 -> F:/claude-hdd-scratch/theory/T16/games

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th16_games.py trial [--out F:/claude-hdd-scratch/theory/T16/trial]
    python th16_games.py build [--out F:/claude-hdd-scratch/theory/T16/games]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from th14_games import (  # noqa: E402
    K_TYPES,
    analyze_game,
    build_t29_dict,
    build_th_game,
    generate_raw_payoffs,
    infoset_index,
    passes_screen,
)

STAGES = 8
N_TEST_GAMES = 8
TEST_SEED_START = 975000
TEST_SEED_MAX = 975999
TRIAL_SEED_START = 976900
TRIAL_SEED_MAX = 976999

EXPECTED_NODES = 785
EXPECTED_NI = 64
EXPECTED_L = 400


def select_and_export(out_dir, seed_start, seed_max, count):
    """Deterministically scan stages=8 seeds in [seed_start, seed_max], export JSON + manifest CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seed = int(seed_start)
    found = 0
    tried = 0
    while found < count:
        if seed > seed_max or tried > 50:
            raise RuntimeError(
                f"Could not find {count} passing stages={STAGES} games in [{seed_start}, {seed_max}]"
            )
        meta = analyze_game(STAGES, seed, k_types=K_TYPES)
        tried += 1
        assert meta["nodes"] == EXPECTED_NODES, f"unexpected nodes={meta['nodes']}"
        assert meta["NI"] == EXPECTED_NI, f"unexpected NI={meta['NI']}"
        assert meta["L"] == EXPECTED_L, f"unexpected L={meta['L']}"
        if passes_screen(meta):
            d = build_t29_dict(STAGES, seed, k_types=K_TYPES)
            json_path = out / f"{meta['game']}.json"
            json_path.write_text(json.dumps(d), encoding="utf-8")
            meta["json_path"] = str(json_path)
            rows.append(meta)
            found += 1
            print(
                f"[KEEP] {meta['game']}: nodes={meta['nodes']} NI={meta['NI']} L={meta['L']} "
                f"rot={meta['rot']} mixed={meta['mixed_infosets']} reach_last={meta['reach_last']:.3f}"
            )
        else:
            print(
                f"[SKIP] {meta['game']}: rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"reach_last={meta['reach_last']:.3f}"
            )
        seed += 1

    manifest = out / "manifest.csv"
    fieldnames = list(rows[0].keys())
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} stages={STAGES} games ({tried} tried) and manifest to {manifest}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "trial":
        out = args.out or "F:/claude-hdd-scratch/theory/T16/trial"
        select_and_export(out, TRIAL_SEED_START, TRIAL_SEED_MAX, count=1)
    else:
        out = args.out or "F:/claude-hdd-scratch/theory/T16/games"
        select_and_export(out, TEST_SEED_START, TEST_SEED_MAX, count=N_TEST_GAMES)


if __name__ == "__main__":
    main()
