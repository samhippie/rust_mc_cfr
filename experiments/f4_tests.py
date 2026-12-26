"""Follow-up F4: the settings and the pinned files            (C:/Users/Sam/.venvs/t29-torch). Started by f4_runs.py tests

    python f4_tests.py

Every new arm's settings, as the trainer reads them, against those stored with topic 64's runs of the same player, pull and game: only the rate may differ. The files in t64/bin against the hashes noted there and, line
by line, topic 64's committed trainer.
"""

import hashlib
import json
import subprocess
import sys

sys.dont_write_bytecode = True
import f4_core as C
import t64_learn as T                                                       # the trainer from t64/bin

bad = []


def say(name, ok, text):
    bad.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


for arm in ("t2", "t4", "t8", "n2"):
    kind, rate, _ = C.ARMS[arm]
    differs = set()
    for b in C.BETS:
        for a in C.PULLS:
            o = T.N.options(C.variant(arm, a))[1]
            old = json.loads(C.stem("net" if kind == "net" else "table", b, a).with_suffix(".json").read_text())
            differs |= {(k, old["settings"].get(k), o[k]) for k in o if o[k] != old["settings"].get(k)} | {("missing", k) for k in old["settings"] if k not in o}
            assert old["passes"] == C.PASSES
    own = C.ARMS["net" if kind == "net" else "table"][1]
    say(f"settings of {arm}", differs == {("rate", own, rate)} and abs(rate / own / float(C.TIMES[arm]) - 1) < 2e-4, f"as topic 64's {kind}, but rate {rate} instead of {own}, {C.TIMES[arm]} times; falls to a tenth ({o['end']})")
noted = dict(reversed(line.split()) for line in (C.T64.BIN / "sha256.txt").read_text().splitlines())
now = {f: hashlib.sha256((C.T64.BIN / f).read_bytes()).hexdigest() for f in noted}
trainer = subprocess.run(["git", "-C", str(C.T64.ROOT), "show", "HEAD:experiments/t64_trainer.py"], check=True, capture_output=True).stdout.replace(b"\r\n", b"\n")
say("the trainer", now == noted and len(now) == 4 and (C.T64.BIN / "t45_learn.py").read_bytes().replace(b"\r\n", b"\n") == trainer, "t64/bin is as noted there, and its trainer is the committed t64_trainer.py")
sys.exit(bool(bad))
