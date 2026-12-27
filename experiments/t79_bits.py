"""Topic 79: the comparisons `bits` of t79_run.py once more, with the trainer that the main part was made with            (Python with PyTorch)

`bits` was run with the version t79_learn-97fb1e83.py. One line changed after it (how the rates of runs with different rates are rounded), and its entry in tested.json was then set by hand. This runs the same 17
comparisons, stored runs of topics 61, 69, 72 and f8 bit for bit to pass 300 (tables 100), with the pinned t79_learn.py that every try, gate and part used, and writes HOME/tests/bits-again.json. tested.json stays as it is.
Works on logical processor 20, so that t79_run.py can go on beside it.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t79_run as R

K, C = R.K, R.C
C.CORE = 20
C.LOCK = K.DATA / "lock20"
os.environ["T51_CORE"] = "20"
C.begin("test bits again")
T, held = R.learner(), []


def say(name, good, text=""):
    held.append(dict(name=name, good=bool(good), text=text))
    print(f"{time.strftime('%H:%M:%S')} {'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)


R.test_bits(T, say, T.torch, T.L, T.N, T.M)
R.TURN.end()
C.write(K.TESTS / "bits-again.json", json.dumps(dict(sha=C.sha(K.BIN / "t79_learn.py"), hold=sum(x["good"] for x in held), of=len(held), comparisons=held), indent=1))
print(f"{sum(x['good'] for x in held)} of {len(held)} hold")
sys.exit(not all(x["good"] for x in held))
