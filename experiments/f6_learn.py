"""Follow-up F6: topic 69's trainer call with the values' own rate            (C:/Users/Sam/.venvs/t29-torch; the same arguments as t69_learn.py)

Only for settings with value:table. The trainer then keeps the values in a table of their own at rate 0.003333, whatever `rate` says, but expects the model's own values to be used as well. Here they aren't parameters any more.
At scale:each and the plain rate this must be the stored table bit for bit (f6_tests.py)."""

import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t69/bin")
import t69_learn as T


class Chances(T.L.Table):
    def __init__(self, game, seeds):
        super().__init__(game, seeds)
        zero = self.values.detach().clone()
        del self.values
        self.register_buffer("values", zero)


Usual = T.L.Table


def switch(variant):
    T.L.Table = Chances if ",value:table," in variant else Usual


if __name__ == "__main__":
    switch(sys.argv[5])
    T.train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
