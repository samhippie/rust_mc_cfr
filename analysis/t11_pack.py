"""Topic 11: gzip the raw result files (as analysis/e19.py does), so the analysis scripts can
run from the .gz files alone.

    python analysis/t11_pack.py
"""

import gzip
import shutil
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    for raw in sorted(RESULTS.glob("t11-*.csv")):
        packed = RESULTS / f"{raw.name}.gz"
        # gzip stores a time, so rewriting unchanged data would change the file
        if packed.exists():
            with gzip.open(packed, "rb") as old:
                if old.read() == raw.read_bytes():
                    continue
        with open(raw, "rb") as src, gzip.open(packed, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print("packed", packed.name)


if __name__ == "__main__":
    main()
