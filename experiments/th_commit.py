"""Commits named files to the theory branches, and nothing else.

    python th_commit.py docs "MESSAGE" PATH ...       pokemon-cfr-theory (documents)
    python th_commit.py lab  "MESSAGE" PATH ...       pokemon-cfr-theory/code/rust_mc_cfr-lab (code and small results)

Paths are seen from the top of that worktree. A deleted file may be named, too. Refused: a branch whose name does not begin with `theory`, a folder, a file over 5 MB, no path at all.
Several helpers share the worktrees, so commits wait for each other. The repository's housekeeping is off, as other sessions use the same store. Nothing is ever pushed.
"""

import msvcrt
import os
import subprocess
import sys

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WHERE = {"docs": TOP, "lab": os.path.join(TOP, "code", "rust_mc_cfr-lab")}
WHO = ["-c", "user.name=Sam", "-c", "user.email=2013799+samhippie@users.noreply.github.com", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "core.safecrlf=false"]
LAST = "\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"


def git(top, *args, quiet=False):
    r = subprocess.run(["git", "-C", top, *WHO, *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode and not quiet:
        sys.exit(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout.strip()


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in WHERE:
        sys.exit(__doc__)
    top, message, paths = WHERE[sys.argv[1]], sys.argv[2].strip(), [p.replace("\\", "/") for p in sys.argv[3:]]
    if os.path.basename(TOP) != "pokemon-cfr-theory" or not git(top, "branch", "--show-current").startswith("theory"):
        sys.exit(f"{top} isn't the theory worktree")
    for p in paths:
        full = os.path.join(top, p)
        if os.path.isabs(p) or p.startswith("..") or os.path.isdir(full):
            sys.exit(f"{p}: name files, seen from {top}")
        if os.path.exists(full) and os.path.getsize(full) > 5e6:
            sys.exit(f"{p}: {os.path.getsize(full) / 1e6:.1f} MB, too large for git. Large output goes to F:/claude-hdd-scratch/theory")
    os.makedirs("F:/claude-hdd-scratch/theory", exist_ok=True)
    with open("F:/claude-hdd-scratch/theory/commit.lock", "a+") as f:
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)                 # tries for ten seconds
                break
            except OSError:
                pass
        git(top, "add", "--", *paths)
        if not git(top, "diff", "--cached", "--name-only", "--", *paths):
            sys.exit("nothing new in these files")
        git(top, "commit", "--only", "-q", "-m", message + LAST, "--", *paths)
        print(git(top, "log", "-1", "--stat", "--format=%h %s", "--stat-width=100"))
