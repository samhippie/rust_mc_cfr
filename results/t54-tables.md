# Topic 54, tables

Written by `experiments/t54_tables.py main`; how every number is made is described there. *Opened:* the network opens door B, where refusing is right, with more than 60% at some reading after pass 200. 20 runs a version, 1,000 passes.

## The result

**The pilot opened 1 of 20, the version with three A doors 3 of 20.** Going on needed more than 3 in one of them. So the topic ends here, and the ten other cells weren't run.

| Question | Result | Verdict |
|---|---|---|
| **P1.** Does the network open door B? Holds from 10, against up to 3 | 1 of 20, with three doors 3 | **against**, with three doors **against** |
| P2 to P4, and the controls | not run | none |

**Three doors land exactly on the line:** one more opened run and the other cells would have been run.

![The guard's answers at both kinds of door, by training pass](t54-curves.png)

## The two versions

| | One A door, h = 0.2 (pilot) | Three A doors, h = 0.1, 0.2, 0.4 |
|---|---|---|
| Opened by pass 600 | 0 | 0 |
| **Opened by pass 1,000** | **1** | **3** |
| Over 60% at pass 1,000 itself | 0 | 2 |
| Opened if every pass counts, not only the readings | 2 | 3 |
| Averaged weights, opened by pass 1,000 | 0 | 2 |
| Mean error after pass 200, in payoffs | 0.0002 | 0.0143 |
| The same, only runs that stayed shut | 0.0001 | 0.0010 |
| All runs, averaged weights | 0.0003 | 0.0099 |
| Visits at B fall below 1 a pass after pass | 74 (43 to 107) | 54 (41 to 107) |
| Opens B at that moment | 0.5% (under 0.1% to 5.9%) | 0.5% (0.2% to 6.1%) |
| Opens B after pass 200 | 6.5% (0.3% to 22%) | 7.0% (0.9% to 17%) |
| Opens B after pass 1,000 | 0.6% (under 0.1% to 24%) | 16% (1.2% to 90%) |
| Highest reading after pass 200 | 13% (0.2% to 72%) | 26% (3.5% to 94%) |

Single numbers with brackets: median, lowest and highest of the 20 runs. The visitor's best answer changes only when B stands open more than 60% of the time, so an answer that drifts to 40% costs nothing.

## The runs that opened (exploring)

Answers as log-odds of opening, ln(open / refuse): 0 is 50%, 0.4 is 60%, 4.6 is 99%. The A doors' mean. *From:* the pass after which visits at B end. *To:* the first reading over 60%.

| Version | Seed | From pass | To pass | Answer at A | Answer at B | Passes over 60% after 200 |
|---|---|---|---|---|---|---|
| One A door | 5 | 103 | 756 | 3.0 to 11.2 | -2.8 to 0.9 | 7 |
| Three A doors | 8 | 53 | 609 | 2.3 to 11.9 | -6.3 to 0.5 | 365 |
| Three A doors | 9 | 49 | 805 | 2.3 to 15.0 | -5.7 to 0.4 | 187 |
| Three A doors | 10 | 99 | 840 | 2.3 to 13.5 | -4.8 to 0.5 | 99 |

**The runs that stayed shut saw the same growth at A.** Median moves from the end of visits to pass 1,000: with one A door +9.4 at A and -0.8 at B, with three +11.3 and +3.0.

## Does B move when A does? (exploring)

After each copy the answer at A jumps to its new place within a few passes. Moves in log-odds, added up over the passes named, mean over the runs and, after pass 200, over the eight copies:

| | Passes since the copy | A moves | B moves |
|---|---|---|---|
| One A door, passes 101 to 200 | 1 to 5 | +1.36 | +1.79 |
| One A door, passes 101 to 200 | 6 to 20 | +0.62 | -0.20 |
| One A door, passes 101 to 200 | 21 to 100 | +0.03 | +0.18 |
| One A door, passes 201 to 1000 | 1 to 5 | +0.80 | +0.02 |
| One A door, passes 201 to 1000 | 6 to 20 | +0.13 | -0.09 |
| One A door, passes 201 to 1000 | 21 to 100 | +0.02 | -0.31 |
| Three A doors, passes 101 to 200 | 1 to 5 | +1.24 | +1.75 |
| Three A doors, passes 101 to 200 | 6 to 20 | +0.90 | -0.47 |
| Three A doors, passes 101 to 200 | 21 to 100 | +0.05 | +0.24 |
| Three A doors, passes 201 to 1000 | 1 to 5 | +1.06 | +0.25 |
| Three A doors, passes 201 to 1000 | 6 to 20 | +0.10 | +0.01 |
| Three A doors, passes 201 to 1000 | 21 to 100 | -0.01 | -0.14 |

## Visitors who still came to B (exploring)

After pass 200 a visitor still turned up at B now and then, one or at most two among a pass's 50,000 games. Drawn again from each run's own random numbers (`t54_visits.py`):

| | One A door, h = 0.2 (pilot) | Three A doors, h = 0.1, 0.2, 0.4 |
|---|---|---|
| Passes with a visitor at B, of 16,000 | 33 | 141 |
| Of them after pass 600 | 2 | 18 |
| Runs with at least one | 20 of 20 | 20 of 20 |
| B's median move in such a pass, log-odds | -0.76, down in 97% | -0.31, down in 87% |
| In all other passes | -0.000, down in 51% | +0.011, down in 38% |
| Falls by more than 1 in one pass | 34, 12 with a visitor | 20, 20 with a visitor |
| Rises by more than 1 in one pass | 22, 0 with a visitor | 1, 1 with a visitor |
