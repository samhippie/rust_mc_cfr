# Topic 62: the recount

Written by `t62_recount.py`, which shares no code with the scripts it checks.

- agrees: 38 parts with 260 runs, as the plan and its amendments list them
- agrees: the settings the trainer used, in all 46 parts
- agrees: exact play found by trying has an error of at most 5e-17
- agrees: and makes the bluffs a pass the dial's (off by 4e-16)
- agrees: both copies' errors by their chances are the trainer's own NashConv in all 51,340 readings it wrote while training (off by at most 4e-08, its single precision)
- agrees: the games drawn fit the policies that drew them in each part: mean square of the standardised differences by leaf and 20 passes 0.95 to 1.02, largest 4.4
- agrees: 13,000 scores: errors off by at most 5e-11, calls by 5e-11, bluffs seen by 0e+00
- agrees: P1: 0.2051 and 0.0992, holds
- agrees: P2: 0.0032 and 0.0030, holds
- agrees: P4: 0.0004 and 0.0015, not the rule
- agrees: P3: 2.19 (1.88 to 2.61) and 8.30 (7.22 to 9.72), holds; bands with other draws, within 6%
- agrees: P5: 9.31 (6.15 to 14.19), guide
- agrees: the page names these verdicts
- agrees: the look at the cause: 10 cells, error and call at 50 passes each (off by at most 5e-11): 0p045 0.2051, 0p045-common 0.1461, 0p045-common-fromexact 0.0002, 0p045-fromexact 0.0481, 0p045-third 0.0107, 0p1 0.0992, 0p1-common 0.1245, 0p1-common-fromexact 0.0003, 0p1-fromexact 0.0424, 0p1-third 0.0125
- agrees: amendment 19: 0.1370 and 0.0807, only later; settings, the trainer's readings and the table by pass (off by at most 4e-08)

*Seeds with a reading under half of the right chance to call, passes 520 to 1,000:* table-same-300-0p045 0 of 5; table-same-10-0p045 0 of 5; table-same-1-0p045 0 of 5; table-same-0p3-0p045 9 of 10; table-same-0p1-0p045 1 of 5; net-same-300-0p045 0 of 5; net-same-10-0p045 1 of 5; net-same-1-0p045 1 of 5; net-same-0p3-0p045 0 of 10; net-same-0p1-0p045 1 of 5; net-opposite-300-0p045 0 of 5; net-opposite-10-0p045 0 of 5; net-opposite-1-0p045 0 of 5; net-opposite-0p3-0p045 0 of 10; net-opposite-0p1-0p045 0 of 5; table-cost96-0p3-0p045 0 of 10; table-cost90-0p3-0p045 2 of 10; table-cost33-0p3-0p045 2 of 10; table-opposite-0p3-0p045 7 of 10; table-same-300-0p1 0 of 5; table-same-10-0p1 0 of 5; table-same-1-0p1 0 of 5; table-same-0p3-0p1 2 of 10; table-same-0p1-0p1 0 of 5; net-same-300-0p1 0 of 5; net-same-10-0p1 0 of 5; net-same-1-0p1 0 of 5; net-same-0p3-0p1 0 of 10; net-same-0p1-0p1 0 of 5; net-opposite-300-0p1 0 of 5; net-opposite-10-0p1 0 of 5; net-opposite-1-0p1 0 of 5; net-opposite-0p3-0p1 0 of 10; net-opposite-0p1-0p1 0 of 5; table-cost96-0p3-0p1 0 of 10; table-cost90-0p3-0p1 0 of 10; table-cost33-0p3-0p1 1 of 10; table-opposite-0p3-0p1 3 of 10.

*Median odds of fold to call, tables, 0.3 bluffs a pass:* table-same-0p3-0p045 1.959; table-cost96-0p3-0p045 0.005663; table-cost90-0p3-0p045 0.2963; table-cost33-0p3-0p045 1.521; table-same-0p3-0p1 0.3797; table-cost96-0p3-0p1 0.00265; table-cost90-0p3-0p1 0.05166; table-cost33-0p3-0p1 1.249.
