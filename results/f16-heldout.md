# Topic 16 follow-up 3: the held-out games

Written by `experiments/f16_heldout.py` before any rule ran on these games. 1. Collects every game string the lab has used: the `game` column of every results/**/*.csv(.gz) (the .csv where both exist; this follow-up's own f16-* files left out), plus every game-like token in results/**/*.md and *.txt and in claude-scratch/research_topics/*.md (topic files). From them, the seeds used by each seeded generator (signal, duel, matrix: `seed=N`) and by each seeded transform (mistake, noise, skew, dup, drop: the last parameter). 2. Draws candidates with E4's generators and transforms (experiments/e4.py candidates(): the same parameter menus) but with seeds from 1,000-99,999, from random.Random(zlib.crc32(b"topic16-heldout")), in a fixed order of families with quotas in proportion to the 192's seeded families (signal 56, duel 35, transformed 56, matrix 19 of 166 -> 10, 6, 10, 4 of 30). Families with fixed game lists (classic poker, liars-dice, goofspiel; 26 of the 192) have no unused instances, so none are drawn; transformed games keep E4's bases (kuhn, leduc, kuhn:6, liars-dice:4, two goofspiel:4 variants, or a fresh signal/duel seed). 3. Keeps a candidate when its string, its generator seed and every transform seed are unused, it builds, it has 20 to 20,000 nodes (E4 allowed 100,000; the cap keeps 480 runs at 50,000 inside the budget, and is fixed here before any run), and it is not degenerate as the 192/84 split defines it (analysis/e4.py: plain CFR's last iterate at 5,000 full-pass iterations has NashConv below 1e-12 times the payoff range). 4. Shuffles the 30 with the same generator: the first 10 are the screen games, the other 20 the report games. Writes results/f16-heldout-games.csv (game, family, base_family, nodes, range, role, cfr's last iterate at 5,000) and results/f16-heldout.md (what was collected and every rejected candidate with its reason), and results/f16-ranges.csv (the 30 games' payoff ranges, for the analyses).

Collected 2006 distinct game strings from the `game` columns of 3191 result CSVs and 1111 game-like tokens from 492 text files (results/**/*.md, *.txt and the topic files).

Seeds already used: signal 85 (largest 948), duel 79 (largest 976), matrix 20 (largest 38), mistake 20 (largest 971), noise 10 (largest 953), skew 17 (largest 998), dup 7 (largest 930), drop 12 (largest 997).

Drawn: 66 candidates; kept 30; rejected 36.

| game | family | base family | nodes | payoff range | role | cfr's last iterate at 5,000 |
|---|---|---|---|---|---|---|
| `signal:seed=1702` | signal | signal | 4801 | 18 | report | 0.552 |
| `signal:seed=98039` | signal | signal | 18271 | 32 | report | 1.43 |
| `signal:seed=61145` | signal | signal | 9241 | 26 | screen | 0.27 |
| `signal:seed=77967` | signal | signal | 811 | 12 | screen | 0.139 |
| `signal:seed=72166` | signal | signal | 253 | 20 | report | 0.0789 |
| `signal:seed=74131` | signal | signal | 3151 | 18 | report | 0.0327 |
| `signal:seed=5024` | signal | signal | 6157 | 12 | screen | 0.104 |
| `signal:seed=96408` | signal | signal | 1177 | 14 | screen | 0.202 |
| `signal:seed=20111` | signal | signal | 16741 | 26 | report | 0.582 |
| `signal:seed=24896` | signal | signal | 18271 | 26 | report | 0.279 |
| `duel:seed=43055` | duel | duel | 161 | 2 | report | 0.0528 |
| `duel:seed=14412` | duel | duel | 11053 | 2 | report | 0.0607 |
| `duel:seed=69329` | duel | duel | 361 | 1.33333 | report | 0.0237 |
| `duel:seed=48229` | duel | duel | 9109 | 2 | screen | 0.00275 |
| `duel:seed=30484` | duel | duel | 1013 | 2 | report | 0.0161 |
| `duel:seed=33341` | duel | duel | 280 | 0.8 | report | 0.0023 |
| `signal:seed=49181+depth:6` | transformed | signal | 505 | 10 | report | 0.13 |
| `kuhn+dup:1:0.5:16306` | transformed | poker | 86 | 4 | screen | 0.0825 |
| `liars-dice:4+noise:0.03:99220+noise:0.3:46535` | transformed | dice | 8177 | 4.04678 | report | 0.0519 |
| `duel:seed=11830+noise:0.03:37217` | transformed | duel | 1964 | 2.17501 | report | 0.0099 |
| `kuhn+drop:0.25:45266+noise:0.1:53408` | transformed | poker | 46 | 4.17427 | report | 0.0455 |
| `goofspiel:4:order=random+depth:6` | transformed | goofspiel | 2581 | 2 | screen | 0.0643 |
| `leduc+depth:4+mistake:15:1:24135` | transformed | poker | 781 | 30 | screen | 0.0494 |
| `liars-dice:4+drop:0.25:8993` | transformed | dice | 7705 | 2 | report | 0.00585 |
| `duel:seed=30810+mistake:15:0.25:40638` | transformed | duel | 10066 | 30 | report | 0.0247 |
| `duel:seed=96408+noise:0.3:52825` | transformed | duel | 361 | 1.90167 | screen | 0.00908 |
| `matrix:seed=53396` | matrix | matrix | 43 | 3.9871 | report | 0.16 |
| `matrix:seed=73649` | matrix | matrix | 26 | 3.61258 | report | 0.0425 |
| `matrix:seed=92635` | matrix | matrix | 37 | 3.67955 | report | 0.151 |
| `matrix:seed=34509` | matrix | matrix | 25 | 3.11515 | screen | 0.141 |

Rejected candidates, in draw order:

- `signal:seed=11341`: 107731 nodes
- `signal:seed=54916`: 75601 nodes
- `signal:seed=6138`: degenerate (cfr's last iterate 0, range 18)
- `signal:seed=98746`: degenerate (cfr's last iterate 1.54e-33, range 14)
- `signal:seed=6364`: degenerate (cfr's last iterate 3.08e-33, range 14)
- `signal:seed=1791`: 47953 nodes
- `signal:seed=43105`: 108865 nodes
- `signal:seed=20545`: degenerate (cfr's last iterate 0, range 26)
- `signal:seed=31890`: degenerate (cfr's last iterate -1.54e-33, range 10)
- `signal:seed=30408`: 75601 nodes
- `duel:seed=2106`: 216874 nodes
- `duel:seed=14164`: 112265 nodes
- `duel:seed=1594`: degenerate (cfr's last iterate 0, range 2)
- `duel:seed=19066`: 20129 nodes
- `duel:seed=33516`: 24098 nodes
- `duel:seed=16614`: degenerate (cfr's last iterate 0, range 0.8)
- `duel:seed=94145`: degenerate (cfr's last iterate 0, range 1.33333)
- `duel:seed=27960`: degenerate (cfr's last iterate 0, range 2)
- `duel:seed=76068`: degenerate (cfr's last iterate 0, range 1.33333)
- `goofspiel:4:order=random+skew:2:44480`: 68245 nodes
- `goofspiel:4:info=winners+dup:2:0.5:59686`: 58522 nodes
- `goofspiel:4:order=random+noise:0.1:35141`: 68245 nodes
- `duel:seed=78901+drop:0.25:27539`: degenerate (cfr's last iterate 0, range 1.6)
- `duel:seed=82640+reveal:0.1+drop:0.5:38867`: 211611 nodes
- `signal:seed=53567+dup:2:0.5:22434`: degenerate (cfr's last iterate 0, range 18)
- `goofspiel:4:order=random+noise:0.3:83625`: 68245 nodes
- `liars-dice:4+dup:1:0.5:76333+mistake:30:0.5:51553`: 26594 nodes
- `signal:seed=38842+noise:0.03:77024`: degenerate (cfr's last iterate 0, range 20.1593)
- `matrix:seed=73882`: 19 nodes
- `matrix:seed=51407`: 7 nodes
- `matrix:seed=34341`: 11 nodes
- `matrix:seed=19902`: 10 nodes
- `matrix:seed=97468`: 13 nodes
- `matrix:seed=50604`: 17 nodes
- `matrix:seed=43083`: 16 nodes
- `matrix:seed=9001`: 7 nodes
