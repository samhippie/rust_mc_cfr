# Topic 42, follow-up F5: UC against UCF on large Goofspiel

Made by `python experiments/t42_follow.py tables`; the words and the lines are explained in that script. `goofspiel:6:order=fixed`, at most 5,000 iterations.

**Verdict, by rule: "drop the warning".** New copies 11 to 20: UC solves 10 of 10, UCF 10 of 10. With the three old copies: UC 12 of 13, UCF 13 of 13.

**What the test could have missed.** The chance of each outcome with 10 pairs, if UCF solves every run:

| UC really solves | "say so and bring it to the user" | "the warning stays, with the new counts" | "drop the warning" |
| --- | --- | --- | --- |
| two thirds of its runs | 90% | 9% | 2% |
| half | 99% | 1% | 0% |
| 90% | 26% | 39% | 35% |

## Every run

| Copy | UC: solved | UC: ended at | UC: NashConv there | UC: processor seconds | UCF: solved | UCF: ended at | UCF: NashConv there | UCF: processor seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | yes | 1,251 | 4.7e-13 | 317 | yes | 1,503 | 3.0e-14 | 401 |
| 12 | yes | 1,500 | 4.5e-15 | 403 | yes | 1,250 | 5.0e-13 | 333 |
| 13 | yes | 1,502 | 5.2e-14 | 402 | yes | 1,250 | 1.7e-13 | 319 |
| 14 | yes | 1,251 | 9.9e-13 | 324 | yes | 1,250 | 3.0e-13 | 326 |
| 15 | yes | 1,500 | 4.5e-14 | 384 | yes | 1,500 | 3.9e-14 | 386 |
| 16 | yes | 1,250 | 3.6e-13 | 316 | yes | 1,500 | 8.4e-15 | 382 |
| 17 | yes | 1,500 | 2.0e-14 | 374 | yes | 1,500 | 1.2e-13 | 403 |
| 18 | yes | 1,500 | 4.4e-14 | 362 | yes | 1,500 | 4.3e-14 | 406 |
| 19 | yes | 1,251 | 4.3e-13 | 298 | yes | 1,500 | 1.7e-14 | 406 |
| 20 | yes | 1,250 | 3.9e-13 | 301 | yes | 1,500 | 4.4e-13 | 383 |
| 0 (old) | **no** | 5,000, no stop | 3.0e-09 | 1425, wall | yes | 5,000, no stop | 1.3e-15 | 1340, wall |
| 1 (old) | yes | 5,000, no stop | 6.4e-16 | 1595, wall | yes | 5,000, no stop | 9.6e-16 | 1594, wall |
| -1 (old) | yes | 5,000, no stop | 5.4e-16 | 1597, wall | yes | 5,000, no stop | 1.8e-15 | 1595, wall |

Where both solve (10 copies): UC ends earlier 4 times, at the same checkpoint 3, later 3; iterations to the end, UC over UCF, 0.96 (geometric mean).

## The new runs on the way

The better of the answer's and the last iterate's NashConv, every 500 iterations.

| Copy | Rule | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 | 4,500 | 5,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | UC | 5e-04 | 5e-10 |  |  |  |  |  |  |  |  |
| 11 | UCF | 5e-04 | 2e-10 | 3e-14 |  |  |  |  |  |  |  |
| 12 | UC | 8e-04 | 2e-10 | 4e-15 |  |  |  |  |  |  |  |
| 12 | UCF | 8e-04 | 6e-11 |  |  |  |  |  |  |  |  |
| 13 | UC | 7e-04 | 1e-09 | 5e-14 |  |  |  |  |  |  |  |
| 13 | UCF | 7e-04 | 2e-10 |  |  |  |  |  |  |  |  |
| 14 | UC | 3e-04 | 4e-11 |  |  |  |  |  |  |  |  |
| 14 | UCF | 3e-04 | 1e-10 |  |  |  |  |  |  |  |  |
| 15 | UC | 5e-04 | 8e-10 | 5e-14 |  |  |  |  |  |  |  |
| 15 | UCF | 5e-04 | 5e-09 | 4e-14 |  |  |  |  |  |  |  |
| 16 | UC | 6e-04 | 2e-10 |  |  |  |  |  |  |  |  |
| 16 | UCF | 6e-04 | 1e-10 | 8e-15 |  |  |  |  |  |  |  |
| 17 | UC | 1e-03 | 9e-10 | 2e-14 |  |  |  |  |  |  |  |
| 17 | UCF | 1e-03 | 2e-09 | 1e-13 |  |  |  |  |  |  |  |
| 18 | UC | 5e-04 | 1e-10 | 4e-14 |  |  |  |  |  |  |  |
| 18 | UCF | 5e-04 | 9e-10 | 4e-14 |  |  |  |  |  |  |  |
| 19 | UC | 5e-06 | 2e-10 |  |  |  |  |  |  |  |  |
| 19 | UCF | 5e-06 | 6e-11 | 2e-14 |  |  |  |  |  |  |  |
| 20 | UC | 1e-04 | 2e-10 |  |  |  |  |  |  |  |  |
| 20 | UCF | 2e-04 | 2e-10 | 4e-13 |  |  |  |  |  |  |  |

## The two recorded old runs on the way (copy 0)

The same at every stored checkpoint from 100 on.

| Iteration | UC | UCF |
| --- | --- | --- |
| 100 | 2.0e-02 | 2.0e-02 |
| 178 | 5.1e-03 | 5.1e-03 |
| 316 | 1.6e-03 | 1.6e-03 |
| 562 | 5.2e-04 | 1.1e-04 |
| 1,000 and 1,001 | 3.3e-08 | 1.1e-08 |
| 1,778 | 1.9e-08 | 2.1e-12 |
| 3,162 | 1.6e-08 | 2.1e-12 |
| 5,000 | 3.0e-09 | 1.3e-15 |

## Price

2.11 core-hours, `check` included.

| Run | Processor seconds an iteration | Share of its time with another run of ours beside it |
| --- | --- | --- |
| UC 11 | 0.253 | 0% |
| UCF 11 | 0.267 | 100% |
| UC 12 | 0.269 | 100% |
| UCF 12 | 0.267 | 100% |
| UC 13 | 0.267 | 100% |
| UCF 13 | 0.255 | 100% |
| UC 14 | 0.259 | 100% |
| UCF 14 | 0.260 | 100% |
| UC 15 | 0.256 | 100% |
| UCF 15 | 0.257 | 100% |
| UC 16 | 0.253 | 100% |
| UCF 16 | 0.255 | 100% |
| UC 17 | 0.249 | 100% |
| UCF 17 | 0.269 | 100% |
| UC 18 | 0.241 | 100% |
| UCF 18 | 0.271 | 100% |
| UC 19 | 0.238 | 100% |
| UCF 19 | 0.270 | 100% |
| UC 20 | 0.241 | 100% |
| UCF 20 | 0.255 | 5% |
