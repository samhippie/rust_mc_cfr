# F4, seen afterwards: 150 fresh trees

**Counted again.** To 1e-3 over half prediction 0.955 [0.900, 1.000], to 1e-6 over UC 0.810 [0.731, 0.914], not at 1e-10: uc 12, q30 12, q100 11, q300 10, half 37, c23 19

**Games that only one of two arms misses** (quiet UC : the other)
- to 1e-06: uc 0 : 2, c23 0 : 5, half 0 : 9
- to 1e-08: uc 2 : 2, c23 2 : 9, half 1 : 22
- to 1e-10: uc 1 : 2, c23 2 : 10, half 0 : 26

**Only the average (or last restart point) is read,** quiet UC over UC and over half prediction read the same way
- to 1e-02: over UC 0.500 [0.467, 0.500], over half prediction 1.000 [1.000, 1.000], over quiet UC read both ways 1.100 [1.000, 1.133]
- to 1e-03: over UC 0.562 [0.520, 0.597], over half prediction 0.958 [0.900, 1.000], over quiet UC read both ways 1.000 [1.000, 1.000]
- to 1e-04: over UC 0.679 [0.611, 0.735], over half prediction 0.847 [0.799, 0.897], over quiet UC read both ways 1.000 [1.000, 1.000]
- to 1e-06: over UC 0.883 [0.788, 0.954], over half prediction 0.668 [0.590, 0.784], over quiet UC read both ways 1.000 [1.000, 1.000]

**The run ends when it knows that it is there.** UC knows by its own checks. The others are looked at after 1, 2, 3, 4, 6, 9, 13, 19, ... passes, and a look costs 1 pass (at the average) or 2 (at the last strategy, too)
- to 1e-02, 1 a look: quiet UC over UC 0.886 [0.844, 0.931], over half prediction 1.000 [1.000, 1.000]; median passes UC 22, quiet 20, half 15; sums 3532, 2986, 2866
- to 1e-02, 2 a look: quiet UC over UC 1.092 [1.022, 1.167], over half prediction 1.000 [1.000, 1.000]; median passes UC 22, quiet 27, half 21; sums 3532, 3651, 3488
- to 1e-03, 1 a look: quiet UC over UC 0.737 [0.692, 0.812], over half prediction 1.000 [1.000, 1.000]; median passes UC 56, quiet 37, half 37; sums 10232, 8125, 8991
- to 1e-03, 2 a look: quiet UC over UC 0.900 [0.852, 0.955], over half prediction 1.000 [1.000, 1.000]; median passes UC 56, quiet 46, half 46; sums 10232, 9216, 9892

**After the recount: its price for looks on these 150 trees,** in seconds (a pass is 1, a check or look 0.78). Quiet UC over UC
- to 1e-03, looks at the average: 0.781 [0.734, 0.845]; sums 9379, 7610
- to 1e-06, looks at the average: 1.010 [0.945, 1.050]; sums 134675, 131332
- to 1e-06, looks at average and last strategy: 0.970 [0.905, 1.065]; sums 134675, 131783
