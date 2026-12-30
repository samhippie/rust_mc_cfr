Number checks for T55-proofs.md, by th55_proofs.py.

```
1. EIGENVALUES of a pass beside a rest point, 200 tables: 1 four times (two lengths, two free directions), the cubic of 1.2 for each rotation, 0 for the rest. Largest gap 3.4e-10. All others inside the unit circle exactly if h < 1: 200 of 200

2. ONE CURVE. 40 tables. Conditions kept from clock 0.1 to 3 at all sizes (shares above 0.02, strength under 0.95 where looked): 11; a share under 0.02 in 13, strength over 0.95 in 28. Last strategy, largest gap over clocks 0.1, 0.3, 1, 3 between neighbouring sizes, median (worst)
   0.01 against 0.001: conditions kept: error/size 3.6e+00 (4.5e+00), plays 1.5e-02 (2.5e-02); the others: error/size 4.7e+00 (7.0e+01), plays 2.1e-02 (1.2e-01)
   0.001 against 0.0001: conditions kept: error/size 1.7e-04 (7.4e-04), plays 3.1e-04 (8.0e-04); the others: error/size 1.5e-02 (3.0e+02), plays 2.9e-03 (3.2e-02)

3. THE TIMED LADDER, error asked for: size/100. First rung (size 0.01) to a third of it: 39 of 40 tables there within 60,000 passes, median 16887, the average taken over in 38. Then a FIXED number of passes a rung. Last strategy's error/(size/100) at the rungs' ends, sizes 1e-3, 1e-4, .. 1e-8, median (worst)
   20 passes a rung, strength .3 to .95, shares over .02 (26): 0.32 (16), 0.33 (17.7), 0.33 (17.8), 0.33 (17.9), 0.33 (17.9), 0.33 (17.9)
   20 passes a rung, the others (13): 34.60 (764), 69.46 (1.23e+04), 79.78 (1.63e+05), 84.51 (1.73e+06), 86.66 (1.45e+07), 87.65 (1.01e+08)
   60 passes a rung, strength .3 to .95, shares over .02 (26): 0.26 (0.487), 0.26 (0.506), 0.26 (0.508), 0.26 (0.508), 0.26 (0.508), 0.26 (0.508)
   60 passes a rung, the others (13): 0.47 (1.57e+03), 0.49 (1.07e+04), 0.49 (2.51e+04), 0.49 (5.36e+04), 0.49 (1.14e+05), 0.49 (2.41e+05)
   200 passes a rung, strength .3 to .95, shares over .02 (26): 0.26 (0.475), 0.26 (0.493), 0.26 (0.495), 0.26 (0.495), 0.26 (0.495), 0.26 (0.495)
   200 passes a rung, the others (13): 0.20 (172), 0.21 (17.6), 0.21 (5.45), 0.21 (4.48), 0.21 (4.41), 0.21 (4.4)

4. THE AVERAGE'S BOUND 6S/t, both players at once, random tables, 7 looks each up to pass 3,000: largest error over bound 0.528, from pass 100 on 0.390

4. THE AVERAGE'S BOUND 6S/t, in turns, random tables, 7 looks each up to pass 3,000: largest error over bound 0.474, from pass 100 on 0.057

4. THE AVERAGE'S BOUND 6S/t, in turns, easy tables with a change of 1e-2, 7 looks each up to pass 3,000: largest error over bound 0.239, from pass 100 on 0.239
```
