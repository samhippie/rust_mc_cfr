# F7: all numbers

uc, quiet (/warmup:100), half (half prediction), free (/freecheck), every (/freecheck:every). Seconds are in passes of the same tree, by its own prices. Medians with exact 95% bands. know: until the user knows; free looks: until the strategy is there.

## fresh (120 trees, 106 to 4801 nodes)

- trees without a price for a check, given the median: 22
- price of half, in passes: 0.914 [0.904, 0.924], quarters [0.893 0.943]
- price of keep_uc, in passes: 0.006 [0.000, 0.011], quarters [0.    0.018]
- price of score, in passes: 0.776 [0.775, 0.777], quarters [0.766 0.789]
- price of solve, in passes: 0.000 [0.000, 0.000], quarters [0. 0.]
- price of keep, in passes: 0.025 [0.022, 0.026], quarters [0.018 0.033]
- price of read, in passes: 0.035 [0.034, 0.035], quarters [0.027 0.042]
- price of point, in passes: 0.083 [0.082, 0.083], quarters [0.065 0.132]
- the program's own seconds for a whole run over the priced ones, uc (71 runs of 5 ms or more, log off): 0.996 [0.988, 1.004]
- the program's own seconds for a whole run over the priced ones, quiet (75 runs of 5 ms or more, log off): 1.002 [0.997, 1.015]
- the program's own seconds for a whole run over the priced ones, free (66 runs of 5 ms or more, log off): 1.002 [0.994, 1.011]

**LINE: YES** [True, True, True] []: free over UC to 1e-6 0.771 [0.697, 0.890]; free over quiet to 1e-3 0.752 [0.704, 0.822]; missing at 1e-10 free 9, UC 11


**know** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 12; 23; 0 | 30; 51; 0 | 78; 105; 3 | 140; 182; 12 | 198; 238; 17 | 358; 312; 26 |
| quiet: median passes; seconds; never | 13; 18; 0 | 28; 36; 0 | 94; 103; 1 | 152; 199; 13 | 210; 275; 16 | 372; 338; 25 |
| half: median passes; seconds; never | 13; 17; 0 | 42; 45; 0 | 94; 99; 2 | 316; 314; 27 | 474; 454; 37 | 711; 662; 40 |
| free: median passes; seconds; never | 11; 12; 0 | 28; 30; 0 | 70; 75; 1 | 144; 150; 7 | 198; 208; 13 | 294; 257; 18 |
| every: median passes; seconds; never | 10; 11; 0 | 28; 30; 0 | 72; 80; 0 | 142; 155; 9 | 194; 221; 13 | 265; 290; 15 |
| free over uc, seconds | 0.561 [0.524, 0.603] | 0.585 [0.541, 0.665] | 0.732 [0.641, 0.784] | 0.771 [0.697, 0.890] | 0.821 [0.744, 0.865] | 0.799 [0.716, 0.888] |
| free over uc, passes | 1.000 [1.000, 1.111] | 0.937 [0.874, 0.987] | 0.997 [0.917, 1.063] | 1.034 [0.976, 1.087] | 1.000 [0.984, 1.068] | 1.000 [0.980, 1.051] |
| over 2 times quicker : slower, seconds | 41:0 | 35:0 | 23:0 | 15:2 | 12:1 | 18:5 |
| free over quiet, seconds | 0.643 [0.604, 0.687] | 0.752 [0.704, 0.822] | 0.815 [0.744, 0.872] | 0.761 [0.697, 0.862] | 0.797 [0.721, 0.852] | 0.827 [0.694, 0.937] |
| free over quiet, passes | 0.846 [0.833, 0.923] | 0.893 [0.842, 0.929] | 0.855 [0.829, 0.946] | 0.901 [0.835, 0.987] | 0.944 [0.819, 1.000] | 0.951 [0.848, 1.000] |
| over 2 times quicker : slower, seconds | 28:1 | 12:0 | 11:1 | 24:1 | 22:1 | 27:5 |
| free over half, seconds | 0.669 [0.617, 0.712] | 0.750 [0.716, 0.785] | 0.746 [0.687, 0.816] | 0.570 [0.423, 0.728] | 0.589 [0.386, 0.703] | 0.579 [0.329, 0.699] |
| every over free, seconds | 1.000 [1.000, 1.000] | 1.000 [0.969, 1.003] | 0.994 [0.971, 1.005] | 1.021 [1.000, 1.077] | 1.026 [1.000, 1.082] | 1.044 [1.000, 1.109] |
| every over free, passes | 1.000 [1.000, 1.000] | 1.000 [0.962, 1.000] | 0.955 [0.926, 1.000] | 1.000 [0.956, 1.038] | 1.000 [1.000, 1.058] | 1.009 [1.000, 1.057] |
| over 2 times quicker : slower, seconds | 0:0 | 1:1 | 2:3 | 5:8 | 5:6 | 10:8 |
| quiet over uc, seconds | 0.844 [0.781, 0.925] | 0.783 [0.733, 0.834] | 0.872 [0.814, 0.932] | 1.023 [0.996, 1.116] | 1.000 [0.997, 1.060] | 1.000 [1.000, 1.044] |

**free looks** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 11; 21; 0 | 28; 47; 0 | 68; 95; 0 | 131; 190; 3 | 167; 240; 11 | 212; 310; 11 |
| quiet: median passes; seconds; never | 11; 11; 0 | 26; 26; 0 | 72; 72; 0 | 153; 186; 4 | 204; 256; 10 | 262; 330; 10 |
| half: median passes; seconds; never | 11; 10; 0 | 28; 26; 0 | 82; 75; 2 | 286; 261; 27 | 400; 379; 37 | 503; 462; 40 |
| free: median passes; seconds; never | 11; 12; 0 | 27; 29; 0 | 70; 76; 0 | 140; 150; 3 | 193; 209; 9 | 243; 263; 9 |
| every: median passes; seconds; never | 11; 12; 0 | 28; 31; 0 | 76; 84; 0 | 150; 162; 10 | 200; 232; 13 | 260; 296; 14 |
| free over uc, seconds | 0.560 [0.524, 0.584] | 0.678 [0.625, 0.727] | 0.762 [0.709, 0.815] | 0.848 [0.778, 0.907] | 0.844 [0.764, 0.904] | 0.825 [0.761, 0.893] |
| free over uc, passes | 1.000 [1.000, 1.000] | 1.048 [1.000, 1.083] | 1.043 [0.971, 1.100] | 1.053 [1.000, 1.100] | 1.012 [1.000, 1.090] | 1.042 [1.000, 1.080] |
| over 2 times quicker : slower, seconds | 42:0 | 18:0 | 14:1 | 7:2 | 8:1 | 7:1 |
| free over quiet, seconds | 1.091 [1.078, 1.104] | 1.141 [1.087, 1.208] | 1.051 [0.995, 1.084] | 0.942 [0.880, 1.015] | 0.863 [0.837, 0.941] | 0.900 [0.795, 0.947] |
| free over quiet, passes | 1.000 [1.000, 1.000] | 1.048 [1.000, 1.111] | 1.000 [0.953, 1.057] | 0.945 [0.879, 1.000] | 0.947 [0.861, 0.987] | 0.989 [0.877, 1.006] |
| over 2 times quicker : slower, seconds | 2:1 | 1:2 | 5:1 | 10:3 | 12:2 | 13:3 |
| free over half, seconds | 1.166 [1.128, 1.232] | 1.170 [1.114, 1.228] | 0.995 [0.868, 1.099] | 0.722 [0.517, 1.024] | 0.790 [0.462, 0.942] | 0.716 [0.406, 0.920] |
| every over free, seconds | 1.000 [1.000, 1.000] | 1.005 [1.000, 1.008] | 1.032 [1.004, 1.066] | 1.054 [1.006, 1.085] | 1.063 [1.009, 1.090] | 1.053 [1.013, 1.114] |
| every over free, passes | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.064] | 1.000 [1.000, 1.064] | 1.000 [1.000, 1.068] |
| over 2 times quicker : slower, seconds | 0:0 | 0:1 | 1:4 | 3:11 | 1:6 | 1:7 |
| quiet over uc, seconds | 0.515 [0.474, 0.545] | 0.576 [0.539, 0.619] | 0.754 [0.676, 0.806] | 0.943 [0.875, 1.000] | 1.000 [0.913, 1.007] | 1.000 [0.942, 1.008] |
- signal (24), know, seconds: free over UC to 1e-6 0.703 [0.543, 0.923]; free over quiet to 1e-3 0.850 [0.642, 0.964], to 1e-6 0.784 [0.667, 1.035]; never at 1e-10 (free looks) uc 1, quiet 0, free 0
- duel (24), know, seconds: free over UC to 1e-6 0.771 [0.590, 1.000]; free over quiet to 1e-3 0.716 [0.604, 0.820], to 1e-6 0.866 [0.629, 0.972]; never at 1e-10 (free looks) uc 7, quiet 7, free 7
- leduc (24), know, seconds: free over UC to 1e-6 0.683 [0.592, 1.000]; free over quiet to 1e-3 0.717 [0.603, 0.755], to 1e-6 0.685 [0.506, 0.823]; never at 1e-10 (free looks) uc 1, quiet 1, free 1
- liars-dice (24), know, seconds: free over UC to 1e-6 0.758 [0.687, 0.977]; free over quiet to 1e-3 0.715 [0.604, 0.879], to 1e-6 0.767 [0.537, 1.104]; never at 1e-10 (free looks) uc 2, quiet 2, free 1
- goofspiel (24), know, seconds: free over UC to 1e-6 0.859 [0.697, 1.000]; free over quiet to 1e-3 0.948 [0.681, 1.165], to 1e-6 0.818 [0.688, 1.009]; never at 1e-10 (free looks) uc 0, quiet 0, free 0

## other (40 trees, 53 to 4771 nodes)

- trees without a price for a check, given the median: 3
- price of half, in passes: 0.911 [0.902, 0.925], quarters [0.895 0.931]
- price of keep_uc, in passes: 0.012 [0.000, 0.017], quarters [0.    0.023]
- price of score, in passes: 0.800 [0.789, 0.812], quarters [0.776 0.817]
- price of solve, in passes: 0.000 [0.000, 0.000], quarters [0.   0.39]
- price of keep, in passes: 0.026 [0.017, 0.033], quarters [0.016 0.034]
- price of read, in passes: 0.033 [0.029, 0.036], quarters [0.025 0.04 ]
- price of point, in passes: 0.204 [0.133, 0.345], quarters [0.108 0.402]
- the program's own seconds for a whole run over the priced ones, uc (18 runs of 5 ms or more, log off): 0.997 [0.982, 1.011]
- the program's own seconds for a whole run over the priced ones, quiet (17 runs of 5 ms or more, log off): 0.996 [0.992, 1.007]
- the program's own seconds for a whole run over the priced ones, free (16 runs of 5 ms or more, log off): 0.987 [0.977, 1.020]

**SECOND LINE: HOLDS**: free over UC to 1e-6 0.731 [0.623, 0.796]; missing more at 1e-10: -1


**know** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 8; 16; 0 | 31; 49; 0 | 65; 101; 0 | 157; 223; 2 | 228; 319; 3 | 394; 420; 7 |
| quiet: median passes; seconds; never | 9; 14; 0 | 28; 35; 0 | 63; 72; 0 | 144; 181; 3 | 218; 285; 4 | 344; 374; 7 |
| half: median passes; seconds; never | 9; 13; 0 | 42; 45; 0 | 94; 95; 0 | 316; 313; 7 | 711; 676; 13 | 888; 852; 14 |
| free: median passes; seconds; never | 6; 7; 0 | 24; 26; 0 | 64; 70; 0 | 138; 146; 1 | 209; 221; 1 | 307; 301; 3 |
| every: median passes; seconds; never | 6; 7; 0 | 24; 26; 0 | 65; 70; 0 | 156; 176; 1 | 246; 266; 1 | 326; 333; 2 |
| free over uc, seconds | 0.547 [0.455, 0.596] | 0.591 [0.525, 0.645] | 0.683 [0.604, 0.740] | 0.731 [0.623, 0.796] | 0.709 [0.616, 0.821] | 0.711 [0.633, 0.780] |
| free over uc, passes | 1.000 [0.833, 1.000] | 0.968 [0.875, 1.000] | 0.914 [0.862, 1.062] | 0.913 [0.829, 1.000] | 0.943 [0.862, 1.027] | 0.955 [0.811, 0.997] |
| over 2 times quicker : slower, seconds | 17:0 | 11:0 | 7:0 | 4:0 | 6:0 | 8:2 |
| free over quiet, seconds | 0.586 [0.540, 0.703] | 0.706 [0.599, 0.864] | 0.823 [0.701, 0.920] | 0.787 [0.697, 0.874] | 0.752 [0.677, 0.806] | 0.752 [0.621, 0.867] |
| free over quiet, passes | 0.833 [0.684, 1.000] | 0.881 [0.737, 1.000] | 0.886 [0.777, 0.980] | 0.890 [0.810, 1.000] | 0.890 [0.792, 0.955] | 0.917 [0.748, 0.990] |
| over 2 times quicker : slower, seconds | 13:0 | 8:0 | 4:0 | 5:0 | 7:0 | 9:2 |
| free over half, seconds | 0.618 [0.563, 0.724] | 0.676 [0.630, 0.834] | 0.788 [0.701, 0.902] | 0.435 [0.338, 0.589] | 0.299 [0.201, 0.457] | 0.273 [0.136, 0.462] |
| every over free, seconds | 1.000 [1.000, 1.000] | 1.000 [0.983, 1.011] | 1.005 [0.988, 1.091] | 1.129 [1.002, 1.184] | 1.172 [1.068, 1.290] | 1.180 [1.031, 1.322] |
| every over free, passes | 1.000 [1.000, 1.000] | 1.000 [0.973, 1.000] | 1.000 [0.966, 1.039] | 1.057 [0.975, 1.131] | 1.094 [1.028, 1.207] | 1.105 [1.000, 1.206] |
| over 2 times quicker : slower, seconds | 0:0 | 0:1 | 0:1 | 1:3 | 1:2 | 3:4 |
| quiet over uc, seconds | 0.861 [0.756, 0.994] | 0.760 [0.694, 0.979] | 0.805 [0.741, 0.910] | 0.968 [0.819, 1.039] | 0.973 [0.898, 1.017] | 1.000 [0.938, 1.017] |

**free looks** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 7; 14; 0 | 31; 47; 0 | 65; 98; 0 | 161; 226; 1 | 234; 328; 1 | 314; 436; 2 |
| quiet: median passes; seconds; never | 8; 8; 0 | 26; 26; 0 | 62; 62; 0 | 148; 167; 1 | 223; 273; 1 | 296; 369; 2 |
| half: median passes; seconds; never | 7; 6; 0 | 29; 27; 0 | 82; 76; 0 | 292; 269; 7 | 575; 524; 13 | 784; 720; 14 |
| free: median passes; seconds; never | 7; 7; 0 | 24; 26; 0 | 62; 66; 0 | 144; 154; 1 | 216; 227; 1 | 296; 314; 1 |
| every: median passes; seconds; never | 7; 7; 0 | 26; 27; 0 | 64; 69; 0 | 170; 187; 1 | 252; 272; 1 | 306; 340; 1 |
| free over uc, seconds | 0.497 [0.455, 0.594] | 0.572 [0.469, 0.660] | 0.701 [0.596, 0.740] | 0.752 [0.638, 0.857] | 0.733 [0.619, 0.823] | 0.725 [0.649, 0.805] |
| free over uc, passes | 1.000 [1.000, 1.000] | 0.985 [0.897, 1.000] | 0.937 [0.862, 1.000] | 0.951 [0.863, 1.082] | 0.940 [0.878, 1.032] | 0.949 [0.917, 1.006] |
| over 2 times quicker : slower, seconds | 20:0 | 14:0 | 7:0 | 5:0 | 5:0 | 4:0 |
| free over quiet, seconds | 1.094 [1.086, 1.136] | 1.093 [1.012, 1.144] | 1.018 [0.941, 1.087] | 0.926 [0.824, 1.083] | 0.867 [0.792, 0.984] | 0.810 [0.710, 0.906] |
| free over quiet, passes | 1.000 [1.000, 1.000] | 1.000 [0.949, 1.049] | 1.000 [0.891, 1.053] | 0.951 [0.816, 1.017] | 0.949 [0.850, 0.988] | 0.955 [0.824, 1.000] |
| over 2 times quicker : slower, seconds | 0:1 | 0:0 | 2:0 | 4:0 | 3:0 | 5:0 |
| free over half, seconds | 1.203 [1.177, 1.272] | 1.182 [1.081, 1.216] | 0.913 [0.807, 1.166] | 0.542 [0.436, 0.800] | 0.361 [0.231, 0.580] | 0.329 [0.203, 0.518] |
| every over free, seconds | 1.000 [1.000, 1.000] | 1.009 [1.000, 1.051] | 1.023 [1.000, 1.081] | 1.163 [1.060, 1.274] | 1.207 [1.075, 1.328] | 1.160 [1.085, 1.314] |
| every over free, passes | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.043] | 1.000 [1.000, 1.064] | 1.069 [1.000, 1.200] | 1.119 [1.057, 1.218] | 1.119 [1.000, 1.185] |
| over 2 times quicker : slower, seconds | 0:0 | 0:2 | 0:1 | 1:3 | 1:2 | 1:3 |
| quiet over uc, seconds | 0.458 [0.400, 0.504] | 0.540 [0.466, 0.625] | 0.735 [0.595, 0.789] | 0.805 [0.751, 0.905] | 0.846 [0.771, 0.938] | 0.915 [0.884, 0.963] |
- dear (8), know, seconds: free over UC to 1e-6 0.615 [0.000, 0.965]; free over quiet to 1e-3 0.599 [0.328, 1.570], to 1e-6 0.717 [0.000, 1.336]; never at 1e-10 (free looks) uc 0, quiet 0, free 0
- cards (8), know, seconds: free over UC to 1e-6 0.684 [0.509, 0.902]; free over quiet to 1e-3 0.811 [0.552, 0.917], to 1e-6 0.854 [0.423, 1.064]; never at 1e-10 (free looks) uc 0, quiet 0, free 0
- builders (8), know, seconds: free over UC to 1e-6 0.720 [0.351, 1.000]; free over quiet to 1e-3 0.748 [0.352, 1.031], to 1e-6 0.766 [0.215, 1.000]; never at 1e-10 (free looks) uc 1, quiet 1, free 1
- matrix (8), know, seconds: free over UC to 1e-6 0.759 [0.505, 1.346]; free over quiet to 1e-3 0.890 [0.619, 1.204], to 1e-6 0.729 [0.581, 1.363]; never at 1e-10 (free looks) uc 0, quiet 0, free 0
- uneven (8), know, seconds: free over UC to 1e-6 0.810 [0.502, 1.251]; free over quiet to 1e-3 0.466 [0.409, 1.101], to 1e-6 0.806 [0.000, 1.179]; never at 1e-10 (free looks) uc 1, quiet 1, free 0

## large (8 trees, 20129 to 87583 nodes)

- trees without a price for a check, given the median: 2
- price of half, in passes: 0.926 [0.891, 0.993], quarters [0.897 0.968]
- price of keep_uc, in passes: 0.000 [0.000, 0.000], quarters [0. 0.]
- price of score, in passes: 0.882 [0.814, 0.991], quarters [0.861 0.905]
- price of solve, in passes: 0.040 [0.000, 0.254], quarters [0.029 0.048]
- price of keep, in passes: 0.023 [0.000, 0.073], quarters [0.009 0.035]
- price of read, in passes: 0.020 [0.009, 0.034], quarters [0.019 0.024]
- price of point, in passes: 0.025 [0.009, 0.048], quarters [0.018 0.035]
- the program's own seconds for a whole run over the priced ones, uc (8 runs of 5 ms or more, log off): 1.021 [0.974, 1.100]
- the program's own seconds for a whole run over the priced ones, quiet (8 runs of 5 ms or more, log off): 1.013 [0.978, 1.087]
- the program's own seconds for a whole run over the priced ones, free (8 runs of 5 ms or more, log off): 0.972 [0.945, 1.007]

**know** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 18; 31; 0 | 75; 108; 0 | 208; 277; 0 | 901; 894; 5 | 901; 894; 5 | 1651; 894; 8 |
| quiet: median passes; seconds; never | 24; 31; 0 | 63; 72; 0 | 178; 218; 0 | 818; 871; 4 | 1251; 900; 7 | 1651; 900; 8 |
| half: median passes; seconds; never | 19; 25; 0 | 102; 105; 0 | 256; 244; 4 | 301; 286; 7 | 301; 278; 8 | 301; 278; 8 |
| free: median passes; seconds; never | 19; 21; 0 | 54; 60; 0 | 194; 203; 0 | 855; 840; 3 | 901; 879; 5 | 1651; 879; 8 |
| free over uc, seconds | 0.598 [0.396, 0.727] | 0.658 [0.437, 0.807] | 0.791 [0.610, 0.929] | 0.881 [0.000, 1.382] | 1.000 [0.762, 1.110] | 1.000 [1.000, 1.000] |
| free over uc, passes | 1.082 [0.700, 1.222] | 0.922 [0.580, 1.070] | 0.982 [0.754, 1.140] | 0.955 [0.000, 1.687] | 1.000 [0.901, 1.332] | 1.000 [1.000, 1.000] |
| over 2 times quicker : slower, seconds | 2:0 | 1:0 | 0:0 | 2:0 | 0:0 | 0:0 |
| free over quiet, seconds | 0.641 [0.499, 0.921] | 0.951 [0.744, 1.087] | 0.995 [0.836, 1.298] | 1.000 [0.000, 1.317] | 1.000 [0.000, 1.131] | 1.000 [1.000, 1.000] |
| free over quiet, passes | 0.897 [0.714, 1.000] | 1.107 [0.794, 1.170] | 1.094 [0.883, 1.577] | 1.026 [0.000, 1.464] | 1.000 [0.000, 1.330] | 1.000 [1.000, 1.000] |
| over 2 times quicker : slower, seconds | 1:0 | 0:0 | 0:0 | 1:0 | 2:0 | 0:0 |
| free over half, seconds | 0.719 [0.489, 1.018] | 0.767 [0.483, 1.018] | 0.404 [0.000, 1.071] | 0.324 [0.000, 1.000] | 1.000 [0.000, 1.000] | 1.000 [1.000, 1.000] |
| quiet over uc, seconds | 0.835 [0.548, 1.139] | 0.711 [0.450, 0.832] | 0.778 [0.553, 0.991] | 1.000 [0.000, 1.050] | 1.000 [0.673, inf] | 1.000 [1.000, 1.000] |

**free looks** | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes; seconds; never | 16; 29; 0 | 68; 99; 0 | 162; 220; 0 | 846; 889; 3 | 846; 889; 4 | 1651; 894; 8 |
| quiet: median passes; seconds; never | 18; 18; 0 | 50; 50; 0 | 159; 176; 0 | 797; 861; 2 | 880; 900; 5 | 1651; 900; 8 |
| half: median passes; seconds; never | 17; 16; 0 | 72; 67; 0 | 230; 212; 4 | 301; 276; 7 | 301; 278; 8 | 301; 278; 8 |
| free: median passes; seconds; never | 18; 20; 0 | 55; 60; 0 | 178; 186; 0 | 702; 746; 2 | 838; 880; 4 | 1651; 879; 8 |
| free over uc, seconds | 0.586 [0.478, 0.802] | 0.742 [0.561, 0.910] | 0.762 [0.667, 0.964] | 0.902 [0.000, 1.265] | 1.000 [0.765, 1.132] | 1.000 [1.000, 1.000] |
| free over uc, passes | 1.009 [0.963, 1.125] | 1.061 [0.765, 1.179] | 0.954 [0.810, 1.119] | 0.930 [0.000, 1.548] | 1.000 [0.907, 1.358] | 1.000 [1.000, 1.000] |
| over 2 times quicker : slower, seconds | 1:0 | 0:0 | 0:0 | 1:0 | 0:0 | 0:0 |
| free over quiet, seconds | 1.153 [1.032, 1.268] | 1.242 [1.123, 1.305] | 1.097 [0.689, 1.248] | 1.000 [0.751, 1.358] | 1.000 [0.000, 1.215] | 1.000 [1.000, 1.000] |
| free over quiet, passes | 1.042 [0.950, 1.200] | 1.182 [1.000, 1.243] | 1.107 [0.707, 1.334] | 1.026 [0.790, 1.413] | 1.000 [0.000, 1.375] | 1.000 [1.000, 1.000] |
| over 2 times quicker : slower, seconds | 0:0 | 0:0 | 0:0 | 0:0 | 1:0 | 0:0 |
| free over half, seconds | 1.207 [1.084, 1.423] | 1.098 [0.672, 1.450] | 0.463 [0.000, 1.438] | 0.000 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] |
| quiet over uc, seconds | 0.517 [0.428, 0.669] | 0.584 [0.432, 0.780] | 0.732 [0.583, 1.014] | 0.933 [0.000, 1.071] | 1.000 [0.630, inf] | 1.000 [1.000, 1.000] |
- signal (2), know, seconds: free over UC to 1e-6 0.881 [0.000, inf]; free over quiet to 1e-3 1.029 [0.000, inf], to 1e-6 1.089 [0.000, inf]; never at 1e-10 (free looks) uc 2, quiet 2, free 2
- duel (1), know, seconds: free over UC to 1e-6 0.658 [0.000, inf]; free over quiet to 1e-3 0.744 [0.000, inf], to 1e-6 0.875 [0.000, inf]; never at 1e-10 (free looks) uc 1, quiet 1, free 1
- leduc (2), know, seconds: free over UC to 1e-6 0.500 [0.000, inf]; free over quiet to 1e-3 0.966 [0.000, inf], to 1e-6 0.500 [0.000, inf]; never at 1e-10 (free looks) uc 2, quiet 2, free 2
- dice (2), know, seconds: free over UC to 1e-6 0.500 [0.000, inf]; free over quiet to 1e-3 0.964 [0.000, inf], to 1e-6 1.019 [0.000, inf]; never at 1e-10 (free looks) uc 2, quiet 2, free 2
- goofspiel (1), know, seconds: free over UC to 1e-6 1.382 [0.000, inf]; free over quiet to 1e-3 0.921 [0.000, inf], to 1e-6 1.317 [0.000, inf]; never at 1e-10 (free looks) uc 1, quiet 1, free 1
- the program's own seconds, free looks, to 1e-02: 8 trees where all three arrive, together uc 0.38, quiet 0.25, free 0.29; free over uc 0.656 [0.546, 0.835], free over quiet 1.195 [1.030, 1.448]
- the program's own seconds, free looks, to 1e-03: 8 trees where all three arrive, together uc 1.32, quiet 0.84, free 0.96; free over uc 0.761 [0.544, 0.906], free over quiet 1.213 [1.092, 1.367]
- the program's own seconds, free looks, to 1e-04: 8 trees where all three arrive, together uc 2.82, quiet 2.20, free 2.27; free over uc 0.749 [0.619, 0.957], free over quiet 1.048 [0.668, 1.250]
- the program's own seconds, free looks, to 1e-06: 5 trees where all three arrive, together uc 4.03, quiet 3.71, free 4.46; free over uc 0.764 [0.000, inf], free over quiet 1.002 [0.000, inf]
- the program's own seconds, free looks, to 1e-08: 3 trees where all three arrive, together uc 0.83, quiet 0.69, free 0.66; free over uc 0.775 [0.000, inf], free over quiet 0.949 [0.000, inf]
