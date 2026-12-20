# Topic 11, P2: PCA of the tier-2 traits on the LP games

Written by analysis/t11_pca.py. 21 traits on 136 LP games; complete cases 128. Main analysis: Spearman (ranks), complete cases. Components kept: the fewest reaching 80% of the variance, then varimax-rotated; each trait goes to the component of its largest |loading|.

Missing before dropping: {'margin': 8}

## Summary

| analysis | games | PC1 | PC1-3 | PC1-5 | components for 80% | eigenvalues > 1 | sharpness on | margin on | same component |
|---|---|---|---|---|---|---|---|---|---|
| Spearman, complete cases | 128 | 37.4% | 68.1% | 81.9% | 5 | 5 | RC1 | RC1 | True |
| Pearson on logs, complete cases | 128 | 35.5% | 65.7% | 79.2% | 6 | 5 | RC1 | RC1 | True |
| Spearman, median-filled (136) | 136 | 36.8% | 69.8% | 82.5% | 5 | 5 | RC1 | RC1 | True |

## Varimax loadings, main analysis

| trait | RC1 | RC2 | RC3 | RC4 | RC5 | assigned |
|---|---|---|---|---|---|---|
| sharpness | -0.86 | +0.10 | +0.32 | +0.15 | -0.14 | RC1 |
| face_sharpness | -0.85 | +0.05 | +0.33 | +0.09 | -0.12 | RC1 |
| perturb | +0.61 | +0.15 | -0.55 | -0.35 | +0.04 | RC1 |
| punish_min | -0.69 | +0.41 | +0.42 | +0.14 | +0.08 | RC1 |
| punish_dist_min | -0.70 | +0.38 | +0.44 | +0.17 | +0.01 | RC1 |
| margin | -0.84 | +0.23 | +0.22 | +0.12 | -0.08 | RC1 |
| delta_b | -0.91 | +0.01 | -0.09 | +0.03 | +0.00 | RC1 |
| mix_share | +0.02 | +0.89 | -0.05 | +0.11 | +0.26 | RC2 |
| pure_w | +0.06 | -0.94 | -0.02 | +0.09 | -0.11 | RC2 |
| entropy_w | -0.23 | +0.76 | +0.18 | -0.44 | +0.08 | RC2 |
| support_w | +0.35 | +0.13 | +0.17 | -0.75 | +0.03 | RC4 |
| min_mixed | -0.92 | -0.03 | -0.13 | -0.04 | -0.03 | RC1 |
| evpi | -0.25 | +0.06 | +0.87 | +0.15 | +0.02 | RC3 |
| belief_Hn | +0.27 | -0.62 | +0.08 | -0.42 | +0.16 | RC2 |
| gap_median | -0.12 | -0.25 | -0.12 | +0.17 | -0.77 | RC5 |
| gap_mean | -0.04 | -0.25 | +0.13 | -0.09 | -0.88 | RC5 |
| G_min | -0.08 | +0.05 | +0.95 | -0.07 | -0.02 | RC3 |
| dv | -0.14 | -0.06 | +0.88 | -0.19 | -0.13 | RC3 |
| O | -0.23 | +0.09 | +0.51 | +0.38 | -0.60 | RC5 |
| O_ratio | -0.36 | +0.55 | +0.02 | +0.44 | +0.27 | RC2 |
| luck | -0.00 | -0.03 | -0.49 | -0.57 | +0.27 | RC4 |

Cumulative variance, main analysis: 1: 37.4%, 2: 55.3%, 3: 68.1%, 4: 76.0%, 5: 81.9%, 6: 84.9%, 7: 87.7%, 8: 90.1%

Spearman between sharpness and margin on the complete cases: +0.90.
