# Sharpness of the equilibrium against PDCFR+'s progress

136 games with mixed equilibria and at most 400 sequences a player. Sharpness: how fast a strategy's guarantee falls (over the payoff range) as it leaves the equilibrium set, from how the ranges of near-optimal strategies grow between 1e-6 and 1e-5 below the value. PDCFR+'s NashConv after 5,000 iterations (E9), over the payoff range, log10 (-16 is the floor).

**Rank correlations with PDCFR+'s log NashConv** (average; last iterate)

- log_sharpness: -0.67; -0.62
- infosets: +0.32; +0.42
- entropy: +0.10; +0.23
- gap_median: -0.34; -0.27
- reach_min: -0.35; -0.46

**By quarter of sharpness** (medians, log10)

| Quarter | Games | Sharpness | Average's NashConv | Last iterate's | Last iterate at the floor |
|---|---|---|---|---|---|
| flattest quarter | 34.0 | -4.5 | -6.1 | -5.4 | 24% |
| third | 34.0 | -3.5 | -11.5 | -16.0 | 74% |
| second | 34.0 | -2.6 | -15.1 | -16.0 | 91% |
| sharpest quarter | 34.0 | -1.9 | -15.5 | -16.0 | 97% |
