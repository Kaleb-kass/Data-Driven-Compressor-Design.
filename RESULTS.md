# Numerical test results

From `study.py` (model with wall heat exchange, fits at 720 steps per cycle; 2880 without valve losses). Raw values: `results/results.json`. Errors are mean / max.

**Verification.** Power at 720 vs 5760 steps: 0.04 % (Secop), 0.10 % (Bitzer). Energy balance 0.06 % and 0.46 %. Ideal limit: difference from the exact isentropic cycle falls to 0.03 % (volumetric efficiency) and 0.10 % (work).

**Held-out points.** Secop, 5 rating points: mass flow 1.9 % / 5.0 %, power 0.8 % / 1.5 %, capacity 1.9 % / 5.0 %. Bitzer, 8 points of the published equations: 0.7 % / 1.3 % and 0.1 % / 0.3 %.

**Stability.** Leave-one-out: mass flow 2.7 % / 6.1 %, power 1.0 % / 2.9 %. Random starts: 6 of 8 reach the same optimum. Correlations up to 0.93; constant loss uncertain by 78 %.

**Removing one part (Secop, held-out mean: mass flow, power; fit cost).** Full 1.9 %, 0.8 % (0.0041). No wall heat exchange 1.8 %, 0.9 % (0.0041). No constant loss 1.7 %, 1.5 % (0.0042). No valve losses 2.1 %, 2.3 % (0.0122). No suction heating 2.7 %, 3.0 % (0.0123).

**Against regressions on pressure ratio (6 tests).** Power: better than the quadratic version in 5, than the linear one in 6. Mass flow: worse in 5. Cold to warm is the clearest failure (power 7.0 % vs 2.1 %).

| Fitted on → tested on | Mass flow: model / regression (%) | Power: model / quadratic / linear (%) |
|---|---|---|
| map → rating points | 1.9 / 1.7 | 0.8 / 1.6 / 2.8 |
| 45 → 55 °C condensing | 5.2 / 4.4 | 1.9 / 2.7 / 3.3 |
| 55 → 45 °C condensing | 3.9 / 3.7 | 1.8 / 2.0 / 2.8 |
| te ≤ −20 → te ≥ −10 °C | 4.3 / 1.6 | 7.0 / 2.1 / 7.4 |
| te ≥ −10 → te ≤ −20 °C | 3.5 / 3.6 | 2.4 / 386 / 16.6 |
| leave-one-out | 2.7 / 2.3 | 1.0 / 2.0 / 3.5 |

**Known limits.** Fitted suction heat (143 W at −10/45 °C) exceeds the modelled losses (118 W). Discharge temperature of the Secop machine is not predicted. Mass flow is 9 % too high at 5 K superheat (Bitzer). Speed and cylinder pressure are not validated.

**Plausibility checks (not part of `study.py`).** Data sheet capacity agrees with its mass flow within 0.4 % at all 17 points. Gas speed in the Secop valves reaches Mach 0.45 to 0.7; refitting with a compressible valve formula gives the same cost (0.0041) and held-out errors of 1.8 % and 0.9 %. The gas in the cylinder stays superheated (at least 3.4 K) in the five cycles checked. Suction heating is 31 K for Secop (28 K measured for an R22 hermetic machine, cited by Da Riva and Del Col) and 0.1 K for Bitzer (they estimate 11 to 15 K), so the Bitzer value is not plausible.
