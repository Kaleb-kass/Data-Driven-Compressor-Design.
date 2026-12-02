# Data-Driven Compressor Design

A crank-angle model of a propane (R290) reciprocating compressor with pressure-driven valves, calibrated on published compressor data, with an interactive Streamlit app. Made in the context of the Refrigeration course, M.Sc. Energy Engineering, University of Padova.

![Model against reference data](figures/validation.png)

## How it works

- **Cylinder:** one control volume. Mass and energy balances are integrated over crank angle (Heun, 720 steps per cycle) until the cycle repeats. Propane properties come from CoolProp.
- **Valves:** each valve starts to open when the pressure difference exceeds its cracking pressure; lift then rises linearly to full lift. Flow is `m = CdA · lift · sqrt(2 ρ Δp)`. Pressure losses, opening angles and lift curves are results, not inputs.
- **Suction heating:** a fraction of the electrical input heats the suction gas before the cylinder (hermetic and semi-hermetic machines).
- **Electrical power:** indicated power / electro-mechanical efficiency + a constant loss.

Five parameters are fitted per compressor: clearance, suction valve area, suction heating fraction, electro-mechanical efficiency and constant loss. The discharge valve area is fixed at 0.7 of the suction area.

## Data and results

| | Secop NLE10CN | Bitzer 6G-40.2-40P |
|---|---|---|
| Type | hermetic, 1 cylinder, 10.09 cm³ | semi-hermetic, 6 cylinders, 75 × 55 mm, 126.8 m³/h |
| Source | manufacturer data sheet [1] | published efficiency equations (8) and (9) [2] |
| Used in the fit | 12-point map | 4 corner points of the superheated range |
| Held out | 5 standard rating points | 8 points inside that range |
| Mass flow error, held out: mean / max | 1.8 % / 4.8 % | 0.7 % / 1.4 % |
| Power error, held out: mean / max | 0.8 % / 1.7 % | 0.2 % / 0.3 % |
| Cooling capacity error, held out: mean / max | 1.9 % / 4.9 % | not checked |

Checks: the gas enthalpy rise equals the indicated work within 0.05 %, and going from 720 to 2880 steps changes mass flow and power by at most about 0.1 %.

## Run it

```bash
pip install -r requirements.txt
streamlit run main.py     # app: P-V diagram, valve lift, crank view, maps with CSV export, validation
python calibrate.py       # optional: repeat the calibration and the figure
```

| File | Content |
|---|---|
| `model.py` | compressor model |
| `calibrate.py` | calibration and validation |
| `study.py` | further numerical tests (in progress, no results yet) |
| `diagrams.py` | cycle and methodology figures |
| `main.py` | Streamlit app |
| `data/` | reference data and fitted parameters |

## Limitations

- The fitted parameters are effective values that absorb effects not modelled (leakage, cylinder heat transfer, valve inertia, oil). They are not measurements of the real machines.
- The Secop bore/stroke ratio, all rod lengths and the 2900 rpm speed (taken from a sister Secop model) are assumptions; only the Secop displacement is published for this model.
- The Bitzer reference is a correlation, not raw measurements, so its errors show agreement with that correlation. It covers 0 °C evaporation, 40 to 55 °C condensation and 21 to 35 K superheat here.
- The default valve cracking pressures and lift ranges (see `model.py`) and the 0.7 valve area ratio are also assumptions.
- The discharge temperature assumes an adiabatic cylinder and was not validated.
- Outside the calibrated ranges the model extrapolates. Speed was not validated.

## Sources

1. Secop, technical data sheet NLE10CN (105H6175), R290, in [single pack 195B4104](https://www.secop.com/fr/products/product-selector/single-pack-search/195B4104.pdf). The data belong to Secop; a small set of points is reproduced with attribution.
2. E. Da Riva, D. Del Col, Performance of a semi-hermetic reciprocating compressor with propane and mineral oil, *Int. J. Refrigeration* 34 (2011) 752–763, [doi:10.1016/j.ijrefrig.2010.12.013](https://doi.org/10.1016/j.ijrefrig.2010.12.013). Only the equations and compressor specifications are used.
3. I. H. Bell et al., CoolProp, *Ind. Eng. Chem. Res.* 53 (2014) 2498–2508, [doi:10.1021/ie4033999](https://doi.org/10.1021/ie4033999).

## Author

Kaleb Kassa Lafebo, M.Sc. Energy Engineering, University of Padova · [kalebkassa.com](https://www.kalebkassa.com)
