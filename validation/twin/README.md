# L0 twin with an ensemble Kalman filter

`run.py` (`results.toml`, about 9 minutes) drives the twin of `minor/twin/` with noisy power, core
inlet and outlet temperature. Synthetic data come from the L1 loop model, which differs from the
L0 twin: unknown temperature coefficients (0.8 to 1.2 of design), a reactivity step and a change
of the heat sink, 600 s. 16 cases calibrate one noise factor (by the coverage of the filter alone),
the offset between L1 and L0 of each hidden quantity and the spread the ensemble misses; 30 other
cases, drawn from the same generator and not looked at before, are scored.

| Hidden quantity | Inside 95 %, filter alone | after calibration | rms error | rms of a guess that reads no sensor |
|---|---|---|---|---|
| graphite temperature | 1.00 | 1.00 | 0.75 K | 1.2 K |
| mean core salt temperature | 0.96 | 0.96 | 0.22 K | 1.7 K |
| inserted reactivity | 0.97 | 1.00 | 8 pcm | 14 pcm |
| heat sink fraction | 0.98 | 0.98 | 0.048 | 0.10 |
| temperature feedback factor, filter | 1.00 | 1.00 | 0.14 | 0.14 |
| temperature feedback factor, fit to the record | | 1.00 | **0.065** | 0.14 |

- **Correction.** Results published here before 25 December 2026 used faulty data: the coefficients
  of the L1 plant were changed after its steady state had been computed, so every case began with a
  hidden reactivity step (57 % in power within 10 s at a factor of 0.8). The plant now starts steady
  (`plant` in `run.py`, with a test) and all numbers are new. The guess that reads no sensor became
  better too, because the plant now moves less.
- The filter does not learn the feedback factor. This holds with the corrected data, and also when
  it is told the rod position: it has to guess the heat sink at the same time and trades one for the
  other. It leaves the factor at its first guess and carries its uncertainty (a consider parameter).
- **The factor is found from the whole record when the rod position is known**
  (`minor/twin/feedback.py`). The measured inlet temperature drives a model of the core alone, so the
  heat sink drops out, and the factor is the one whose power curve fits. The error is half that of
  the guess, with a correlation of 0.90 to the truth, and an error of 3 % (assumed) in the rod worth.
- That fit needs a disturbance. In one calibration case nothing much happened (-2 pcm, sink 0.996)
  and it was 0.29 off; most others were within 0.08. The standard deviation it returns warns of
  this, but counts sensor noise only. The interval scored here comes from the calibration cases,
  that one included, and is wide: about ±0.21.
- The intervals of graphite temperature and reactivity are wider than needed.
- Reactivity is better than the guess only after the calibrated offset (16 pcm without it).
- After the outlet sensor fails at 300 s the outlet temperature is predicted with 1.2 K rms,
  98 % inside the interval.
- The noise factor chosen, 4, is the largest tried.
- The standard error of the coverage over the 30 cases is 0.005 or less.

## MSRE natural convection test (U-233)

The pump is off: the flow is taken to grow as the core temperature rise to the power 0.57 (turbulent
buoyancy, from the friction laws of L1; before 28 December 2026 proportional to the rise, which gave
better one-step predictions: 0.41 to 0.53 K and 0.66 to 0.82 K),
and its constant and the heat sink are unknown. The control rods are fixed, so the inserted
reactivity is known and the filter corrects the feedback factor. The faulty synthetic data did not
touch this test. Data every 600 s (ORNL-4396,
digitised). The random walks and the noise factor are those with the highest likelihood of the
outlet readings up to 10800 s; scores are for predictions one step ahead after it.

| Sensor before the step | Twin, rms (4 seeds) | Repeating the last reading, rms |
|---|---|---|
| outlet working | 0.45 to 0.57 K | 0.45 K |
| outlet lost at 10800 s | 0.65 to 1.02 K | 3.27 K |

With the sensor the twin is no better than repeating the reading, which is already at the 0.6 K
reading error of the digitised figure. All points lie inside the interval, about ±8 K (±13 K
without the sensor), wider than needed. This is not an independent test: the buoyancy law and the
correction of the feedback factor were added after the first runs on these data had been seen.
No true value of the hidden state exists.

## Found while building it

- Without a free effective flow the twin could not match the outlet: L1 splits the heat round the
  loop differently. It was 2 K off with the sensor present.
- Ensemble members beyond prompt critical and a temperature feedback turned positive by the
  update made the convection run diverge.
- With the flow as a random walk only, the convection data gave 1.1 K rms and an interval of
  ±24 K. Without correcting the feedback factor there, it was 9 K.
- A noise factor chosen by the coverage after calibration, on the calibration cases themselves,
  came out too small: the offsets fitted on those cases hid it.
