# Merge review: issue already present on `main`

**Finding:** With final outturns and no outturn vintages, changing the order of the input rows can change an MSE-weighted forecast. This was reproduced using the estimator from `main` (`0717329`), without the trimming code. This report covers the issue found during the branch review, not a full audit of `main`.

## Forecasts and outturns can be paired with different dates

The [training-data selection on main](https://github.com/bank-of-england/forecast-combo/blob/07173297e5aa4ad342dc24a6947d8ec7da01c260/src/forecast_combo/forecast_combo.py#L1312) selects the same set of dates from forecasts and outturns, but preserves each table's own row order. It then discards the dates and compares the values by position. If the forecasts are ordered Q1, Q2 and the outturns Q2, Q1, the Q1 forecast is scored against the Q2 outturn.

**Reproduction:** Use three quarterly training outturns `[10, 20, 30]`, model A forecasts `[11, 21, 31]`, and model B forecasts `[32, 22, 12]`. For the fourth quarter, A forecasts `41` and B forecasts `12`. Fit both methods for that quarter, then reverse the input rows without changing any dates or values and fit again.

| Input row order | MSE weight on A | MSE-weighted forecast | Plain average |
|---|---:|---:|---:|
| Chronological | 0.9963 | 40.8933 | 26.5 |
| Reversed | 0.0147 | 12.4270 | 26.5 |

**Suggested fix:** Select both training arrays using the same ordered date index before converting them to NumPy. Add a regression test that shuffles the input rows and checks that weights and forecasts stay unchanged.

**Relation to the branch:** Trimming uses these existing training arrays to decide which models survive. That exposes the bug in a trimmed average, but the branch did not introduce the date mismatch.
