# Merge review: issues introduced by `feat/trimming`

**Compared:** `main` (`0717329`) to `feat/trimming` (`00629b5`). **Recommendation:** request changes. The 209 targeted tests passed, but the cases below are not covered. The [separate main report](./merge-review-main.md) covers the pre-existing date-alignment bug.

| Priority | Finding | Suggested change |
|---|---|---|
| P2 | **Integer forecasts can select the worse model.** The [MSE calculation](./src/forecast_combo/combinations/trimming.py#L43) squares errors in the input dtype. For `int8` forecasts `[16, 1]` against `0`, it returns losses `[0, 1]` instead of `[256, 1]` and keeps the first model. | Convert the inputs to floating point before subtracting and squaring. Test that integer and floating-point versions of the same forecasts select the same model. |
| P2 | **The audit omits vintages with one available model.** The [trimming guard](./src/forecast_combo/forecast_combo.py#L1403) skips the sole model even though it receives a weight. In a two-vintage example, `b` won the first vintage and only `a` was available in the second. The audit stopped at the first vintage, so the summary still reported `b` as the latest winner. | Record the sole model as kept, and include that vintage in the summary and keep rates. |
| P2 | **The keep count can be one too high.** The [percentage calculation](./src/forecast_combo/trimming.py#L47) keeps 8 of 25 models at 28%, not 7: the floating-point product is just above 7 before the ceiling is taken. | Handle whole-number percentage boundaries without rounding down genuinely fractional results. Test `keep_pct=0.28` with 25 models. |
| P3 | **Fit identity ignores the order used to break ties.** The [configuration key](./src/forecast_combo/forecast_combo.py#L48) sorts source names. Reversing two tied sources under the same label changed the forecast from `6` to `9`, but the conflict check treated the fits as identical. The write then failed with a duplicate-record error. | Preserve source order in the configuration key for trimmed fits. Keep the existing behavior for untrimmed fits. |

**Cold-start behavior needs a documented decision.** With two available models, no training observations, and the default 50% keep rate, the [fallback](./src/forecast_combo/forecast_combo.py#L1407) gives both models equal weight in a trimmed average. The [documented rule](./docs/methods.md#trimming) says one is kept. If an untrimmed average is the intended fallback, document and test that exception; otherwise do not emit it as a trimmed result.

**Resolved since review:** The first-stage restriction was removed. A stage can now rank a fitted child as one input alongside raw models, without changing the child's fit.
