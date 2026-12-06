# Results summary: heart-rate estimation without ECG (SensSmartTech)

*For the supervisor · 6 December 2026 · interactive details in `07_dashboard/index.html`; full tables in `05_results/tables/paper_tables.xlsx`*

## What was done

We used the public SensSmartTech recordings: 32 healthy volunteers, 338 thirty-second recordings at rest and after treadmill running, with heart rates of 55–181 bpm. Each recording has synchronised ECG, four light-based pulse signals (**PPG**: carotid and brachial, red 660 nm and infrared 880 nm), a heart-sound microphone (**PCG**) and a chest accelerometer (**SCG**, the chest vibration of each heartbeat).

**Steps:**
1. **Reproduce the reference heart rate.** We reproduced the dataset's reference heart rate from the ECG (agreement 0.19 bpm). We also found that the 660/880 nm wavelength tags in the data files are swapped at both PPG sites (carotid and brachial), so all four PPG column labels are affected. We use corrected channel names throughout.
2. **Cut and summarise the signals.** Recordings were cut into 10-second windows (1690 in total). For each channel and window we computed simple heart-rate estimates and signal-quality indicators.
3. **Test sensor combinations and models.** We tested every sensor and channel combination with simple signal processing and 13 machine-learning models: about 1750 evaluated configurations in total.
4. **Score fairly.** Every score is **leave-one-subject-out**: the model is trained on 31 people and tested on the 32nd, for each person in turn. The scores therefore describe performance on *new people*.
5. **Get an unbiased headline.** The headline number comes from **nested cross-validation**: the choice of channels and model settings was repeated inside each training split, so the test person never influenced any choice.

## Headline

> **Without ECG, combining PPG, heart sounds and chest vibration estimates heart rate within 0.82 bpm on average in people the model has never seen (95% range 0.61–1.11 bpm), with 98% of 10-second readings within ±5 bpm.**

## Four key findings

1. **The ECG-free result is accurate and robust.**
   - Average error is 0.82 bpm per 10-s window and 0.76 bpm per 30-s recording.
   - Bland–Altman 95% limits of agreement are −4.2 to +4.4 bpm (95% of individual errors fall in this range).
   - That is 27% better than our earlier best model (better in 29 of 32 people) and half the error of the best simple signal-processing method (no machine learning).
2. **Heart sounds and chest vibration matter most.**
   - The nested procedure picked PCG in 32 of 32 splits, brachial red PPG in 31, the accelerometer in 30 and carotid red PPG in 28.
   - Infrared (880 nm) PPG was almost never chosen and slightly hurts. This is consistent with its lower signal quality.
3. **Better features mattered more than fancier models.**
   - Improving the per-channel heart-rate estimates (feature versions v2 and v3) cut the error by up to 20%.
   - Among tuned models, tree ensembles lead a group that cannot be told apart statistically: random forest, extra trees, XGBoost, and a "gated" model that switches to a robust linear model at very low and very high heart rates. Their typical errors are 0.75–0.80 bpm.
   - Neural networks, nearest-neighbours, SVR and CatBoost were significantly worse.
4. **The remaining errors are concentrated.**
   - They occur at heart rates above 150 bpm, and in one person (subject 9) whose heart-sound signal was very noisy.
   - A new quality-aware feature fixes subject 9 on its own (error 0.95 bpm vs 5.0 bpm), but the models only partly use it yet.

## Main results (Table 2)

| Trust | Method | Avg error (MAE, bpm) [95% range] | Large-miss error (RMSE, bpm) | Limits of agreement (bpm) | Per recording (MAE, bpm) |
|---|---|---|---|---|---|
| **Unbiased** | **ECG-free, nested channel + setting choice (headline)** | **0.82** [0.61–1.11] | **2.17** | −4.16 to +4.35 | **0.76** |
| Optimistic | Gated extra-trees/robust-linear, fixed channels b660+acc+pcg | 0.75 [0.59–0.97] | 2.08 | −3.96 to +4.20 | 0.67 |
| Optimistic | Tuned random forest, same channels | 0.75 [0.59–0.97] | 2.31 | −4.41 to +4.62 | 0.68 |
| Optimistic | Earlier best (Phase 2): extra trees, PPG + accelerometer | 1.12 [0.82–1.56] | 2.95 | −5.64 to +5.91 | 1.00 |
| Optimistic | Best signal processing without machine learning | 1.63 [1.25–2.09] | 5.76 | −11.6 to +10.9 | 1.29 |
| Reference | With ECG allowed (upper bound; not nested) | 0.54 | 1.17 | −2.28 to +2.31 | 0.56 |

**How to read the table:**
- **MAE** is the typical size of the error.
- **RMSE** weighs large misses more heavily, so a big gap between RMSE and MAE means rare large errors.
- **Unbiased** means no choice was made using the test people. **Optimistic** means some design choices were made after seeing results on the same 32 people, which can flatter the score slightly.

The headline is statistically as good as the optimistic rows (p ≥ 0.53), so this optimism turned out to be small. It is significantly better than the Phase 2 model (p = 1.8 × 10⁻⁶) and than simple signal processing (p = 3.9 × 10⁻⁵).

## Three limitations

1. **Same-data design choices.** Feature design and some settings were developed while looking at results from these 32 people. Only an independent test set can confirm the number fully.
2. **Small sample.** With 32 volunteers the uncertainty ranges are wide, and many methods cannot be separated statistically.
3. **The reference comes from ECG.** The models learn to reproduce an ECG-derived heart rate. Methods that use ECG are therefore an upper bound rather than fair competitors.

## Suggested next steps

1. **External validation:** test the frozen headline pipeline on another multi-sensor dataset, or on a few newly recorded participants.
2. **Use signal quality more directly:** let the quality-aware estimate decide when to distrust a sensor (this would target subject-9-type failures).
3. **Report and publish:** write up the ECG-free result as the main finding, with the dashboard figures (journey chart, Bland–Altman plot, channel-selection frequency) and Tables 2–5.
4. **If time allows:** run the nested with-ECG reference (about 4.6 h of compute, skipped here) and give the hyper-parameter search a larger budget.
