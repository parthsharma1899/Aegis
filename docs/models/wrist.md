# Wrist model card

## What it is

A gradient-boosted tree (XGBoost) that scores acute stress from wrist signals:
pulse (BVP), skin conductance (EDA) and movement, summarised over 60-second
windows. Every feature is expressed relative to the same person's resting
baseline, so the model reads a change from rest, not an absolute level.

This keeps the owner's design (XGBoost on wrist signals) but is retrained from
scratch; the legacy `biomedical_model.pkl` (the paper's 99.82% model, trained on
one subject with a random split) is not used. Weights are in
`artifacts/wrist/wrist_xgb.json`.

## Features (each relative to the person's 120 s resting baseline)

Heart rate and heart-rate variability (SDNN, RMSSD) from BVP; skin-conductance
level, slope, response rate and response amplitude from EDA. Movement (`acc_std`)
is computed but excluded from the shipped model, because in WESAD the stress task
is performed standing and the others seated, so movement would be a shortcut.

## Training data

WESAD (Schmidt et al., 2018): 15 subjects wearing an Empatica E4, in baseline,
stress (Trier Social Stress Test) and amusement conditions. Stress is the
positive class; baseline and amusement are negative. See `docs/datasets.md`.

## Evaluation

Leave-one-subject-out (train on 14 people, test on the 15th, repeated), by
`scripts/train_wrist.py`. See `results/wrist_loso.md`.

- 981 windows from 15 subjects (311 stress)
- **Out-of-fold accuracy: 0.8899** (majority baseline 0.6830)
- AUC: 0.9512, F1: 0.8218
- No single feature dominates (top importance 0.446, skin-conductance response
  amplitude), unlike the legacy model, which was effectively a single
  skin-temperature cutoff.

## Known limits

- Lab-induced stress in 15 adults on one device (Empatica E4). Real-world
  generalisation is untested.
- **The device matters.** The model is validated on the E4's BVP and EDA units.
  The Aegis wearable uses different sensors (a Grove GSR v1.2 and a MAX30102
  fingertip pulse sensor), and the mapping to the E4's units is unvalidated
  until the Phase 4 pilot.
- Needs at least 60 s per reading; on too-noisy signal (fewer than 30 usable
  heartbeats) it returns "unavailable".

## On the Aegis wearable (live check-in)

In the web app the model is used **without a personal resting baseline**, so a
check-in needs no 2-minute rest. Each 60-second reading is compared with a
*typical* person at rest: the median, over the 15 WESAD subjects, of the
features of their first 120 s of rest (`scripts/fit_wrist_reference.py`, stored
in `src/aegis/models/wrist_reference.json`). The person's own normal is then
learned at the score level by the fusion (v3) after 6 wrist check-ins, as for
text, voice and face. The model and its weights are unchanged.

What this costs, and what to check in the pilot:

- Without a personal baseline the score carries a personal offset (a naturally
  fast pulse reads a little higher). The fusion's per-person baseline is what
  absorbs it.
- Resting skin conductance in WESAD varies 40-fold between people (0.19 to
  8.2 uS), so a typical value is a weak reference for the skin features, and
  finger electrodes read higher than the E4's wrist electrodes.
- The E4's wrist pulse is noisy: resting RMSSD in WESAD comes out near 240 ms
  with this beat detector, against a typical 20 to 80 ms. A clean fingertip
  pulse may therefore look like low heart-rate variability.
- When the skin electrodes are not touching (or their cable is broken), the
  reading is scored from the pulse alone, with the skin features set to the
  typical resting values so they push the score neither way.

Treat the wearable's score as experimental until real recordings from the board
are checked against it.

## Calibration

Platt scaling fitted on the out-of-fold scores; Brier 0.0825 -> 0.0788. See
`results/calibration.md`.
