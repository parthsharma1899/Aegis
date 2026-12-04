"""Readings from the Aegis wearable (ESP32 board) into wrist-model inputs.

The board (firmware/aegis_wearable) sends one line per pulse sample, 50 a second:

    n:<seq>,ir:<raw IR>,gsr:<raw ADC 0-4095>,ax:<g>,ay:<g>,az:<g>,temp:<C>

plus status lines starting with '#'. `parse` reads that text, `check` says why a
recording cannot be scored (no finger on the pulse sensor, electrodes off the
skin, too much movement, readings lost), and `score` runs the wrist model on it.

If the skin-conductance electrodes are not touching (or their cable is broken),
the reading is scored from the pulse alone: the skin features are set to those
of a typical person at rest, so they push the score neither way.

There is no personal resting baseline here: the reading is compared with a
typical person at rest (wrist_reference.json, from WESAD), and the person's own
normal is learned at the score level by the fusion, as for the other signals.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .base import ModalityScore
from .wrist import PRED_MIN_S, Baseline, WristModel, _resample
from .wrist_features import BVP_HZ, EDA_HZ, window_features
from .wrist_windows import FEATURES, _relative

DEFAULT_RATE_HZ = 50.0
MIN_SECONDS = 60.0
CONTACT_IR = 50_000        # below this the pulse sensor has no finger on it
GSR_OPEN_ADC = 2536        # Grove GSR v1.2 reading with nothing touching the electrodes
MAX_LOST = 0.05            # at most 5% of samples lost over USB
MAX_OFF_FINGER = 0.5       # the finger must be on the pulse sensor at least half the time
MAX_MOTION_G = 0.15        # std of acceleration magnitude, in g

_PAIR = re.compile(r"(\w+):([^,]*)")
_RATE = re.compile(r"rate=(\d+(?:\.\d+)?)")
REFERENCE_FILE = Path(__file__).with_name("wrist_reference.json")


@dataclass
class Recording:
    ir: np.ndarray
    gsr: np.ndarray
    acc: np.ndarray        # (N, 3) in g; rows are NaN where the accelerometer failed
    rate: float
    lost: float            # fraction of samples missing (sequence gaps), filled in

    @property
    def seconds(self) -> float:
        return len(self.ir) / self.rate


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse(text: str) -> Recording:
    """Read the board's text. Junk lines are skipped. If the board restarted
    (the sequence number went back), only the last unbroken run is kept. Missing
    sequence numbers are filled by interpolation and counted in `lost`."""
    rate = DEFAULT_RATE_HZ
    rows: list[tuple[int, float, float, float, float, float]] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            m = _RATE.search(line)
            if m:
                rate = float(m.group(1))
            continue
        d = dict(_PAIR.findall(line))
        try:
            n, ir, gsr = int(d["n"]), float(d["ir"]), float(d["gsr"])
        except (KeyError, ValueError):
            continue
        if rows and n <= rows[-1][0]:
            rows = []  # the board restarted: start again from here
        rows.append((n, ir, gsr, _num(d.get("ax", "")), _num(d.get("ay", "")), _num(d.get("az", ""))))

    if not rows:
        return Recording(np.zeros(0), np.zeros(0), np.zeros((0, 3)), rate, 0.0)
    a = np.array(rows, dtype=float)
    seq = a[:, 0]
    full = np.arange(seq[0], seq[-1] + 1)
    lost = 1.0 - len(seq) / len(full)

    def fill(col):
        v = a[:, col]
        ok = ~np.isnan(v)
        if not ok.any():
            return np.full(len(full), np.nan)
        return np.interp(full, seq[ok], v[ok])

    acc = np.stack([fill(3), fill(4), fill(5)], axis=1)
    return Recording(fill(1), fill(2), acc, rate, lost)


def check(rec: Recording, gsr_open: float = GSR_OPEN_ADC) -> Optional[str]:
    """The reason this recording cannot be scored, or None if it can."""
    if rec.seconds < MIN_SECONDS:
        return f"need {MIN_SECONDS:.0f} s of wearable signal, got {rec.seconds:.0f} s"
    if rec.lost > MAX_LOST:
        return "too many wearable readings were lost; check the USB cable"
    if np.mean(rec.ir < CONTACT_IR) > MAX_OFF_FINGER:
        return "the pulse sensor lost contact with your finger"
    mag = np.sqrt(np.nansum(rec.acc ** 2, axis=1))
    if not np.isnan(rec.acc).all() and np.std(mag) > MAX_MOTION_G:
        return "too much movement; keep your hand still on the table"
    return None


def skin_touching(rec: Recording, gsr_open: float = GSR_OPEN_ADC) -> bool:
    """False when the skin-conductance electrodes read open (not on the skin, or
    a broken cable) or zero (a short); the pulse is then used alone."""
    median = float(np.median(rec.gsr)) if len(rec.gsr) else gsr_open
    return 5 < median < gsr_open - 30


def grove_microsiemens(adc, gsr_open: float = GSR_OPEN_ADC) -> np.ndarray:
    """Grove GSR v1.2 raw 12-bit reading -> skin conductance in microsiemens.

    Seeed's formula for the module, R = (1024 + 2x) * 10000 / (open - x) ohms at
    10-bit, is written here at 12-bit: R = (4096 + 2x) * 10000 / (open - x),
    where `open` is the reading with nothing touching the electrodes.
    """
    x = np.asarray(adc, dtype=float)
    denom = np.clip(gsr_open - x, 1e-6, None)
    ohms = (4096.0 + 2.0 * x) * 10000.0 / denom
    return 1e6 / ohms


def signals(rec: Recording, gsr_open: float = GSR_OPEN_ADC) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pulse wave, conductance in uS, acceleration) at rec.rate. The IR reading
    dips on each beat (blood absorbs IR), so it is flipped to peak on each beat
    like the training device's BVP."""
    return -rec.ir, grove_microsiemens(rec.gsr, gsr_open), rec.acc


def gsr_open_adc() -> float:
    return float(os.environ.get("AEGIS_GSR_OPEN", GSR_OPEN_ADC))


def population_baseline() -> Baseline:
    ref = json.loads(REFERENCE_FILE.read_text())
    return Baseline(features=ref["features"], eda_ref=ref["eda_ref"])


def score(model: WristModel, rec: Recording, gsr_open: float = GSR_OPEN_ADC) -> ModalityScore:
    """Run the wrist model on a recording that passed `check`."""
    baseline = population_baseline()
    pulse, conductance, _acc = signals(rec, gsr_open)
    if skin_touching(rec, gsr_open):
        return model.predict(pulse, conductance, rec.rate, rec.rate, baseline)

    # Pulse only: heart-rate features from the reading, skin features of a
    # typical person at rest (from the same reference), so skin is neutral.
    bvp = _resample(pulse, rec.rate, BVP_HZ)
    if len(bvp) / BVP_HZ < PRED_MIN_S:
        return ModalityScore(None, False, "window shorter than 60 s")
    eda = np.full(int(len(bvp) * EDA_HZ / BVP_HZ), baseline.eda_ref)
    feat = window_features(bvp, eda, np.zeros((1, 3)), eda_ref=baseline.eda_ref)
    if feat is None:
        return ModalityScore(None, False, "no steady pulse found; rest your fingertip lightly on the sensor")
    for k in ("eda_mean", "eda_slope", "scr_rate", "scr_amp"):
        feat[k] = baseline.features[k]
    rel = _relative(feat, baseline.features)
    model.load()
    x = np.array([[rel[f] for f in FEATURES]], dtype=float)
    p = float(model._model.predict_proba(x)[0, 1])
    return ModalityScore(round(p, 4), True, "skin sensor not touching: scored from pulse only")
