#!/usr/bin/env python3
"""Fit the typical resting reference the wrist model uses when a person has no
resting baseline of their own (the live wearable check-in).

The wrist model reads every feature relative to a resting reference. Training
used each WESAD subject's own first 120 s of rest. Here the reference is the
median, across the 15 subjects, of those same resting features, so a reading
is compared with a typical person at rest. The person's own normal is then
learned at the score level by the fusion (v3), as for text, voice and face.

    python scripts/fit_wrist_reference.py     # needs WESAD in data/raw/wesad/WESAD

Writes src/aegis/models/wrist_reference.json (tracked: a handful of numbers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis.data.wesad import EDA_HZ, LABEL_HZ, load_subject, subject_paths  # noqa: E402
from aegis.models.wrist_windows import CAL_S, _extract, _longest_run, _slice  # noqa: E402

WESAD = ROOT / "data" / "raw" / "wesad" / "WESAD"
OUT = ROOT / "src" / "aegis" / "models" / "wrist_reference.json"


def resting_features(subj):
    """The features of the subject's first 120 s of rest, as training used them."""
    run = _longest_run(subj.label, 1)
    if run is None:
        return None
    a = run[0] / LABEL_HZ
    eda = _slice(subj.eda, EDA_HZ, a, a + CAL_S)
    eda_ref = float(np.mean(eda)) if len(eda) else 1.0
    feat = _extract(subj, a, a + CAL_S, eda_ref)
    return None if feat is None else (feat, eda_ref)


def main() -> int:
    paths = subject_paths(WESAD)
    if not paths:
        print(f"WESAD not found under {WESAD}")
        return 1
    rows = []
    for p in paths:
        r = resting_features(load_subject(p))
        if r is not None:
            rows.append(r)
            print(f"{p.stem}: hr {r[0]['hr']:.1f}  rmssd {r[0]['rmssd']:.1f}  eda {r[0]['eda_mean']:.3f} uS")
    keys = list(rows[0][0])
    features = {k: round(float(np.median([f[k] for f, _ in rows])), 6) for k in keys}
    eda_ref = round(float(np.median([e for _, e in rows])), 6)
    OUT.write_text(json.dumps({
        "source": "WESAD wrist (Empatica E4), first 120 s of rest, median over subjects",
        "subjects": len(rows),
        "features": features,
        "eda_ref": eda_ref,
    }, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} from {len(rows)} subjects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
