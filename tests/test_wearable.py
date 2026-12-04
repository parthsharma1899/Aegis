import numpy as np
import pytest

from aegis.models import wearable
from aegis.models.wearable import check, grove_microsiemens, parse, population_baseline, signals
from aegis.models.wrist_features import BVP_HZ, EDA_HZ, window_features
from aegis.models.wrist import _resample

RATE = 50


def board_text(seconds=70.0, bpm=72.0, ir_level=95_000, gsr=1800, motion=0.0, drop_every=0, seed=0):
    """Lines as the Aegis board sends them: IR dips on each beat, 50 per second."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    phase = 2 * np.pi * (bpm / 60.0) * t
    beat = np.sin(phase) + 0.25 * np.sin(2 * phase + 0.8)  # main pulse plus a small dicrotic wave
    ir = ir_level - 300 * beat + rng.normal(0, 5, len(t))
    g = gsr + rng.normal(0, 2, len(t))
    az = 1.0 + motion * np.sin(2 * np.pi * 1.5 * t)
    lines = ["#aegis v1 rate=50"]
    for n in range(len(t)):
        if drop_every and n % drop_every == 0 and n:
            continue
        lines.append(f"n:{n},ir:{ir[n]:.0f},gsr:{g[n]:.0f},ax:0.010,ay:-0.020,az:{az[n]:.3f},temp:31.20")
    return "\n".join(lines)


def test_parse_reads_rate_values_and_skips_junk():
    text = "garbage\n#aegis v1 rate=50\nn:0,ir:95000,gsr:1800,ax:0.1,ay:0,az:1,temp:31\nn:1,ir:95010,gsr:1801,ax:,ay:,az:,temp:\n"
    rec = parse(text)
    assert rec.rate == 50
    assert list(rec.ir) == [95000, 95010]
    assert rec.lost == 0.0
    assert not np.isnan(rec.acc[1]).any()  # a failed accelerometer read is filled from neighbours


def test_parse_fills_gaps_and_counts_them():
    rec = parse("n:0,ir:100,gsr:10\nn:3,ir:400,gsr:40\n")
    assert list(rec.ir) == [100, 200, 300, 400]
    assert rec.lost == pytest.approx(0.5)


def test_parse_keeps_the_run_after_a_board_restart():
    rec = parse("n:5,ir:1,gsr:1\nn:6,ir:2,gsr:2\nn:0,ir:9,gsr:9\nn:1,ir:8,gsr:8\n")
    assert list(rec.ir) == [9, 8]


def test_parse_of_nothing_is_empty():
    assert parse("").seconds == 0


def test_good_recording_passes_the_checks():
    assert check(parse(board_text())) is None


@pytest.mark.parametrize("kwargs, words", [
    ({"seconds": 30}, "need 60 s"),
    ({"ir_level": 600}, "pulse sensor"),
    ({"motion": 0.5}, "movement"),
    ({"drop_every": 5}, "lost"),
])
def test_bad_recordings_say_why(kwargs, words):
    assert words in check(parse(board_text(**kwargs)))


def test_grove_conversion():
    us = grove_microsiemens(np.array([500, 1500, 2500]))
    assert np.all(np.diff(us) < 0)            # more sweat -> lower reading -> higher conductance
    assert grove_microsiemens(2536) < 1e-3     # open electrodes: no conductance
    assert 1 < grove_microsiemens(1800) < 20   # a plausible finger reading


def test_pulse_is_flipped_and_heart_rate_recovered():
    rec = parse(board_text(bpm=72))
    pulse, conductance, _ = signals(rec)
    bvp = _resample(pulse, rec.rate, BVP_HZ)
    eda = _resample(conductance, rec.rate, EDA_HZ)
    f = window_features(bvp[: 60 * BVP_HZ], eda[: 60 * EDA_HZ], np.zeros((60 * 32, 3)), eda_ref=float(eda.mean()))
    assert f is not None
    assert f["hr"] == pytest.approx(72, abs=1.5)


def test_population_baseline_loads():
    b = population_baseline()
    assert 50 < b.features["hr"] < 100
    assert b.eda_ref > 0


def test_real_bundle_scores_a_good_recording():
    from aegis.api.bundle import RealBundle, installed

    if not installed()["wrist"]:
        pytest.skip("wrist weights not installed")
    s = RealBundle().score_wearable(board_text())  # the wrist model loads lazily
    assert s.available and 0.0 <= s.score <= 1.0
    s = RealBundle().score_wearable(board_text(ir_level=600))
    assert not s.available and "pulse sensor" in s.reason


@pytest.mark.parametrize("gsr", [2536, 0])
def test_skin_sensor_off_scores_from_pulse_alone(gsr):
    from aegis.api.bundle import RealBundle, installed

    rec = parse(board_text(gsr=gsr))
    assert check(rec) is None and not wearable.skin_touching(rec)
    if not installed()["wrist"]:
        pytest.skip("wrist weights not installed")
    s = RealBundle().score_wearable(board_text(gsr=gsr))
    assert s.available and 0.0 <= s.score <= 1.0
    assert "pulse only" in s.reason


def test_wobbly_finger_is_accepted_but_mostly_off_is_not():
    text = board_text()
    lines = text.splitlines()
    # Lift the finger for 20 of the 70 seconds: still usable.
    wobbly = [ln.replace("ir:9", "ir:3", 1) if 1 + 25 * 50 <= i < 1 + 45 * 50 else ln for i, ln in enumerate(lines)]
    assert check(parse("\n".join(wobbly))) is None
    assert "pulse sensor" in check(parse(board_text(ir_level=600)))


def test_gsr_open_value_can_be_set(monkeypatch):
    monkeypatch.setenv("AEGIS_GSR_OPEN", "2400")
    assert wearable.gsr_open_adc() == 2400
