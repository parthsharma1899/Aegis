#!/usr/bin/env python3
"""Record the Aegis wearable over USB to a file, with a live summary each second.

    python scripts/record_wearable.py --port /dev/cu.usbserial-0001 --seconds 300 --out data/wearable/rest.txt

The file holds the board's lines exactly as sent (see firmware/aegis_wearable), so
it can be replayed through aegis.models.wearable or attached to a check-in. With
--score, the last 60 s are scored by the wrist model at the end.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis.models.wearable import CONTACT_IR, gsr_open_adc, grove_microsiemens  # noqa: E402

PAIR = re.compile(r"(\w+):([^,]*)")


def summary(rows: list[dict], gaps: int, elapsed: float) -> str:
    if not rows:
        return f"t={elapsed:5.0f}s  no readings yet"
    ir = sum(r["ir"] for r in rows) / len(rows)
    gsr = sum(r["gsr"] for r in rows) / len(rows)
    us = float(grove_microsiemens(gsr, gsr_open_adc()))
    contact = "finger ON " if ir >= CONTACT_IR else "finger OFF"
    return (f"t={elapsed:5.0f}s  {len(rows):3d}/s  ir={ir:8.0f} {contact}  gsr={gsr:5.0f} ({us:5.2f} uS)"
            + (f"  LOST {gaps}" if gaps else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", required=True, help="serial port, e.g. /dev/cu.usbserial-0001")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--score", action="store_true", help="score the last 60 s at the end")
    args = ap.parse_args(argv)

    import serial

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    start = time.time()
    tick, rows, gaps, last_n = start + 1, [], 0, None
    with serial.Serial(args.port, args.baud, timeout=0.5) as ser, open(out_path, "w") as out:
        ser.reset_input_buffer()
        while time.time() - start < args.seconds:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                out.write(line + "\n")
                lines.append(line)
                d = dict(PAIR.findall(line))
                try:
                    n, row = int(d["n"]), {"ir": float(d["ir"]), "gsr": float(d["gsr"])}
                except (KeyError, ValueError):
                    if line.startswith("#error"):
                        print(line, flush=True)
                    n = None
                if n is not None:
                    if last_n is not None and n > last_n + 1:
                        gaps += n - last_n - 1
                    last_n = n
                    rows.append(row)
            now = time.time()
            if now >= tick:
                print(summary(rows, gaps, now - start), flush=True)
                tick, rows, gaps = tick + 1, [], 0
    print(f"saved {len(lines)} lines to {out_path}")

    if args.score:
        from aegis.api.bundle import RealBundle

        data_lines = [ln for ln in lines if ln.startswith("n:")]
        last = "\n".join(data_lines[-int(60 * 50) - 50:])
        score = RealBundle().load().score_wearable(last)
        print(f"wrist score (last 60 s): {score.score}  available={score.available}  {score.reason or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
