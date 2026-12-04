import { useEffect, useRef, useState } from "react";
import { checkWearable } from "../api";
import { type Connection, connect, estimateBpm, parseLine, RATE_HZ, type Sample, serialSupported } from "../wearable";
import { CheckIcon } from "./Icons";

export interface WearableSettings {
  seconds: number;
  contact_ir: number;
  gsr_open: number;
}

const DEFAULTS: WearableSettings = { seconds: 60, contact_ir: 50_000, gsr_open: 2536 };
const TRACE_S = 5;
const KEEP = RATE_HZ * 10; // samples kept for the live view

type State = "idle" | "connecting" | "live" | "recording" | "checking" | "done";

export function WearableCapture({
  reading,
  onReading,
  settings,
}: {
  reading: string | null;
  onReading: (r: string | null) => void;
  settings?: WearableSettings;
}) {
  const cfg = settings ?? DEFAULTS;
  const [state, setState] = useState<State>(reading ? "done" : "idle");
  const [error, setError] = useState("");
  const [hint, setHint] = useState("");
  const [, setFrame] = useState(0); // re-render the live view
  const conn = useRef<Connection | null>(null);
  const recent = useRef<Sample[]>([]);
  const recorded = useRef<string[] | null>(null);
  const stateRef = useRef<State>(state);
  stateRef.current = state;

  const need = Math.round(cfg.seconds * RATE_HZ) + RATE_HZ; // one spare second

  // Redraw ~8 times a second while connected.
  useEffect(() => {
    if (state !== "live" && state !== "recording") return;
    const id = setInterval(() => setFrame((f) => f + 1), 125);
    return () => clearInterval(id);
  }, [state]);

  // Close the port when the card goes away.
  useEffect(() => () => void conn.current?.close(), []);

  const onLine = (line: string) => {
    const s = parseLine(line);
    if (!s) return;
    const r = recent.current;
    r.push(s);
    if (r.length > KEEP) r.splice(0, r.length - KEEP);
    const rec = recorded.current;
    if (rec && stateRef.current === "recording") {
      rec.push(line);
      if (rec.length >= need) void finish(rec);
    }
  };

  const start = async () => {
    setError("");
    setHint("");
    setState("connecting");
    try {
      conn.current = await connect(onLine, (e) => {
        conn.current = null;
        recorded.current = null;
        setError(e ?? "The wearable stopped sending. Connect again.");
        setState((s) => (s === "done" ? s : "idle"));
      });
      setState("live");
    } catch (e) {
      // Closing the port picker without choosing is not an error worth showing.
      if (!(e instanceof DOMException && e.name === "NotFoundError")) {
        setError(e instanceof Error ? e.message : "Couldn't connect to the wearable.");
      }
      setState("idle");
    }
  };

  const record = () => {
    setHint("");
    onReading(null);
    recorded.current = [`#aegis v1 rate=${RATE_HZ}`];
    setState("recording");
  };

  const finish = async (lines: string[]) => {
    recorded.current = null;
    setState("checking");
    const text = lines.join("\n");
    try {
      const result = await checkWearable(text);
      if (result.available) {
        onReading(text);
        setState("done");
      } else {
        setHint(`We couldn't use that reading: ${result.reason}. Please try again.`);
        setState(conn.current ? "live" : "idle");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Couldn't check the reading.");
      setState(conn.current ? "live" : "idle");
    }
  };

  const disconnect = async () => {
    await conn.current?.close();
    conn.current = null;
    recorded.current = null;
    setState(reading ? "done" : "idle");
  };

  if (!serialSupported()) {
    return (
      <div className="capture">
        <p className="note">To use the wearable, open Aegis in Chrome or Edge on a computer and plug the wearable in by USB.</p>
      </div>
    );
  }

  // ---- live values ----
  const r = recent.current;
  const lastSecond = r.slice(-RATE_HZ);
  const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
  const fingerOn = lastSecond.length > 0 && avg(lastSecond.map((s) => s.ir)) >= cfg.contact_ir;
  const gsrNow = avg(lastSecond.map((s) => s.gsr));
  const skinOn = lastSecond.length > 0 && gsrNow > 5 && gsrNow < cfg.gsr_open - 30;
  const bpm = fingerOn ? estimateBpm(r.slice(-RATE_HZ * 8).map((s) => s.ir)) : null;
  const got = recorded.current ? recorded.current.length - 1 : 0;
  const left = Math.max(0, Math.ceil((need - got) / RATE_HZ) - 1);
  const receiving = lastSecond.length > 0;

  return (
    <div className="capture">
      {state === "idle" || state === "connecting" ? (
        <>
          <p className="prompt-label">
            Plug the wearable into this computer by USB. Put one fingertip on the pulse sensor and the two skin
            electrodes on two fingers of your other hand.
          </p>
          <button className="btn secondary" onClick={start} disabled={state === "connecting"}>
            {state === "connecting" ? "Connecting…" : "Connect wearable"}
          </button>
        </>
      ) : state === "done" ? (
        <div className="captured-row">
          <span className="ok"><CheckIcon /> Wearable reading taken</span>
          <button className="btn link" onClick={conn.current ? record : start}>Take again</button>
        </div>
      ) : (
        <>
          <PulseTrace samples={r.slice(-RATE_HZ * TRACE_S)} active={fingerOn} />
          <div className="wearable-status" role="status" aria-live="polite">
            {!receiving ? (
              <span className="hint">Waiting for the wearable…</span>
            ) : (
              <>
                <span className={fingerOn ? "ok" : "warn"}>{fingerOn ? "Pulse sensor: finger on" : "Pulse sensor: place a fingertip on it"}</span>
                <span className={skinOn ? "ok" : "warn"}>{skinOn ? "Skin sensor: touching" : "Skin sensor: not touching (pulse will be used alone)"}</span>
                <span className="bpm">{bpm ? `${bpm} bpm` : "– bpm"}</span>
              </>
            )}
          </div>

          {state === "recording" ? (
            <div className="recording">
              <span className="rec-dot" />
              <span>Sit still, hand resting on the table… {left}s</span>
              <span className="meter" aria-hidden><span style={{ width: `${Math.min(100, (got / need) * 100)}%` }} /></span>
            </div>
          ) : state === "checking" ? (
            <div className="recording">Checking your reading…</div>
          ) : (
            <div className="captured-row">
              <button className="btn secondary" onClick={record} disabled={!fingerOn}>
                Start {cfg.seconds}-second reading
              </button>
              <button className="btn link" onClick={disconnect}>Disconnect</button>
            </div>
          )}
          {state === "recording" && !fingerOn && (
            <p className="hint">Your finger came off the pulse sensor. Rest it back on lightly and keep still.</p>
          )}
        </>
      )}
      {hint && <p className="hint">{hint}</p>}
      {error && <p className="field-error">{error}</p>}
    </div>
  );
}

function PulseTrace({ samples, active }: { samples: Sample[]; active: boolean }) {
  const W = 300, H = 60;
  if (samples.length < 2) return <svg className="pulse-trace" viewBox={`0 0 ${W} ${H}`} aria-hidden />;
  const y = samples.map((s) => -s.ir); // IR dips on each beat; flip so beats point up
  const lo = Math.min(...y), hi = Math.max(...y);
  const span = hi - lo || 1;
  const pts = y.map((v, i) => `${((i / (RATE_HZ * TRACE_S - 1)) * W).toFixed(1)},${(H - 4 - ((v - lo) / span) * (H - 8)).toFixed(1)}`).join(" ");
  return (
    <svg className={`pulse-trace${active ? "" : " idle"}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Live pulse from the wearable">
      <polyline points={pts} fill="none" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}
