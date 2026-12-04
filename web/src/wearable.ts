// The Aegis wearable over USB (Web Serial, Chrome and Edge only).
//
// The board sends one line per pulse sample, 50 a second (firmware/aegis_wearable):
//   n:<seq>,ir:<raw IR>,gsr:<raw ADC>,ax:<g>,ay:<g>,az:<g>,temp:<C>
// This file only reads lines and works out what to show live (pulse trace,
// heart rate, contact). Scoring is done by the server from the raw lines.

export interface Sample {
  n: number;
  ir: number;
  gsr: number;
}

export const RATE_HZ = 50;
const BAUD = 115200;

// Minimal Web Serial types (not yet in TypeScript's DOM library).
interface SerialPortLike {
  open(options: { baudRate: number }): Promise<void>;
  close(): Promise<void>;
  readable: ReadableStream<Uint8Array> | null;
}
interface SerialLike extends EventTarget {
  requestPort(options?: object): Promise<SerialPortLike>;
}
const serial = (): SerialLike | undefined => (navigator as unknown as { serial?: SerialLike }).serial;

export const serialSupported = () => serial() !== undefined && window.isSecureContext;

export function parseLine(line: string): Sample | null {
  const d: Record<string, string> = {};
  for (const part of line.split(",")) {
    const i = part.indexOf(":");
    if (i > 0) d[part.slice(0, i).trim()] = part.slice(i + 1).trim();
  }
  // An empty field means the board couldn't read that sensor: never treat it as 0.
  if (!d.n || !d.ir || !d.gsr) return null;
  const n = Number(d.n), ir = Number(d.ir), gsr = Number(d.gsr);
  if ([n, ir, gsr].some(Number.isNaN)) return null;
  return { n, ir, gsr };
}

/** Heart rate from the last few seconds of IR, for display only (the server does
 * the real analysis). Returns null when no steady pulse is found. */
export function estimateBpm(ir: number[], rate = RATE_HZ): number | null {
  if (ir.length < rate * 4) return null;
  // Flip (IR dips on each beat), remove the slow drift with a 1 s moving average.
  const w = Math.round(rate);
  const x = ir.map((v, i) => {
    const a = Math.max(0, i - w / 2), b = Math.min(ir.length, i + w / 2);
    let s = 0;
    for (let k = a; k < b; k++) s += ir[k];
    return -(v - s / (b - a));
  });
  const mean = x.reduce((s, v) => s + v, 0) / x.length;
  const sd = Math.sqrt(x.reduce((s, v) => s + (v - mean) ** 2, 0) / x.length);
  if (sd === 0) return null;
  const minGap = Math.round(0.33 * rate);
  const peaks: number[] = [];
  for (let i = 1; i < x.length - 1; i++) {
    if (x[i] > mean + 0.5 * sd && x[i] >= x[i - 1] && x[i] > x[i + 1]) {
      if (peaks.length && i - peaks[peaks.length - 1] < minGap) {
        if (x[i] > x[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
      } else peaks.push(i);
    }
  }
  if (peaks.length < 3) return null;
  const gaps = peaks.slice(1).map((p, i) => (p - peaks[i]) / rate).sort((a, b) => a - b);
  const median = gaps[Math.floor(gaps.length / 2)];
  const bpm = 60 / median;
  return bpm >= 40 && bpm <= 180 ? Math.round(bpm) : null;
}

export interface Connection {
  close: () => Promise<void>;
}

/** Asks the person to pick the board, then calls onLine for every line until
 * close() or the board is unplugged (onEnd). */
export async function connect(onLine: (line: string) => void, onEnd: (error?: string) => void): Promise<Connection> {
  const s = serial();
  if (!s) throw new Error("This browser can't connect to the wearable. Please use Chrome or Edge.");
  // Only list USB-serial chips used on ESP32 boards, so the picker shows the
  // wearable and not Bluetooth or debug ports: Silicon Labs CP210x (this board),
  // WCH CH340/CH9102, FTDI, and the ESP32's own USB.
  const port = await s.requestPort({
    filters: [{ usbVendorId: 0x10c4 }, { usbVendorId: 0x1a86 }, { usbVendorId: 0x0403 }, { usbVendorId: 0x303a }],
  });
  await port.open({ baudRate: BAUD });
  if (!port.readable) throw new Error("The wearable didn't respond. Unplug it, plug it back in and try again.");

  let stopped = false;
  const decoder = new TextDecoderStream();
  const piped = port.readable.pipeTo(decoder.writable as unknown as WritableStream<Uint8Array>).catch(() => {});
  const reader = decoder.readable.getReader();
  (async () => {
    let buffer = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const l of lines) if (l.trim()) onLine(l.trim());
      }
      if (!stopped) onEnd();
    } catch {
      if (!stopped) onEnd("The wearable was disconnected. Check the USB cable and connect again.");
    }
  })();

  return {
    close: async () => {
      stopped = true;
      try {
        await reader.cancel();
      } catch {
        /* already closed */
      }
      reader.releaseLock();
      await piped; // the port can only close once the pipe has finished
      try {
        await port.close();
      } catch {
        /* already closed */
      }
    },
  };
}
