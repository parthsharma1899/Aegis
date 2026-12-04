import { describe, expect, it } from "vitest";
import { estimateBpm, parseLine, RATE_HZ } from "./wearable";

describe("parseLine", () => {
  it("reads a board line", () => {
    expect(parseLine("n:12,ir:95000,gsr:1800,ax:0.010,ay:,az:1.000,temp:31.20")).toEqual({ n: 12, ir: 95000, gsr: 1800 });
  });
  it("ignores status lines and junk", () => {
    expect(parseLine("#aegis v1 rate=50")).toBeNull();
    expect(parseLine("ACCEL [g] -> X: 0.14")).toBeNull();
    expect(parseLine("n:1,ir:,gsr:5")).toBeNull();
  });
});

describe("estimateBpm", () => {
  const pulse = (bpm: number, seconds = 8) =>
    Array.from({ length: seconds * RATE_HZ }, (_, i) => {
      const phase = (2 * Math.PI * bpm * i) / (60 * RATE_HZ);
      return 95000 - 300 * (Math.sin(phase) + 0.25 * Math.sin(2 * phase + 0.8));
    });

  it("finds the heart rate of a clean pulse", () => {
    expect(estimateBpm(pulse(72))).toBeGreaterThanOrEqual(70);
    expect(estimateBpm(pulse(72))).toBeLessThanOrEqual(74);
    expect(Math.abs((estimateBpm(pulse(110)) ?? 0) - 110)).toBeLessThanOrEqual(4);
  });
  it("gives nothing for a flat or too short signal", () => {
    expect(estimateBpm(Array(8 * RATE_HZ).fill(600))).toBeNull();
    expect(estimateBpm(pulse(72, 2))).toBeNull();
  });
});
