// World parity: multi-machine golden entries (see docs/playground/test/
// golden.json, entries with a "machines" array instead of "expected").
// Regenerate golden.json with tools/make_golden.py; mirrors versor/world.py's
// round-robin loop (docs/playground/versor.js World class).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { LoadError, World, fromDict, outText } from "../versor.js";

const golden = JSON.parse(
  readFileSync(join(dirname(fileURLToPath(import.meta.url)), "golden.json")),
);

for (const entry of golden) {
  if (!entry.machines) continue;
  test(`world golden: ${entry.name}`, () => {
    const world = new World(fromDict(entry.program), { input: entry.input });
    const res = world.run();
    assert.equal(res.machines.length, entry.machines.length);
    assert.equal(res.rounds, entry.rounds);
    for (let i = 0; i < entry.machines.length; i++) {
      const expected = entry.machines[i];
      const actual = res.machines[i];
      assert.equal(actual.haltReason, expected.haltReason, `machine ${i} haltReason`);
      assert.equal(actual.steps, expected.steps, `machine ${i} steps`);
      assert.equal(outText(actual.out), expected.outText, `machine ${i} outText`);
    }
  });
}

// --- fromDict machines validation (mirrors versor/loader.py:157-195) ---

// One trivial chain (immediate halt at vertex 0), so these tests exercise
// only the "machines" validation path, not execution.
function baseProgram(machines) {
  return {
    name: "t", decoder: "cubic26",
    chains: [{ id: 0, vertices: [{ id: 0, out: [] }] }],
    machines,
  };
}

test("fromDict: empty machines list is a LoadError", () => {
  assert.throws(() => fromDict(baseProgram([])), LoadError);
});

test("fromDict: duplicate machine names are a LoadError", () => {
  assert.throws(
    () => fromDict(baseProgram([{ name: "a", chain: 0 }, { name: "a", chain: 0 }])),
    LoadError,
  );
});

test("fromDict: missing chain is a LoadError", () => {
  assert.throws(() => fromDict(baseProgram([{ name: "a" }])), LoadError);
});

test("fromDict: non-integer chain is a LoadError", () => {
  assert.throws(() => fromDict(baseProgram([{ name: "a", chain: 0.5 }])), LoadError);
});

test("fromDict: out-of-range chain is a LoadError", () => {
  assert.throws(() => fromDict(baseProgram([{ name: "a", chain: 1 }])), LoadError);
});

test("fromDict: zero-norm F0 is a LoadError", () => {
  assert.throws(
    () => fromDict(baseProgram([{ name: "a", chain: 0, F0: [0, 0, 0, 0] }])),
    LoadError,
  );
});

test("fromDict: non-unit F0 is normalized, not rejected", () => {
  const prog = fromDict(baseProgram([{ name: "a", chain: 0, F0: [2, 0, 0, 0] }]));
  assert.deepEqual(prog.machines[0].F0, [1, 0, 0, 0]);
});

test("fromDict: non-numeric S0 is a LoadError", () => {
  assert.throws(
    () => fromDict(baseProgram([{ name: "a", chain: 0, S0: "abc" }])),
    LoadError,
  );
});

test("fromDict: numeric-string S0 coerces, like Python's float()", () => {
  const prog = fromDict(baseProgram([{ name: "a", chain: 0, S0: "2.5" }]));
  assert.equal(prog.machines[0].S0, 2.5);
});

// --- outText / fmtG %.6g rounding-boundary parity (Python: f"{x:.6g}") ---

test("outText: %.6g rounds to precision BEFORE choosing fixed-vs-scientific", () => {
  // 999999.5 rounds to 6 sig figs as 1.00000e+6 (scientific), not as if its
  // unrounded exponent (5, fixed) still applied.
  assert.equal(outText([999999.5]), "1e+06");
  // 9.999995e-05 rounds to 6 sig figs as 1.00000e-4 -> exp -4, which is fixed
  // notation under %g's threshold (exp < -4, not <=).
  assert.equal(outText([9.999995e-05]), "0.0001");
});

test("outText: negative zero keeps its sign, like Python's %g", () => {
  assert.equal(outText([-0.0]), "-0");
  assert.equal(outText([0.0]), "0");
});
