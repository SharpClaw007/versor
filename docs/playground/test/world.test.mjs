// World parity: multi-machine golden entries (see docs/playground/test/
// golden.json, entries with a "machines" array instead of "expected").
// Regenerate golden.json with tools/make_golden.py; mirrors versor/world.py's
// round-robin loop (docs/playground/versor.js World class).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { World, fromDict, outText } from "../versor.js";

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
