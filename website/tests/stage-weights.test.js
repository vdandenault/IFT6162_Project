import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { pointeClaireMargin, springCost, traceIndex } from "../assets/js/stage-weights.js";

test("the four dropdowns address all 625 combinations in Python product order", () => {
  const axes = Array.from({ length: 4 }, () => Array(5));
  const visited = [];
  for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) {
    for (let c = 0; c < 5; c++) for (let d = 0; d < 5; d++) visited.push(traceIndex([a, b, c, d], axes));
  }
  assert.deepEqual(visited, Array.from({ length: 625 }, (_, i) => i));
});

test("spring cost contains only the four weighted April–June terms", () => {
  const trace = { stage_terms: [2, 3, 4, 5] };
  assert.equal(springCost(trace, [0, 0, 0, 0]), 0);
  assert.ok(Math.abs(springCost(trace, [1, 1, 0.25, 0.01]) - 6.05) < 1e-10);
});

test("both published spring banks keep all choices aligned with April through June", async () => {
  const periods = Array.from({ length: 12 }, (_, i) => i + 13);
  for (const year of [2017, 2019]) {
    const url = new URL(`../static/experiments/stage-weights-${year}.json`, import.meta.url);
    const bank = JSON.parse(await readFile(url, "utf8"));
    assert.deepEqual(bank.quarter_months, periods);
    assert.deepEqual(Object.keys(bank.policies).sort(), ["forecast_mpc", "stackelberg_mpc"]);
    for (const ids of Object.values(bank.policies)) {
      assert.equal(ids.length, 625);
      assert.ok(ids.every(id => Number.isInteger(id) && bank.traces[id]));
    }
    for (const trace of [bank.baseline, ...bank.traces]) {
      assert.equal(trace.stage_terms.length, 4);
      for (const key of ["ontario_applied_m3_s", "ontario_end_m", "pointe_claire_m", "downstream_target_m"]) {
        assert.equal(trace[key].length, periods.length);
        assert.ok(trace[key].every(Number.isFinite));
      }
    }
  }
});

test("June 2019 uses the Pointe-Claire target for each policy", async () => {
  const url = new URL("../static/experiments/stage-weights-2019.json", import.meta.url);
  const bank = JSON.parse(await readFile(url, "utf8"));
  const june = bank.quarter_months.indexOf(22);
  const study = traceIndex([2, 2, 2, 2], bank.weights);
  const mpc = bank.traces[bank.policies.stackelberg_mpc[study]];
  assert.equal(mpc.downstream_target_m[june], 22.33);
  assert.equal(bank.baseline.downstream_target_m[june], 22.10);
  assert.equal(pointeClaireMargin(bank.baseline)[june], 0.20);
  assert.equal(pointeClaireMargin(mpc)[june], Number((mpc.pointe_claire_m[june] - 22.33).toFixed(2)));
});
