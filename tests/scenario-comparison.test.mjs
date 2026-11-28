import assert from "node:assert/strict";
import test from "node:test";
import { compareForecasts } from "../frontend/forecast-scenario.js";

const baseline = {
  values: {
    outlet: "Station Road", day_type: "weekday", price_rs: 40, temp_c: -2.5,
    footfall_index: 59, competitor_shops: 6, shelf_hours: 12, orders_previous_day: 173,
  },
  prediction: 234.6,
  mode: "champion",
  model_version: "2",
};

test("exports the submitted inputs and the same whole-loaf change shown on screen", () => {
  const scenario = {
    ...baseline,
    values: { ...baseline.values, outlet: "Mall Road", price_rs: 42.5 },
    prediction: 234.4,
  };
  const { estimate, difference, csv } = compareForecasts(baseline, scenario);
  assert.equal(estimate, 234);
  assert.equal(difference, -1);
  assert.deepEqual(csv.trimEnd().split("\r\n"), [
    '"field","baseline","scenario"',
    '"outlet","Station Road","Mall Road"',
    '"day_type","weekday","weekday"',
    '"price_rs",40,42.5',
    '"temp_c",-2.5,-2.5',
    '"footfall_index",59,59',
    '"competitor_shops",6,6',
    '"shelf_hours",12,12',
    '"orders_previous_day",173,173',
    '"predicted_loaves",235,234',
    '"change_from_baseline_loaves",0,-1',
    '"model_mode","champion","champion"',
    '"model_version","2","2"',
  ]);
});

test("quotes model labels and keeps formula-like text literal in spreadsheets", () => {
  const forecast = { ...baseline, model_version: '=test("a,b")' };
  const { difference, csv } = compareForecasts(forecast, forecast);
  assert.equal(difference, 0);
  const escapedVersion = `"'=test(""a,b"")"`;
  assert.ok(csv.includes(`"model_version",${escapedVersion},${escapedVersion}\r\n`));
});

test("requires the same serving mode and model version for both forecasts", () => {
  for (const change of [{ mode: "demo" }, { model_version: "3" }]) {
    assert.throws(() => compareForecasts(baseline, { ...baseline, ...change }), /model changed/);
  }
});
