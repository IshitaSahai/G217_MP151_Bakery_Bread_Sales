export function readForecastInputs(form) {
  const values = Object.fromEntries(new FormData(form));
  for (const input of form.querySelectorAll('input[type="number"]')) {
    values[input.name] = input.valueAsNumber;
  }
  return values;
}

function csvCell(value) {
  if (typeof value === "number") return String(value);
  const text = /^\s*[=+@-]/.test(value) ? "'" + value : value;
  return '"' + text.replaceAll('"', '""') + '"';
}

export function compareForecasts(baseline, scenario) {
  if (scenario.mode !== baseline.mode || scenario.model_version !== baseline.model_version) {
    throw new Error("The forecast model changed. Run a new baseline using Predict sales.");
  }

  const before = Math.round(baseline.prediction);
  const after = Math.round(scenario.prediction);
  const difference = after - before;
  const rows = [
    ["field", "baseline", "scenario"],
    ...Object.entries(baseline.values).map(([name, value]) => [name, value, scenario.values[name]]),
    ["predicted_loaves", before, after],
    ["change_from_baseline_loaves", 0, difference],
    ["model_mode", baseline.mode, scenario.mode],
    ["model_version", baseline.model_version, scenario.model_version],
  ];
  const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  return { estimate: after, difference, csv };
}

export function createScenarioComparison(forecastForm, requestForecast, format) {
  const get = (id) => document.getElementById(id);
  const form = get("scenario-form");
  const empty = get("scenario-empty");
  const workspace = get("scenario-workspace");
  const submit = get("scenario-submit");
  const error = get("scenario-error");
  const baselineOutput = get("scenario-baseline");
  const estimateOutput = get("scenario-estimate");
  const differenceOutput = get("scenario-difference");
  const download = get("scenario-download");

  const fields = forecastForm.querySelector(".fields").cloneNode(true);
  get("scenario-fields").append(fields);

  let baseline;
  let pending;
  const wholeLoaves = (estimate) => `${format.format(estimate)} loaves`;

  function clearComparison() {
    pending?.abort();
    pending = undefined;
    submit.disabled = false;
    submit.textContent = "Compare forecast";
    error.hidden = true;
    estimateOutput.textContent = "—";
    differenceOutput.textContent = "—";
    download.hidden = true;
    download.removeAttribute("href");
  }

  function resetInputs() {
    for (const [name, value] of Object.entries(baseline.values)) {
      form.elements.namedItem(name).value = value;
    }
    clearComparison();
  }

  get("scenario-reset").addEventListener("click", resetInputs);
  form.addEventListener("input", clearComparison);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!baseline || pending) return;

    clearComparison();
    const controller = new AbortController();
    pending = controller;
    submit.disabled = true;
    submit.textContent = "Comparing…";

    try {
      const values = readForecastInputs(form);
      const result = await requestForecast(values, controller.signal);
      if (pending !== controller) return;
      const { estimate, difference, csv } = compareForecasts(baseline, { values, ...result });
      const sign = difference > 0 ? "+" : "";
      estimateOutput.textContent = wholeLoaves(estimate);
      differenceOutput.textContent = `${sign}${wholeLoaves(difference)}`;
      download.href = "data:text/csv;charset=utf-8," + encodeURIComponent(csv);
      download.hidden = false;
    } catch (failure) {
      if (pending !== controller) return;
      error.textContent = failure instanceof TypeError
        ? "Could not reach the forecast service. Try again." : failure.message;
      error.hidden = false;
    } finally {
      if (pending === controller) {
        pending = undefined;
        submit.disabled = false;
        submit.textContent = "Compare forecast";
      }
    }
  });

  return {
    clear() {
      baseline = undefined;
      clearComparison();
      workspace.hidden = true;
      empty.hidden = false;
    },
    setBaseline(values, result) {
      baseline = { values, ...result };
      baselineOutput.textContent = wholeLoaves(result.prediction);
      resetInputs();
      empty.hidden = true;
      workspace.hidden = false;
    },
  };
}
