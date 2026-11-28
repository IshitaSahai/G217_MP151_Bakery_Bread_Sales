export function readForecastInputs(form) {
  const values = Object.fromEntries(new FormData(form));
  for (const input of form.querySelectorAll('input[type="number"]')) {
    values[input.name] = input.valueAsNumber;
  }
  return values;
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
      const result = await requestForecast(readForecastInputs(form), controller.signal);
      if (pending !== controller) return;
      if (result.mode !== baseline.mode || result.model_version !== baseline.model_version) {
        throw new Error("The forecast model changed. Run a new baseline using Predict sales.");
      }

      const difference = Math.round(result.prediction) - Math.round(baseline.prediction);
      const sign = difference > 0 ? "+" : "";
      estimateOutput.textContent = wholeLoaves(result.prediction);
      differenceOutput.textContent = `${sign}${wholeLoaves(difference)}`;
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
