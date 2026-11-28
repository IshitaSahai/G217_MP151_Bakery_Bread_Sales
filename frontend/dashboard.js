import { clearLocalizedForecast, configureLanguages, setLocalizedForecast } from "./forecast-language.js";
import { createScenarioComparison, readForecastInputs } from "./forecast-scenario.js";

const get = (id) => document.getElementById(id);
const form = get("forecast-form");
const submit = get("submit");
const error = get("error");
const number = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });
const integer = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
let pending = false;
let forecastValues;
let planningEnabled = false;
let planningRequest;
const aiPreview = get("ai-preview");
const planButton = get("generate-plan");
const planStatus = get("planning-status");
const planTips = get("planning-tips");
const scenario = createScenarioComparison(form, requestForecast, integer);

function clearResult() {
  get("estimate").value = "—";
  get("result-detail").textContent = "Run a forecast to see estimated daily sales.";
  error.hidden = true;
  clearLocalizedForecast();
  scenario.clear();
  forecastValues = undefined;
  aiPreview.hidden = !aiPreview.textContent;
  planningRequest?.abort();
  planningRequest = undefined;
  get("production-plan").hidden = true;
  planButton.disabled = false;
  planButton.hidden = false;
  planStatus.textContent = "";
  planTips.replaceChildren();
  planTips.hidden = true;
}

get("load-example").addEventListener("click", () => {
  form.reset();
  clearResult();
});
form.addEventListener("input", clearResult);

async function read(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) {
    const details = Array.isArray(body.detail)
      ? body.detail.map(({ loc, msg }) => `${loc.at(-1)}: ${msg}`).join(". ")
      : body.detail;
    throw new Error(details || "The forecast service could not complete the request.");
  }
  return body;
}

function requestForecast(values, signal) {
  return read("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
    signal,
  });
}

function showModel(mode, version) {
  const text = {
    demo: ["Demo model", "Demo estimates use simulated training data."],
    champion: [`Champion v${version}`, "Estimates use the active champion model."],
    unavailable: ["Model unavailable", "Load a trained champion or start the server in demo mode."],
  };
  get("status").dataset.mode = mode;
  [get("status").textContent, get("model-note").textContent] = text[mode];
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending) return;
  clearResult();
  const values = readForecastInputs(form);
  pending = true;
  submit.disabled = true;
  get("load-example").disabled = true;
  for (const field of form.querySelectorAll("input, select")) field.disabled = true;
  submit.textContent = "Predicting…";
  try {
    const result = await requestForecast(values);
    get("estimate").value = integer.format(result.prediction);
    get("result-detail").textContent = `${values.outlet} / ${values.day_type}`;
    showModel(result.mode, result.model_version);
    setLocalizedForecast(values);
    forecastValues = values;
    scenario.setBaseline(values, result);
    aiPreview.hidden = true;
    get("production-plan").hidden = !planningEnabled;
  } catch (failure) {
    error.textContent = failure instanceof TypeError ? "Could not reach the forecast service. Try again." : failure.message;
    error.hidden = false;
  } finally {
    pending = false;
    submit.disabled = false;
    get("load-example").disabled = false;
    for (const field of form.querySelectorAll("input, select")) field.disabled = false;
    submit.textContent = "Predict sales";
  }
});

function showRows(target, entries, { chart = false, highlighted = "" } = {}) {
  const max = Math.max(1, ...entries.map(([, value]) => value ?? 0));
  for (const [label, value] of entries) {
    const item = document.createElement("li");
    item.dataset.highlight = String(label === highlighted);
    const row = document.createElement("div");
    row.className = "metric-row";
    const labelElement = document.createElement("span");
    labelElement.textContent = label;
    const valueElement = document.createElement("strong");
    valueElement.textContent = value === null ? "—" : number.format(value);
    row.append(labelElement, valueElement);
    item.append(row);
    if (chart && value !== null) {
      const bar = document.createElement("span");
      bar.className = "bar";
      bar.setAttribute("aria-hidden", "true");
      const fill = document.createElement("i");
      fill.style.width = `${value / max * 100}%`;
      bar.append(fill);
      item.append(bar);
    }
    get(target).append(item);
  }
}

const features = {
  price_rs: "Bread price",
  temp_c: "Temperature",
  footfall_index: "Footfall index",
  competitor_shops: "Nearby competitors",
  shelf_hours: "Shelf time",
  orders_previous_day: "Previous day’s orders",
};
read("/api/model").then(({ mode, model_version }) => showModel(mode, model_version))
  .catch(() => showModel("unavailable"));

read("/api/monitoring").then(({ source, monitoring }) => {
  const baseline = monitoring.mae_v1_on_check;
  const retrained = monitoring.mae_v2_on_check;
  const improvement = baseline > 0 ? (baseline - retrained) / baseline : null;
  get("improvement").textContent = improvement === null
    ? "—" : new Intl.NumberFormat("en-IN", { style: "percent", maximumFractionDigits: 1 }).format(Math.abs(improvement));
  get("decision").textContent = improvement === null ? "Baseline MAE was zero"
    : `${improvement >= 0 ? "Lower" : "Higher"} MAE after retraining`;
  const decision = monitoring.decision === "promote" ? "Retrained model promoted." : "Baseline model retained.";
  get("report-source").textContent = source === "supplied"
    ? `Historical metrics from the supplied project findings. ${decision}`
    : `Metrics from the latest training run. ${decision}`;
  showRows("comparison", [["Baseline", baseline], ["Retrained", retrained]], { chart: true, highlighted: "Retrained" });
  showRows("outlets", Object.entries(monitoring.mae_by_group).sort((a, b) => b[1] - a[1]), {
    chart: true, highlighted: monitoring.worst_served_group,
  });
  const drift = Object.entries(monitoring.psi).sort((a, b) => (b[1] ?? -1) - (a[1] ?? -1));
  showRows("drift", drift.map(([name, value]) => [features[name] || name, value]), {
    highlighted: features[monitoring.most_drifted_feature],
  });
  get("metrics").hidden = false;
}).catch(() => {
  get("report-source").textContent = "Monitoring results are unavailable.";
});

planButton.addEventListener("click", async () => {
  if (!forecastValues || planningRequest) return;
  const request = new AbortController();
  planningRequest = request;
  planButton.disabled = true;
  planStatus.textContent = "Preparing planning tips…";
  try {
    const { tips, provider } = await read("/api/forecast/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(forecastValues),
      signal: request.signal,
    });
    if (planningRequest !== request) return;
    planTips.replaceChildren(...tips.map((tip) => {
      const item = document.createElement("li");
      item.textContent = tip;
      return item;
    }));
    planTips.hidden = false;
    planStatus.textContent = `Generated by ${provider}.`;
    planButton.hidden = true;
  } catch (failure) {
    if (planningRequest === request) {
      planStatus.textContent = failure instanceof TypeError ? "Could not reach the planning service." : failure.message;
    }
  } finally {
    if (planningRequest === request) {
      planningRequest = undefined;
      planButton.disabled = false;
    }
  }
});

read("/api/dashboard").then(({
  languages,
  planning_enabled: canPlan,
  planning_providers: providers,
  netdata_url: netdataUrl,
}) => {
  planningEnabled = canPlan;
  get("production-plan").hidden = !forecastValues || !planningEnabled;
  configureLanguages(languages);

  const aiFeatures = [];
  if (Object.keys(languages).length) aiFeatures.push("Sarvam AI for translation and audio");
  const [primary, fallback] = providers;
  if (primary) {
    const fallbackText = fallback ? ` with ${fallback} as a fallback` : "";
    aiFeatures.push(`${primary} for planning tips${fallbackText}`);
    get("planning-provider").textContent = `Powered by ${primary}${fallbackText}.`;
  }
  aiPreview.textContent = aiFeatures.length ? `After forecasting, use ${aiFeatures.join(" or ")}.` : "";
  aiPreview.hidden = Boolean(forecastValues) || !aiFeatures.length;
  if (netdataUrl && /^https?:\/\//i.test(netdataUrl)) {
    get("netdata-dashboard").href = netdataUrl;
    get("netdata-dashboard").hidden = false;
  }
}).catch(() => configureLanguages({}));
