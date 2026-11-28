const panel = document.getElementById("forecast-language");
const actions = document.getElementById("language-actions");
const picker = document.getElementById("language");
const translate = document.getElementById("translate");
const listen = document.getElementById("listen");
const status = document.getElementById("language-status");
const summary = document.getElementById("localized-summary");
const player = document.getElementById("forecast-audio");

let forecast;
let activeRequest;
let audioUrl;

function setBusy(busy) {
  translate.disabled = busy;
  listen.disabled = busy;
}

function clearAudio() {
  if (!audioUrl) return;
  player.pause();
  player.removeAttribute("src");
  player.load();
  URL.revokeObjectURL(audioUrl);
  audioUrl = undefined;
  player.hidden = true;
}

function resetLanguage() {
  activeRequest?.abort();
  activeRequest = undefined;
  clearAudio();
  summary.hidden = true;
  summary.textContent = "";
  status.textContent = actions.hidden ? "Sarvam language tools are unavailable." : "";
  setBusy(false);
}

export function configureLanguages(languages) {
  for (const [code, name] of Object.entries(languages)) {
    const option = new Option(name, code);
    option.lang = code;
    picker.add(option);
  }
  actions.hidden = !picker.options.length;
  resetLanguage();
}

export function setLocalizedForecast(values) {
  forecast = values;
  resetLanguage();
  panel.hidden = false;
}

export function clearLocalizedForecast() {
  forecast = undefined;
  panel.hidden = true;
  resetLanguage();
}

picker.addEventListener("change", resetLanguage);

async function localizeForecast(audio) {
  if (!forecast || activeRequest) return;
  const request = new AbortController();
  activeRequest = request;
  const language = picker.value;
  const query = new URLSearchParams({ language, audio: String(audio) });
  if (audio) clearAudio();
  status.textContent = audio ? "Preparing audio…" : "Translating forecast…";
  setBusy(true);

  try {
    const response = await fetch(`/api/forecast/translation?${query}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(forecast),
      signal: request.signal,
    });
    if (!response.ok) {
      const { detail } = await response.json();
      throw new Error(typeof detail === "string" ? detail : "Could not prepare this forecast.");
    }

    if (audio) {
      const blob = await response.blob();
      if (activeRequest !== request) return;
      audioUrl = URL.createObjectURL(blob);
      player.src = audioUrl;
      player.hidden = false;
      status.textContent = "Audio ready.";
      player.play().catch(() => {});
    } else {
      const result = await response.json();
      if (activeRequest !== request) return;
      summary.lang = result.language;
      summary.textContent = result.summary;
      summary.hidden = false;
      status.textContent = "";
    }
  } catch (failure) {
    if (activeRequest === request) {
      status.textContent = failure instanceof TypeError ? "Could not reach the language service." : failure.message;
    }
  } finally {
    if (activeRequest === request) {
      activeRequest = undefined;
      setBusy(false);
    }
  }
}

translate.addEventListener("click", () => localizeForecast(false));
listen.addEventListener("click", () => localizeForecast(true));
