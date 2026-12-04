/* PromptToVideo - tiny vanilla frontend (no build step, no framework) */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const STAGES = [
  ["script", "Script"],
  ["images", "Images"],
  ["voice", "Voice"],
  ["music", "Music"],
  ["render", "Render"],
];

const state = {
  view: "create",
  projectId: null,
  project: null,
  settings: null,
  es: null,
  duration: 30,
  aspect: "16:9",
  profile: "auto",
  reviewKey: "",
  videoSrc: "",
  history: [],
};

/* ------------------------------------------------------------------ helpers */
function esc(value) {
  return String(value == null ? "" : value)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

async function api(path, opts = {}) {
  const options = { ...opts, headers: { "Content-Type": "application/json", ...(opts.headers || {}) } };
  if (options.body && typeof options.body !== "string") options.body = JSON.stringify(options.body);
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data && data.detail) detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  const type = res.headers.get("content-type") || "";
  return type.includes("application/json") ? res.json() : res.text();
}

function toast(message, level = "info") {
  const node = document.createElement("div");
  node.className = `toast ${level}`;
  node.textContent = message;
  $("#toasts").appendChild(node);
  setTimeout(() => { node.classList.add("fade-out"); node.remove(); }, 4200);
}

function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function fmtDuration(sec) {
  if (!sec) return "0s";
  if (sec < 60) return `${Math.round(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return s ? `${m}m ${s}s` : `${m}m`;
}

/* --------------------------------------------------------------------- init */
document.addEventListener("DOMContentLoaded", () => {
  bindNav();
  bindComposer();
  bindProjectActions();
  bindSettingsEvents();
  $("#btn-save-settings").addEventListener("click", () => saveSettings());
  $("#btn-refresh-history").addEventListener("click", loadHistory);
  pollSystem();
  setInterval(pollSystem, 4000);
  loadSettings();
  loadHistory();
});

function showView(name) {
  state.view = name;
  $$(".view").forEach((el) => el.classList.add("hidden"));
  const view = $(`#view-${name}`);
  if (view) view.classList.remove("hidden");
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  if (name !== "project" && state.es) {
    state.es.close();
    state.es = null;
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function bindNav() {
  $("#nav").addEventListener("click", (event) => {
    const tab = event.target.closest(".tab");
    if (!tab) return;
    if (tab.dataset.view === "history") loadHistory();
    if (tab.dataset.view === "settings") renderSettings();
    showView(tab.dataset.view);
  });
}

/* ------------------------------------------------------------------- system */
async function pollSystem() {
  try {
    const sys = await api("/api/system");
    const ram = sys.live.ram;
    const vram = sys.live.vram;
    $("#ram-bar").style.width = `${ram.percent || 0}%`;
    $("#ram-text").textContent = `${(ram.used_gb || 0).toFixed(1)}/${(ram.total_gb || 0).toFixed(0)}G`;
    $("#vram-bar").style.width = `${vram.percent || 0}%`;
    $("#vram-text").textContent = vram.total_mb
      ? `${Math.round((vram.used_mb || 0) / 102.4) / 10}/${Math.round(vram.total_mb / 102.4) / 10}G`
      : "n/a";
    $("#profile-badge").textContent = (sys.active_profile || "auto").toUpperCase();
    $("#profile-badge").title = sys.hardware.gpu + " · " + sys.hardware.ram_total_gb + " GB RAM";
    $("#vram-meter").title = sys.hardware.gpu;

    const banner = $("#ffmpeg-banner");
    if (!sys.ffmpeg.ready) {
      banner.classList.remove("hidden");
      banner.textContent = sys.ffmpeg.hint;
    } else {
      banner.classList.add("hidden");
    }
    const ffStatus = $("#ffmpeg-status");
    if (ffStatus && ffStatus.textContent === "checking...") {
      ffStatus.textContent = sys.ffmpeg.ready
        ? `${sys.ffmpeg.version} · NVENC ${sys.ffmpeg.nvenc ? "yes" : "no"} · subtitles ${sys.ffmpeg.subtitles ? "yes" : "no"}`
        : "not found - install FFmpeg and restart";
    }
    state.system = sys;
  } catch (_) { /* server restarting */ }
}

/* ---------------------------------------------------------------- composer */
function bindComposer() {
  $("#prompt").addEventListener("input", () => {
    $("#prompt-count").textContent = `${$("#prompt").value.length} characters`;
  });
  $$("[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#prompt").value = btn.dataset.example;
      $("#prompt").dispatchEvent(new Event("input"));
    });
  });

  $("#duration-chips").addEventListener("click", (event) => {
    const btn = event.target.closest(".chip-btn");
    if (!btn) return;
    $$("#duration-chips .chip-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const value = btn.dataset.duration;
    if (value === "custom") {
      state.duration = "custom";
      $("#custom-duration").classList.remove("hidden");
    } else {
      state.duration = Number(value);
      $("#custom-duration").classList.add("hidden");
    }
  });

  $("#aspect").addEventListener("click", (event) => {
    const btn = event.target.closest("button");
    if (!btn) return;
    $$("#aspect button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.aspect = btn.dataset.value;
  });

  $("#profile").addEventListener("click", (event) => {
    const btn = event.target.closest("button");
    if (!btn) return;
    $$("#profile button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.profile = btn.dataset.value;
  });

  $("#language").addEventListener("change", () => {
    const lang = $("#language").value;
    const fallback = state.settings?._static?.languages?.[lang];
    buildVoiceOptions(lang, fallback);
  });

  $("#create-btn").addEventListener("click", createProject);
}

function buildVoiceOptions(language, selected) {
  const voices = state.settings?._static?.voices || [];
  const matching = voices.filter((v) => !language || v.lang === language);
  const list = matching.length ? matching : voices;
  const chosen = selected || (matching[0] && matching[0].id) || voices[0]?.id || "";
  $("#voice").innerHTML = list
    .map((v) => `<option value="${esc(v.id)}" ${v.id === chosen ? "selected" : ""}>${esc(v.label)}</option>`)
    .join("");
}

function currentDuration() {
  if (state.duration !== "custom") return state.duration;
  const raw = Math.max(0.1, Number($("#custom-value").value) || 1);
  const unit = $("#custom-unit").value;
  let seconds = unit === "min" ? raw * 60 : raw;
  return Math.max(5, Math.min(900, Math.round(seconds)));
}

async function createProject() {
  const prompt = $("#prompt").value.trim();
  if (prompt.length < 3) {
    toast("Write a prompt with at least a few words.", "warn");
    return;
  }
  const autoRun = $("#auto-run").checked;
  const payload = {
    prompt,
    duration_sec: currentDuration(),
    aspect: state.aspect,
    language: $("#language").value,
    voice: $("#voice").value,
    style: $("#style").value,
    music: $("#music").checked,
    profile: state.profile,
    auto_run: autoRun,
    resolution: state.settings?.resolution || "720p",
    fps: 24,
  };
  const btn = $("#create-btn");
  btn.disabled = true;
  btn.textContent = "Starting...";
  try {
    const res = await api("/api/projects", { method: "POST", body: payload });
    state.projectId = res.id;
    state.project = res.project;
    state.reviewKey = "";
    state.videoSrc = "";
    state.keywordsLoaded = false;
    showView("project");
    renderProject();
    connectEvents(res.id);
    if (!autoRun) {
      await api(`/api/projects/${res.id}/script/generate`, { method: "POST" });
      toast("Writing the script for review...");
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate video";
  }
}

/* ------------------------------------------------------------------ project */
function connectEvents(id) {
  if (state.es) state.es.close();
  const es = new EventSource(`/api/projects/${id}/events`);
  state.es = es;
  es.addEventListener("state", (event) => {
    state.project = JSON.parse(event.data);
    renderProject();
  });
  es.addEventListener("log", () => { /* state snapshots carry the log */ });
  es.addEventListener("toast", (event) => {
    const data = JSON.parse(event.data);
    toast(data.msg, data.level || "info");
  });
  es.addEventListener("end", () => {
    es.close();
    if (state.es === es) state.es = null;
    loadHistory();
  });
  es.onerror = () => {
    /* browser retries; give up after the job is clearly finished */
    if (state.project && ["done", "error"].includes(state.project.status)) es.close();
  };
}

async function openProject(id) {
  try {
    const project = await api(`/api/projects/${id}`);
    state.projectId = id;
    state.project = project;
    state.reviewKey = "";
    state.videoSrc = "";
    state.keywordsLoaded = false;
    showView("project");
    renderProject();
    connectEvents(id);
  } catch (err) {
    toast(err.message, "error");
  }
}

function bindProjectActions() {
  $("#btn-new").addEventListener("click", () => {
    if (state.es) { state.es.close(); state.es = null; }
    state.projectId = null;
    state.project = null;
    showView("create");
  });

  $("#btn-cancel").addEventListener("click", async () => {
    if (!state.projectId) return;
    try {
      await api(`/api/projects/${state.projectId}/cancel`, { method: "POST" });
      toast("Cancel requested");
    } catch (err) { toast(err.message, "error"); }
  });

  $("#btn-rerender").addEventListener("click", async () => {
    if (!state.projectId) return;
    try {
      await api(`/api/projects/${state.projectId}/run`, {
        method: "POST",
        body: { force: "render" },
      });
      toast("Rendering again");
    } catch (err) { toast(err.message, "error"); }
  });

  $("#btn-save-review").addEventListener("click", () => saveReview(false));
  $("#btn-render-review").addEventListener("click", () => saveReview(true));

  $("#copy-keywords").addEventListener("click", async () => {
    const text = $("#keywords-text").textContent || "";
    try {
      await navigator.clipboard.writeText(text);
      toast("Keywords copied");
    } catch (_) {
      toast("Clipboard blocked by the browser", "warn");
    }
  });
}

function renderProject() {
  const p = state.project;
  if (!p) return;
  const script = p.script || {};
  $("#project-title").textContent = script.title || (p.request.prompt || "").slice(0, 64) || "Project";
  $("#project-sub").textContent = [
    fmtDuration(p.request.duration_sec),
    p.request.aspect,
    p.request.style,
    (p.profile || "auto").toUpperCase(),
    `voice: ${String(p.request.voice || "").split("-").slice(-1)[0]}`,
  ].join(" · ");

  const statusEl = $("#project-status");
  statusEl.textContent = p.status;
  statusEl.className = "chip " + (p.status === "done" ? "ok" :
    p.status === "error" ? "error" :
    p.status === "running" || p.status === "queued" ? "warn" : "");

  $("#project-progress").style.width = `${p.progress || 0}%`;
  $("#project-message").textContent = p.message || "";
  $("#provider-badge").textContent = p.provider || "idle";

  const errEl = $("#project-error");
  if (p.error) {
    errEl.textContent = p.error;
    errEl.classList.remove("hidden");
  } else {
    errEl.classList.add("hidden");
  }

  const running = p.status === "running" || p.status === "queued";
  $("#btn-cancel").classList.toggle("hidden", !running);
  $("#btn-rerender").classList.toggle("hidden", running || !p.script);
  $("#btn-rerender").textContent = ["error", "interrupted", "cancelled"].includes(p.status)
    ? "Resume" : "Render again";

  renderStages(p);
  renderLog(p);
  renderReview(p);
  renderResult(p);
}

function renderStages(p) {
  const order = STAGES.map((s) => s[0]);
  const current = order.indexOf(p.stage);
  const done = p.status === "done";
  $("#stage-list").innerHTML = STAGES.map(([key, label], index) => {
    let cls = "stage";
    if (done) cls += " done";
    else if (current === index && ["running", "queued"].includes(p.status)) cls += " active";
    else if (current > index) cls += " done";
    return `<div class="${cls}"><span class="stage-dot"></span><span>${esc(label)}</span></div>`;
  }).join("");
}

function renderLog(p) {
  const el = $("#log");
  const logs = p.logs || [];
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  el.innerHTML = logs
    .map((l) => `<span class="${esc(l.level)}">[${esc(l.t)}] ${esc(l.msg)}</span>`)
    .join("\n");
  if (atBottom) el.scrollTop = el.scrollHeight;
}

/* ------------------------------------------------------------------- review */
function renderReview(p) {
  const wrap = $("#review-wrap");
  const canReview = p.script && p.script.scenes && !["running", "queued"].includes(p.status);
  if (!canReview) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  const key = `${p.id}:${p.script.scenes.length}:${p.status}`;
  if (key === state.reviewKey) return;
  state.reviewKey = key;

  const html = p.script.scenes.map((scene, index) => `
    <div class="scene-row" data-index="${index}">
      <div class="scene-idx">${index + 1}</div>
      <textarea class="scene-narration" spellcheck="false" placeholder="Narration">${esc(scene.narration)}</textarea>
      <textarea class="scene-prompt" spellcheck="false" placeholder="Image prompt">${esc(scene.image_prompt)}</textarea>
      <input class="scene-duration" type="number" min="1" max="30" step="0.5" value="${Number(scene.duration_sec || 0).toFixed(1)}" title="seconds" />
      <div class="scene-tools">
        <button data-act="up" title="Move up">↑</button>
        <button data-act="down" title="Move down">↓</button>
        <button data-act="image" title="Regenerate image">IMG</button>
        <button data-act="delete" title="Delete scene">✕</button>
      </div>
    </div>`).join("");
  $("#review-table").innerHTML = html;

  $("#review-table").addEventListener("click", async (event) => {
    const btn = event.target.closest("button[data-act]");
    if (!btn) return;
    const row = btn.closest(".scene-row");
    const index = Number(row.dataset.index);
    const act = btn.dataset.act;
    if (act === "up" && index > 0) {
      const scenes = collectReviewScenes();
      [scenes[index - 1], scenes[index]] = [scenes[index], scenes[index - 1]];
      applyDraft(scenes);
    } else if (act === "down") {
      const scenes = collectReviewScenes();
      if (index < scenes.length - 1) {
        [scenes[index + 1], scenes[index]] = [scenes[index], scenes[index + 1]];
        applyDraft(scenes);
      }
    } else if (act === "delete") {
      const scenes = collectReviewScenes().filter((_, i) => i !== index);
      if (!scenes.length) { toast("Keep at least one scene", "warn"); return; }
      applyDraft(scenes);
    } else if (act === "image") {
      btn.disabled = true;
      btn.textContent = "...";
      try {
        await api(`/api/projects/${state.projectId}/scenes/${index + 1}/image`, { method: "POST" });
        toast(`Regenerating image for scene ${index + 1}`);
      } catch (err) {
        toast(err.message, "error");
        btn.disabled = false;
        btn.textContent = "IMG";
      }
    }
  });
}

function collectReviewScenes() {
  return $$("#review-table .scene-row").map((row, index) => {
    const source = state.project?.script?.scenes?.[index] || {};
    return {
      id: index + 1,
      narration: $(".scene-narration", row).value.trim(),
      image_prompt: $(".scene-prompt", row).value.trim(),
      duration_sec: Number($(".scene-duration", row).value) || 3,
      keywords: source.keywords || [],
    };
  });
}

function applyDraft(scenes) {
  const script = { ...(state.project.script || {}) };
  script.scenes = scenes.map((s, i) => ({ ...s, id: i + 1 }));
  state.project.script = script;
  state.reviewKey = "";
  renderReview(state.project);
}

async function saveReview(andRender) {
  const scenes = collectReviewScenes();
  if (!scenes.length || scenes.some((s) => !s.narration)) {
    toast("Every scene needs narration.", "warn");
    return;
  }
  const total = scenes.reduce((sum, s) => sum + s.duration_sec, 0);
  try {
    await api(`/api/projects/${state.projectId}/script`, {
      method: "PUT",
      body: { ...state.project.script, scenes, duration_sec: total },
    });
    toast("Script saved");
    state.reviewKey = "";
    const project = await api(`/api/projects/${state.projectId}`);
    state.project = project;
    renderProject();
    if (andRender) {
      await api(`/api/projects/${state.projectId}/run`, { method: "POST", body: {} });
      toast("Rendering...");
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ------------------------------------------------------------------- result */
function renderResult(p) {
  const wrap = $("#result-wrap");
  const assets = p.assets || {};
  if (p.status !== "done" || !assets.video) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  if (state.videoSrc !== assets.video) {
    state.videoSrc = assets.video;
    $("#result-video").src = assets.video;
  }
  const render = p.meta?.render || {};
  $("#result-meta").textContent = [
    render.width && render.height ? `${render.width}x${render.height}` : null,
    render.fps ? `${render.fps} fps` : null,
    render.duration ? fmtDuration(render.duration) : null,
    render.encoder || null,
    render.subs_burned === false ? "no burned subs" : null,
  ].filter(Boolean).join(" · ");

  $("#dl-video").href = assets.video;
  $("#dl-video").setAttribute("download", `${(p.script?.title || "video").replace(/[^\w\-]+/g, "_").slice(0, 48)}.mp4`);
  $("#dl-script").href = assets.script_json || "#";
  $("#dl-srt").href = assets.srt || "#";
  $("#dl-srt").classList.toggle("hidden", !assets.srt);
  $("#dl-assets").href = `/api/projects/${p.id}/assets.zip`;

  const images = assets.images || [];
  $("#image-strip").innerHTML = images
    .map((src, i) => `<img src="${esc(src)}" alt="Scene ${i + 1}" loading="lazy" />`)
    .join("") || '<p class="muted small">No images.</p>';

  const metas = p.meta?.images || [];
  const stock = metas.filter((m) => m.source === "Pexels" || m.source === "Pixabay");
  $("#attribution").innerHTML = stock.length
    ? "Stock photo credits: " + stock.map((m) =>
        `${esc(m.source)}${m.photographer ? " / " + esc(m.photographer) : ""} (${esc(m.license || "")})`
      ).join(" · ")
    : "";

  if (!state.keywordsLoaded) loadKeywords(p.id);
}

async function loadKeywords(id) {
  try {
    const text = await api(`/api/projects/${id}/file/keywords.txt`);
    $("#keywords-text").textContent = text;
    state.keywordsLoaded = true;
  } catch (_) {
    $("#keywords-text").textContent = "keywords.txt not available yet";
  }
}

/* ------------------------------------------------------------------ history */
async function loadHistory() {
  try {
    const data = await api("/api/projects");
    state.history = data.projects;
    renderHistory(data.projects);
  } catch (_) { /* ignore */ }
}

function renderHistory(projects) {
  const grid = $("#history-grid");
  $("#history-empty").classList.toggle("hidden", projects.length > 0);
  grid.innerHTML = projects.map((p) => {
    const statusClass = p.status === "done" ? "ok" : p.status === "error" ? "error" : "warn";
    const title = p.title || p.prompt || "Untitled";
    return `<article class="history-card">
      ${p.thumbnail ? `<img class="history-thumb" src="${esc(p.thumbnail)}" alt="" loading="lazy" />`
                    : '<div class="history-thumb"></div>'}
      <div class="history-body">
        <div class="row between">
          <span class="history-title">${esc(title)}</span>
          <span class="chip ${statusClass}">${esc(p.status)}</span>
        </div>
        <span class="muted tiny">${fmtDuration(p.request.duration_sec)} · ${esc(p.request.aspect)} · ${esc(fmtTime(p.created_at))}</span>
        <div class="history-actions">
          <button data-act="open" data-id="${esc(p.id)}">Open</button>
          <button data-act="rerender" data-id="${esc(p.id)}">Re-render</button>
          <button data-act="duplicate" data-id="${esc(p.id)}">Duplicate</button>
          <button data-act="delete" data-id="${esc(p.id)}">Delete</button>
        </div>
      </div>
    </article>`;
  }).join("");
}

$("#history-grid").addEventListener("click", async (event) => {
  const btn = event.target.closest("button[data-act]");
  if (!btn) return;
  const id = btn.dataset.id;
  const act = btn.dataset.act;
  try {
    if (act === "open") {
      openProject(id);
    } else if (act === "rerender") {
      await api(`/api/projects/${id}/run`, { method: "POST", body: { force: "render" } });
      toast("Rendering again");
      openProject(id);
    } else if (act === "duplicate") {
      const res = await api(`/api/projects/${id}/duplicate`, { method: "POST" });
      toast("Project duplicated");
      openProject(res.id);
      loadHistory();
    } else if (act === "delete") {
      if (!confirm("Delete this project and all its files?")) return;
      await api(`/api/projects/${id}`, { method: "DELETE" });
      toast("Project deleted");
      loadHistory();
    }
  } catch (err) {
    toast(err.message, "error");
  }
});

/* ----------------------------------------------------------------- settings */
async function loadSettings() {
  try {
    state.settings = await api("/api/settings");
    applyStaticSettings();
    renderSettings();
  } catch (err) {
    toast(err.message, "error");
  }
}

function applyStaticSettings() {
  const stat = state.settings?._static || {};
  const languages = Object.keys(stat.languages || { English: "en-US-AriaNeural" });
  $("#language").innerHTML = languages.map((l) => `<option>${esc(l)}</option>`).join("");
  buildVoiceOptions("English", stat.languages?.English);
  $("#style").innerHTML = (stat.styles || ["cinematic"])
    .map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
}

const SETTINGS_SECTIONS = [
  {
    title: "API keys",
    open: true,
    fields: [
      { key: "gemini_key", label: "Gemini API key", type: "secret", test: "gemini", hint: "Free key: aistudio.google.com/app/apikey - used for script + images." },
      { key: "hf_token", label: "Hugging Face token", type: "secret", test: "huggingface", hint: "Free tier, used as the last cloud LLM." },
      { key: "pexels_key", label: "Pexels key", type: "secret", test: "pexels", hint: "Free stock images, no GPU cost." },
      { key: "pixabay_key", label: "Pixabay key", type: "secret", test: "pixabay" },
    ],
  },
  {
    title: "Providers",
    open: true,
    fields: [
      { key: "llm_priority", label: "LLM priority", type: "list", wide: true, hint: "Comma separated: gemini, ollama, huggingface, local" },
      { key: "image_priority", label: "Image priority", type: "list", wide: true, hint: "gemini_image, stock, local_sd, http_api, placeholder" },
      { key: "gemini_model", label: "Gemini text model", type: "text" },
      { key: "gemini_image_model", label: "Gemini image model", type: "text" },
      { key: "ollama_url", label: "Ollama URL", type: "text", test: "ollama" },
      { key: "ollama_model", label: "Ollama model", type: "text", hint: "3B Q4 on LOW (llama3.2:3b). 7B Q4 only on MEDIUM." },
      { key: "hf_model", label: "HF router model", type: "text" },
      { key: "hf_local_model", label: "Local transformers model", type: "text", hint: "Last resort, requires requirements-local.txt." },
    ],
  },
  {
    title: "Images",
    fields: [
      { key: "stock_provider", label: "Stock provider", type: "select", options: ["auto", "pexels", "pixabay"] },
      { key: "sd_model", label: "Local Stable Diffusion", type: "select", options: ["sd-turbo", "sd15"] },
      { key: "sd_steps", label: "SD steps (0 = auto)", type: "number" },
      { key: "http_image_url", label: "ComfyUI / A1111 URL", type: "text" },
      { key: "http_image_api", label: "HTTP API type", type: "select", options: ["a1111", "comfyui"] },
      { key: "enable_browser_provider", label: "Experimental browser-session provider", type: "bool", hint: "Off by default. Fragile, needs a manual login, check the site's terms." },
    ],
  },
  {
    title: "Voice",
    fields: [
      { key: "tts_engine", label: "TTS engine", type: "select", options: ["edge", "piper"] },
      { key: "tts_rate", label: "Speech rate", type: "text", hint: "edge-tts format, e.g. +0% or -10%" },
      { key: "piper_bin", label: "Piper binary", type: "text" },
      { key: "piper_model", label: "Piper voice model (.onnx)", type: "text" },
    ],
  },
  {
    title: "Video & audio",
    fields: [
      { key: "resolution", label: "Default resolution", type: "select", options: ["720p", "1080p"] },
      { key: "fps", label: "FPS", type: "number" },
      { key: "transition", label: "Crossfade seconds", type: "number", step: "0.05" },
      { key: "use_nvenc", label: "Use NVENC when available", type: "bool" },
      { key: "ken_burns", label: "Ken Burns motion", type: "bool" },
      { key: "burn_subtitles", label: "Burn in subtitles", type: "bool" },
      { key: "music_enabled", label: "Background music", type: "bool" },
      { key: "music_volume", label: "Music volume (0-1)", type: "number", step: "0.02" },
      { key: "musicgen_enabled", label: "MusicGen (experimental, needs free VRAM)", type: "bool" },
    ],
  },
  {
    title: "Hardware",
    fields: [
      { key: "profile", label: "Profile override", type: "select", options: ["auto", "low", "medium"] },
      { key: "ram_cap_gb", label: "RAM cap (GB, 0 = none)", type: "number" },
    ],
  },
];

function renderSettings() {
  if (!state.settings) return;
  const s = state.settings;
  const secretsSet = s._secrets_set || {};
  const form = $("#settings-form");
  form.innerHTML = SETTINGS_SECTIONS.map((section) => {
    const fields = section.fields.map((field) => {
      const value = s[field.key];
      const id = `set-${field.key}`;
      const wide = field.wide ? " wide" : "";
      let control = "";
      if (field.type === "secret") {
        control = `<div class="inline">
          <input id="${id}" type="password" autocomplete="off"
                 placeholder="${secretsSet[field.key] ? "•••••• saved" : "not set"}" />
          <button type="button" class="ghost" data-clear="${field.key}">Clear</button>
        </div>`;
      } else if (field.type === "bool") {
        control = `<label class="check"><input id="${id}" type="checkbox" ${value ? "checked" : ""} /> enabled</label>`;
      } else if (field.type === "select") {
        control = `<select id="${id}">${field.options
          .map((o) => `<option ${String(o) === String(value) ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
      } else if (field.type === "number") {
        control = `<input id="${id}" type="number" step="${field.step || "1"}" value="${esc(value ?? 0)}" />`;
      } else if (field.type === "list") {
        const text = Array.isArray(value) ? value.join(", ") : String(value || "");
        control = `<input id="${id}" type="text" value="${esc(text)}" />`;
      } else {
        control = `<input id="${id}" type="text" value="${esc(value ?? "")}" />`;
      }
      const test = field.test
        ? `<button type="button" class="ghost" data-test="${field.test}">Test</button>`
        : "";
      return `<div class="settings-field${wide}">
        <label for="${id}">${esc(field.label)}</label>
        ${test ? `<div class="inline">${control}${test}</div>` : control}
        ${field.hint ? `<span class="hint">${esc(field.hint)}</span>` : ""}
        ${field.test ? `<span class="test-result" data-result="${field.test}"></span>` : ""}
      </div>`;
    }).join("");
    return `<details class="settings-section" ${section.open ? "open" : ""}>
      <summary>${esc(section.title)}</summary>
      <div class="settings-body">${fields}</div>
    </details>`;
  }).join("") + `<div class="panel row between">
      <div><strong>FFmpeg</strong><div class="muted small" id="ffmpeg-status">checking...</div></div>
      <button type="button" class="ghost" data-test="ffmpeg">Test FFmpeg</button>
    </div>`;

  const ffStatus = $("#ffmpeg-status");
  if (ffStatus && state.system) {
    ffStatus.textContent = state.system.ffmpeg.ready
      ? `${state.system.ffmpeg.version} · NVENC ${state.system.ffmpeg.nvenc ? "yes" : "no"} · subtitles ${state.system.ffmpeg.subtitles ? "yes" : "no"}`
      : "not found - install FFmpeg and restart";
  }
}

function bindSettingsEvents() {
  const form = $("#settings-form");
  // Pressing Enter in a settings field saves instead of silently doing nothing.
  form.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target.matches("input")) {
      event.preventDefault();
      saveSettings();
    }
  });
  form.addEventListener("click", async (event) => {
    const testBtn = event.target.closest("button[data-test]");
    if (testBtn) {
      const target = testBtn.dataset.test;
      const out = form.querySelector(`[data-result="${target}"]`);
      testBtn.disabled = true;
      if (out) { out.textContent = "testing..."; out.className = "test-result"; }
      try {
        // Send the values currently in the form so a freshly pasted key can be
        // tested before it is saved.
        const body = target === "ffmpeg" ? { target } : { ...collectSettingsForm(), target };
        const res = await api("/api/settings/test", { method: "POST", body });
        if (out) {
          out.textContent = res.detail;
          out.className = "test-result " + (res.ok ? "ok" : "error");
        }
        const ffStatus = $("#ffmpeg-status");
        if (target === "ffmpeg" && ffStatus) ffStatus.textContent = res.detail;
        // A working setup should not be lost because Save was not clicked.
        if (res.ok && target !== "ffmpeg") await saveSettings(true);
      } catch (err) {
        if (out) { out.textContent = err.message; out.className = "test-result error"; }
      } finally {
        testBtn.disabled = false;
      }
    }
    const clearBtn = event.target.closest("button[data-clear]");
    if (clearBtn) {
      const key = clearBtn.dataset.clear;
      try {
        await api("/api/settings", { method: "POST", body: { [key]: null } });
        toast("Key cleared");
        await loadSettings();
      } catch (err) { toast(err.message, "error"); }
    }
  });
}

function collectSettingsForm() {
  const payload = {};
  SETTINGS_SECTIONS.forEach((section) => {
    section.fields.forEach((field) => {
      const el = $(`#set-${field.key}`);
      if (!el) return;
      if (field.type === "secret") {
        const value = el.value.trim();
        if (value) payload[field.key] = value;
      } else if (field.type === "bool") {
        payload[field.key] = el.checked;
      } else if (field.type === "number") {
        payload[field.key] = Number(el.value);
      } else if (field.type === "list") {
        payload[field.key] = el.value.split(",").map((v) => v.trim()).filter(Boolean);
      } else {
        payload[field.key] = el.value.trim();
      }
    });
  });
  return payload;
}

async function saveSettings(quiet = false) {
  try {
    const res = await api("/api/settings", {
      method: "POST",
      body: collectSettingsForm(),
    });
    state.settings = res.settings;
    applyStaticSettings();
    if (!quiet) toast("Settings saved");
    pollSystem();
  } catch (err) {
    toast(err.message, "error");
    return false;
  }
  return true;
}
