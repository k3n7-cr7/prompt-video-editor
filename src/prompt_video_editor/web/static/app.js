const FONT_CSS_MAP = {
  "Arial": "Arial, sans-serif",
  "Montserrat": "'Montserrat', sans-serif",
  "Anton": "'Anton', Impact, sans-serif",
  "Bebas Neue": "'Bebas Neue', Impact, sans-serif",
  "Bangers": "'Bangers', cursive, sans-serif",
  "Poppins": "'Poppins', sans-serif",
  "Impact": "Impact, 'Arial Black', sans-serif",
  "Space Grotesk": "'Space Grotesk', sans-serif",
  "Instrument Serif": "'Instrument Serif', Georgia, serif",
  "JetBrains Mono": "'JetBrains Mono', monospace",
};

const COLOR_HEX = {
  yellow: "#f5c518",
  white: "#f4efe6",
  red: "#ef4444",
  green: "#36c973",
  blue: "#3b82f6",
  pink: "#ec4899",
};

const DEFAULT_SETTINGS = {
  duration: null,
  subtitles: true,
  subtitle_color: "yellow",
  remove_silence: false,
  aspect_ratio: "original",
  zoom: false,
  style: "normal",
};

const STAGE_PROGRESS = {
  "Queued": 8,
  "Preparing": 16,
  "Removing Silence": 32,
  "Smart Reframing": 56,
  "Generating Captions": 78,
  "Rendering MP4": 92,
  "Completed": 100,
  "Failed": 100,
};

const state = {
  settings: { ...DEFAULT_SETTINGS },
  uploadedFile: null,
  activeTab: "original",
  activeJob: null,
  pollTimer: null,
  showGuide: true,
  logsOpen: false,
};

const el = (id) => document.getElementById(id);

function formatTC(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  const cs = Math.floor((s % 1) * 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

function buildWaveform() {
  const wf = el("waveformBars");
  if (!wf) return;
  wf.innerHTML = "";
  const pattern = [
    38, 65, 82, 54, 70, 92, 46, 28, 18, 12, 14, 10,
    50, 78, 88, 60, 44, 72, 95, 68, 36, 52, 76, 62,
    18, 12, 10, 14, 48, 84, 90, 58, 72, 44, 66, 86,
    50, 26, 12, 10, 16, 42, 74, 60, 88, 46, 30, 54,
  ];
  pattern.forEach((h) => {
    const bar = document.createElement("span");
    const isSilent = h <= 18;
    bar.className = "wf-bar";
    bar.dataset.silent = isSilent ? "1" : "0";
    bar.style.height = `${h}%`;
    wf.appendChild(bar);
  });
}

function showToast(message, isError = false) {
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " err" : ""}`;
  toast.textContent = message;
  el("toastStack").appendChild(toast);
  setTimeout(() => toast.remove(), 3600);
}

function updateCropGuide() {
  const guide = el("cropGuide");
  const label = el("guideLabel");
  const ar = state.settings.aspect_ratio;
  const shouldShow =
    state.showGuide &&
    state.activeTab === "original" &&
    (ar === "9:16" || ar === "1:1");

  guide.classList.toggle("hidden", !shouldShow);
  if (!shouldShow) return;

  if (ar === "9:16") {
    guide.style.width = "31.64%";
    label.textContent = "9:16 REFRAME";
  } else if (ar === "1:1") {
    guide.style.width = "56.25%";
    label.textContent = "1:1 CROP";
  }
}

function updateTimeline() {
  const s = state.settings;
  el("tlSpec").textContent = `${s.aspect_ratio.toUpperCase()} · ${s.style.toUpperCase()}`;

  // V1 trim overlay
  const sourceDur = state.uploadedFile?.metadata?.duration || 30;
  const trimMask = el("trimMask");
  if (s.duration && s.duration < sourceDur) {
    const cutPct = Math.max(0, Math.min(92, ((sourceDur - s.duration) / sourceDur) * 100));
    trimMask.style.width = `${cutPct}%`;
    trimMask.classList.remove("hidden");
    el("v1Label").textContent = `TRIM 00:00 → ${formatTC(s.duration)}`;
  } else {
    trimMask.classList.add("hidden");
    el("v1Label").textContent = s.duration ? `LIMIT ${s.duration}s` : "FULL SOURCE CLIP";
  }

  // Ruler ticks
  const ruler = el("timelineRuler");
  ruler.innerHTML = "";
  for (let i = 0; i <= 5; i++) {
    const span = document.createElement("span");
    span.textContent = formatTC((sourceDur * i) / 5).slice(0, 5);
    ruler.appendChild(span);
  }

  // A1 silence visualization
  el("a1Block").classList.toggle("silence-cut", Boolean(s.remove_silence));
  document.querySelectorAll("#waveformBars .wf-bar").forEach((bar) => {
    bar.classList.toggle("cut", Boolean(s.remove_silence) && bar.dataset.silent === "1");
  });

  // T1 segmented caption chips
  const strip = el("captionStrip");
  if (strip) {
    strip.innerHTML = "";
    const hex = COLOR_HEX[s.subtitle_color] || COLOR_HEX.yellow;
    const wpc = Math.max(1, parseInt(el("wordsPerCaption").value || "1", 10));
    const sampleWords = ["HEY", "THIS", "REEL", "IS", "SO", "CLEAN"];
    const cues = [];
    for (let i = 0; i < sampleWords.length; i += wpc) {
      cues.push(sampleWords.slice(i, i + wpc).join(" "));
    }
    const labels = s.subtitles ? cues : ["CAPTIONS OFF"];
    labels.forEach((txt) => {
      const chip = document.createElement("div");
      chip.className = `cap-chip${s.subtitles ? "" : " off"}`;
      chip.textContent = txt;
      if (s.subtitles) {
        chip.style.background = `${hex}55`;
        chip.style.borderLeft = `6px solid ${hex}`;
      }
      strip.appendChild(chip);
    });
  }

  // FX pills
  el("fxZoom").classList.toggle("hidden", !s.zoom);
  el("fxCinema").classList.toggle("hidden", s.style !== "cinematic");
  el("fxNone").classList.toggle("hidden", Boolean(s.zoom) || s.style === "cinematic");
}

function syncUI() {
  const s = state.settings;
  document.querySelectorAll("#aspectGroup .aspect-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.value === s.aspect_ratio);
  });
  document.querySelectorAll("#styleGroup .look-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.value === s.style);
  });
  document.querySelectorAll("#colorSwatches .ink-chip").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.color === s.subtitle_color);
  });

  el("durationInput").value = s.duration ?? "";
  el("subtitlesToggle").checked = Boolean(s.subtitles);
  el("silenceToggle").checked = Boolean(s.remove_silence);
  el("zoomToggle").checked = Boolean(s.zoom);
  el("colorGroupWrap").style.opacity = s.subtitles ? "1" : "0.45";
  el("noiseDbVal").textContent = `${el("noiseDb").value} dB`;
  el("jsonPreview").textContent = JSON.stringify(s, null, 2);

  // Caption overlay preview
  const activeFont = (el("fontName").value || "Arial").trim() || "Arial";
  const fontCss = FONT_CSS_MAP[activeFont] || `'${activeFont}', Arial, sans-serif`;
  const fontStyleVal = activeFont === "Instrument Serif" ? "italic" : "normal";
  if (el("activeFontLabel")) el("activeFontLabel").textContent = activeFont;

  const cap = el("captionPreview");
  const pos = el("subtitlePos").value;
  cap.classList.toggle("hidden", !s.subtitles || state.activeTab === "output");
  cap.classList.remove("pos-top", "pos-center");
  if (pos === "top") cap.classList.add("pos-top");
  if (pos === "center") cap.classList.add("pos-center");
  cap.style.color = COLOR_HEX[s.subtitle_color] || COLOR_HEX.yellow;
  cap.style.fontFamily = fontCss;
  cap.style.fontStyle = fontStyleVal;
  cap.textContent = el("uppercaseCheck").checked ? "YOUR CAPTION HERE" : "Your caption here";

  el("aspectFrame").classList.toggle(
    "preview-cinematic",
    s.style === "cinematic" && state.activeTab === "original"
  );

  updateCropGuide();
  updateTimeline();

  // Interactive Hero Live Preview + Dynamic Vibe Badge
  const vibeBadge = el("heroVibeBadge");
  if (vibeBadge) {
    let vibe = "RAW EDIT";
    if (s.style === "cinematic") vibe = "CINEMA MODE";
    else if (s.aspect_ratio === "9:16" && s.remove_silence && s.subtitles) vibe = "VIRAL REEL ★";
    else if (s.aspect_ratio === "9:16") vibe = "REELS READY";
    else if (s.aspect_ratio === "1:1") vibe = "FEED SQUARE";
    else if (s.remove_silence) vibe = "NO DEAD AIR";
    vibeBadge.textContent = vibe;
    el("dockStatus").textContent =
      state.activeJob && state.activeJob.status === "running"
        ? state.activeJob.stage.toUpperCase()
        : vibe;
  }

  const heroStrip = el("heroPreviewStrip");
  const heroMeta = el("heroPreviewMeta");
  const heroCap = el("heroCapDemo");
  if (heroStrip && heroMeta && heroCap) {
    heroStrip.classList.toggle("is-cinematic", s.style === "cinematic");
    const extras = [];
    if (s.remove_silence) extras.push("NO PAUSE");
    if (s.zoom) extras.push("ZOOM");
    heroMeta.textContent = [s.aspect_ratio.toUpperCase(), s.style.toUpperCase(), ...extras].join(" · ");
    heroCap.style.color = COLOR_HEX[s.subtitle_color] || COLOR_HEX.yellow;
    heroCap.style.fontFamily = fontCss;
    heroCap.style.fontStyle = fontStyleVal;
    heroCap.classList.toggle("off", !s.subtitles);
    heroCap.textContent = s.subtitles
      ? el("uppercaseCheck").checked
        ? "YOUR REEL"
        : "Your reel"
      : "NO CAPTIONS";
    heroCap.classList.remove("pop");
    void heroCap.offsetWidth;
    heroCap.classList.add("pop");
    setTimeout(() => heroCap.classList.remove("pop"), 220);
  }

  const isRunning = state.activeJob && state.activeJob.status === "running";
  el("globalTally").classList.toggle("rendering", Boolean(isRunning));
  el("renderBtn").disabled = !state.uploadedFile || Boolean(isRunning);

  if (!state.uploadedFile) {
    el("renderBtnLabel").textContent = "LOAD FOOTAGE TO RENDER";
  } else if (isRunning) {
    el("renderBtnLabel").textContent = "RENDERING…";
  } else {
    el("renderBtnLabel").textContent = "● RENDER EDIT";
  }
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const caps = data.capabilities || {};

    const setLed = (id, label, ok) => {
      const node = el(id);
      node.className = `led ${ok ? "ok" : "warn"}`;
      node.querySelector("span").textContent = label;
    };
    setLed("pillFfmpeg", caps.ffmpeg ? "FFM" : "FFM!", caps.ffmpeg);
    setLed("pillOllama", caps.ollama ? "OLL" : "OLL!", caps.ollama);
    const dev = caps.torch_device && caps.torch_device !== "unavailable"
      ? caps.torch_device.toUpperCase()
      : "NO-PT";
    setLed("pillTorch", dev, caps.torch_device && caps.torch_device !== "unavailable");
  } catch {
    showToast("Server health check failed", true);
  }
}

async function parsePrompt() {
  const prompt = el("promptInput").value.trim();
  if (!prompt) {
    showToast("Write a prompt first", true);
    return;
  }
  el("parseStatus").textContent = "PARSING…";
  el("parsePromptBtn").disabled = true;
  try {
    const res = await fetch("/api/parse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Parse failed");
    state.settings = { ...DEFAULT_SETTINGS, ...data.settings };
    el("parseStatus").textContent = "APPLIED";
    syncUI();
    showToast("Prompt applied to inspector");
  } catch (err) {
    el("parseStatus").textContent = "OFFLINE";
    showToast(err.message, true);
  } finally {
    el("parsePromptBtn").disabled = false;
  }
}

async function applyPreset(name) {
  document.querySelectorAll(".preset-key").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === name);
  });
  try {
    const res = await fetch("/api/parse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: name }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Preset error");
    state.settings = { ...DEFAULT_SETTINGS, ...data.settings };
    el("parseStatus").textContent = `PRESET · ${name.toUpperCase()}`;
    syncUI();
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderMetadata(fileData) {
  const metaWrap = el("mediaMeta");
  metaWrap.innerHTML = "";
  const chips = [];
  if (fileData.metadata) {
    const m = fileData.metadata;
    chips.push(`${m.width}×${m.height}`);
    chips.push(`${m.fps} FPS`);
    chips.push(m.has_audio ? "STEREO" : "MOS");
    el("binFileMeta").textContent = `${m.width}×${m.height} · ${formatTC(m.duration)}`;
  } else {
    chips.push(`${(fileData.size_bytes / (1024 * 1024)).toFixed(1)} MB`);
    el("binFileMeta").textContent = `${(fileData.size_bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  el("binFileName").textContent = fileData.filename;
  chips.forEach((text) => {
    const span = document.createElement("span");
    span.className = "meta-chip";
    span.textContent = text;
    metaWrap.appendChild(span);
  });
}

function switchPreviewTab(tab) {
  state.activeTab = tab;
  el("tabOriginal").classList.toggle("active", tab === "original");
  el("tabOutput").classList.toggle("active", tab === "output");

  const player = el("videoPlayer");
  if (tab === "output" && state.activeJob?.output_url) {
    player.src = state.activeJob.output_url;
    el("activeFileName").textContent = state.activeJob.output_filename;
    el("downloadBtn").href = state.activeJob.output_url;
    el("downloadBtn").classList.remove("hidden");
  } else if (state.uploadedFile) {
    player.src = state.uploadedFile.url;
    el("activeFileName").textContent = state.uploadedFile.filename;
    el("downloadBtn").classList.add("hidden");
  }
  syncUI();
}

async function uploadFile(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  el("browseBtn").textContent = "LOADING…";
  el("browseBtn").disabled = true;

  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    state.uploadedFile = data;
    el("dropzone").classList.add("hidden");
    el("playerShell").classList.remove("hidden");
    el("tabOutput").disabled = true;
    renderMetadata(data);
    switchPreviewTab("original");
    showToast(`Loaded ${data.filename}`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    el("browseBtn").textContent = "SELECT SOURCE CLIP";
    el("browseBtn").disabled = false;
  }
}

function setLogsOpen(open) {
  state.logsOpen = open;
  el("logDrawer").classList.toggle("hidden", !open);
}

function updateStepper(job) {
  const order = ["Removing Silence", "Smart Reframing", "Generating Captions", "Rendering MP4"];
  const idx = order.indexOf(job.stage);
  document.querySelectorAll("#renderStepper .pipe-node").forEach((node) => {
    const nIdx = order.indexOf(node.dataset.stage);
    node.classList.remove("active", "done");
    if (job.status === "completed") node.classList.add("done");
    else if (nIdx !== -1 && nIdx === idx) node.classList.add("active");
    else if (nIdx !== -1 && idx > nIdx) node.classList.add("done");
  });
  const pct = STAGE_PROGRESS[job.stage] ?? 0;
  el("renderProgressFill").style.width = `${pct}%`;
  el("dockStatus").textContent = (job.stage || job.status).toUpperCase();
}

function renderLogs(job) {
  el("jobStageTag").textContent = (job.stage || job.status).toUpperCase();
  const box = el("logConsole");
  if (!job.logs.length) return;
  box.innerHTML = "";
  job.logs.forEach((line) => {
    const div = document.createElement("div");
    div.className = `log-line${line.startsWith("ERROR:") ? " err" : ""}`;
    div.textContent = line;
    box.appendChild(div);
  });
  box.scrollTop = box.scrollHeight;
}

async function refreshJobsList() {
  try {
    const res = await fetch("/api/jobs");
    const data = await res.json();
    const jobs = data.jobs || [];
    el("jobCount").textContent = `${jobs.length} ${jobs.length === 1 ? "TAKE" : "TAKES"}`;
    const list = el("jobList");
    if (!jobs.length) {
      list.innerHTML = '<div class="empty-hint">Rendered takes appear here for instant A/B playback and download.</div>';
      return;
    }
    list.innerHTML = "";
    jobs.forEach((job, i) => {
      const item = document.createElement("div");
      item.className = "job-item";
      const info = document.createElement("div");
      const nameDiv = document.createElement("div");
      nameDiv.className = "job-name";
      nameDiv.textContent = `TAKE ${String(jobs.length - i).padStart(2, "0")} · ${job.source_name}`;
      const subDiv = document.createElement("div");
      subDiv.className = "job-sub";
      subDiv.textContent = `${job.settings.aspect_ratio.toUpperCase()} · ${job.stage.toUpperCase()}`;
      info.appendChild(nameDiv);
      info.appendChild(subDiv);
      item.appendChild(info);
      if (job.output_url) {
        const dl = document.createElement("a");
        dl.className = "job-dl";
        dl.href = job.output_url;
        dl.download = job.output_filename || "output.mp4";
        dl.textContent = "GET";
        item.appendChild(dl);
      }
      list.appendChild(item);
    });
  } catch {
    // ignore transient poll error
  }
}

async function pollJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    state.activeJob = job;
    updateStepper(job);
    renderLogs(job);
    syncUI();

    if (job.status === "completed") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      el("tabOutput").disabled = false;
      switchPreviewTab("output");
      refreshJobsList();
      showToast("Export complete");
    } else if (job.status === "failed") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      refreshJobsList();
      showToast(job.error || "Render failed", true);
    }
  } catch {
    // retry next tick
  }
}

async function startRender() {
  if (!state.uploadedFile) return;
  const reframeSelection = el("reframeMode").value;
  const fastCrop = reframeSelection === "static";
  const reframeMode = fastCrop ? "accurate" : reframeSelection;

  const payload = {
    file_id: state.uploadedFile.file_id,
    settings: state.settings,
    whisper_model: el("whisperModel").value,
    whisper_language: el("whisperLang").value.trim() || null,
    subtitle_position: el("subtitlePos").value,
    font_name: el("fontName").value.trim() || "Arial",
    words_per_caption: Math.max(1, parseInt(el("wordsPerCaption").value || "1", 10)),
    uppercase: el("uppercaseCheck").checked,
    animate_captions: el("animateCheck").checked,
    noise_db: parseFloat(el("noiseDb").value || "-25"),
    min_silence: parseFloat(el("minSilence").value || "0.3"),
    reframe_mode: reframeMode,
    fast_crop: fastCrop,
  };

  setLogsOpen(true);
  try {
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Failed to start render");

    state.activeJob = job;
    updateStepper(job);
    renderLogs(job);
    syncUI();
    refreshJobsList();

    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(() => pollJob(job.job_id), 900);
  } catch (err) {
    showToast(err.message, true);
  }
}

function wireEvents() {
  el("refreshHealthBtn").addEventListener("click", fetchHealth);
  el("parsePromptBtn").addEventListener("click", parsePrompt);
  el("promptInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") parsePrompt();
  });

  document.querySelectorAll(".preset-key").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  document.querySelectorAll(".recipe-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      el("promptInput").value = btn.dataset.example;
    });
  });

  document.querySelectorAll("#aspectGroup .aspect-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.settings.aspect_ratio = btn.dataset.value;
      syncUI();
    });
  });

  document.querySelectorAll("#styleGroup .look-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.settings.style = btn.dataset.value;
      syncUI();
    });
  });

  document.querySelectorAll("#colorSwatches .ink-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.settings.subtitle_color = btn.dataset.color;
      syncUI();
    });
  });

  document.querySelectorAll("#fontPicker .font-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#fontPicker .font-card").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      const choice = btn.dataset.font;
      const input = el("fontName");
      if (choice === "__custom__") {
        input.classList.remove("hidden");
        input.focus();
        input.select();
      } else {
        input.classList.add("hidden");
        input.value = choice;
      }
      syncUI();
    });
  });

  el("fontName").addEventListener("input", syncUI);

  el("durationInput").addEventListener("input", (e) => {
    const val = parseInt(e.target.value, 10);
    state.settings.duration = Number.isFinite(val) && val > 0 ? val : null;
    syncUI();
  });

  el("subtitlesToggle").addEventListener("change", (e) => {
    state.settings.subtitles = e.target.checked;
    syncUI();
  });
  el("silenceToggle").addEventListener("change", (e) => {
    state.settings.remove_silence = e.target.checked;
    syncUI();
  });
  el("zoomToggle").addEventListener("change", (e) => {
    state.settings.zoom = e.target.checked;
    syncUI();
  });
  el("subtitlePos").addEventListener("change", syncUI);
  el("wordsPerCaption").addEventListener("input", syncUI);
  el("uppercaseCheck").addEventListener("change", syncUI);
  el("noiseDb").addEventListener("input", syncUI);

  el("resetSettingsBtn").addEventListener("click", () => {
    state.settings = { ...DEFAULT_SETTINGS };
    document.querySelectorAll(".preset-key").forEach((b) => b.classList.remove("active"));
    syncUI();
  });

  el("guideToggleBtn").addEventListener("click", () => {
    state.showGuide = !state.showGuide;
    el("guideToggleBtn").classList.toggle("active", state.showGuide);
    updateCropGuide();
  });

  el("toggleLogsBtn").addEventListener("click", () => setLogsOpen(!state.logsOpen));

  // Upload & drag/drop
  const fileInput = el("fileInput");
  const dz = el("dropzone");
  el("browseBtn").addEventListener("click", () => fileInput.click());
  el("binBrowseBtn").addEventListener("click", () => fileInput.click());
  el("replaceVideoBtn").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => uploadFile(e.target.files[0]));

  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
  });

  // Monitor transport + timeline scrub
  const player = el("videoPlayer");
  el("playPauseBtn").addEventListener("click", () => {
    if (!player.src) return;
    if (player.paused) player.play();
    else player.pause();
  });
  player.addEventListener("play", () => {
    el("playPauseBtn").textContent = "❚❚";
    document.body.classList.add("playing");
  });
  player.addEventListener("pause", () => {
    el("playPauseBtn").textContent = "▶";
    document.body.classList.remove("playing");
  });
  player.addEventListener("timeupdate", () => {
    el("timecodeDisplay").textContent = formatTC(player.currentTime);
    if (player.duration > 0) {
      el("playhead").style.left = `${(player.currentTime / player.duration) * 100}%`;
    }
  });
  el("timelineLanes").addEventListener("click", (e) => {
    const rect = el("timelineLanes").getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    el("playhead").style.left = `${ratio * 100}%`;
    if (player.duration > 0) {
      player.currentTime = ratio * player.duration;
    } else {
      const refDur = state.uploadedFile?.metadata?.duration || 30;
      el("timecodeDisplay").textContent = formatTC(ratio * refDur);
    }
  });

  el("tabOriginal").addEventListener("click", () => switchPreviewTab("original"));
  el("tabOutput").addEventListener("click", () => switchPreviewTab("output"));
  el("renderBtn").addEventListener("click", startRender);
}

buildWaveform();
wireEvents();
syncUI();
fetchHealth();
refreshJobsList();
