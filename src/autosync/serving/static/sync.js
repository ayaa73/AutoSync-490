const $ = id => document.getElementById(id);
const DEVELOPER = document.body.dataset.mode === "developer";
let job = null, feedbackOn = false, INFO = {};
const isNum = x => typeof x === "number" && Number.isFinite(x);
const short = (x, d) => Number(x).toFixed(d).replace(/\.?0+$/, "");        // 0.750 -> "0.75"
function showInfo(data) {
  if (DEVELOPER) {
    showDeveloperInfo(data);
    return;
  }
  if (isNum(data.keep_hours)) $("info").textContent = `Your files are deleted after ${short(data.keep_hours, 1)} h.`;
  $("missing_box").classList.toggle("hidden", data.ready);
  $("missing_box").textContent = data.ready ? "" : "Sync is unavailable. Ask the person who set up AutoSync for help.";
  updateUpload();
}

// ---- (28 Nov) the chosen file's name and size under each file box
function size(n) { return n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(1)} GB` : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`; }
[["in_video", "video_pick"], ["in_audio", "audio_pick"]].forEach(([inp, out]) => $(inp).addEventListener("change", () => {
  const f = $(inp).files[0]; $(out).textContent = f ? `Chosen: ${f.name} (${size(f.size)})` : "";
}));

let timer, pollVersion = 0, fails = 0;
let initializing = true, uploading = false, offerUpload = false, view = "sync", jobStatus = null;
let queue = { running: null, queued: [] };
const stopping = new Set();
const JOB_KEY = "autosync-current-job";
const CLOSED = "The program was closed. Start it again with run_gui and reload this page.";
const JOB_LABELS = { queued: "Queued", running: "Running", done: "Done", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted" };
const isActive = status => status === "running" || status === "queued";

function rememberedJob() {
  try { return localStorage.getItem(JOB_KEY); } catch { return null; }
}

function rememberJob(id) {
  try {
    if (id) localStorage.setItem(JOB_KEY, id);
    else localStorage.removeItem(JOB_KEY);
  } catch { /* storage is optional */ }
}

async function request(url, options) {
  const headers = DEVELOPER ? {} : { "X-AutoSync-Mode": "user" };
  const response = await fetch(url, { cache: "no-store", headers, ...options });
  if (DEVELOPER && response.headers.get("X-AutoSync-Mode") === "user") {
    location.reload();
    throw new Error("Mode changed");
  }
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : response.statusText);
    error.status = response.status;
    error.retryAfter = Number(response.headers.get("Retry-After"));
    throw error;
  }
  return data;
}

function activeJobs() {
  return queue.running ? [queue.running, ...queue.queued] : queue.queued;
}

function updateUpload() {
  const showForm = !initializing && view === "sync" && (!job || offerUpload || jobStatus === "cancelled");
  $("f").classList.toggle("hidden", !showForm);
  $("go").disabled = uploading || !$("missing_box").classList.contains("hidden");
  if (showForm) {
    $("queue_notice").textContent = activeJobs().length
      ? `A sync is already running or queued. This sync will join the queue at position ${activeJobs().length + 1}.`
      : "";
  }
}

function clearResults() {
  if (DEVELOPER) lastReport = null;
  for (const id of ["result", "vids", "touch", "diagnostics"]) $(id)?.classList.add("hidden");
  for (const id of ["v_before", "v_after", "v_touch", "a_touch"]) {
    if ($(id)?.hasAttribute("src")) {
      $(id).pause();
      $(id).removeAttribute("src");
      $(id).load();
    }
  }
}

function selectJob(id) {
  if (job !== id) {
    clearResults();
    jobStatus = null;
  }
  job = id;
  rememberJob(id);
  const url = new URL(location.href);
  if (url.searchParams.has("job")) {
    url.searchParams.set("job", id);
    history.replaceState(null, "", url);
  }
  offerUpload = false;
  fails = 0;
  updateUpload();
  return poll();
}

function resetJob() {
  if (rememberedJob() === job) rememberJob(null);
  if (new URLSearchParams(location.search).has("job")) {
    history.replaceState(null, "", location.pathname);
  }
  job = null;
  jobStatus = null;
  offerUpload = false;
  $("progress").classList.add("hidden");
  $("job_notice").textContent = "";
  $("upload_message").textContent = "";
  clearResults();
  tab("sync");
  return poll();
}

function renderQueue() {
  const jobs = activeJobs();
  $("queue_panel").classList.toggle("hidden", jobs.length === 0);
  const list = $("job_queue");
  const signature = JSON.stringify([job, ...jobs.map(entry => [entry.job_id, entry.status, entry.position])]);
  if (list.dataset.rendered === signature) return;
  list.dataset.rendered = signature;
  const items = jobs.map(entry => {
    const item = el("li");
    const label = entry.names.video || entry.job_id;
    const button = el("button", label, "ghost");
    button.type = "button";
    if (entry.job_id === job) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => selectJob(entry.job_id));
    item.append(el("span", `${entry.position ?? "–"} · ${JOB_LABELS[entry.status]}`, "badge"), button);
    return item;
  });
  list.replaceChildren(...items);
}
const PHASES = ["Preparing your files", "Checking the recordings", "Getting your video ready"];

function renderUserProgress(data) {
  const items = PHASES.map((label, index) => {
    const number = index + 1;
    const current = data.status === "running" && data.phase === number;
    const finished = data.status === "done" || data.phase > number;
    const item = el("li");
    if (current) item.setAttribute("aria-current", "step");
    item.append(el("span", finished ? "Done" : current ? "Current" : "Pending", "badge"), el("span", label));
    return item;
  });
  $("job_steps").replaceChildren(...items);
  $("slow_step").classList.toggle("hidden", !data.taking_longer);
}

function renderJob(data) {
  const previous = jobStatus;
  jobStatus = data.status;
  const active = isActive(jobStatus);
  $("progress").classList.toggle("hidden", !DEVELOPER && jobStatus === "done");
  $("stop_sync").classList.toggle("hidden", !active);
  $("stop_sync").disabled = stopping.has(data.job_id);
  $("queue_sync").classList.toggle("hidden", !active || offerUpload);
  $("new_sync").classList.toggle("hidden", active);
  $("job_progress").hidden = !active && jobStatus !== "done";
  $("job_inputs").replaceChildren(...Object.entries(data.names || {}).map(([kind, name]) =>
    el("li", `${kind === "video" ? "Video" : "Audio"}: ${name}${data.sizes?.[kind] === undefined ? "" : ` (${size(data.sizes[kind])})`}`)
  ));
  if (DEVELOPER) renderDeveloperProgress(data);
  else renderUserProgress(data);
  $("secs").textContent = jobStatus === "queued" ? `${fmt(Date.now() / 1000 - data.created, 0)} s waiting`
    : isNum(data.seconds) ? `${fmt(data.seconds, 1)} s elapsed` : "";
  if (active) {
    $("job_progress").removeAttribute("value");
    $("state").textContent = jobStatus === "queued"
      ? `Queued (position ${data.position ?? data.queue_position ?? 1})`
      : "Working...";
  } else if (jobStatus === "done") {
    if (previous !== "done") show(data);
  } else if (jobStatus === "failed") {
    fail(DEVELOPER ? data.error || "the tool stopped" : "We couldn't finish this sync. Please try again.");
  } else {
    $("state").textContent = JOB_LABELS[jobStatus];
    if (data.error) $("job_notice").textContent = data.error;
  }
  updateUpload();
}

async function poll(initial = false, knownQueue = null) {
  clearTimeout(timer);
  const version = ++pollVersion;
  const id = job;
  try {
    const [active, detail] = await Promise.all([
      knownQueue || request("/api/jobs/active"),
      id ? request(`/api/jobs/${id}`).catch(err => {
        if (err.status === 404) return null;
        throw err;
      }) : null,
    ]);
    if (version !== pollVersion) return;
    queue = active;
    if (id && detail) renderJob(detail);
    else if (id) {
      if (rememberedJob() === id) rememberJob(null);
      job = null;
      jobStatus = null;
      $("progress").classList.add("hidden");
      clearResults();
    }
    renderQueue();
    fails = 0;
    request("/api/jobs").then(rows => {
      if (version === pollVersion) renderHistory(rows);
    }).catch(err => {
      if (version === pollVersion) $("history_notice").textContent = err.message;
    });
  } catch (err) {
    if (version !== pollVersion) return;
    if (id && (isActive(jobStatus) || !jobStatus)) {
      if (++fails >= 3) fail(CLOSED);
      else $("state").textContent = "The program does not answer, trying again…";
    } else if (initial) {
      $("upload_message").textContent = err.message;
    }
  } finally {
    if (version === pollVersion) {
      initializing = false;
      updateUpload();
      timer = setTimeout(poll, activeJobs().length ? 900 : job ? 2000 : 5000);
    }
  }
}

async function restoreJob() {
  const explicit = new URLSearchParams(location.search).get("job");
  const stored = rememberedJob();
  let active = null;
  try {
    active = await request("/api/jobs/active");
    queue = active;
  } catch { /* poll retries the server */ }
  const entries = activeJobs();
  job = explicit || entries.find(entry => entry.job_id === stored)?.job_id || entries[0]?.job_id || stored || null;
  if (job && !explicit) rememberJob(job);
  request("/api/info").then(showInfo).catch(() => {});
  await poll(true, active);
}

$("f").addEventListener("submit", async event => {
  event.preventDefault();
  if (uploading) return;
  const data = new FormData(event.currentTarget);
  data.set("use_camera_sound", event.currentTarget.use_camera_sound.checked ? "true" : "false");
  uploading = true;
  updateUpload();
  $("upload_message").textContent = "Uploading…";
  try {
    const result = await request("/api/sync", { method: "POST", body: data });
    $("upload_message").textContent = "";
    $("f").reset();
    for (const id of ["video_pick", "audio_pick"]) $(id).textContent = "";
    await selectJob(result.job_id);
  } catch (err) {
    $("job_notice").textContent = "";
    $("upload_message").textContent = err.message;
  } finally {
    uploading = false;
    $("go").disabled = !$("missing_box").classList.contains("hidden");
  }
});

async function stopJob(id, button) {
  if (!id || stopping.has(id) || !confirm("Stop this sync? Progress will be lost.")) return;
  stopping.add(id);
  button.disabled = true;
  try {
    const data = await request(`/api/jobs/${id}/cancel`, { method: "POST" });
    if (id === job) {
      ++pollVersion;
      $("job_notice").textContent = "";
      tab("sync");
      renderJob(data);
    }
    await poll();
  } catch (err) {
    $(id === job ? "job_notice" : "history_notice").textContent = err.message;
  } finally {
    stopping.delete(id);
    button.disabled = false;
    if (id === job) $("stop_sync").disabled = false;
  }
}

$("stop_sync").addEventListener("click", event => stopJob(job, event.currentTarget));
$("queue_sync").addEventListener("click", () => {
  offerUpload = true;
  $("queue_sync").classList.add("hidden");
  tab("sync");
  $("in_video").focus();
});
function startNewSync() {
  resetJob();
  $("in_video").focus();
}
$("new_sync").addEventListener("click", startNewSync);
function fmt(x, d) { return x === null || x === undefined ? "–" : Number(x).toFixed(d); }
function show(data) {
  $("job_progress").value = 1;
  $("state").textContent = "Finished";
  const { badge, title, reason } = data.outcome;
  const tones = { Synced: "auto", Review: "review", "No match": "no_match" };
  $("badge").className = `badge ${tones[badge] || "review"}`;
  $("badge").textContent = badge;
  $("headline").textContent = title;
  $("friendly_reason").textContent = reason;
  $("result").classList.remove("hidden");
  $("nudge_message").textContent = "";
  shiftStep.value = defaultShift;
  shiftCustom.value = "";
  renderForce(data);
  renderMedia(data);
  startTouch(data);
  if (DEVELOPER) showDeveloperResult(data);
}

let forced = false;
function renderForce(data) {
  forced = !!data.forced;
  $("force_box").classList.toggle("hidden", !data.can_force && !forced);
  $("force_sync").classList.toggle("hidden", !data.can_force);
  $("force_sync").disabled = false;
  $("force_message").textContent = "";
  $("force_warning").textContent = forced
    ? "Synced anyway: this audio most likely does not match this video. The result below is only a best guess."
    : "This audio most likely does not match this video. You can still sync it to the closest position found.";
}

$("force_sync").addEventListener("click", async () => {
  const id = job;
  if (!id) return;
  $("force_sync").disabled = true;
  $("force_message").textContent = "Making the video...";
  try {
    const reply = await request(`/api/jobs/${id}/force`, { method: "POST" });
    if (job !== id) return;
    renderForce(reply);
    renderMedia(reply);
    startTouch(reply);
  } catch (err) {
    if (job !== id) return;
    $("force_message").textContent = err.message;
    $("force_sync").disabled = false;
  }
});

function renderMedia(data, keepPlace = false) {
  const path = name => `/api/jobs/${data.job_id}/media/${name}`;
  const has = name => data.media.includes(name);
  const before = has("before.mp4");
  const after = has("after.mp4") ? "after.mp4" : has("synced.mp4") ? "synced.mp4" : null;
  $("before_box").classList.toggle("hidden", !before);
  $("after_box").classList.toggle("hidden", !after);
  $("videos").classList.toggle("hidden", !before && !after);
  $("vids").classList.remove("hidden");
  if (before && $("v_before").getAttribute("src") !== path("before.mp4")) $("v_before").src = path("before.mp4");
  const video = $("v_after");
  if (after) {
    const next = `${path(after)}?v=${encodeURIComponent(data.version)}`;
    if (video.getAttribute("src") !== next) {
      const time = video.currentTime;
      const resume = !video.paused;
      if (keepPlace) video.addEventListener("loadedmetadata", () => {
        if (video.getAttribute("src") !== next) return;
        video.currentTime = Math.min(time, video.duration);
        if (resume) video.play().catch(() => {});
      }, { once: true });
      video.src = next;
    }
  } else if (video.hasAttribute("src")) {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  const download = has("synced.mp4") ? "synced.mp4" : after;
  $("dl_synced").classList.toggle("hidden", !download);
  $("dl_synced").textContent = data.forced ? "Download the forced sync (probably wrong)" : "Download the synced video";
  if (download) $("dl_synced").href = path(download) + "?download=true";
  $("quick_nudge").classList.toggle("hidden", !data.can_nudge);
  canReset = data.can_reset;
  updateQuickControls();
}

const quickButtons = [...$("quick_nudge").querySelectorAll("button[data-direction]")];
const resetAfter = $("reset_after");
const shiftStep = $("shift_step"), shiftCustom = $("shift_custom");
const defaultShift = shiftStep.value;
const V = () => $("v_touch"), A = () => $("a_touch");
let cur = 0, toolOff = 0, rendering = false, canReset = false;

function selectedShift() {
  if (shiftStep.value !== "custom") return Number(shiftStep.value);
  return shiftCustom.validity.valid ? shiftCustom.valueAsNumber : null;
}

function updateQuickControls() {
  const custom = shiftStep.value === "custom";
  const step = selectedShift();
  $("shift_custom_field").hidden = !custom;
  $("shift_error").hidden = step !== null;
  shiftCustom.setAttribute("aria-invalid", String(step === null));
  resetAfter.disabled = rendering || !canReset;
  for (const button of quickButtons) {
    button.disabled = rendering || step === null;
    const direction = button.dataset.direction;
    button.setAttribute("aria-label", step === null
      ? `Shift audio ${direction}` : `Shift audio ${direction} by ${step} ms`);
  }
}

function startTouch(data) {
  if (!data.edit) return;
  toolOff = data.edit.original_s;
  cur = data.edit.current_s;
  V().src = `/api/jobs/${data.job_id}/media/before.mp4`;
  A().dataset.fallback = `/api/jobs/${data.job_id}/audio`;
  A().src = A().dataset.fallback + "?direct=true";
  $("t_status").textContent = data.outcome.badge === "No match" && !data.forced
    ? "AutoSync found no match, so the start point is 0 s (the audio as given)." : "";
  showOff();
  $("touch").classList.remove("hidden");
}

function sgn(x) { return (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3) + " s"; }
function showOff() {
  $("t_off").textContent = sgn(cur);
  const change = cur - toolOff;
  const note = Math.abs(change) < 5e-4
    ? (forced ? "AutoSync's best guess (no match)" : "AutoSync's answer (no change)")
    : `changed by ${sgn(change)} from AutoSync's ${sgn(toolOff)}`;
  $("t_change").textContent = note + (DEVELOPER ? developerAdjustmentNote(cur) : "");
}

function follow(force) {
  const v = V(), a = A(), want = v.currentTime + cur;
  if (v.paused || v.ended) { a.pause(); return; }
  if (want < 0 || (a.duration && want >= a.duration)) { a.pause(); if (want < 0) a.currentTime = 0; return; }
  if (force || a.paused || Math.abs(a.currentTime - want) > 0.08) a.currentTime = want;
  if (a.paused) a.play().catch(() => {});
}

async function updateVideo(endpoint, message, options = {}) {
  const id = job;
  if (!id || rendering) return;
  rendering = true;
  updateQuickControls();
  $("t_make").disabled = true;
  message.textContent = "Updating the video...";
  try {
    const url = `/api/jobs/${id}/${endpoint}`;
    const deadline = performance.now() + 150000;
    let reply;
    while (job === id && !reply) {
      try {
        reply = await request(url, { method: "POST", ...options });
      } catch (error) {
        if (endpoint !== "adjust" || error.status !== 409 || !error.retryAfter ||
            performance.now() >= deadline) throw error;
        await new Promise(resolve => setTimeout(resolve, error.retryAfter * 1000));
      }
    }
    if (job !== id) return;
    const updated = reply.media ? reply : await request(`/api/jobs/${id}`);
    if (job !== id) return;
    renderMedia(updated, true);
    if (updated.edit) {
      if ($("touch").classList.contains("hidden")) startTouch(updated);
      else {
        cur = updated.edit.current_s;
        showOff();
        follow(true);
      }
    }
    if (DEVELOPER) rememberAdjustment(updated);
    message.textContent = "";
    if (endpoint === "adjust") {
      const link = el("a", "Download this version");
      link.href = `/api/jobs/${id}/media/synced.mp4?download=true`;
      message.appendChild(link);
    }
  } catch (err) {
    if (job === id) message.textContent = err.message;
  } finally {
    rendering = false;
    updateQuickControls();
    $("t_make").disabled = false;
  }
}

quickButtons.forEach(button => button.addEventListener("click", () => {
  const step = selectedShift();
  if (step !== null) updateVideo(`nudge/${button.dataset.direction}?step_ms=${step}`, $("nudge_message"));
}));
resetAfter.addEventListener("click", () => updateVideo("reset", $("nudge_message")));
shiftStep.addEventListener("change", () => {
  updateQuickControls();
  if (shiftStep.value === "custom") shiftCustom.focus();
});
shiftCustom.addEventListener("input", updateQuickControls);

["play", "seeked", "timeupdate"].forEach(event => V().addEventListener(event, () => follow(event !== "timeupdate")));
["pause", "ended"].forEach(event => V().addEventListener(event, () => A().pause()));
A().addEventListener("error", () => {
  const fallback = A().dataset.fallback;
  if (fallback && A().getAttribute("src") !== fallback) A().src = fallback;
});
$("touch").querySelectorAll(".nudge button").forEach(button => button.addEventListener("click", () => {
  cur = Math.round((cur + Number(button.dataset.d)) * 10000) / 10000;
  showOff();
  follow(true);
  button.focus({ preventScroll: true });
}));
$("t_reset").addEventListener("click", () => {
  cur = toolOff;
  showOff();
  follow(true);
});
$("t_make").addEventListener("click", () => {
  const body = new FormData();
  body.set("offset_s", String(cur));
  updateVideo("adjust", $("t_status"), { body });
});
$("mode_switch").addEventListener("submit", event => {
  event.currentTarget.elements.job.value = job || "";
});

function tab(which) {
  view = which;
  const selected = DEVELOPER ? "aria-pressed" : "aria-selected";
  $("tab_sync").setAttribute(selected, String(which === "sync"));
  $("tab_saved")?.setAttribute(selected, String(which === "saved"));
  updateUpload();
  $("saved")?.classList.toggle("hidden", which !== "saved");
  if (which === "saved" && !$("saved_body").dataset.loaded) loadSaved(false);
}
$("tab_sync").addEventListener("click", () => {
  if (!DEVELOPER && jobStatus === "done") startNewSync();
  else tab("sync");
});
$("tab_saved")?.addEventListener("click", () => tab("saved"));
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function renderHistory(rows) {
  const historyPanel = $("job_history");
  if (!rows.length) {
    historyPanel.textContent = "No recent syncs.";
    delete historyPanel.dataset.rendered;
    return;
  }
  const signature = JSON.stringify(rows.map(row => [row.job_id, row.status, row.position]));
  if (historyPanel.dataset.rendered === signature) return;
  historyPanel.dataset.rendered = signature;
  historyPanel.replaceChildren(table([
    ["Job", row => {
      const link = el("a", row.names.video || row.job_id);
      link.href = `/?job=${encodeURIComponent(row.job_id)}`;
      return link;
    }, "wrap"],
    ["Status", row => el("span", JOB_LABELS[row.status], `badge job-${row.status}`)],
    ["Created", row => new Date(row.created * 1000).toLocaleString()],
    ["Queue position", row => row.position ?? "–"],
    ["", row => {
      if (row.status !== "queued") return "";
      const button = el("button", "Cancel", "ghost");
      button.type = "button";
      button.disabled = stopping.has(row.job_id);
      button.addEventListener("click", () => stopJob(row.job_id, button));
      return button;
    }],
  ], rows, "Job history table"));
}

function table(cols, rows, label = "Saved results table") {
  const w = el("div", undefined, "tw"), t = el("table", undefined, "res"), h = el("tr");
  w.tabIndex = 0; w.setAttribute("role", "region"); w.setAttribute("aria-label", label);
  cols.forEach(c => h.appendChild(el("th", c[0])));
  const th = el("thead"); th.appendChild(h); t.appendChild(th);
  const tb = el("tbody");
  rows.forEach(r => { const tr = el("tr"); cols.forEach(c => { const td = el("td", undefined, c[2] || ""); const v = c[1](r);
    if (v instanceof Node) td.appendChild(v); else td.textContent = v; tr.appendChild(td); }); tb.appendChild(tr); });
  t.appendChild(tb); w.appendChild(t); return w;
}

function fail(msg) {
  $("go").disabled = !$("missing_box").classList.contains("hidden");
  $("state").innerHTML = ""; const s = document.createElement("span"); s.className = "err"; s.textContent = "Failed: " + msg; $("state").appendChild(s);
}

$("del").addEventListener("click", async () => {
  if (!job) return;
  try {
    await request(`/api/jobs/${job}`, { method: "DELETE" });
    resetJob();
  } catch (err) {
    $("job_notice").textContent = err.message;
  }
});

if (DEVELOPER) initDeveloperControls();
restoreJob();
