const $ = id => document.getElementById(id);
const form = $("upload");
const video = $("after");
const audio = $("preview-audio");
const steps = [...$("timeline").children];
const customer = "?view=customer";
const sessionKey = "autosync-job";
const genericError = "Something went wrong with this video. Please try another file or try again.";
let job, names, audioURL;
let initialShift, currentShift, maxShift;
let started, elapsedTimer, activeStep = 0;
let analysing = false, exporting = false, waiting = false, frame = 0;

function error(message, retry) {
  $("error").textContent = message || genericError;
  $("error-box").hidden = false;
  $("retry").onclick = retry;
  $("retry").focus();
}

function problem(message, code) {
  return Object.assign(new Error(message || genericError), {code});
}

function readableError(failure) {
  if (failure.name === "TimeoutError") return "This is taking longer than expected. Please try again.";
  if (failure instanceof TypeError) return "Couldn’t reach AutoSync. Check that it is running and try again.";
  return failure.message || genericError;
}

async function request(url, options, timeout = 25000) {
  const response = await fetch(url + customer, {...options, signal: AbortSignal.timeout(timeout)});
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) throw problem(body?.message, body?.code);
  return body;
}

function remember(id, shift) {
  try {
    if (id) sessionStorage.setItem(sessionKey, JSON.stringify({id, shift}));
    else sessionStorage.removeItem(sessionKey);
  } catch {} // Playback also works when browser storage is unavailable.
}

function timeline(step, done = false) {
  activeStep = Math.max(activeStep, step);
  steps.forEach((item, index) => {
    const complete = done || index + 1 < activeStep;
    item.classList.toggle("done", complete);
    item.firstElementChild.textContent = complete ? "✓" : "";
    if (!done && index + 1 === activeStep) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function progress(message) {
  const status = $("progress-status");
  if (status.textContent !== message) status.textContent = message;
}

function tick() {
  $("elapsed").textContent = Math.floor((performance.now() - started) / 1000) + " s";
}

function file(name, id = job) {
  return "/api/jobs/" + id + "/files/" + name + customer;
}

function follow(force = false) {
  if (audio.readyState < 1) return;
  // A positive shift skips the start of the recording. A negative shift starts with silence.
  const target = video.currentTime + currentShift / 1000;
  if (target < 0 || target >= audio.duration || video.ended) {
    audio.pause();
    return;
  }
  if (video.paused || waiting || video.seeking) audio.pause();
  if (force || (!audio.seeking && Math.abs(audio.currentTime - target) > 0.04)) {
    audio.currentTime = target;
  }
  if (!video.paused && !waiting && !video.seeking && audio.paused) {
    audio.play().catch(failure => {
      if (failure.name !== "AbortError") $("sound-status").textContent = "Pause and press Play to hear the preview.";
    });
  }
}

function trackFrame() {
  follow();
  frame = video.paused || video.ended ? 0 : requestAnimationFrame(trackFrame);
}

function playPreview() {
  waiting = false;
  $("sound-status").textContent = "";
  follow(true);
  if (!frame) frame = requestAnimationFrame(trackFrame);
}

video.addEventListener("play", playPreview);
video.addEventListener("playing", playPreview);
video.addEventListener("waiting", () => { waiting = true; audio.pause(); });
video.addEventListener("seeking", () => { waiting = true; audio.pause(); });
video.addEventListener("seeked", () => {
  waiting = video.readyState < 3 && !video.paused;
  follow(true);
});
for (const event of ["pause", "ended", "emptied"]) {
  video.addEventListener(event, () => {
    audio.pause();
    cancelAnimationFrame(frame);
    frame = 0;
  });
}
video.addEventListener("ratechange", () => {
  audio.playbackRate = video.playbackRate;
  follow(true);
});
video.addEventListener("volumechange", () => {
  audio.muted = video.muted;
  audio.volume = video.volume;
});
video.addEventListener("timeupdate", () => follow());
audio.addEventListener("loadedmetadata", () => follow(true));

function setShift(shift, save = true) {
  const clamped = Math.max(-maxShift, Math.min(maxShift, shift));
  currentShift = clamped;
  $("shift-label").textContent = clamped === 0 ? "No shift · 0 ms" :
    "Audio " + (clamped > 0 ? "earlier" : "later") + " · " + Math.abs(clamped) + " ms";
  $("shift-limit").textContent = Math.abs(clamped) === maxShift ? "You’ve reached the shift limit for this clip." : "";
  follow(true);
  if (save && !analysing) remember(job, currentShift);
}

async function previewMedia(url, options) {
  const response = await fetch(url, {...options, signal: AbortSignal.timeout(90000)});
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw problem(body?.message || "Couldn’t prepare the preview. Please try again.", body?.code);
  }
  return response;
}

async function showResult(id, state, shift) {
  const source = file("preview.mp4", id);
  progress("Preparing your preview…");
  const [sound] = await Promise.all([
    previewMedia("/api/jobs/" + id + "/audio" + customer).then(response => response.blob()),
    previewMedia(source, {headers: {Range: "bytes=0-0"}}).then(response => response.arrayBuffer()),
  ]);

  video.pause();
  audio.pause();
  if (audioURL) URL.revokeObjectURL(audioURL);
  waiting = false;
  audioURL = URL.createObjectURL(sound);
  job = id;
  names = state.names || {};
  initialShift = state.shift_ms;
  maxShift = state.max_shift_ms;
  setShift(Number.isInteger(shift) ? shift : initialShift, false);
  remember(job, currentShift);

  $("before").dataset.fallback = file("before.mp4");
  $("before").src = file("original.mp4");
  audio.src = audioURL;
  audio.playbackRate = video.playbackRate;
  audio.muted = video.muted;
  audio.volume = video.volume;
  video.src = source;
  video.load();
  $("result").hidden = false;
  $("result-heading").focus();
  $("sound-status").textContent = "";
  timeline(steps.length, true);
  progress("Your video is ready.");
}

$("before").addEventListener("error", () => {
  const before = $("before");
  if (!before.dataset.fallback) return;
  before.src = before.dataset.fallback;
  delete before.dataset.fallback;
});
video.addEventListener("error", () => {
  if (job) error("This browser couldn’t play the preview. Try an H.264 MP4 video.", () => analyse(job, currentShift));
});

async function analyse(id, shift) {
  if (analysing) return;
  analysing = true;
  $("error-box").hidden = true;
  $("sync").disabled = true;
  updateExport();
  activeStep = 0;
  timeline(0);
  progress(id ? "Checking your video…" : "Uploading your files…");
  started = performance.now();
  tick();
  elapsedTimer = setInterval(tick, 1000);
  try {
    if (!id) {
      const upload = await request("/api/sync", {method: "POST", body: new FormData(form)}, 180000);
      id = upload.job_id;
      remember(id);
    }
    while (true) {
      const state = await request("/api/jobs/" + id, {cache: "no-store"});
      if (state.status === "done") {
        await showResult(id, state, shift);
        break;
      }
      if (state.status === "failed") throw problem(state.message, "job_failed");
      if (state.status === "queued") progress("Waiting to start…");
      else {
        timeline(state.step || 1);
        progress("Analysing… " + steps[activeStep - 1].textContent.replace(/^✓/, ""));
      }
      await new Promise(resolve => setTimeout(resolve, 900));
    }
  } catch (failure) {
    progress("");
    steps[activeStep - 1]?.removeAttribute("aria-current");
    if (["expired", "job_failed"].includes(failure.code)) {
      if (job && job !== id) remember(job, currentShift);
      else remember();
      id = null;
    }
    error(readableError(failure), () => id ? analyse(id, shift) : form.requestSubmit());
  } finally {
    clearInterval(elapsedTimer);
    tick();
    analysing = false;
    $("sync").disabled = exporting;
    updateExport();
  }
}
form.addEventListener("submit", event => {
  event.preventDefault();
  if (!exporting) analyse();
});
try {
  const saved = JSON.parse(sessionStorage.getItem(sessionKey));
  if (/^[a-f0-9]{12}$/.test(saved?.id || "")) analyse(saved.id, saved.shift);
} catch {}

function nudge(direction, multiplier = 1) {
  if (!$("step").reportValidity()) return;
  setShift(currentShift + direction * multiplier * $("step").valueAsNumber);
}

for (const [id, direction] of [["minus", -1], ["plus", 1]]) {
  const button = $(id);
  let hold, repeat, repeated = false;
  const stop = () => {
    clearTimeout(hold);
    clearInterval(repeat);
  };
  button.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    repeated = false;
    button.setPointerCapture(event.pointerId);
    hold = setTimeout(() => {
      repeated = true;
      nudge(direction);
      repeat = setInterval(() => nudge(direction), 75);
    }, 350);
  });
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(event, stop);
  window.addEventListener("blur", stop);
  button.addEventListener("click", event => {
    if (!repeated || event.detail === 0) nudge(direction);
  });
}

document.addEventListener("keydown", event => {
  if ($("result").hidden || !["ArrowLeft", "ArrowRight"].includes(event.key) || event.altKey || event.ctrlKey ||
      event.metaKey || event.target.closest?.("input, textarea, select, video, audio, [contenteditable=true]")) return;
  event.preventDefault();
  nudge(event.key === "ArrowRight" ? 1 : -1, event.shiftKey ? 10 : 1);
});
for (const preset of document.querySelectorAll("[data-step]")) {
  preset.addEventListener("click", () => { $("step").value = preset.dataset.step; });
}
$("reset").addEventListener("click", () => setShift(initialShift));

function updateExport() {
  $("save").disabled = exporting || analysing;
  $("save").textContent = exporting ? "Exporting…" : "Save video";
  $("updating").textContent = exporting ? "Preparing your download…" : "";
}

async function exportVideo() {
  if (exporting || analysing) return;
  exporting = true;
  $("sync").disabled = true;
  $("error-box").hidden = true;
  updateExport();
  try {
    const data = new FormData();
    data.set("offset_s", (currentShift / 1000).toFixed(3));
    const deadline = performance.now() + 150000;
    let result;
    while (!result) {
      try {
        result = await request("/api/jobs/" + job + "/adjust", {method: "POST", body: data}, 150000);
      } catch (failure) {
        if (failure.code !== "export_busy" || performance.now() >= deadline) throw failure;
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    }
    if (!result.render) throw problem("Couldn’t export the video. Please try again.");
    const link = document.createElement("a");
    link.href = file("shifted.mp4") + "&render=" + encodeURIComponent(result.render) + "&download=true";
    link.download = "synced-video.mp4";
    link.click();
  } catch (failure) {
    error(readableError(failure), exportVideo);
  } finally {
    exporting = false;
    $("sync").disabled = false;
    updateExport();
  }
}
$("save").addEventListener("click", exportVideo);


$("report").addEventListener("click", () => {
  const report = document.implementation.createHTMLDocument("Sync report");
  const title = report.createElement("h1");
  title.textContent = "Sync report";
  report.body.append(title);
  const details = report.createElement("dl");
  const date = new Intl.DateTimeFormat(undefined, {dateStyle: "long"}).format(new Date());
  for (const [label, value] of [
    ["Video", names.video || "Video"],
    ["Audio", names.audio || "Audio recording"],
    ["Date", date],
    ["Final shift", $("shift-label").textContent]
  ]) {
    const term = report.createElement("dt");
    const description = report.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    details.append(term, description);
  }
  report.documentElement.lang = "en";
  const charset = report.createElement("meta");
  charset.setAttribute("charset", "utf-8");
  report.head.prepend(charset);
  report.body.append(details);
  const url = URL.createObjectURL(new Blob(["<!doctype html>", report.documentElement.outerHTML], {type: "text/html"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "sync-report.html";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
