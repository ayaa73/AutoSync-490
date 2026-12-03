let handOff = null, lastReport = null;
const STEP_NAMES = ["Convert files", "Find and track faces", "Score each face", "Compare camera audio", "Decide and prepare results"];
const FRAME_MS = 40;                      // one video frame at 25 fps (a fact about the video, not the window of error)

// ---- (28 Nov) the window of error: from the report when it has one, else from api/info. Never hard-coded.
function windowMs(r) { return r && isNum(r.window_ms) ? r.window_ms : (isNum(INFO.window_ms) ? INFO.window_ms : null); }
function frames(ms) { const n = Math.round(ms / FRAME_MS); return `${n} frame${n === 1 ? "" : "s"}`; }
function winText(ms) { return `${frames(ms)} (${short(ms, 1)} ms)`; }       // "2 frames (80 ms)"

function showDeveloperInfo(i) {
  INFO = i || {};
  const parts = [];
  if (isNum(INFO.window_ms)) parts.push(["Right answer = within ", `${short(INFO.window_ms, 1)} ms`]);
  const fa = (INFO.thresholds || {}).face_auto;
  if (isNum(fa)) parts.push(["automatic when confidence ≥ ", short(fa, 3)]);
  if (INFO.model) parts.push(["model ", String(INFO.model)]);
  const dev = { cuda: "GPU", cpu: "CPU" }[String(INFO.device || "").toLowerCase()];
  if (dev) parts.push(["", dev]);
  const ids = ["strip_window", "strip_auto", "strip_model", "strip_device"];
  $("strip").innerHTML = "";
  parts.forEach(([pre, val], k) => {
    const sp = el("span"); sp.id = ids[k]; if (pre) sp.appendChild(document.createTextNode(pre));
    sp.appendChild(el("b", val)); $("strip").appendChild(sp);
  });
  if (isNum(INFO.keep_hours)) $("info").textContent = `your files are deleted after ${short(INFO.keep_hours, 1)} h`;
  const miss = Array.isArray(INFO.missing) ? INFO.missing : Object.keys(INFO.missing || {});
  $("missing_box").classList.toggle("hidden", !miss.length);
  $("missing_box").textContent = miss.length ? `The model files are not found: ${miss.join(", ")}. Ask the person who set this up.` : "";
  updateUpload();
  if (DEVELOPER) {
    $("model_path").textContent = INFO.model_path || "Unavailable";
    $("confidence_path").textContent = INFO.confidence_path || "Unavailable";
    $("runtime_device").textContent = dev || "Unknown";
    $("runtime_threshold").textContent = isNum(fa) ? short(fa, 3) : "Unavailable";
  }
  feedbackOn = !!INFO.feedback_enabled;
  if (jobStatus === "done" && lastReport) {
    $("fb").classList.toggle("hidden", !feedbackOn);
    showResultContext(lastReport);
    if (!$("touch").classList.contains("hidden")) setTouchWindow(lastReport);
  }
}
function renderDeveloperSteps(data) {
  const current = data.current_step;
  const count = current?.total ?? STEP_NAMES.length;
  const steps = new Map(data.steps.map(step => [step.number, step]));
  const items = Array.from({ length: count }, (_, index) => {
    const number = index + 1, step = steps.get(number);
    const state = data.status === "done" || number < (current?.number ?? 0) ? "Done"
      : number === current?.number ? (isActive(data.status) ? "Current" : JOB_LABELS[data.status]) : "Pending";
    const item = el("li");
    if (state === "Current") item.setAttribute("aria-current", "step");
    item.append(el("span", state, "badge"), el("span", step?.text || STEP_NAMES[index] || `Step ${number}`));
    if (DEVELOPER && step) {
      const seconds = (step.finished ?? Date.now() / 1000) - step.started;
      const started = new Date(step.started * 1000).toLocaleTimeString();
      item.append(el("small", `${started} · ${Math.max(0, seconds).toFixed(1)} s`, "time-chip"));
    }
    return item;
  });
  $("job_steps").replaceChildren(...items);
}
function predictionOffset(seconds) {
  return isNum(seconds) ? `${fmt(seconds * 1000, 1)} ms / ${fmt(seconds * 1000 / FRAME_MS, 2)} frames` : "–";
}

function showDiagnostics(data) {
  const report = data.report;
  $("raw_prediction").textContent = `Offset: ${predictionOffset(report.offset_s)} · Confidence: ${report.confidence ?? "–"}`;
  const candidates = (report.tracks || []).map(track => ({ ...track, label: `Face track ${track.track}` }));
  if (report.gcc) candidates.push({ ...report.gcc, label: "Camera audio (GCC-PHAT)" });
  $("candidate_scores").replaceChildren();
  if (candidates.length) {
    $("candidate_scores").append(table([
      ["Candidate", row => row.label],
      ["Offset", row => predictionOffset(row.tau_s)],
      ["Confidence", row => row.confidence ?? "–"],
      ["Match probability", row => row.match_p ?? "–"],
      ["Peak-to-sidelobe ratio", row => row.psr ?? "–"],
    ], candidates, "Candidate scores"));
  }
  $("raw_result").textContent = JSON.stringify(report, null, 2);
  $("copy_state").textContent = "";
  $("output_files").classList.toggle("hidden", !data.files.length);
  $("job_files").replaceChildren(...data.files.map(name => {
    const link = el("a", name);
    link.href = (`/api/jobs/${data.job_id}/files/${encodeURIComponent(name)}?download=true`);
    const item = el("li");
    item.append(link);
    return item;
  }));
  $("diagnostics").classList.remove("hidden");
}

// ", within 2 frames (80 ms): right" / ", more than 2 frames (80 ms): wrong" ("" when the window is not known)
function verdictText(errFrames, ms) {
  if (!isNum(ms) || !isNum(errFrames)) return "";
  return Math.abs(errFrames) * FRAME_MS <= ms + 1e-6 ? `, within ${winText(ms)}: right` : `, more than ${winText(ms)}: wrong`;
}
function showDeveloperResult(b) {
  $("job_progress").value = 1;
  const r = b.report;
  lastReport = r;
  $("go").disabled = !$("missing_box").classList.contains("hidden");
  $("state").textContent = b.saved_run ? `Saved run: ${b.saved_run.split("/").slice(1).join(" / ")}` : `Done in ${b.seconds} s`;
  $("r_match").textContent = r.match;
  const hasOffset = r.offset_s !== null && r.offset_s !== undefined;
  $("r_offset").firstElementChild.textContent = hasOffset ? `${r.offset_s >= 0 ? "+" : ""}${fmt(r.offset_s, 3)} s` : "–";
  $("r_offset").lastElementChild.textContent = hasOffset
    ? `  (${r.offset_s >= 0 ? "the audio file starts earlier: AutoSync cuts its start" : "the audio file starts later: AutoSync adds silence before it"})` : "";
  const byGcc = (r.method || "").startsWith("audio-to-audio"), th = r.thresholds || {};
  $("r_conf").firstElementChild.textContent = fmt(r.confidence, 2);
  $("r_conf").lastElementChild.textContent =
    `  (automatic sync needs ${fmt(byGcc ? th.gcc_auto : th.face_auto, 3)} ${byGcc ? "for sound-to-sound" : "for the face model"})`;
  $("r_method").textContent = r.method || "–";
  $("r_reason").textContent = r.reason || "";
  showResultContext(r);
  if (DEVELOPER) showDiagnostics(b);
  handOff = b.adjusted?.offset_s ?? null; $("fb_state").textContent = ""; $("fb").classList.toggle("hidden", !feedbackOn);
  document.querySelectorAll("#fb button").forEach(x => x.disabled = false);
  $("result").classList.remove("hidden");
  $("del").classList.toggle("hidden", !!b.saved_run);
  $("dl_report").classList.toggle("hidden", !b.files.includes("report.json"));
  $("dl_report").href = `/api/jobs/${job}/files/report.json?download=true`;
  if (b.edit) setTouchWindow(r);
}

function rememberAdjustment(data) {
  handOff = data.adjusted?.offset_s ?? null;
}

function showResultContext(r) {
  const hasTruth = r.truth_s !== undefined && r.truth_s !== null;
  ["r_truth_t", "r_truth"].forEach(i => $(i).classList.toggle("hidden", !hasTruth));
  if (hasTruth) {
    const e = (r.offset_s === null || r.offset_s === undefined) ? null : (r.offset_s - r.truth_s) * 1000 / FRAME_MS;
    $("r_truth").textContent = `${r.truth_s >= 0 ? "+" : ""}${fmt(r.truth_s, 3)} s (known for this test)` +
      (e === null ? "" : `: AutoSync is ${e >= 0 ? "+" : ""}${e.toFixed(1)} frames off` + verdictText(e, windowMs(r)));
  }
  showRule(r);
}
function timingChip(x, digits) {
  const text = x === null || x === undefined ? "–" : `${x >= 0 ? "+" : ""}${Number(x).toFixed(digits)}`;
  return el("span", text, "time-chip");
}
function badge(st) { return st ? el("span", st.replace("_", " ").toUpperCase(), `badge ${st}`) : el("span", "–"); }

function openBtn(r) {
  if (!r.run) return el("span", "–");
  const b = el("button", "Open"); b.type = "button"; b.className = "ghost";
  b.addEventListener("click", () => openSaved(r.run, r.truth_s));
  return b;
}
function verdict(p) { return p === null || p === undefined ? el("span", "–") : el("span", p ? "PASS" : "FAIL", p ? "pass" : "fail"); }

async function loadSaved(refresh) {
  $("saved_state").textContent = "Reading the saved runs (can take a minute on Google Drive)…";
  try {
    const r = await fetch(("/api/results" + (refresh ? "?refresh=true" : ""))); const b = await r.json();
    if (!r.ok) throw new Error(b.detail || r.statusText);
    const body = $("saved_body"); body.innerHTML = ""; body.dataset.loaded = "1";
    b.tables.forEach(t => {
      const box = el("div", undefined, "saved-table");
      box.appendChild(el("h3", t.title));
      if (t.kind === "six_cases") {
        box.appendChild(el("p", `Passed ${t.summary.passed} of ${t.summary.total}.` + (t.summary.mode ? ` ${t.summary.mode}.` : ""), "note"));
        box.appendChild(table([["Case", r => r.case], ["Input", r => r.name, "wrap"], ["Expected", r => r.expected, "wrap"],
          ["Answer", r => badge(r.status)], ["Offset (s)", r => timingChip(r.offset_s, 3)], ["True (s)", r => timingChip(r.reference_s, 3)],
          ["Conf.", r => fmt(r.confidence, 2)], ["Result", r => verdict(r.passed)], ["", openBtn]], t.rows));
      } else {
        const s = t.summary || {}, pct = x => x === null || x === undefined ? "–" : `${Math.round(100 * x)} %`;
        const wf = isNum(s.window_frames) ? s.window_frames : (isNum(INFO.window_ms) ? Math.round(INFO.window_ms / FRAME_MS) : null);
        const within = isNum(s.within_window)
          ? `Shifted cases within ${winText((wf || 1) * FRAME_MS)}: ${pct(s.within_window)}` +
            (isNum(s.within_1f) && wf !== 1 ? ` · within 1 frame (40 ms, strict): ${pct(s.within_1f)}` : "")
          : `Shifted cases within 1 frame: ${pct(s.within_1f)}`;
        box.appendChild(el("p", `${within} · automatic: ${pct(s.auto)} · ` +
          `wrong sound not synced: ${pct(s.mismatch_not_auto)} · wrong sound called no match: ${pct(s.mismatch_no_match)}`, "note"));
        box.appendChild(table([["Clip", r => (r.name || "").slice(0, 28)], ["Case", r => r.case], ["True (s)", r => r.truth_s === null ? "other clip" : timingChip(r.truth_s, 2)],
          ["Found (s)", r => timingChip(r.offset_s, 3)], ["Error (frames)", r => timingChip(r.err_frames, 1)], ["Answer", r => badge(r.status)],
          ["Conf.", r => fmt(r.confidence, 2)], ["Result", r => r.case === "mismatch" ? verdict(r.status !== "auto") : verdict(r.passed)], ["", openBtn]], t.rows));
      }
      body.appendChild(box);
    });
    if (b.runs.length) {
      const box = el("div", undefined, "saved-table"); box.appendChild(el("h3", "Other runs"));
      box.appendChild(table([["Run", r => r.name, "wrap"], ["Answer", r => badge(r.status)], ["Offset (s)", r => timingChip(r.offset_s, 3)],
        ["Conf.", r => fmt(r.confidence, 2)], ["Decided by", r => r.method || "–", "wrap"], ["", openBtn]], b.runs));
      body.appendChild(box);
    }
    if (!b.enabled) body.appendChild(el("p", "Start AutoSync with --results and a folder to view saved runs.", "note"));
    else if (!b.tables.length && !b.runs.length) body.appendChild(el("p", "No saved runs yet. Run a test step in the notebook (18, 18b, 18f, 18h), then press Refresh.", "note"));
    $("saved_state").textContent = "";
  } catch (e) { $("saved_state").textContent = "Could not read the saved runs: " + e.message; }
}

async function openSaved(run, truth) {
  ["result", "vids", "touch"].forEach(s => $(s).classList.add("hidden"));
  $("job_progress").removeAttribute("value");
  $("progress").classList.remove("hidden"); $("state").textContent = "Opening the saved run…"; $("log").textContent = ""; $("secs").textContent = "";
  try {
    const fd = new FormData(); fd.set("run", run); if (truth !== null && truth !== undefined) fd.set("truth_s", String(truth));
    const r = await fetch(("/api/results/open"), { method: "POST", body: fd }); const b = await r.json();
    if (!r.ok) throw new Error(b.detail || r.statusText);
    $("saved_state").textContent = "";
    await selectJob(b.job_id);
    if (jobStatus === "done") $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) { $("saved_state").textContent = e.message; }
}

// ---- the decision rule, with this video's numbers (professor, 20 Nov: "based on the threshold")
function chosenTrack(r) {
  const m = /track (\d+)/.exec(r.method || ""), T = r.tracks || [];
  if (m) return T.find(t => String(t.track) === m[1]) || null;
  return T.length ? T.reduce((a, b) => (b.match_p > a.match_p ? b : a)) : null;
}

// info.decision_rule: plain sentences from the server ("auto (...): ...", "no_match: ...", "review (...): ...")
function serverRule(kind) {
  const s = (INFO.decision_rule || []).find(x => typeof x === "string" && x.toLowerCase().startsWith(kind));
  return s ? s.replace(/^[a-z_]+(\s*\([^)]*\))?\s*:\s*/i, "").replace(/>=/g, "≥").replace(/<=/g, "≤") : "";
}

function showRule(r) {
  const th = r.thresholds || {}, t = chosenTrack(r), g = r.gcc;
  const own = ["face_auto", "face_match", "face_nomatch", "gcc_auto"].some(k => isNum(th[k]));
  const fa = fmt(th.face_auto, 3), fm = fmt(th.face_match, 3), fn = fmt(th.face_nomatch, 3), ga = fmt(th.gcc_auto, 3);
  if (own) {
    $("rule_auto_t").textContent = `face model: confidence ≥ ${fa}` + (isNum(th.face_match) ? ` and match probability ≥ ${fm}` : "") +
      (isNum(th.gcc_auto) ? `; or camera sound (GCC-PHAT): confidence ≥ ${ga}` : "");
    $("rule_review_t").textContent = `everything in between, or two faces (or a face and the camera sound) more than 2 frames apart`;
    $("rule_no_match_t").textContent = isNum(th.face_nomatch) ? `every face: match probability < ${fn}` : (serverRule("no_match") || "–");
  } else {                                     // a report without its own thresholds: the server's rule sentences
    $("rule_auto_t").textContent = serverRule("auto") || "–";
    $("rule_review_t").textContent = serverRule("review") || "–";
    $("rule_no_match_t").textContent = serverRule("no_match") || "–";
  }
  const face = t ? `face: confidence ${fmt(t.confidence, 3)}, match ${fmt(t.match_p, 3)}` : "no usable face";
  const cam = g ? `camera sound: confidence ${fmt(g.confidence, 3)}` : (r.camera_sound ? "camera sound not used" : "no camera sound");
  ["auto", "review", "no_match"].forEach(k => {
    $("rule_" + k).classList.toggle("on", r.status === k);
    $("rule_" + k + "_v").textContent = r.status === k ? `${face}; ${cam}` : "";
  });
  const ms = windowMs(r);
  $("rule_why").textContent = `AUTO is set so that 95 % of automatic answers on the Calib split are within ${isNum(ms) ? winText(ms) : "the window of error"}. ` +
    "The NO MATCH line was raised by hand after the final tests, to reject more wrong audio. A REVIEW answer still " +
    "gives the best guess, which you can correct below.";
}

function setTouchWindow(r) {
  const ms = windowMs(r);
  $("t_tol").classList.toggle("hidden", !isNum(ms));
  $("t_tol").textContent = isNum(ms)
    ? `AutoSync counts an answer as right within ±${short(ms, 1)} ms (${frames(ms)})` : "";
  showOff();
}

function developerAdjustmentNote(current) {
  const truth = lastReport?.truth_s;
  if (truth === undefined || truth === null) return "";
  const error = (current - truth) * 1000 / FRAME_MS;
  return ` ? true offset ${sgn(truth)}: now ${error.toFixed(1)} frames off`
    + verdictText(error, windowMs(lastReport));
}

function renderDeveloperProgress(data) {
  const log = $("log");
  const text = (data.full_log || data.log).join("\n");
  if (log.textContent !== text) {
    const followLog = !log.textContent || log.scrollHeight - log.scrollTop - log.clientHeight < 24;
    log.textContent = text;
    if (followLog) log.scrollTop = log.scrollHeight;
  }
  renderDeveloperSteps(data);
  const slow = data.status === "running" && INFO.device !== "cuda"
    && Date.now() / 1000 - (data.last_log_at ?? data.started) >= 180;
  $("slow_step").textContent = "Still working. This step is slow on CPU.";
  $("slow_step").classList.toggle("hidden", !slow);
}

function initDeveloperControls() {
  $("saved_refresh").addEventListener("click", () => loadSaved(true));
  $("copy_result").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("raw_result").textContent);
      $("copy_state").textContent = "Copied";
    } catch {
      $("copy_state").textContent = "Select and copy the JSON below.";
    }
  });

  // optional feedback (only shown when the server has AUTOSYNC_FEEDBACK_LOG set); sends the hand-made offset if any
  document.querySelectorAll("#fb button").forEach(x => x.addEventListener("click", async () => {
    if (!job) return;
    const fd = new FormData(); fd.set("correct", x.dataset.fb); if (handOff !== null) fd.set("offset_s", String(handOff));
    try {
      const r = await fetch((`/api/jobs/${job}/feedback`), { method: "POST", body: fd }); const b = await r.json();
      if (!r.ok) throw new Error(b.detail || r.statusText);
      $("fb_state").textContent = "Thank you!"; document.querySelectorAll("#fb button").forEach(y => y.disabled = true);
    } catch (e) { $("fb_state").textContent = "Not saved: " + e.message; }
  }));
}
