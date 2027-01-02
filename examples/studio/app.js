import { Spaniel, SpanielError } from "/sdk/index.js";

const $ = query => document.querySelector(query);
const video = $("video"), overlay = $("#overlay"), draw = overlay.getContext("2d");
const frame = document.createElement("canvas"), pixels = frame.getContext("2d");
const orderPrompts = {
  warehouse: "Did the second worker enter the scene before both workers crossed the tape?",
  parking: "Did the red car enter the bottom third before it reached the top third?",
  conveyor: "Did a pineapple enter the frame before it crossed the center of the belt?",
  file: "Did the car move before the lights went out?",
};
const prompts = {
  warehouse: ["How many workers are visible?", "Are both workers to the right of the tape?",
    "What color are the safety vests?", "A worker crossed the tape", "person", "orange vest", "orange, yellow, cannot tell"],
  parking: ["How many cars are visible?", "Is the red car in the lower half?",
    "Where is the red car?", "A vehicle came to a stop", "red car", "rear light", "left, center, right, not visible"],
  conveyor: ["How many pineapples are on the belt?", "Is a pineapple in the left half?",
    "Which part of the belt is occupied?", "A pineapple entered the frame", "pineapple", "pineapple leaves", "left, right, both, neither"],
  file: ["How many people are visible?", "Is anyone on the left?", "Where is this scene?", "Someone entered the frame",
    "person", "face", "indoors, outdoors, cannot tell"],
};

let clip = "warehouse", url = null, stream = null, applied = null;
let playing = false, busy = false, queued = null, timer = null, elapsed = 0, startMs = 0, frames = 0, log = [];
let needsRefresh = false;
const time = ms => Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0");
const precise = ms => time(ms) + "." + String(ms % 1000).padStart(3, "0");
const duration = () => Math.round((video.duration || 0) * 1000);
const wait = (element, event) => new Promise((resolve, reject) => {
  const clear = () => {
    element.removeEventListener(event, done);
    element.removeEventListener("error", failed);
    clearTimeout(timeout);
  };
  const done = () => { clear(); resolve(); };
  const failed = () => { clear(); reject(new Error("This video could not be decoded in your browser.")); };
  const timeout = setTimeout(failed, 8000);
  element.addEventListener(event, done);
  element.addEventListener("error", failed);
});

function status(message = "") {
  $("#message").textContent = message;
}

function problem(error) {
  if (error instanceof SpanielError && error.status === 401) return "Set the bearer token under Local engine.";
  if (error instanceof TypeError) return "Local engine unavailable. Check the port and allowed origin under Local engine.";
  return error.message;
}

function client() {
  return new Spaniel({ port: Number($("#port").value), token: $("#token").value });
}

function question() {
  const type = $("#kind").value, text = $("#prompt").value.trim();
  if (!text) throw new Error("Enter a question or a phrase first.");
  if (type === "order" && !/\b(before|after)\b/i.test(text)) throw new Error("Include before or after between the events.");
  const q = { id: "live", type: type === "order" ? "yes_no" : type, text };
  if (type === "choice") q.options = $("#choices").value.split(",").map(x => x.trim()).filter(Boolean);
  if (type === "points" || type === "boxes") q.heatmap = $("#heat").checked;
  return q;
}

// Service metadata includes defaults that are implicit in this form.
function sameQuestion(a, b) {
  return a.id === b?.id && a.type === b.type && a.text === b.text &&
    Boolean(a.heatmap) === Boolean(b.heatmap) && JSON.stringify(a.options ?? []) === JSON.stringify(b.options ?? []);
}

function refresh() {
  const locked = playing || busy;
  $("#run").disabled = !video.videoWidth || !Number.isFinite(video.duration) || (busy && !playing);
  $("#run").textContent = playing ? "Pause" : stream ? "Resume" : elapsed >= duration() && elapsed ? "Replay" : "Run";
  for (const el of document.querySelectorAll("[data-clip], #reset, #seek, #settings, #load")) el.disabled = locked;
  $("#seek").disabled ||= !duration();
  let dirty = true;
  try { dirty = !sameQuestion(question(), queued ?? applied); } catch {}
  $("#apply").disabled = !(stream || playing) || !dirty;
  $("#apply").firstChild.textContent = queued ? "Queued " : "Apply change ";
  $("#download").disabled = !log.length;
  $("#clock").textContent = time(video.currentTime * 1000) + " / " + time(duration());
  $("#seek").max = String(video.duration || 0);
  $("#seek").value = String(video.currentTime || 0);
  $("#version").textContent = stream ? "v" + stream.version : "Draft";
}

function preset() {
  const selected = $("#kind").selectedIndex;
  const type = $("#kind").value;
  $("#prompt").value = type === "order" ? orderPrompts[clip] : prompts[clip][selected];
  $("#choices").value = prompts[clip][6];
  $("#options").hidden = type !== "choice";
  $("#maps").hidden = type !== "boxes" && type !== "points";
  $("#hint").hidden = type !== "order";
  refresh();
}

function clear() {
  draw.clearRect(0, 0, overlay.width, overlay.height);
  $("#raw").textContent = $("#stable").textContent = "—";
  $("#evidence").hidden = true;
}

function showEvidence(event, final = false) {
  const e = event.evidence;
  const interval = range => range ? range.map(precise).join(" – ") : "Waiting";
  let text = "";
  if (e?.relation) {
    text = "A   " + interval(e.left_ms) + "\nB   " + interval(e.right_ms);
    if (e.reason === "overlap") text += "\nThe time ranges overlap.";
    if (final && e.reason === "insufficient_evidence") text += "\nCould not confirm both events.";
  } else if (e?.window_ms) {
    text = "Compared " + interval(e.window_ms);
  }
  $("#evidence").textContent = text;
  $("#evidence").hidden = !text;
}

function locations(answer) {
  draw.clearRect(0, 0, overlay.width, overlay.height);
  if (!Array.isArray(answer.value)) return;
  const { width: w, height: h } = overlay;
  if (answer.heatmap) {
    const { w: cols, h: rows, cells } = answer.heatmap;
    const data = atob(cells);
    for (let i = 0; i < data.length; i++) {
      draw.fillStyle = "rgba(80, 255, 153, " + .58 * data.charCodeAt(i) / 255 + ")";
      draw.fillRect((i % cols) * w / cols, Math.floor(i / cols) * h / rows, w / cols, h / rows);
    }
  }
  draw.lineWidth = Math.max(2, w / 400);
  draw.fillStyle = draw.strokeStyle = "#a3ffc4";
  draw.shadowColor = "#0009";
  draw.shadowBlur = 4;
  for (const item of answer.value) {
    if (answer.type === "boxes") {
      draw.strokeRect(item.x0 * w, item.y0 * h, (item.x1 - item.x0) * w, (item.y1 - item.y0) * h);
    } else {
      draw.beginPath();
      draw.arc(item.x * w, item.y * h, Math.max(3, w / 135), 0, 2 * Math.PI);
      draw.fill();
    }
  }
}

function value(event) {
  if (Array.isArray(event.value)) return String(event.value.length);
  if (event.value === null) return "Unknown";
  if (typeof event.value === "boolean") return event.value ? "Yes" : "No";
  return event.value === 9 ? "9+" : String(event.value);
}

function record(packet) {
  if (log.length >= 5000) log.shift();
  log.push(JSON.stringify(packet));
  const answer = packet.answers.live;
  if (answer) {
    frames++;
    showEvidence(answer);
    locations(answer);
    $("#raw").textContent = value(answer);
    $("#stats").textContent = frames + " frames · " + Math.round(packet.latency_ms) + " ms";
    const spatial = ["boxes", "points"].includes(answer.type);
    $("#eventName").textContent = spatial ? "Top score" : answer.type === "moment" ? "Last pulse" : "Stable";
    if (spatial) {
      $("#stable").textContent = answer.value?.length ? Math.round(Math.max(...answer.value.map(v => v.score)) * 100) + "%" : "—";
    }
  }
  for (const e of packet.changes) {
    if (e.reason === "config_changed" || e.reason === "retired") continue;
    if (packet.kind === "end") showEvidence(e, true);
    if (e.type === "moment") $("#stable").textContent = precise(e.time_ms);
    else if (!["points", "boxes"].includes(e.type)) $("#stable").textContent = value(e);
    const feed = $("#feed"), row = document.createElement("div");
    row.className = "row";
    feed.querySelector("p")?.remove();
    for (const [i, text] of [precise(e.time_ms), e.type, e.question, value(e)].entries()) {
      const cell = document.createElement(i === 3 ? "strong" : "span");
      cell.textContent = text;
      if (i < 2) cell.className = "mono";
      row.append(cell);
    }
    feed.prepend(row);
    while (feed.children.length > 5) feed.lastChild.remove();
  }
}

async function finish() {
  const current = stream;
  stream = null;
  needsRefresh = false;
  queued = applied = null;
  if (current) {
    try { record(await current.close()); }
    catch (error) { status(problem(error)); }
  }
}

async function complete() {
  playing = false;
  await finish();
  $("#badge").textContent = "Complete";
}

async function reset(at = 0) {
  playing = false;
  clearTimeout(timer);
  busy = true;
  refresh();
  await finish();
  elapsed = startMs = at;
  frames = 0;
  log = [];
  clear();
  $("#stats").textContent = "0 frames";
  $("#badge").textContent = "Preview";
  $("#eventName").textContent = "Stable";
  const note = document.createElement("p");
  note.textContent = "Press Run to send sampled frames to your local Spaniel engine.";
  $("#feed").replaceChildren(note);
  if (video.readyState) video.currentTime = at / 1000;
  busy = false;
  status();
  refresh();
}

async function source(name, file) {
  await reset();
  if (url) URL.revokeObjectURL(url);
  clip = name;
  url = file ? URL.createObjectURL(file) : null;
  video.src = url || "/" + name + ".mp4";
  $("#source").textContent = file?.name || name + ".mp4";
  for (const el of document.querySelectorAll("[data-clip]")) el.setAttribute("aria-pressed", String(el.dataset.clip === name));
  preset();
}

function advance() {
  // A processed frame advances the video even when its reply never reached the log.
  elapsed = startMs + Math.round(stream.nextSeq * 1000 / stream.frameRate);
}

async function reconcile() {
  const { version, nextSeq } = stream;
  await stream.refresh();
  needsRefresh = false;
  applied = stream.questions[0];
  if (version !== stream.version || nextSeq !== stream.nextSeq) clear();
  advance();
  if (elapsed >= duration()) {
    // Collect unresolved order verdicts before offering Replay, which clears the log.
    status("The last frame reply was lost. The log has a gap.");
    await complete();
  } else if (nextSeq !== stream.nextSeq) {
    status("A frame reply was lost. The log has a gap. Resume at " + precise(elapsed) + ".");
  } else if (version !== stream.version) {
    status("The edit reply was lost. The engine is using “" + applied.text + "”.");
  } else {
    status("The engine is still using “" + applied.text + "”. Apply your draft or resume.");
  }
}

async function failed(error) {
  playing = false;
  $("#badge").textContent = "Paused";
  if (stream && (error.status === 409 || error instanceof TypeError || error.name === "TimeoutError")) {
    needsRefresh = true;
    try {
      await reconcile();
      return;
    } catch (retryError) {
      error = retryError;
    }
  }
  if (!stream || error.status === 404 || error.status === 500) {
    stream = queued = applied = null;
    needsRefresh = false;
    clear();
  }
  status(problem(error));
}

async function applyQueued() {
  if (needsRefresh) await reconcile();
  while (queued) {
    const q = queued;
    // Keep the in-flight edit visible so a user can even revert it before it lands.
    try {
      if (sameQuestion(q, applied)) continue;
      const reply = await stream.replace(q);
      clear();
      applied = q;
      record(reply);
    } finally {
      if (queued === q) queued = null;
    }
  }
}

async function sample() {
  if (busy || !playing) return;
  const start = performance.now();
  busy = true;
  refresh();
  try {
    if (!stream) {
      $("#badge").textContent = "Connecting…";
      // Start from the form. Only edits submitted during this open should follow it.
      queued = null;
      const q = question();
      stream = await client().connect(q);
      applied = q;
      startMs = elapsed;
      $("#settings").classList.add("connected");
      clear();
    }
    await applyQueued();
    if (!playing) return;
    $("#badge").textContent = "Sampling · " + stream.frameRate + " fps";
    draw.clearRect(0, 0, overlay.width, overlay.height);
    if (Math.abs(video.currentTime - elapsed / 1000) > .0001) video.currentTime = elapsed / 1000;
    if (video.seeking) await wait(video, "seeked");
    if (video.readyState < 2) await wait(video, "loadeddata");
    const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(1, Math.round(video.videoWidth * scale)), h = Math.max(1, Math.round(video.videoHeight * scale));
    if (frame.width !== w || frame.height !== h) {
      frame.width = overlay.width = w;
      frame.height = overlay.height = h;
    }
    pixels.drawImage(video, 0, 0, w, h);
    const jpeg = await new Promise(resolve => frame.toBlob(resolve, "image/jpeg", .92));
    if (!jpeg) throw new Error("Could not read the current image.");
    record(await stream.send(jpeg, { timeMs: elapsed }));
    const period = 1000 / stream.frameRate;
    advance();
    if (elapsed >= duration()) {
      await complete();
    } else {
      await applyQueued();
      if (playing) timer = setTimeout(sample, Math.max(0, period - (performance.now() - start)));
      else $("#badge").textContent = "Paused";
    }
  } catch (error) {
    await failed(error);
  } finally {
    busy = false;
    refresh();
  }
}

$("#run").onclick = async () => {
  if (playing) {
    playing = false;
    clearTimeout(timer);
    $("#badge").textContent = "Paused";
    refresh();
    return;
  }
  if (!stream && elapsed >= duration()) await reset();
  status();
  playing = true;
  sample();
};

$("#apply").onclick = async () => {
  status();
  try { queued = question(); }
  catch (error) { status(problem(error)); return; }
  if (stream && !busy && !playing) {
    busy = true;
    refresh();
    try { await applyQueued(); }
    catch (error) { await failed(error); }
    finally { busy = false; }
  }
  refresh();
};

$("#load").onclick = () => $("#file").click();
$("#file").onchange = () => {
  const file = $("#file").files[0];
  if (file) source("file", file);
  $("#file").value = "";
};
for (const el of document.querySelectorAll("[data-clip]")) el.onclick = () => source(el.dataset.clip);
$("#reset").onclick = () => reset();
$("#seek").onchange = () => reset(Math.round(Number($("#seek").value) * 1000));
$("#kind").onchange = preset;
for (const el of document.querySelectorAll("aside textarea, aside input")) el.oninput = refresh;
$("aside").onkeydown = e => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("#apply").click();
};
$("#download").onclick = () => {
  const file = document.createElement("a");
  file.href = URL.createObjectURL(new Blob([log.join("\n") + "\n"], { type: "application/x-ndjson" }));
  file.download = "spaniel.jsonl";
  file.click();
  setTimeout(() => URL.revokeObjectURL(file.href), 1000);
};
$("#settings").onclick = () => $("dialog").showModal();
$("#cancel").onclick = () => $("dialog").close();
$("#test").onclick = async () => {
  $("#check").textContent = "Checking…";
  try {
    const info = await client().health();
    $("#check").textContent = "Ready · " + info.streams + " of " + info.capacity + " streams active";
    $("#settings").classList.add("connected");
  } catch (error) {
    $("#check").textContent = problem(error);
    $("#settings").classList.remove("connected");
  }
};
const command = () => { $("#command").textContent = "spaniel serve --mode none --port " + $("#port").value + " --origin " + location.origin; };
function connectionChanged() {
  command();
  $("#check").textContent = "Check this connection to verify the new settings.";
  $("#settings").classList.remove("connected");
  // A paused session has its own client. Never resume sending to the previous port.
  if (stream) {
    busy = true;
    refresh();
    finish().finally(() => {
      busy = false;
      clear();
      refresh();
    });
  }
}
$("#port").oninput = $("#token").oninput = connectionChanged;
if (!/Mac/.test(navigator.platform)) $("kbd").textContent = "Ctrl ↵";
command();
video.onloadeddata = video.onseeked = refresh;
video.onerror = () => { status("Choose a video this browser can play."); refresh(); };
preset();
