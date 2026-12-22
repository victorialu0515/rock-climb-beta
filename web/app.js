/* Rock Climb Beta - front end.
 * Talks to server.py: /api/holds, /api/pose and /api/next-move.
 * All overlays are SVG drawn in image pixel
 * coordinates, so they line up exactly with the photo at any display size.
 */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";

const SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7],
  [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
const KP_NAMES = ["nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder",
  "left elbow", "right elbow", "left wrist", "right wrist", "left hip", "right hip", "left knee",
  "right knee", "left ankle", "right ankle"];
// left side = warm, right side = cool, centre = white
const KP_SIDE = i => (i === 0 ? "c" : (i % 2 ? "l" : "r"));
const SIDE_COL = { l: "#ff8a3d", r: "#3dc5ff", c: "#ffffff" };
const LIMB_SHORT = { left_hand: "LH", right_hand: "RH", left_foot: "LF", right_foot: "RF" };

const state = {
  sets: [],
  set: null,
  wall: null,       // {example} or {file, url}
  climber: null,
  holds: null,
  pose: null,
  rec: null,
  route: null,      // null = auto
  focusTrack: null, // legend highlight in step 1
  hoverMove: null,
};

/* ------------------------------------------------------------------ utils */

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function rgbToHsl(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, s = 0; const l = (max + min) / 2;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    h = max === r ? (g - b) / d + (g < b ? 6 : 0) : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    h /= 6;
  }
  return [h * 360, s, l];
}

/** Display colour for a route: the holds' real colour, made vivid enough to read on a photo. */
function routeColor(rgb) {
  let [h, s, l] = rgbToHsl(...rgb);
  if (s > 0.18) s = Math.max(s, 0.75);
  l = Math.min(Math.max(l, 0.45), 0.72);
  return `hsl(${h.toFixed(0)} ${(s * 100).toFixed(0)}% ${(l * 100).toFixed(0)}%)`;
}
const realColor = rgb => `rgb(${rgb.map(v => Math.round(v)).join(",")})`;

function trackMap(holds) {
  const m = {};
  for (const t of holds?.tracks || []) m[t.track] = t;
  return m;
}

function unit(w, h) { return Math.max(w, h) / 900; } // ~1 screen px at typical display size

function holdShape(svg, r, attrs, sx = 1, sy = 1) {
  if (r.outline && r.outline.length >= 3) {
    const pts = r.outline.map(([x, y]) => `${(x * sx).toFixed(1)},${(y * sy).toFixed(1)}`).join(" ");
    return el("polygon", { points: pts, ...attrs }, svg);
  }
  const [cx, cy, w, h] = r.bbox;
  return el("rect", {
    x: (cx - w / 2) * sx, y: (cy - h / 2) * sy, width: w * sx, height: h * sy,
    rx: Math.min(w * sx, h * sy) * 0.25, ...attrs,
  }, svg);
}

function setStage(stageId, src) {
  const stage = $(`#${stageId}`);
  const img = $("img", stage);
  return new Promise(res => {
    if (img.getAttribute("src") === src && img.complete) return res(img);
    img.onload = () => res(img);
    img.src = src;
  });
}

function clearSvg(stageId, w, h) {
  const svg = $(`#${stageId} svg`);
  svg.innerHTML = "";
  if (w && h) svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  return svg;
}

function loading(stageId, on) { $(`#${stageId}`).classList.toggle("loading", on); }

async function postImage(url, src, extra = {}) {
  const fd = new FormData();
  if (src.file) fd.append("file", src.file);
  else fd.append("example", src.example);
  for (const [k, v] of Object.entries(extra)) fd.append(k, v);
  const r = await fetch(url, { method: "POST", body: fd });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

const srcUrl = s => (s.file ? s.url : `/examples/${s.example}`);

/* ------------------------------------------------------------ examples UI */

async function loadSets() {
  state.sets = await (await fetch("/api/examples")).json();
  const box = $("#sets");
  box.innerHTML = "";
  for (const s of state.sets) {
    const b = document.createElement("button");
    b.className = "set";
    b.dataset.id = s.id;
    b.innerHTML = `<img src="/examples/${s.wall}" alt=""><div><strong>${s.name}</strong><span>${s.blurb}</span></div>`;
    b.onclick = () => chooseSet(s.id);
    box.appendChild(b);
  }
  if (state.sets.length) chooseSet(state.sets[0].id);
}

function chooseSet(id) {
  state.set = state.sets.find(s => s.id === id);
  document.querySelectorAll(".set").forEach(b => b.classList.toggle("active", b.dataset.id === id));
  state.route = null;
  renderWallThumbs();
  renderClimberThumbs();
  setWall({ example: state.set.wall });
  setClimber({ example: state.set.climbers[0] });
}

function thumb(src, active, onclick, uploaded = false) {
  const b = document.createElement("button");
  b.className = "thumb" + (active ? " active" : "") + (uploaded ? " uploaded" : "");
  b.innerHTML = `<img src="${src}" alt="">`;
  b.onclick = onclick;
  return b;
}

function renderWallThumbs() {
  const box = $("#wallThumbs");
  box.innerHTML = "";
  // step 1 offers every set's wall; picking one switches the whole set
  for (const s of state.sets) {
    box.appendChild(thumb(`/examples/${s.wall}`, state.wall?.example === s.wall || (!state.wall && s === state.set),
      () => chooseSet(s.id)));
  }
  if (state.wall?.file) box.appendChild(thumb(state.wall.url, true, () => {}, true));
}

function renderClimberThumbs() {
  const box = $("#climberThumbs");
  box.innerHTML = "";
  // step 2 offers the climber photos that belong to the chosen wall
  for (const c of state.set?.climbers || []) {
    box.appendChild(thumb(`/examples/${c}`, state.climber?.example === c, () => setClimber({ example: c })));
  }
  if (state.climber?.file) box.appendChild(thumb(state.climber.url, true, () => {}, true));
}

/* ----------------------------------------------------------------- step 1 */

async function setWall(src) {
  state.wall = src;
  renderWallThumbs();
  await runHolds();
}

async function runHolds() {
  const src = state.wall;
  if (!src) return;
  loading("stage1", true);
  $("#holdStats").textContent = "";
  await setStage("stage1", srcUrl(src));
  try {
    const holds = await postImage("/api/holds", src, { num_tracks: $("#tracks").value, conf: $("#conf").value, outlines: $("#outlines").checked });
    if (state.wall !== src) return;
    state.holds = holds;
    state.focusTrack = null;
    drawHolds();
    renderLegend();
    $("#holdStats").textContent = `${holds.rocks.length} holds · ${holds.tracks.length} routes · ${holds.ms} ms`;
  } catch (e) {
    $("#holdStats").innerHTML = `<span class="err">${e.message}</span>`;
  } finally {
    loading("stage1", false);
  }
  drawPose();
  runNextMove();
}

function drawHolds() {
  const h = state.holds;
  const svg = clearSvg("stage1", h.image_width, h.image_height);
  const u = unit(h.image_width, h.image_height);
  const tm = trackMap(h);
  const showIds = $("#showIds").checked;
  for (const r of h.rocks) {
    const col = routeColor(tm[r.track].colour);
    const dim = state.focusTrack !== null && r.track !== state.focusTrack;
    const g = el("g", { opacity: dim ? 0.15 : 1 }, svg);
    holdShape(g, r, { fill: "none", stroke: "rgba(0,0,0,.55)", "stroke-width": 5 * u, "stroke-linejoin": "round" });
    holdShape(g, r, { fill: col, "fill-opacity": 0.18, stroke: col, "stroke-width": 2.6 * u, "stroke-linejoin": "round" });
    if (showIds) {
      const t = el("text", {
        x: r.bbox[0], y: r.bbox[1], "font-size": 15 * u, "font-weight": 700, "text-anchor": "middle",
        "dominant-baseline": "central", fill: "#fff", stroke: "#000", "stroke-width": 3 * u,
        "paint-order": "stroke", "font-family": "ui-sans-serif, sans-serif",
      }, g);
      t.textContent = r.id;
    }
  }
}

function renderLegend() {
  const box = $("#trackLegend");
  box.innerHTML = "";
  for (const t of state.holds.tracks) {
    const b = document.createElement("button");
    b.className = "chip" + (state.focusTrack !== null && state.focusTrack !== t.track ? " dim" : "");
    b.innerHTML = `<span class="sw" style="background:${realColor(t.colour)};border-color:${routeColor(t.colour)}"></span>${t.count} holds`;
    b.title = "Highlight this route";
    b.onclick = () => {
      state.focusTrack = state.focusTrack === t.track ? null : t.track;
      drawHolds(); renderLegend();
    };
    box.appendChild(b);
  }
}

/* ----------------------------------------------------------------- step 2 */

async function setClimber(src) {
  state.climber = src;
  renderClimberThumbs();
  await runPose();
}

async function runPose() {
  const src = state.climber;
  if (!src) return;
  loading("stage2", true);
  $("#poseStats").textContent = "";
  await setStage("stage2", srcUrl(src));
  await setStage("stage3", srcUrl(src));
  try {
    const pose = await postImage("/api/pose", src, { model: $("#poseModel").value });
    if (state.climber !== src) return;
    state.pose = pose;
    drawPose();
    const p = pose.people[0];
    $("#poseStats").textContent = p
      ? `${p.visible}/17 keypoints · person ${(p.score * 100).toFixed(0)}% · ${pose.ms} ms`
      : `No climber found · ${pose.ms} ms`;
    renderKpList();
  } catch (e) {
    $("#poseStats").innerHTML = `<span class="err">${e.message}</span>`;
  } finally {
    loading("stage2", false);
  }
  runNextMove();
}

function drawSkeleton(svg, person, u, opts = {}) {
  const kp = person.keypoints;
  const g = el("g", { opacity: opts.opacity ?? 1 }, svg);
  for (const [a, b] of SKELETON) {
    if (!kp[a] || !kp[b]) continue;
    const side = KP_SIDE(a) === KP_SIDE(b) ? KP_SIDE(a) : "c";
    el("line", { x1: kp[a][0], y1: kp[a][1], x2: kp[b][0], y2: kp[b][1], stroke: "rgba(0,0,0,.5)",
      "stroke-width": 7 * u, "stroke-linecap": "round" }, g);
    el("line", { x1: kp[a][0], y1: kp[a][1], x2: kp[b][0], y2: kp[b][1], stroke: SIDE_COL[side],
      "stroke-width": 3.5 * u, "stroke-linecap": "round" }, g);
  }
  kp.forEach((k, i) => {
    if (!k) return;
    el("circle", { cx: k[0], cy: k[1], r: 5 * u, fill: SIDE_COL[KP_SIDE(i)], stroke: "#000",
      "stroke-width": 1.5 * u }, g);
  });
  return g;
}

function drawPose() {
  const pose = state.pose;
  if (!pose) return;
  const svg = clearSvg("stage2", pose.image_width, pose.image_height);
  const u = unit(pose.image_width, pose.image_height);
  if ($("#showWallHolds").checked && state.holds) {
    const sx = pose.image_width / state.holds.image_width, sy = pose.image_height / state.holds.image_height;
    const tm = trackMap(state.holds);
    for (const r of state.holds.rocks) {
      holdShape(svg, r, { fill: "none", stroke: routeColor(tm[r.track].colour), "stroke-width": 2 * u,
        opacity: 0.7 }, sx, sy);
    }
  }
  for (const p of pose.people) {
    if ($("#showBox").checked) {
      const [x1, y1, x2, y2] = p.box;
      el("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, fill: "none", stroke: "#fff",
        "stroke-width": 2 * u, "stroke-dasharray": `${8 * u} ${6 * u}`, opacity: 0.8 }, svg);
    }
    drawSkeleton(svg, p, u);
  }
}

function renderKpList() {
  const box = $("#kpList");
  box.innerHTML = "";
  const p = state.pose?.people[0];
  if (!p) return;
  // nose first, then left/right pairs side by side
  const order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
  order.forEach(i => {
    const k = p.keypoints[i];
    const li = document.createElement("li");
    li.className = (k ? "" : "miss") + (i === 0 ? " wide" : "");
    const c = k ? Math.min(1, k[2]) : 0;
    li.innerHTML = `<span>${KP_NAMES[i]}</span><span class="bar"><i style="width:${(c * 100).toFixed(0)}%"></i></span>`;
    li.title = k ? `confidence ${c.toFixed(2)}` : "not visible";
    box.appendChild(li);
  });
}

/* ----------------------------------------------------------------- step 3 */

let nmToken = 0;
async function runNextMove() {
  const { holds, pose } = state;
  renderRouteChips();
  if (!holds || !pose) return;
  const person = pose.people[0];
  if (!person) {
    state.rec = null;
    showVerdict("No climber in the step 2 photo, so there's nothing to score.", true);
    drawNext();
    return;
  }
  const my = ++nmToken;
  loading("stage3", true);
  try {
    const r = await fetch("/api/next-move", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ holds, poses: person.poses, track: state.route, top_k: 6,
        pose_size: [pose.image_width, pose.image_height] }),
    });
    const rec = await r.json();
    if (my !== nmToken) return;
    if (!r.ok) throw new Error(rec.detail || r.statusText);
    state.rec = rec;
    renderRouteChips();
    renderMoves();
    drawNext();
  } catch (e) {
    showVerdict(e.message, true);
  } finally {
    if (my === nmToken) loading("stage3", false);
  }
}

function showVerdict(html, muted) {
  const v = $("#verdict");
  v.className = "verdict" + (muted ? " muted" : "");
  v.innerHTML = html;
}

function renderRouteChips() {
  const box = $("#routeChips");
  box.innerHTML = "";
  if (!state.holds) return;
  const auto = document.createElement("button");
  auto.className = "chip auto" + (state.route === null ? " active" : "");
  const autoT = state.rec?.track_auto ? trackMap(state.holds)[state.rec.track] : null;
  auto.innerHTML = autoT
    ? `Auto <span class="sw" style="background:${realColor(autoT.colour)};border-color:${routeColor(autoT.colour)}"></span>`
    : "Auto";
  auto.onclick = () => { state.route = null; runNextMove(); };
  box.appendChild(auto);
  for (const t of state.holds.tracks) {
    const b = document.createElement("button");
    b.className = "chip" + (state.route === t.track ? " active" : "");
    b.innerHTML = `<span class="sw" style="background:${realColor(t.colour)};border-color:${routeColor(t.colour)}"></span>${t.count}`;
    b.onclick = () => { state.route = t.track; runNextMove(); };
    box.appendChild(b);
  }
}

function renderMoves() {
  const rec = state.rec, box = $("#moves");
  box.innerHTML = "";
  if (!rec) return;
  if (!rec.best) {
    showVerdict(rec.message || "No suggestion.", true);
    return;
  }
  const b = rec.best;
  showVerdict(`${b.label} → hold #${b.to}<small>${rec.num_candidates} reachable moves scored on this route${rec.track_auto ? " (route picked automatically)" : ""} · ${rec.ms} ms</small>`);
  for (const c of rec.candidates) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="rk">${c.rank}</span><span>${c.label}: #${c.from} → #${c.to}</span>
      <span class="bar"><i style="width:${Math.max(4, c.confidence * 100).toFixed(0)}%"></i></span>`;
    li.title = `model score ${c.score.toFixed(3)}`;
    li.onmouseenter = () => { state.hoverMove = c.rank; drawNext(); };
    li.onmouseleave = () => { state.hoverMove = null; drawNext(); };
    box.appendChild(li);
  }
}

function arrow(svg, x1, y1, x2, y2, { color, width, dash, head, u, halo = true }) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const ex = x2 - Math.cos(ang) * head * 0.6, ey = y2 - Math.sin(ang) * head * 0.6;
  const g = el("g", {}, svg);
  if (halo) el("line", { x1, y1, x2: ex, y2: ey, stroke: "rgba(0,0,0,.55)", "stroke-width": width + 3 * u,
    "stroke-linecap": "round" }, g);
  el("line", { x1, y1, x2: ex, y2: ey, stroke: color, "stroke-width": width, "stroke-linecap": "round",
    ...(dash ? { "stroke-dasharray": dash } : {}) }, g);
  const p = (a, r) => `${x2 - Math.cos(ang + a) * r},${y2 - Math.sin(ang + a) * r}`;
  el("polygon", { points: `${x2},${y2} ${p(0.45, head)} ${p(-0.45, head)}`, fill: color,
    stroke: "rgba(0,0,0,.55)", "stroke-width": 1.5 * u }, g);
  return g;
}

function badge(svg, x, y, text, u, { fill = "#1d1d1f", color = "#fff", r = 13 } = {}) {
  el("circle", { cx: x, cy: y, r: r * u, fill, stroke: "#fff", "stroke-width": 2 * u }, svg);
  const t = el("text", { x, y, "font-size": r * 0.95 * u, "font-weight": 800, fill: color, "text-anchor": "middle",
    "dominant-baseline": "central", "font-family": "ui-sans-serif, sans-serif" }, svg);
  t.textContent = text;
}

function drawNext() {
  const { pose, holds, rec } = state;
  if (!pose) return;
  const W = pose.image_width, H = pose.image_height;
  const svg = clearSvg("stage3", W, H);
  const u = unit(W, H);
  if (!holds) return;
  const sx = W / holds.image_width, sy = H / holds.image_height;
  const byId = Object.fromEntries(holds.rocks.map(r => [r.id, r]));
  const tm = trackMap(holds);
  const ctr = id => [byId[id].bbox[0] * sx, byId[id].bbox[1] * sy];

  // dim the photo a touch so the overlay reads
  el("rect", { x: 0, y: 0, width: W, height: H, fill: "#000", opacity: 0.18 }, svg);

  if (rec) {
    const col = routeColor(tm[rec.track]?.colour || [255, 255, 255]);
    for (const r of holds.rocks.filter(r => r.track === rec.track)) {
      holdShape(svg, r, { fill: "none", stroke: "rgba(0,0,0,.5)", "stroke-width": 4.5 * u }, sx, sy);
      holdShape(svg, r, { fill: col, "fill-opacity": 0.15, stroke: col, "stroke-width": 2.2 * u }, sx, sy);
    }
  }
  for (const p of pose.people) drawSkeleton(svg, p, u, { opacity: 0.55 });
  if (!rec) return;

  // current holds
  const onHold = {};
  for (const [limb, id] of Object.entries(rec.current || {})) {
    if (id === null || id === undefined || !byId[id]) continue;
    (onHold[id] = onHold[id] || []).push(LIMB_SHORT[limb]);
  }
  for (const [id, limbs] of Object.entries(onHold)) {
    holdShape(svg, byId[id], { fill: "none", stroke: "#fff", "stroke-width": 3.5 * u }, sx, sy);
    const [x, y] = ctr(id);
    const r = byId[id];
    limbs.forEach((l, i) => badge(svg, x + (i - (limbs.length - 1) / 2) * 29 * u, y - r.bbox[3] * sy / 2 - 16 * u, l, u, { r: 12 }));
  }

  // candidates: alternatives first (underneath), best last
  const cands = [...(rec.candidates || [])].reverse();
  for (const c of cands) {
    if (!byId[c.from] || !byId[c.to]) continue;
    const [x1, y1] = ctr(c.from), [x2, y2] = ctr(c.to);
    const best = c.rank === 1, hover = state.hoverMove === c.rank;
    const show = best || hover || state.hoverMove === null;
    if (!show) continue;
    if (best || hover) {
      holdShape(svg, byId[c.to], { fill: "#ff5a1f", "fill-opacity": 0.35, stroke: "#ff5a1f", "stroke-width": 4 * u }, sx, sy);
      arrow(svg, x1, y1, x2, y2, { color: hover && !best ? "#ffd23d" : "#ff5a1f", width: 6 * u, head: 26 * u, u });
    } else {
      arrow(svg, x1, y1, x2, y2, { color: "rgba(255,255,255,.85)", width: 2.2 * u, head: 13 * u, u,
        dash: `${7 * u} ${6 * u}`, halo: false });
      badge(svg, x2, y2, String(c.rank), u, { r: 10, fill: "#fff", color: "#1d1d1f" });
    }
  }
  if (rec.best && byId[rec.best.to]) {
    const [x, y] = ctr(rec.best.to);
    badge(svg, x, y, "1", u, { r: 14, fill: "#ff5a1f" });
  }
}

/* ------------------------------------------------------------------ wire */

function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

function bind() {
  const rerunHolds = debounce(runHolds, 250);
  $("#tracks").oninput = e => { $("#tracksOut").textContent = e.target.value; state.route = null; rerunHolds(); };
  $("#conf").oninput = e => { $("#confOut").textContent = (+e.target.value).toFixed(2); state.route = null; rerunHolds(); };
  $("#showIds").onchange = () => state.holds && drawHolds();
  $("#outlines").onchange = runHolds;
  $("#poseModel").onchange = runPose;
  $("#showBox").onchange = drawPose;
  $("#showWallHolds").onchange = drawPose;

  $("#wallUpload").onchange = e => {
    const f = e.target.files[0]; if (!f) return;
    state.route = null;
    setWall({ file: f, url: URL.createObjectURL(f) });
    e.target.value = "";
  };
  $("#climberUpload").onchange = e => {
    const f = e.target.files[0]; if (!f) return;
    setClimber({ file: f, url: URL.createObjectURL(f) });
    e.target.value = "";
  };
}

bind();
loadSets();
