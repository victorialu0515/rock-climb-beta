/* Rock Climb Beta - front end.
 * One stage, three views (holds / climber / next move), one answer.
 * Talks to server.py: /api/examples, /api/holds, /api/pose, /api/next-move.
 * Overlays are SVG in image-pixel coordinates, so they line up at any display size.
 */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";

const SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7],
  [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
const KP_SIDE = i => (i === 0 ? "c" : (i % 2 ? "l" : "r"));
const SIDE_COL = { l: "#ff8a3d", r: "#3dc5ff", c: "#ffffff" };
const LIMB_SHORT = { left_hand: "LH", right_hand: "RH", left_foot: "LF", right_foot: "RF" };
const ACCENT = "#ff5a1f";

// Under the photo only when something needs saying; the overlays explain themselves.
const CAPTIONS = {
  holds: () => "",
  climber: p => (p.people.length ? "" : "No climber found in this photo."),
  move: () => "",
};

const state = {
  sets: [], set: null,
  wall: null, climber: null,   // {example} or {file, url}
  holds: null, pose: null, rec: null,
  view: "move",                // the preloaded example opens on its answer
  focus: null,                 // limb whose options are shown on the photo
  focusMove: null,             // index of a hovered likely move (preview)
  pickedMove: 0,               // index of the likely move shown on the photo (#1 by default)
  token: 0,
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

/** The route's real colour, made vivid enough to read on top of a photo. */
function vivid(rgb) {
  let [h, s, l] = rgbToHsl(...rgb);
  if (s > 0.18) s = Math.max(s, 0.75);
  l = Math.min(Math.max(l, 0.45), 0.72);
  return `hsl(${h.toFixed(0)} ${(s * 100).toFixed(0)}% ${(l * 100).toFixed(0)}%)`;
}
const realColor = rgb => `rgb(${rgb.map(v => Math.round(v)).join(",")})`;

const trackOf = (holds, t) => holds?.tracks.find(x => x.track === t);
const unit = (w, h) => Math.max(w, h) / 900;   // about one screen pixel at normal size
const tags = {};   // example path -> content hash, so changed photos are never shown from the browser cache
const exampleUrl = path => `/examples/${path}${tags[path] ? `?v=${tags[path]}` : ""}`;
const srcUrl = s => (s.file ? s.url : exampleUrl(s.example));

function holdShape(parent, r, attrs, sx = 1, sy = 1) {
  if (r.outline && r.outline.length >= 3) {
    const pts = r.outline.map(([x, y]) => `${(x * sx).toFixed(1)},${(y * sy).toFixed(1)}`).join(" ");
    return el("polygon", { points: pts, ...attrs }, parent);
  }
  const [cx, cy, w, h] = r.bbox;
  return el("rect", { x: (cx - w / 2) * sx, y: (cy - h / 2) * sy, width: w * sx, height: h * sy,
    rx: Math.min(w * sx, h * sy) * 0.22, ...attrs }, parent);
}

function arrow(svg, x1, y1, x2, y2, { color, width, head, u }) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const ex = x2 - Math.cos(ang) * head * 0.6, ey = y2 - Math.sin(ang) * head * 0.6;
  el("line", { x1, y1, x2: ex, y2: ey, stroke: "rgba(0,0,0,.55)", "stroke-width": width + 3 * u, "stroke-linecap": "round" }, svg);
  el("line", { x1, y1, x2: ex, y2: ey, stroke: color, "stroke-width": width, "stroke-linecap": "round" }, svg);
  const p = (a, r) => `${x2 - Math.cos(ang + a) * r},${y2 - Math.sin(ang + a) * r}`;
  el("polygon", { points: `${x2},${y2} ${p(0.45, head)} ${p(-0.45, head)}`, fill: color,
    stroke: "rgba(0,0,0,.55)", "stroke-width": 1.5 * u }, svg);
}

function badge(svg, x, y, text, u, { fill = "#18181b", color = "#fff", r = 12 } = {}) {
  el("circle", { cx: x, cy: y, r: r * u, fill, stroke: "#fff", "stroke-width": 2 * u }, svg);
  const t = el("text", { x, y, "font-size": r * 0.95 * u, "font-weight": 800, fill: color, "text-anchor": "middle",
    "dominant-baseline": "central", "font-family": "ui-sans-serif, sans-serif" }, svg);
  t.textContent = text;
}

function drawSkeleton(svg, person, u, opacity = 1) {
  const kp = person.keypoints;
  const g = el("g", { opacity, "pointer-events": "none" }, svg);
  for (const [a, b] of SKELETON) {
    if (!kp[a] || !kp[b]) continue;
    const side = KP_SIDE(a) === KP_SIDE(b) ? KP_SIDE(a) : "c";
    const line = { x1: kp[a][0], y1: kp[a][1], x2: kp[b][0], y2: kp[b][1], "stroke-linecap": "round" };
    el("line", { ...line, stroke: "rgba(0,0,0,.5)", "stroke-width": 7 * u }, g);
    el("line", { ...line, stroke: SIDE_COL[side], "stroke-width": 3.5 * u }, g);
  }
  kp.forEach((k, i) => k && el("circle", { cx: k[0], cy: k[1], r: 5 * u, fill: SIDE_COL[KP_SIDE(i)],
    stroke: "#000", "stroke-width": 1.5 * u }, g));
}

/** Downscale a photo to at most 1920 px (what the server uses anyway) so uploads stay small. */
async function shrink(file, maxSide = 1920) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const k = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    if (k === 1 && file.size < 4e6) return file;
    const c = document.createElement("canvas");
    c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    return await new Promise(res => c.toBlob(b => res(b || file), "image/jpeg", 0.9));
  } catch {
    return file;  // e.g. a format the browser can't decode: let the server try
  }
}

// Hosted on a serverless function, the first upload after a quiet spell has to load the
// models. Start that as soon as someone opens "Your photos", while they pick their photos.
let warming = null;
function warmUp() { warming ??= fetch("/api/warm").catch(() => {}); }

async function postImage(url, src, extra = {}) {
  const fd = new FormData();
  if (src.file) {
    src.small ??= await shrink(src.file);
    fd.append("file", src.small, "photo.jpg");
  } else fd.append("example", src.example);
  for (const [k, v] of Object.entries(extra)) fd.append(k, v);
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(url, { method: "POST", body: fd }).catch(() => null);
    // a cold server can time out once while it loads the models: try again
    if ((!r || r.status >= 502) && attempt === 0) continue;
    if (!r) throw new Error("Couldn't reach the server");
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }
}

/* ------------------------------------------------------------ choosing */

async function loadSets() {
  state.sets = await (await fetch("/api/examples")).json();
  for (const s of state.sets) Object.assign(tags, s.tags || {});
  const box = $("#sets");
  box.innerHTML = "";
  for (const s of state.sets) {
    const b = document.createElement("button");
    b.className = "set";
    b.dataset.id = s.id;
    b.title = s.blurb;
    b.innerHTML = `<span class="pic"><img src="${exampleUrl(s.climbers[0])}" alt=""></span><span class="name">${s.name}</span>`;
    b.onclick = () => { state.view = "holds"; chooseSet(s.id); };   // a new example starts at step 1
    box.appendChild(b);
  }
  if (state.sets.length) chooseSet(state.sets[0].id);
}

/** Open or close the upload panel. While it's open, the example's results are dimmed. */
function toggleOwn(open = $("#own").hidden) {
  $("#own").hidden = !open;
  $("#ownToggle").setAttribute("aria-expanded", String(open));
  const showingOwn = !state.set && state.climber?.file;
  $("#card").classList.toggle("waiting", open && !showingOwn);
  if (open) { warmUp(); $("#ownWall").focus({ preventScroll: true }); }
  else if (!showingOwn && !state.set && state.sets.length) chooseSet(state.sets[0].id);
}

function markActive(id) {
  document.querySelectorAll(".set").forEach(b => {
    b.classList.toggle("active", b.dataset.id === id);
    b.setAttribute("aria-pressed", String(b.dataset.id === id));
  });
}

function chooseSet(id) {
  state.set = state.sets.find(s => s.id === id);
  markActive(id);
  toggleOwn(false);
  state.wall = { example: state.set.wall };
  state.climber = { example: state.set.climbers[0] };
  renderClimbers();
  run();
}

function renderClimbers() {
  const box = $("#climbers");
  box.innerHTML = "";
  const list = state.set?.climbers || [];
  if (list.length < 2) return;
  list.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = state.climber?.example === c ? "active" : "";
    b.title = `Moment ${i + 1} of ${list.length}`;
    b.setAttribute("aria-label", b.title);
    b.setAttribute("aria-pressed", String(state.climber?.example === c));
    b.innerHTML = `<img src="${exampleUrl(c)}" alt=""><span class="n" aria-hidden="true">${i + 1}</span>`;
    b.onclick = () => showMoment(i);
    box.appendChild(b);
  });
}

/** Jump to the i-th photo of the current climb (holds stay, pose and moves rerun). */
function showMoment(i) {
  const list = state.set?.climbers || [];
  if (!list[i] || state.climber?.example === list[i]) return;
  state.climber = { example: list[i] };
  renderClimbers();
  run({ keepHolds: true });
}

document.addEventListener("keydown", e => {
  if (e.target.closest?.("input, textarea, .tabs") || !state.set || $("#tool").hidden) return;
  const at = state.set.climbers.indexOf(state.climber?.example);
  if (e.key === "ArrowRight") showMoment(at + 1);
  if (e.key === "ArrowLeft") showMoment(at - 1);
});

function useOwnPhotos() {
  for (const [input, drop] of [["#ownWall", "#dropWall"], ["#ownClimber", "#dropClimber"]]) {
    const f = $(input).files[0], d = $(drop), t = $(".thumb", d);
    d.classList.toggle("has", !!f);
    t.hidden = !f;
    if (f && t.dataset.name !== f.name + f.size) {
      t.src = URL.createObjectURL(f); t.dataset.name = f.name + f.size;
      $(".pick", d).textContent = "Change photo";
    }
  }
  const c = $("#ownClimber").files[0];
  if (!c) return;   // wait for the climber photo; the empty wall alone has nothing to rank
  const w = $("#ownWall").files[0];
  state.set = null;
  state.view = "move";
  markActive("own");
  $("#card").classList.remove("waiting");
  state.climber = { file: c, url: URL.createObjectURL(c) };
  state.wall = w ? { file: w, url: URL.createObjectURL(w) } : state.climber;
  renderClimbers();
  run();
}

/* ----------------------------------------------------------------- pipeline */

async function run({ keepHolds = false } = {}) {
  const my = ++state.token;
  if (!keepHolds) state.holds = null;
  state.pose = null; state.rec = null;
  busy(true, keepHolds ? "Finding the climber…" : "Finding the holds…");
  renderStage();
  $("#caption").textContent = "";
  renderAnswer();
  try {
    const getHolds = () => keepHolds && state.holds ? state.holds : postImage("/api/holds", state.wall);
    const getPose = () => postImage("/api/pose", state.climber);
    // Examples are precomputed, so ask for both at once. Uploads run one after the other so
    // both land on the same warm server instead of waking a second one up from cold.
    const uploaded = state.wall.file || state.climber.file;
    const holds = uploaded ? await getHolds() : null;
    if (uploaded) busy(true, "Finding the climber…");
    const [h, pose] = uploaded ? [holds, await getPose()] : await Promise.all([getHolds(), getPose()]);
    if (my !== state.token) return;
    state.holds = h; state.pose = pose;
    await nextMove(my);
  } catch (e) {
    if (my === state.token) renderAnswer(e.message);
  } finally {
    if (my === state.token) busy(false);
  }
}

async function nextMove(my = ++state.token) {
  const { holds, pose } = state;
  const person = pose?.people[0];
  if (!holds || !person) { state.rec = null; render(); return; }
  const r = await fetch("/api/next-move", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ holds, people: pose.people.map(p => p.poses), track: null, top_k: 3,
      pose_size: [pose.image_width, pose.image_height] }),
  });
  const rec = await r.json();
  if (my !== state.token) return;
  if (!r.ok) throw new Error(rec.detail || r.statusText);
  if (rec.person) {  // the climber isn't the most visible person: put them first
    const ppl = pose.people.slice();
    ppl.unshift(...ppl.splice(rec.person, 1));
    state.pose = { ...pose, people: ppl };
    rec.person = 0;
  }
  state.rec = rec; state.pickedMove = 0; state.focusMove = null;
  render();
}

function busy(on, text) {
  $("#stage").classList.toggle("loading", on);
  if (text) $("#busy").textContent = text;
}

/* ------------------------------------------------------------------- render */

function render() {
  renderStage();
  renderAnswer();
}

function setTabs() {
  document.querySelectorAll(".tabs button").forEach(b =>
    b.setAttribute("aria-selected", String(b.dataset.view === state.view)));
  $("#route").hidden = state.view !== "climber";   // the route is named once, on the climber step
  // The empty wall has no moments to step through; the strip keeps its space so the photo doesn't jump.
  $("#climbers").classList.toggle("idle", state.view === "holds");
}

function renderStage() {
  setTabs();
  const { holds, pose, view } = state;
  const showWall = view === "holds";
  const src = showWall ? state.wall : state.climber;
  const dims = showWall ? holds : pose;
  const img = $("#stage img"), svg = $("#stage svg");
  if (img.getAttribute("src") !== srcUrl(src)) img.src = srcUrl(src);
  img.alt = showWall ? "The empty wall" : "The climber on the wall";
  svg.innerHTML = "";
  if (!dims) return;
  const W = dims.image_width, H = dims.image_height, u = unit(W, H);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  if (view === "holds") drawHoldsView(svg, u);
  else if (view === "climber") drawClimberView(svg, u);
  else drawMoveView(svg, W, H, u);
  $("#caption").textContent = CAPTIONS[view](view === "climber" ? pose : holds);
  svg.setAttribute("aria-label", $("#caption").textContent);
}

/** Every hold found on the empty wall, each in its route's colour (all routes, not just the climber's). */
function drawHoldsView(svg, u) {
  const { holds } = state;
  for (const r of holds.rocks) {
    const col = vivid(trackOf(holds, r.track).colour);
    const g = el("g", { class: "hold" }, svg);
    holdShape(g, r, { fill: "none", stroke: "rgba(0,0,0,.55)", "stroke-width": 5 * u });
    holdShape(g, r, { fill: col, "fill-opacity": 0.2, stroke: col, "stroke-width": 2.6 * u });
  }
}

/** The climber, with the holds their hands and feet are on highlighted in the hold's own colour. */
function drawClimberView(svg, u) {
  const { holds, pose, rec } = state;
  if (holds && rec?.current && !rec.off_route) {
    const sx = pose.image_width / holds.image_width, sy = pose.image_height / holds.image_height;
    const byId = Object.fromEntries(holds.rocks.map(r => [r.id, r]));
    for (const id of new Set(LIMB_ORDER.map(l => rec.current[l]))) {
      const r = byId[id];
      if (!r) continue;
      const col = vivid(r.colour);
      holdShape(svg, r, { fill: "none", stroke: "rgba(0,0,0,.55)", "stroke-width": 6 * u }, sx, sy);
      holdShape(svg, r, { fill: col, "fill-opacity": 0.3, stroke: col, "stroke-width": 3.2 * u }, sx, sy);
    }
  }
  for (const p of pose.people) drawSkeleton(svg, p, u);
}

const LIMB_ORDER = ["left_hand", "right_hand", "left_foot", "right_foot"];
const LIMB_NAME = { left_hand: "Left hand", right_hand: "Right hand", left_foot: "Left foot", right_foot: "Right foot" };
const limbColour = limb => SIDE_COL[limb.startsWith("left") ? "l" : "r"];

function drawMoveView(svg, W, H, u) {
  const { holds, pose, rec, focus } = state;
  const sx = W / holds.image_width, sy = H / holds.image_height;
  const byId = Object.fromEntries(holds.rocks.map(r => [r.id, r]));
  const ctr = id => [byId[id].bbox[0] * sx, byId[id].bbox[1] * sy];
  el("rect", { x: 0, y: 0, width: W, height: H, fill: "#000", opacity: 0.25, "pointer-events": "none" }, svg);

  // every hold stays tappable (to switch route); route holds are drawn in their colour
  const t = rec && trackOf(holds, rec.track);
  const col = t ? vivid(t.colour) : "#fff";
  for (const r of holds.rocks) {
    const onRoute = rec && r.track === rec.track;
    const g = el("g", { class: "hold" }, svg);
    if (onRoute) {
      holdShape(g, r, { fill: "none", stroke: "rgba(0,0,0,.5)", "stroke-width": 4 * u }, sx, sy);
      holdShape(g, r, { fill: col, "fill-opacity": 0.1, stroke: col, "stroke-width": 2 * u, "stroke-opacity": 0.75 }, sx, sy);
    } else {
      holdShape(g, r, { fill: "#fff", "fill-opacity": 0.01, stroke: "#fff", "stroke-opacity": 0.22,
        "stroke-width": 1.2 * u }, sx, sy);
    }
  }
  for (const p of pose.people) drawSkeleton(svg, p, u, 0.55);
  if (!rec || rec.off_route) return;

  const layer = el("g", { "pointer-events": "none" }, svg);
  const opts = rec.options || {};
  if (focus) {
    // one limb's options, with arrows from the hold it's on
    for (const id of opts[focus] || []) {
      if (!byId[id]) continue;
      const c = limbColour(focus);
      if (rec.current[focus] != null && byId[rec.current[focus]]) {
        const [x1, y1] = ctr(rec.current[focus]), [x2, y2] = ctr(id);
        arrow(layer, x1, y1, x2, y2, { color: c, width: 3 * u, head: 15 * u, u });
      }
      holdShape(layer, byId[id], { fill: c, "fill-opacity": 0.28, stroke: c, "stroke-width": 3.2 * u,
        "stroke-dasharray": `${7 * u} ${4 * u}` }, sx, sy);
    }
  } else {
    // just one move: the hovered one, else the picked one (#1 by default)
    const m = (rec.likely || [])[state.focusMove ?? state.pickedMove];
    if (m && byId[m.from] && byId[m.to]) {
      const [x1, y1] = ctr(m.from), [x2, y2] = ctr(m.to);
      holdShape(layer, byId[m.to], { fill: ACCENT, "fill-opacity": 0.35, stroke: ACCENT, "stroke-width": 4 * u }, sx, sy);
      arrow(layer, x1, y1, x2, y2, { color: ACCENT, width: 6 * u, head: 24 * u, u });
    }
  }
  // where each hand and foot is now
  const onHold = {};
  for (const limb of LIMB_ORDER) {
    const id = rec.current?.[limb];
    if (id === null || id === undefined || !byId[id]) continue;
    (onHold[id] = onHold[id] || []).push(limb);
  }
  for (const [id, ls] of Object.entries(onHold)) {
    const [x, y] = ctr(id), top = y - byId[id].bbox[3] * sy / 2 - 16 * u;
    ls.forEach((l, i) => badge(layer, x + (i - (ls.length - 1) / 2) * 29 * u, top, LIMB_SHORT[l], u,
      { fill: limbColour(l), color: "#111" }));
  }
}

/* ------------------------------------------------------------------ answer */

const GLYPHS = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"];
const DIRS = ["right", "up and right", "up", "up and left", "left", "down and left", "down", "down and right"];

/** [arrow glyph, "up and left, about half a body length"] for a move. */
function moveWords(m, holds) {
  const byId = Object.fromEntries(holds.rocks.map(r => [r.id, r]));
  const a = byId[m.from].bbox, b = byId[m.to].bbox;
  const dx = b[0] - a[0], up = a[1] - b[1];
  const k = (Math.round(Math.atan2(up, dx) / (Math.PI / 4)) + 8) % 8;
  const reach = Math.hypot(dx, up) / (state.rec?.person_size || 1);
  const far = reach < 0.25 ? "a short move" : reach < 0.5 ? "about half a body length"
    : reach < 0.8 ? "a long reach" : "a big move";
  return [GLYPHS[k], `${DIRS[k]}, ${far}`];
}

function renderAnswer(error) {
  const box = $("#answer"), { rec, holds, pose } = state;
  const set = (id, v) => { $(id).textContent = v; };
  box.classList.remove("empty");
  box.classList.toggle("moves", state.view === "move");
  box.classList.toggle("on-climber", state.view === "climber");
  $("#limbs").classList.toggle("static", state.view !== "move");
  set("#eyebrow", { holds: "Routes found", climber: "", move: "Likely next moves" }[state.view]);
  $("#detail").textContent = "";
  $("#limbs").innerHTML = "";
  $("#likely").innerHTML = "";
  $("#route").innerHTML = "";
  $("#headline").hidden = true;
  const empty = (title, detail) => {
    box.classList.add("empty"); set("#headline", title); $("#headline").hidden = false; set("#detail", detail || "");
  };

  if (error) return empty("Something went wrong", error);
  const row = (dot, dotText, name, where) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot" style="background:${dot}" aria-hidden="true">${dotText}</span>${name}<span class="where">${where}</span>`;
    return $("#limbs").appendChild(li);
  };
  const skeletons = list => {   // loading: placeholder rows shaped like the answer
    box.classList.add("empty");
    for (let i = 0; i < 3; i++) list.appendChild(Object.assign(document.createElement("li"), { className: "skel" }));
  };

  if (state.view === "holds") {   // step 1: just the routes found on the wall
    if (!holds) return skeletons($("#limbs"));
    const tracks = [...holds.tracks].sort((a, b) => b.count - a.count);
    if (!tracks.length) return empty("No holds found", "Try a clearer photo of the wall.");
    for (const t of tracks) row(realColor(t.colour), "", `${t.name[0].toUpperCase() + t.name.slice(1)} route`, t.count === 1 ? "1 hold" : `${t.count} holds`);
    return;
  }
  if (!holds || !pose) return skeletons(state.view === "move" ? $("#likely") : $("#limbs"));
  if (!pose.people.length) return empty("No climber found", "Pick a photo with someone on the wall.");

  const t = rec && trackOf(holds, rec.track);
  if (t) {
    $("#route").innerHTML = `<span class="sw" style="background:${realColor(t.colour)}"></span>
      <span>${t.name[0].toUpperCase() + t.name.slice(1)} route</span>`;
  }
  if (rec?.off_route) {
    return empty("Can't place the climber", rec.message + " Try another photo.");
  }
  if (state.view === "climber") return;   // step 2: the photo shows it; the panel just names the route
  if (!rec?.options) return empty("No options found", rec?.message || "");

  const all = new Set(Object.values(rec.options).flat());
  const likely = rec.likely || [];
  if (state.pickedMove >= likely.length) state.pickedMove = 0;
  if (likely.length) {
    likely.forEach((m, i) => {
      const [glyph, words] = moveWords(m, holds);
      const li = document.createElement("li");
      li.innerHTML = `<span class="rk">${i + 1}</span>
        <span class="what">${m.label} ${glyph}</span>
        <span class="pct">${Math.round(m.p * 100)}%</span>
        <span class="bar" aria-hidden="true"><i style="width:${Math.max(3, m.p * 100).toFixed(0)}%"></i></span>`;
      li.setAttribute("aria-label", `${i + 1}: ${m.label} ${words}, ${Math.round(m.p * 100)}%`);
      li.classList.toggle("on", i === state.pickedMove);
      makeButton(li);
      const show = on => {   // hover previews a move on the photo
        state.focusMove = on ? i : null; state.focus = null;
        if (on) state.view = "move";
        renderStage();
      };
      li.onmouseenter = () => show(true);
      li.onmouseleave = () => show(false);
      li.onclick = () => {   // click (or tap) picks it
        state.pickedMove = i; state.focusMove = null; state.focus = null; state.view = "move";
        document.querySelectorAll("#likely li").forEach(x => x.classList.toggle("on", x === li));
        renderStage();
      };
      $("#likely").appendChild(li);
    });
  } else {
    empty(all.size ? "No ranking available" : "Nothing in reach");
  }
  for (const limb of LIMB_ORDER) {
    const n = (rec.options[limb] || []).length;
    const li = document.createElement("li");
    li.className = n ? "" : "none";
    li.innerHTML = `<span class="dot" style="background:${limbColour(limb)}" aria-hidden="true">${LIMB_SHORT[limb]}</span>${LIMB_NAME[limb]}
      <span class="where">${n === 1 ? "1 option" : `${n} options`}</span>`;
    const show = on => {
      state.focus = on ? limb : null;
      if (on) state.view = "move";
      document.querySelectorAll("#limbs li").forEach(x => x.classList.toggle("on", on && x === li));
      renderStage();
    };
    li.onmouseenter = () => show(true);
    li.onmouseleave = () => show(false);
    li.onclick = () => show(state.focus !== limb);   // tap on phones
    makeButton(li);
    $("#limbs").appendChild(li);
  }
}

/** Let a list row work like a button from the keyboard. */
function makeButton(li) {
  li.tabIndex = 0;
  li.setAttribute("role", "button");
  li.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); li.onclick(); } };
}

/* ------------------------------------------------------------------- wire */

document.querySelectorAll(".tabs button").forEach(b => {
  b.onclick = () => { state.view = b.dataset.view; render(); };
});
$("#ownToggle").onclick = () => toggleOwn();
$("#ownClimber").onchange = useOwnPhotos;
$("#ownWall").onchange = useOwnPhotos;
for (const d of [$("#dropWall"), $("#dropClimber")]) {
  if (matchMedia("(hover: none)").matches) $(".pick", d).textContent = "Choose a photo";   // no dragging on phones
  d.ondragover = e => { e.preventDefault(); d.classList.add("over"); };
  d.ondragleave = () => d.classList.remove("over");
  d.ondrop = e => {
    e.preventDefault(); d.classList.remove("over");
    if (!e.dataTransfer.files.length) return;
    $("input", d).files = e.dataTransfer.files;
    useOwnPhotos();
  };
}
loadSets();
