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

const CAPTIONS = {
  holds: h => `${h.rocks.length} holds found on the empty wall and grouped into ${h.tracks.length} colours. ` +
    "Tap one to pick your route.",
  climber: p => p.people.length
    ? `Climber found with ${p.people[0].visible} of 17 joints visible. Orange is their left side, blue their right.`
    : "No climber found in this photo.",
  move: () => "Badges show where each hand and foot is now (orange = left, blue = right). " +
    "Numbered arrows are the most likely next moves; dashed holds are everything in reach.",
};

const state = {
  sets: [], set: null,
  wall: null, climber: null,   // {example} or {file, url}
  holds: null, pose: null, rec: null,
  route: null,                 // null = picked automatically
  view: "move",
  focus: null,                 // limb hovered in the options list
  focusMove: null,             // index of a hovered likely move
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
const srcUrl = s => (s.file ? s.url : `/examples/${s.example}`);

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
  const box = $("#sets");
  box.innerHTML = "";
  for (const s of state.sets) {
    const b = document.createElement("button");
    b.className = "set";
    b.dataset.id = s.id;
    b.title = s.blurb;
    b.innerHTML = `<span class="pic"><img src="/examples/${s.climbers[0]}" alt=""></span><span class="name">${s.name}</span>`;
    b.onclick = () => chooseSet(s.id);
    box.appendChild(b);
  }
  const up = document.createElement("button");
  up.className = "set upload";
  up.dataset.id = "own";
  up.innerHTML = `<span class="pic">+</span><span class="name">Your photos</span>`;
  up.onclick = () => { $("#own").hidden = !$("#own").hidden; warmUp(); };
  box.appendChild(up);
  if (state.sets.length) chooseSet(state.sets[0].id);
}

function markActive(id) {
  document.querySelectorAll(".set").forEach(b => b.classList.toggle("active", b.dataset.id === id));
}

function chooseSet(id) {
  state.set = state.sets.find(s => s.id === id);
  markActive(id);
  $("#own").hidden = true;
  state.wall = { example: state.set.wall };
  state.climber = { example: state.set.climbers[0] };
  state.route = null;
  renderClimbers();
  run();
}

function renderClimbers() {
  const box = $("#climbers");
  box.innerHTML = "";
  const list = state.set?.climbers || [];
  if (list.length < 2) return;
  box.append("Through the climb");
  list.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = state.climber?.example === c ? "active" : "";
    b.title = `Moment ${i + 1} of ${list.length}`;
    b.innerHTML = `<img src="/examples/${c}" alt=""><span class="n">${i + 1}</span>`;
    b.onclick = () => showMoment(i);
    box.appendChild(b);
  });
  const at = list.indexOf(state.climber?.example);
  const next = document.createElement("button");
  next.className = "step";
  next.textContent = at < list.length - 1 ? "Next moment →" : "↺ Start";
  next.onclick = () => showMoment((at + 1) % list.length);
  box.appendChild(next);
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
  if (e.target.closest?.("input, textarea") || !state.set) return;
  const at = state.set.climbers.indexOf(state.climber?.example);
  if (e.key === "ArrowRight") showMoment(at + 1);
  if (e.key === "ArrowLeft") showMoment(at - 1);
});

function useOwnPhotos() {
  const c = $("#ownClimber").files[0];
  if (!c) return;
  const w = $("#ownWall").files[0];
  state.set = null;
  markActive("own");
  state.climber = { file: c, url: URL.createObjectURL(c) };
  state.wall = w ? { file: w, url: URL.createObjectURL(w) } : state.climber;
  state.route = null;
  renderClimbers();
  run();
}

/* ----------------------------------------------------------------- pipeline */

async function run({ keepHolds = false } = {}) {
  const my = ++state.token;
  if (!keepHolds) state.holds = null;
  state.pose = null; state.rec = null;
  busy(true, "Reading the wall…");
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
    body: JSON.stringify({ holds, people: pose.people.map(p => p.poses), track: state.route, top_k: 3,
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
  state.rec = rec;
  render();
}

function pickRoute(track) {
  state.route = track;
  state.view = "move";
  nextMove().catch(e => renderAnswer(e.message));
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
}

function renderStage() {
  setTabs();
  const { holds, pose, view } = state;
  const showWall = view === "holds";
  const src = showWall ? state.wall : state.climber;
  const dims = showWall ? holds : pose;
  const img = $("#stage img"), svg = $("#stage svg");
  if (img.getAttribute("src") !== srcUrl(src)) img.src = srcUrl(src);
  svg.innerHTML = "";
  if (!dims) return;
  const W = dims.image_width, H = dims.image_height, u = unit(W, H);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  if (view === "holds") drawHoldsView(svg, u);
  else if (view === "climber") drawClimberView(svg, u);
  else drawMoveView(svg, W, H, u);
  $("#caption").textContent = CAPTIONS[view](view === "climber" ? pose : holds);
}

function drawHoldsView(svg, u) {
  const { holds, rec } = state;
  const active = rec?.track;
  for (const r of holds.rocks) {
    const col = vivid(trackOf(holds, r.track).colour);
    const on = active === undefined || r.track === active;
    const g = el("g", { class: "hold", opacity: on ? 1 : 0.35 }, svg);
    holdShape(g, r, { fill: "none", stroke: "rgba(0,0,0,.55)", "stroke-width": 5 * u });
    holdShape(g, r, { fill: col, "fill-opacity": on ? 0.2 : 0.05, stroke: col, "stroke-width": 2.6 * u });
    g.onclick = () => pickRoute(r.track);
  }
}

function drawClimberView(svg, u) {
  for (const p of state.pose.people) drawSkeleton(svg, p, u);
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
    g.onclick = () => pickRoute(r.track);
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
    // everything in reach, faintly
    const reach = new Set(Object.values(opts).flat());
    for (const id of reach) {
      if (byId[id]) holdShape(layer, byId[id], { fill: "none", stroke: "#fff", "stroke-opacity": 0.7,
        "stroke-width": 2 * u, "stroke-dasharray": `${6 * u} ${4 * u}` }, sx, sy);
    }
    // likely moves: #1 bold, #2-3 thin and numbered (or only the hovered one)
    const likely = (rec.likely || []).map((m, i) => ({ ...m, i }))
      .filter(m => state.focusMove === null || m.i === state.focusMove).reverse();
    for (const m of likely) {
      if (!byId[m.from] || !byId[m.to]) continue;
      const [x1, y1] = ctr(m.from), [x2, y2] = ctr(m.to);
      const top = m.i === 0 || state.focusMove === m.i;
      const c = top ? ACCENT : "#fff";
      holdShape(layer, byId[m.to], { fill: c, "fill-opacity": top ? 0.35 : 0.15, stroke: c,
        "stroke-width": (top ? 4 : 2.5) * u }, sx, sy);
      arrow(layer, x1, y1, x2, y2, { color: c, width: (top ? 6 : 2.5) * u, head: (top ? 24 : 14) * u, u });
      badge(layer, x2 + byId[m.to].bbox[2] * sx / 2 + 6 * u, y2 - byId[m.to].bbox[3] * sy / 2, String(m.i + 1), u,
        { r: 11, fill: top ? ACCENT : "#fff", color: top ? "#fff" : "#111" });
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
  $("#limbs").innerHTML = "";
  $("#likely").innerHTML = "";
  set("#accuracy", "");
  $("#route").innerHTML = "";
  const empty = (title, detail) => { box.classList.add("empty"); set("#headline", title); set("#detail", detail || ""); };

  if (error) return empty("Something went wrong", error);
  if (!holds || !pose) return empty("Working on it…");
  if (!pose.people.length) return empty("No climber found", "Pick a photo with someone on the wall.");

  const t = rec && trackOf(holds, rec.track);
  if (t) {
    $("#route").innerHTML = `<span class="sw" style="background:${realColor(t.colour)}"></span>
      <span>${t.name[0].toUpperCase() + t.name.slice(1)} route
      <small>${rec.track_auto ? "Picked from where the hands and feet are" : "You picked this route"}</small></span>`;
  }
  if (rec?.off_route) {
    return empty(rec.track_auto ? "Can't place the climber" : "Not on this route",
      rec.message + (rec.track_auto ? " Try another photo." : " Tap a hold they're on."));
  }
  if (!rec?.options) return empty("No options found", rec?.message || "");

  const all = new Set(Object.values(rec.options).flat());
  const likely = rec.likely || [];
  if (likely.length) {
    const top = likely[0];
    set("#headline", `${top.label} ${moveWords(top, holds)[0]}`);
    likely.forEach((m, i) => {
      const [glyph, words] = moveWords(m, holds);
      const li = document.createElement("li");
      li.innerHTML = `<span class="rk">${i + 1}</span>
        <span class="what">${m.label} ${glyph}<small>${words}</small></span>
        <span class="pct">${Math.round(m.p * 100)}%</span>
        <span class="bar"><i style="width:${Math.max(3, m.p * 100).toFixed(0)}%"></i></span>`;
      const show = on => {
        state.focusMove = on ? i : null; state.focus = null;
        if (on) state.view = "move";
        document.querySelectorAll("#likely li").forEach(x => x.classList.toggle("on", on && x === li));
        renderStage();
      };
      li.onmouseenter = () => show(true);
      li.onmouseleave = () => show(false);
      li.onclick = () => show(state.focusMove !== i);
      $("#likely").appendChild(li);
    });
    const mt = rec.likely_metrics;
    if (mt) set("#accuracy", `Tested on climbs it never saw, the real move was in its top 3 ` +
      `${Math.round(mt.climber.top3 * 100)}% of the time for a new climber and ` +
      `${Math.round(mt.route.top3 * 100)}% on a new route.`);
  } else {
    set("#headline", all.size ? "No ranking available" : "Nothing in reach");
  }
  set("#detail", all.size ? `${all.size} holds on the route are within reach. Hover or tap a hand or foot to see its options.`
    : "Nothing on this route is within reach from here.");
  for (const limb of LIMB_ORDER) {
    const n = (rec.options[limb] || []).length;
    const li = document.createElement("li");
    li.className = n ? "" : "none";
    li.innerHTML = `<span class="dot" style="background:${limbColour(limb)}"></span>${LIMB_NAME[limb]}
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
    $("#limbs").appendChild(li);
  }
}

/* ------------------------------------------------------------------- wire */

document.querySelectorAll(".tabs button").forEach(b => {
  b.onclick = () => { state.view = b.dataset.view; renderStage(); };
});
$("#ownClimber").onchange = useOwnPhotos;
$("#ownWall").onchange = useOwnPhotos;
loadSets();
