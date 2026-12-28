// Dyno timing game. Mounts into #dyno (see the inline script in index.html). All code lives in this IIFE.
(() => {
  const root = document.getElementById("dyno");
  if (!root) return;

  // ---------- data / levels ----------
  const N = 8, ACCENT = "#ff5a1f", INK = "#18181b";
  const LV = [  // sweep = seconds per pass, zone = share of the bar, dy = hold spacing, dx = sideways step (world units, wall is 100 wide)
    { kinds: ["jug"], size: 15, sweep: 1.4, zone: .26, dy: 16, dx: [6, 14], col: "#f2c230", seed: 11 },
    { kinds: ["jug", "edge"], size: 13, sweep: 1.15, zone: .225, dy: 18, dx: [8, 16], col: "#3fae5a", seed: 23 },
    { kinds: ["edge", "sloper"], size: 12, sweep: .95, zone: .19, dy: 20, dx: [10, 19], col: "#3a7bd5", seed: 37 },
    { kinds: ["edge", "crimp"], size: 10, sweep: .78, zone: .155, dy: 22, dx: [12, 22], col: "#8b5cf6", seed: 41 },
    { kinds: ["crimp", "sloper"], size: 9, sweep: .6, zone: .12, dy: 25, dx: [14, 26], col: "#55555f", seed: 59 },
  ];
  const KIND_SCALE = { jug: 1, sloper: 1.05, edge: 1.15, crimp: .75 };
  const FIRST_Y = 48, SC = .3;  // SC = world units per SVG unit of Chalky (his head is about 1.45x a V1 jug)
  let shapes = null;

  const rngOf = seed => () => { // mulberry32
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const pick = (r, a) => a[Math.floor(r() * a.length)];

  function buildWall(L) {
    const c = LV[L - 1], r = rngOf(c.seed), holds = [];
    let sgn = r() < .5 ? -1 : 1;
    for (let i = 0; i < N; i++) {
      let x = 50;
      if (i) {
        if (r() < .75) sgn = -sgn;
        x = Math.min(80, Math.max(20, holds[i - 1].x + sgn * (c.dx[0] + r() * (c.dx[1] - c.dx[0]))));
        if (x === 20 || x === 80) sgn = x === 20 ? 1 : -1;
      }
      const kind = pick(r, c.kinds);
      const rot = (kind === "edge" ? .25 : 6.28) * (r() - .5);
      holds.push({ x, y: FIRST_Y + i * c.dy, kind, shape: pick(r, shapes[kind]), size: c.size * KIND_SCALE[kind], rot });
    }
    const extra = [];  // faint off-route holds for texture
    const top = holds[N - 1].y + 40;
    for (let k = 0; k < 28; k++) {
      const x = 6 + r() * 88, y = 14 + r() * top, kind = pick(r, Object.keys(shapes));
      if (holds.some(h => Math.hypot(h.x - x, h.y - y) < 15)) continue;
      extra.push({ x, y, shape: pick(r, shapes[kind]), size: 6 + r() * 6, rot: r() * 6.28 });
    }
    return { holds, extra };
  }

  // ---------- Chalky (one part list drives both the canvas drawing and the inline SVG) ----------
  const GRN = "#7cc48a", CREAM = "#f4f2ee", BELT = ["#c2410c", 5];
  // [group, kind (p path, e ellipse cx cy rx ry, r rect x y w h rx), geometry, fill, stroke (undefined = ink 3, 0 = none, [colour, width])]
  const PARTS = [
    ["tail", "p", "M78 84 Q106 78 112 98 Q98 98 82 108Z", GRN], ["legl", "r", [40, 98, 15, 17, 7.5], GRN], ["legr", "r", [65, 98, 15, 17, 7.5], GRN],
    ["body", "e", [60, 88, 27, 22], GRN], ["body", "e", [60, 93, 16, 14], CREAM, 0], ["body", "p", "M37 98 Q60 107 83 98", "none", BELT],
    ["bag", "p", "M73 101h14l2 11q0 4-4 4h-10q-4 0-4-4z", "#fff"], ["bag", "r", [72, 97, 16, 6, 3], ACCENT],
    ["arml", "r", [27, 78, 9, 15, 4.5], GRN], ["armr", "r", [84, 78, 9, 15, 4.5], GRN],
    ["head", "e", [47, 26, 6, 6], ACCENT], ["head", "e", [60, 22, 6.5, 6.5], ACCENT], ["head", "e", [73, 26, 6, 6], ACCENT], ["head", "e", [60, 50, 33, 27], GRN],
    ["head", "e", [34, 62, 5, 5], "#ffb08a", 0], ["head", "e", [86, 62, 5, 5], "#ffb08a", 0],
    ["eye", "e", [47, 50, 9, 10.5], "#fff"], ["eye", "e", [49, 52, 6, 6], INK, 0], ["eye", "e", [51, 49.5, 2.2, 2.2], "#fff", 0],
    ["eye", "e", [73, 50, 9, 10.5], "#fff"], ["eye", "e", [71, 52, 6, 6], INK, 0], ["eye", "e", [73, 49.5, 2.2, 2.2], "#fff", 0],
    ["head", "e", [57, 57, 1.5, 1.5], INK, 0], ["head", "e", [63, 57, 1.5, 1.5], INK, 0],
    ["mouth", "p", "M52 62 Q60 70 68 62", "none"], ["mouth", "p", "M52.9 63.8 l2.3 4.3 l2.3 -3.5", "#fff", [INK, 1.8]], ["mouth", "p", "M62.5 64.6 l2.3 3.5 l2.3 -4.3", "#fff", [INK, 1.8]],
    ["mouthO", "e", [60, 66, 5, 6], INK],
  ].map(([g, k, a, f, st]) => {
    const p = k === "p" ? new Path2D(a) : new Path2D();
    if (k === "e") p.ellipse(a[0], a[1], a[2], a[3], 0, 0, 7); else if (k === "r") p.roundRect(a[0], a[1], a[2], a[3], a[4]);
    return [g, k, a, f, st, p];
  });
  const HOLDY = 12;  // SVG y that sits on the hold: his arms only reach his cheeks, so the hold peeks out above his head
  const PV = { tail: [80, 96], legl: [47, 100], legr: [73, 100], arml: [31.5, 80], armr: [88.5, 80], head: [60, 72] };
  const AN = { tail: "tail", legl: "ll", legr: "lr", arml: "al", armr: "ar", head: "head" };  // part group -> angle in a pose
  const POSE = {  // limb angles in degrees (clockwise); al/ar = screen-left/right arm
    hang: { al: 145, ar: -145, ll: 8, lr: -8, tail: -6, head: 0 },
    reach: { al: 165, ar: -165, ll: 40, lr: -40, tail: 10, head: -6 },
    one: { al: 145, ar: -60, ll: 14, lr: -14, tail: -10, head: 6 },
    fall: { al: 128, ar: -70, ll: -32, lr: 38, tail: -26, head: -10, O: 1 },
    cheer: { al: 128, ar: -128, ll: 0, lr: 0, tail: -6, head: 0 },
    stand: { al: 4, ar: -4, ll: 2, lr: -2, tail: -6, head: 0 },
    wave: { al: 4, ar: -130, ll: 2, lr: -2, tail: -6, head: 4, wave: 1 },
    dazed: { al: 50, ar: -40, ll: 60, lr: -50, tail: -12, head: -12, O: 1, rot: 12 },
  };
  function chalkyPose(name, t) {  // t = 0 gives the still pose (used for the SVGs and for reduced motion)
    const P = { ...POSE[name] }, f = Math.sin(t * 13), w = Math.sin(t * 3.2);
    if (name === "hang" || name === "cheer") P.tail += 8 * w;
    if (name === "hang" && t % 4 > 3.85) P.blink = .1;
    if (name === "one") { P.ar += 40 * f; P.lr += 12 * f; P.ll -= 12 * f; }
    if (name === "fall") { P.al += 22 * f; P.ar -= 22 * Math.cos(t * 11); P.ll += 10 * f; }
    P.dy = name === "cheer" ? -7 * Math.abs(Math.sin(t * 6)) : 0;
    return P;
  }
  const ops = (g, P) => {  // [angle, pivotX, pivotY, scaleY?] steps for a part group, outermost first
    const b = g === "eye" || g === "mouth" || g === "mouthO" ? "head" : g, r = [];
    if (PV[b] && P[AN[b]]) r.push([P[AN[b]], ...PV[b]]);
    if (g === "eye" && P.blink) r.push([0, 60, 50, P.blink]);
    return r;
  };
  const shown = (g, P) => !(g === "mouth" && P.O || g === "mouthO" && !P.O);
  // Draws Chalky on a canvas. (x, y) = where his hands meet in px, scale = px per SVG unit, a = body swing in radians.
  function drawChalky(c, x, y, scale, name, t, a = 0) {
    const P = chalkyPose(name, t);
    c.save(); c.translate(x, y); c.rotate(-a); c.scale(scale, scale); c.translate(-60, -HOLDY + P.dy);
    c.lineJoin = c.lineCap = "round";
    PARTS.forEach(([g, , , fill, st, path]) => {
      if (!shown(g, P)) return;
      c.save();
      ops(g, P).forEach(([deg, px, py, sy]) => { c.translate(px, py); sy ? c.scale(1, sy) : c.rotate(deg * Math.PI / 180); c.translate(-px, -py); });
      if (fill !== "none") { c.fillStyle = fill; c.fill(path); }
      if (st !== 0) { c.strokeStyle = st ? st[0] : INK; c.lineWidth = st ? st[1] : 3; c.stroke(path); }
      c.restore();
    });
    c.restore();
  }
  // The same drawing as inline SVG, for the start, help and end screens. A label makes it an image; no label hides it from screen readers.
  function chalkySVG(name, size, label) {
    const P = chalkyPose(name, 0);
    const parts = PARTS.map(([g, k, a, fill, st]) => {
      if (!shown(g, P)) return "";
      const tr = ops(g, P).map(([deg, x, y, sy]) => sy ? `translate(${x} ${y}) scale(1 ${sy}) translate(${-x} ${-y})` : `rotate(${deg} ${x} ${y})`).join(" ");
      const geo = k === "p" ? `path d="${a}"` : k === "e" ? `ellipse cx="${a[0]}" cy="${a[1]}" rx="${a[2]}" ry="${a[3]}"` : `rect x="${a[0]}" y="${a[1]}" width="${a[2]}" height="${a[3]}" rx="${a[4]}"`;
      const el = `<${geo} fill="${fill}" stroke="${st === 0 ? "none" : st ? st[0] : INK}" stroke-width="${st ? st[1] : 3}"${tr ? ` transform="${tr}"` : ""}/>`;
      return P.wave && g === "armr" ? `<g class="dy-wave">${el}</g>` : el;
    }).join("");
    const dizzy = name === "dazed" ? `<path d="M14 18q5-8 10 0M92 8q5-8 10 0M104 30q5-8 10 0" stroke="${INK}" stroke-width="2.5" fill="none"/>` : "";
    return `<svg class="dy-ch" viewBox="0 0 120 120" width="${size}" height="${size}" ${label ? `role="img" aria-label="${label}"` : 'aria-hidden="true"'} focusable="false">${dizzy}<g transform="rotate(${P.rot || 0} 60 104)">${parts}</g></svg>`;
  }

  // ---------- state ----------
  const reduceMq = matchMedia("(prefers-reduced-motion: reduce)");
  let reduce = reduceMq.matches;
  reduceMq.addEventListener("change", e => { reduce = e.matches; });

  const S = { screen: "start", L: 1, idx: 0, score: 0, perf: 0, busy: false, wall: null,
    pose: { x: 50, y: FIRST_Y, a: 0 }, mode: "hang", cam: -8, phase: 0, zc: .5, zw: .2, period: 1, anim: null, raf: 0, last: 0 };
  const loadBest = () => { try { return JSON.parse(localStorage.getItem("dyno.best")) || {}; } catch { return {}; } };
  // Levels open in order: topping a level opens the next one.
  const unlocked = () => Math.min(5, Math.max(1, parseInt(localStorage.getItem("dyno.unlocked"), 10) || 1));
  const unlock = L => { if (L > unlocked()) try { localStorage.setItem("dyno.unlocked", String(Math.min(5, L))); } catch {} };

  // ---------- DOM ----------
  const h = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const card = h("div", "dy-card");
  const start = h("div", "dy-start");
  const game = h("div", "dy-game"); game.hidden = true;
  const hud = h("div", "dy-hud");
  const stage = h("div", "dy-stage");
  const cv = h("canvas", "dy-canvas"); cv.setAttribute("role", "img");
  const fb = h("div", "dy-fb"); fb.setAttribute("aria-hidden", "true");
  const endBox = h("div", "dy-end"); endBox.hidden = true;
  const ctl = h("div", "dy-ctl");
  const bar = h("canvas", "dy-bar"); bar.setAttribute("aria-hidden", "true");
  const btn = h("button", "cta dy-act", "Dyno"); btn.type = "button";
  const live = h("div", "dy-live"); live.setAttribute("aria-live", "polite");
  stage.append(cv, fb, endBox); ctl.append(bar, btn); game.append(hud, stage, ctl);
  card.append(start, game, live); root.append(card);
  const ctx = cv.getContext("2d"), bctx = bar.getContext("2d");
  const say = t => { live.textContent = ""; setTimeout(() => { live.textContent = t; }, 30); };

  // ---------- start screen ----------
  const HOLD = ["M6 30Q4 6 30 3Q56 4 55 30Q54 53 30 53Q8 53 6 30Z", "M3 14Q3 9 9 9L51 7Q57 7 57 13L57 41Q57 47 51 47L9 49Q3 49 3 43Z", "M3 48Q1 22 30 10Q59 22 57 48Q30 54 3 48Z",
    "M8 16Q8 12 13 12L47 11Q52 11 52 16L52 38Q52 43 47 43L13 44Q8 44 8 39Z", "M11 19Q11 16 15 16L45 16Q49 16 49 19L49 35Q49 38 45 38L15 38Q11 38 11 35Z"];  // jug, edge, sloper, small edge, crimp silhouettes
  const holdBtn = (i, inner) => `<span class="dy-h"><svg viewBox="0 0 60 56" aria-hidden="true"><path d="${HOLD[i - 1]}"/></svg><b>V${i}</b></span>${inner}`;
  const LOCK = '<svg class="dy-lock" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false"><rect x="3" y="7" width="10" height="7" rx="1.5" fill="currentColor"/><path d="M5 7V5a3 3 0 0 1 6 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';
  let helpBtn = null;
  const help = h("dialog", "dy-help", `${chalkySVG("stand", 64)}<h3 id="dy-help-t">How to play</h3><ol>
    <li>Tap, click or press Space when the marker is in the hatched zone.</li>
    <li>The middle of the zone is Perfect (3 points). The edge is One hand (1 point). Miss and you fall.</li>
    <li>Top a level to open the next one.</li></ol>
    <p class="dy-credit">Hold shapes traced from ClimbInst (CC BY-NC-SA 4.0).</p>
    <button type="button" class="cta dy-close">Close</button>`);
  help.setAttribute("aria-labelledby", "dy-help-t");
  card.append(help);
  const closeBtn = help.querySelector(".dy-close");
  const openHelp = () => { if (!help.open) help.showModal(); closeBtn.focus(); };
  closeBtn.onclick = () => help.close();
  help.addEventListener("click", e => { if (e.target === help) help.close(); });
  help.addEventListener("close", () => { if (helpBtn && !root.hidden && S.screen === "start") helpBtn.focus(); });
  const firstVisit = () => {
    let seen = true;
    try { seen = !!localStorage.getItem("dyno.seenHelp"); localStorage.setItem("dyno.seenHelp", "1"); } catch {}
    if (!seen && !root.hidden && S.screen === "start") openHelp();
  };
  function showStart() {
    stop(); S.screen = "start"; game.hidden = true; start.hidden = false;
    const best = loadBest(), open = unlocked();
    if (S.L > open) S.L = open;
    start.innerHTML = `${chalkySVG("wave", 140, "Chalky the dinosaur waving")}<h2>Dyno</h2>
      <div class="dy-levels" role="group" aria-label="Level">${[1, 2, 3, 4, 5].map(i =>
        i > open
          ? `<button type="button" data-l="${i}" disabled aria-label="V${i}, locked">${holdBtn(i, LOCK)}</button>`
          : `<button type="button" data-l="${i}" aria-pressed="${i === S.L}" style="--hc:${LV[i - 1].col};--tc:${i < 3 ? INK : "#fff"}">${holdBtn(i, `<span>${best["V" + i] ? "Best " + best["V" + i].score : ""}</span>`)}</button>`).join("")}</div>
      <button type="button" class="cta dy-play">Play</button>
      <button type="button" class="dy-alt dy-help-btn"><i class="dy-q" aria-hidden="true">?</i>How to play</button>`;
    helpBtn = start.querySelector(".dy-help-btn"); helpBtn.onclick = openHelp;
    const play = start.querySelector(".dy-play");
    if (!shapes) { play.disabled = true; load().then(ok => { if (ok) play.disabled = false; else play.insertAdjacentHTML("afterend", '<p class="dy-err">Could not load the hold shapes. Reload the page to try again.</p>'); }); }
    start.querySelectorAll("[data-l]:not(:disabled)").forEach(b => b.onclick = () => {
      S.L = +b.dataset.l; start.querySelectorAll("[data-l]:not(:disabled)").forEach(o => o.setAttribute("aria-pressed", o === b));
    });
    play.onclick = () => startRun(S.L);
  }
  const load = () => shapes ? Promise.resolve(true) : fetch("/static/game/holds.json").then(r => r.json()).then(j => { shapes = j.classes; return true; }, () => false);

  // ---------- run ----------
  function startRun(L) {
    S.L = L; S.wall = buildWall(L); S.idx = 0; S.score = S.perf = 0; S.busy = false; S.anim = null;
    const h0 = S.wall.holds[0]; S.pose = { x: h0.x, y: h0.y, a: 0 }; S.mode = "hang";
    S.cam = -8; S.phase = 0; newZone();
    S.screen = "play"; start.hidden = true; game.hidden = false; endBox.hidden = true; btn.disabled = false; fb.classList.remove("show");
    card.scrollIntoView({ block: "start" });
    resize(); hudUpdate(); describe(); btn.focus({ preventScroll: true }); resume();
  }
  function newZone() {
    const c = LV[S.L - 1];
    S.period = Math.max(.4, c.sweep / Math.pow(1.08, S.idx));
    S.zw = Math.max(.08, c.zone * Math.pow(.92, S.idx));
    S.zc = .12 + S.zw / 2 + Math.random() * (.76 - S.zw);
  }
  const pos = () => 1 - Math.abs(1 - (S.phase % 2));
  function hudUpdate() {
    hud.innerHTML = [["Level", "V" + S.L], ["Holds", `${S.idx + 1}/${N}`], ["Score", S.score]]
      .map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
  }
  function describe() {
    const { holds } = S.wall, c = holds[S.idx], n = holds[S.idx + 1];
    const dir = !n ? "" : `, next hold up and ${n.x < c.x - 2 ? "left" : n.x > c.x + 2 ? "right" : "straight ahead"}`;
    cv.setAttribute("aria-label", `Climber on hold ${S.idx + 1} of ${N}${dir}`);
  }
  function feedback(word) {
    const k = word[0].toLowerCase(), n = { p: 10, o: 4, f: 4 }[k];  // k: p(erfect), o(ne hand), f(all)
    fb.className = "dy-fb"; void fb.offsetWidth; fb.className = "dy-fb show " + k;
    const txt = { p: "PERFECT!", o: "ONE HAND", f: "OOPS!" }[k];
    fb.innerHTML = `<b data-t="${txt}">${txt}</b>` + Array.from({ length: n }, (_, i) => {
      const a = (i / n) * 6.28 + .4, d = 62 + (i % 3) * 14;
      return `<i class="${k === "f" ? "x" : k === "p" && i % 5 > 2 ? "st" : "pf"}" style="--dx:${Math.round(Math.cos(a) * d * 1.5)}px;--dy:${Math.round(Math.sin(a) * d * .8)}px"></i>`;
    }).join("");
    clearTimeout(feedback.t); feedback.t = setTimeout(() => fb.classList.remove("show"), 1000);
    say(`${word}. ${S.idx + 1} holds.`);
  }

  function act() {
    if (S.screen !== "play" || S.busy) return;
    const d = Math.abs(pos() - S.zc), hit = d <= S.zw / 2, perfect = d <= S.zw * .15;
    S.busy = true;
    if (!hit) return fall();
    S.idx++;
    S.score += perfect ? 3 : 1; if (perfect) S.perf++;
    const word = perfect ? "Perfect" : "One hand";
    hudUpdate(); feedback(word); describe();
    const t = S.wall.holds[S.idx], p0 = { ...S.pose }, dir = t.x < p0.x ? -1 : 1;
    const done = () => {
      S.pose = { x: t.x, y: t.y, a: 0 }; S.mode = "hang";
      if (S.idx === N - 1) S.mode = "cheer";
      if (S.idx === N - 1) return setTimeout(() => finish(true), reduce ? 400 : 700);
      newZone(); S.busy = false;
    };
    if (reduce) { S.pose = { x: t.x, y: t.y, a: 0 }; S.mode = perfect ? "hang" : "one"; return anim(200, () => {}, done); }
    S.mode = "reach";
    anim(350, p => {  // ease-out with a slight overshoot, plus an arc
      const e = 1 + 2.2 * Math.pow(p - 1, 3) + 1.2 * Math.pow(p - 1, 2);
      S.pose = { x: p0.x + (t.x - p0.x) * e, y: p0.y + (t.y - p0.y) * e + Math.sin(Math.PI * p) * 7, a: dir * .2 * Math.sin(Math.PI * p) };
    }, () => {
      if (perfect) return done();
      anim(650, q => { S.mode = q < .75 ? "one" : "hang"; S.pose = { x: t.x, y: t.y, a: dir * .5 * Math.exp(-4.5 * q * 1.5) * Math.cos(q * 18) }; }, done);
    });
  }
  function fall() {
    feedback("Fall"); S.mode = "fall";
    const p0 = { ...S.pose }, endY = 18, dir = p0.x > 50 ? -1 : 1;
    const fd = reduce ? 0 : 450 + 450 * Math.min(1, (p0.y - endY) / 140);
    if (reduce) S.pose = { x: p0.x, y: endY, a: dir * 1.3 };
    anim(fd + (reduce ? 300 : 320), (p, ms) => {
      if (reduce) return;
      if (ms < fd) { const q = ms / fd; S.pose = { x: p0.x, y: p0.y + (endY - p0.y) * q * q, a: dir * 1.3 * q }; }
      else S.pose = { x: p0.x, y: endY + 4 * Math.sin(Math.PI * Math.min(1, (ms - fd) / 320)), a: dir * 1.3 };
    }, () => finish(false));
  }
  function anim(dur, fn, done) { S.anim = { t0: performance.now(), dur, fn, done }; }

  // ---------- end screen ----------
  function finish(topped) {
    S.busy = true; S.screen = "end"; btn.disabled = true;
    const holds = S.idx + 1, key = "V" + S.L, best = loadBest(), prev = best[key];
    if (topped) unlock(S.L + 1);
    const isBest = !prev || S.score > prev.score;
    if (isBest) { best[key] = { score: S.score, holds, perfects: S.perf }; try { localStorage.setItem("dyno.best", JSON.stringify(best)); } catch {} }
    const title = topped ? `Topped ${key}!` : `Fell at hold ${holds + 1}`;
    S.mode = topped ? "cheer" : "fall";
    endBox.innerHTML = `${chalkySVG(topped ? "cheer" : "dazed", 96)}<h2>${title}</h2><dl>${[["Holds", `${holds}/${N}`], ["Perfects", S.perf], ["Score", S.score]]
      .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>${isBest && S.score ? '<p class="dy-new">New best</p>' : ""}
      <div class="dy-btns">${topped && S.L < 5 ? '<button type="button" class="cta dy-next">Next level</button><button type="button" class="dy-alt dy-again">Play again</button>' : '<button type="button" class="cta dy-again">Play again</button>'}
      <button type="button" class="dy-alt dy-change">Levels</button></div>`;
    endBox.hidden = false;
    const q = s => endBox.querySelector(s);
    q(".dy-again").onclick = () => startRun(S.L);
    if (q(".dy-next")) q(".dy-next").onclick = () => startRun(S.L + 1);
    q(".dy-change").onclick = () => { showStart(); start.querySelector("[aria-pressed=true]").focus(); };
    (q(".dy-next") || q(".dy-again")).focus(); say(`${title}. ${S.score} points.`);
    stop(); draw();
  }

  // ---------- drawing ----------
  let W = 0, H = 0, dpr = 1, BW = 0;
  function fit(c, w, hh) { c.width = Math.round(w * dpr); c.height = Math.round(hh * dpr); }
  function resize() {
    if (game.hidden) return;
    dpr = window.devicePixelRatio || 1;
    W = cv.clientWidth; H = cv.clientHeight; BW = bar.clientWidth;
    if (!W) return;
    fit(cv, W, H); fit(bar, BW, bar.clientHeight); draw();
  }
  function polygon(c, h, x, y) {
    const cs = Math.cos(h.rot), sn = Math.sin(h.rot);
    c.beginPath();
    h.shape.forEach(([px, py], i) => {
      const u = px * h.size, v = -py * h.size;
      c[i ? "lineTo" : "moveTo"](x + u * cs - v * sn, y + u * sn + v * cs);
    });
    c.closePath();
  }
  function draw() {
    if (!W || !S.wall) return;
    const k = dpr * (W / 100), vh = H / (W / 100), cam = S.cam;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#e4ddd0"; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.setTransform(k, 0, 0, -k, 0, dpr * H + cam * k);
    ctx.fillStyle = "#b9b09d";  // bolt holes
    for (let y = Math.max(6, Math.floor(cam / 12) * 12 + 6); y < cam + vh + 12; y += 12) for (let x = 6; x < 100; x += 12) { ctx.beginPath(); ctx.arc(x, y, .55, 0, 7); ctx.fill(); }
    ctx.lineJoin = "round";
    ctx.fillStyle = "#cfc9bc"; ctx.strokeStyle = "#bdb6a8"; ctx.lineWidth = .3;
    S.wall.extra.forEach(e => { polygon(ctx, e, e.x, e.y); ctx.fill(); ctx.stroke(); });
    const c = LV[S.L - 1], next = S.wall.holds[S.idx + 1];
    S.wall.holds.forEach(o => {
      polygon(ctx, o, o.x, o.y);
      if (o === next) { ctx.strokeStyle = ACCENT; ctx.lineWidth = 2.2; ctx.stroke(); }
      ctx.fillStyle = c.col; ctx.fill(); ctx.strokeStyle = INK; ctx.lineWidth = .5; ctx.stroke();
    });
    ctx.fillStyle = "#4f6272"; ctx.fillRect(0, -30, 100, 36); ctx.fillStyle = "#657b8e"; ctx.fillRect(0, 3.5, 100, 2.5);  // mat
    ctx.strokeStyle = "#3d4b58"; ctx.lineWidth = .4; ctx.beginPath();
    for (let x = 25; x < 100; x += 25) { ctx.moveTo(x, -30); ctx.lineTo(x, 3.5); }
    ctx.moveTo(0, 3.5); ctx.lineTo(100, 3.5); ctx.stroke();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    drawChalky(ctx, S.pose.x * k, dpr * (H - (S.pose.y - cam) * (W / 100)), SC * k, S.mode, reduce ? 0 : performance.now() / 1000, S.pose.a);
    // "Next" badge
    if (next) {
      const bx = next.x * k, by = dpr * (H - (next.y - cam) * (W / 100)) - next.size * k * .75 - 10 * dpr;
      ctx.font = `700 ${12 * dpr}px ${getComputedStyle(root).fontFamily}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const bw = 44 * dpr, bh = 20 * dpr;
      ctx.fillStyle = ACCENT; ctx.beginPath(); ctx.roundRect(bx - bw / 2, by - bh / 2, bw, bh, bh / 2); ctx.fill();
      ctx.fillStyle = INK; ctx.fillText("Next", bx, by + dpr * .5);
    }
    drawBar();
  }
  function drawBar() {
    const w = BW, bh = bar.clientHeight, c = bctx;
    if (!w) return;
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, bh);
    const x0 = 6, bw = w - 12, ty = 18, th = 34, zx = x0 + (S.zc - S.zw / 2) * bw, zw = S.zw * bw;
    c.fillStyle = "#efece5"; c.beginPath(); c.roundRect(x0, ty, bw, th, 17); c.fill();
    c.strokeStyle = "#cfc9bc"; c.lineWidth = 1; c.stroke();
    c.save(); c.beginPath(); c.rect(zx, ty, zw, th); c.clip();
    c.fillStyle = "#cfe9d6"; c.fillRect(zx, ty, zw, th);
    c.strokeStyle = "#2f7d46"; c.lineWidth = 1.5; c.beginPath();
    for (let x = zx - th; x < zx + zw; x += 7) { c.moveTo(x, ty + th); c.lineTo(x + th, ty); }
    c.stroke(); c.restore();
    c.strokeStyle = "#1f6b38"; c.lineWidth = 2; c.strokeRect(zx, ty, zw, th);
    const px = zx + zw * .35, pw = zw * .3;  // perfect band: centre 30% of the zone, marked by a tick at each edge
    c.strokeStyle = INK; c.lineWidth = 1.5; c.beginPath(); c.moveTo(px, ty - 5); c.lineTo(px, ty + th); c.moveTo(px + pw, ty - 5); c.lineTo(px + pw, ty + th); c.stroke();
    const m = x0 + pos() * bw;
    c.fillStyle = INK; c.strokeStyle = "#fff"; c.lineWidth = 2;
    c.beginPath(); c.roundRect(m - 3, ty - 5, 6, th + 10, 3); c.stroke(); c.fill();
    if (reduce && S.screen === "play" && !S.busy && Math.abs(pos() - S.zc) <= S.zw / 2) { c.fillStyle = "#c2410c"; c.font = `700 14px ${getComputedStyle(root).fontFamily}`; c.textBaseline = "alphabetic"; c.textAlign = "right"; c.fillText("Tap now", w - 6, 12); }
  }

  // ---------- loop ----------
  function frame(now) {
    const dt = Math.min(.05, (now - S.last) / 1000); S.last = now;
    if (S.screen === "play" && !S.busy) S.phase += dt / S.period;
    const a = S.anim;
    if (a) {
      const ms = now - a.t0;
      a.fn(Math.min(1, ms / a.dur), ms);
      if (ms >= a.dur) { S.anim = null; a.done(); }
    }
    const H_ = H / (W / 100), target = Math.max(-8, S.pose.y - H_ * .55);
    S.cam = reduce ? target : S.cam + (target - S.cam) * Math.min(1, dt * 6);
    draw();
    S.raf = requestAnimationFrame(frame);
  }
  function resume() { cancelAnimationFrame(S.raf); if (S.screen === "play") { S.last = performance.now(); S.raf = requestAnimationFrame(frame); } }
  function stop() { cancelAnimationFrame(S.raf); S.raf = 0; }

  // ---------- input ----------
  const press = e => { if (e.button === 0 || e.pointerType !== "mouse") { e.preventDefault(); act(); } };
  cv.addEventListener("pointerdown", press);
  btn.addEventListener("pointerdown", press);
  // Pointer and key presses are handled on press. A click with no pointer and no recent key press
  // comes from a screen reader or switch control, so it counts too.
  let lastKey = 0;
  btn.addEventListener("click", e => { e.preventDefault(); if (e.detail === 0 && performance.now() - lastKey > 600) act(); });
  document.addEventListener("keydown", e => {
    if (e.key === " " || e.key === "Enter") lastKey = performance.now();
    if (root.hidden || S.screen !== "play" || e.repeat || (e.key !== " " && e.key !== "Enter")) return;
    const t = e.target;
    if (t.closest && t.closest("input,textarea,select,[contenteditable]")) return;
    if (t.closest && t.closest("button,a") && t !== btn) return;
    e.preventDefault(); act();
  });
  new ResizeObserver(resize).observe(stage);
  window.addEventListener("modechange", e => {
    if (e.detail === "tool") { stop(); if (help.open) help.close(); }
    else if (S.screen === "play" && S.raf === 0) { S.phase = 0; resize(); resume(); }
    else if (e.detail === "dyno") resize();
  });

  showStart();
  firstVisit();
})();
