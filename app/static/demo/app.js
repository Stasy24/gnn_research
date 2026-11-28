"use strict";

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const PAD = 14;
const CLOSURES = new Set(["vertical_outage", "wing_closure"]);
const MODEL_NAMES = { gbdt: "бустинг", gnn: "GNN", table: "таблиця", classic: "класичний" };
const REASONS = {
  model_unavailable: "модель не завантажена",
  model_error: "модель повернула помилку",
  invalid_output: "модель повернула некоректні ваги",
  timeout: "модель не вклалась у бюджет часу",
};
const POI = new Set(["anchor", "food_court", "cinema", "restroom", "entrance", "atrium"]);
const CONNECTOR = { escalator_node: "Ескалатор", lift_node: "Ліфт", stairs_node: "Сходи" };

const S = { geo: null, dayInfo: null, view: "true", source: null, target: null, pickNext: "source",
            req: 0, timer: null, playing: null, floors: [], edgeEls: [], connEls: new Map() };

// ---------- helpers ----------
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};
const stepToTime = (t) => { const m = 600 + 5 * t; return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`; };
const timeToStep = (s) => { const [h, m] = s.split(":").map(Number); return Math.round((h * 60 + m - 600) / 5); };
const fmtDur = (s) => { s = Math.round(s); const m = Math.floor(s / 60); return m ? `${m} хв ${String(s % 60).padStart(2, "0")} с` : `${s} с`; };
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `HTTP ${r.status}`);
  return body;
}
function colors() {
  const cs = getComputedStyle(document.documentElement);
  const hex = (n) => { const v = cs.getPropertyValue(n).trim().replace("#", ""); return [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16)); };
  return { free: hex("--free"), busy: hex("--busy"), jam: hex("--jam"), corridor: cs.getPropertyValue("--corridor").trim() };
}
let PAL = colors();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { PAL = colors(); paint(); });
function heat(s) {
  // slowdown 1 = free flow, 1.5 = busy, >= 2 = jam
  const t = Math.max(0, Math.min(1, (s - 1) / 1.0));
  const [a, b, u] = t < 0.5 ? [PAL.free, PAL.busy, t / 0.5] : [PAL.busy, PAL.jam, (t - 0.5) / 0.5];
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * u)).join(",")})`;
}

// ---------- setup ----------
async function init() {
  const [status, malls] = await Promise.all([api("/api/status"), api("/api/malls")]);
  for (const opt of $("model").options) {
    const m = status.models[opt.value];
    if (!m || !m.available) opt.textContent += " (не завантажена)";
  }
  for (const m of malls) {
    const o = new Option(`ТРЦ ${m.seed}: ${m.floors} пов., ${m.nodes} вузлів`, m.seed);
    $("mall").add(o);
  }
  $("mall").addEventListener("change", loadMall);
  $("day").addEventListener("change", loadDay);
  $("events").addEventListener("change", loadDay);
  $("time").addEventListener("input", () => { updateClock(); schedule(); });
  for (const id of ["model", "accessible", "algorithm", "fault"]) $(id).addEventListener("change", () => schedule(0));
  $("source").addEventListener("change", () => { S.source = +$("source").value; schedule(0); });
  $("target").addEventListener("change", () => { S.target = +$("target").value; schedule(0); });
  for (const b of document.querySelectorAll(".seg button")) {
    b.addEventListener("click", () => {
      S.view = b.dataset.view;
      document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
      paint();
    });
  }
  $("play").addEventListener("click", togglePlay);
  await loadMall();
}

async function loadMall() {
  S.geo = await api(`/api/malls/${$("mall").value}`);
  buildFloors();
  fillPlaces();
  await loadDay();
}

function fillPlaces() {
  const nodes = S.geo.nodes;
  for (const id of ["source", "target"]) {
    const sel = $(id);
    sel.innerHTML = "";
    for (let f = 0; f < S.geo.floors; f++) {
      const g = document.createElement("optgroup");
      g.label = `Поверх ${f + 1}`;
      for (const n of nodes) if (n.label && n.floor === f) g.appendChild(new Option(n.label, n.id));
      sel.appendChild(g);
    }
  }
  const first = (t) => nodes.find((n) => n.type === t);
  const top = S.geo.floors - 1;
  S.source = (first("entrance") || nodes[0]).id;
  S.target = (nodes.find((n) => n.type === "cinema" && n.floor === top) || first("food_court") || nodes[nodes.length - 1]).id;
  setPlace("source", S.source);
  setPlace("target", S.target);
}

function setPlace(which, id) {
  const sel = $(which);
  if (![...sel.options].some((o) => +o.value === id)) {
    const n = S.geo.nodes[id];
    const o = new Option(`Точка ${id}`, id);
    sel.querySelector(`optgroup:nth-of-type(${n.floor + 1})`).appendChild(o);
  }
  sel.value = id;
  S[which] = id;
}

async function loadDay() {
  S.dayInfo = await api(`/api/malls/${$("mall").value}/day?day=${$("day").value}&events=${$("events").value}`);
  drawTimeline();
  const crowd = S.dayInfo.events.find((e) => !CLOSURES.has(e.kind));
  if (crowd) $("time").value = Math.round((timeToStep(crowd.start) + timeToStep(crowd.end)) / 2);
  updateClock();
  schedule(0);
}

// ---------- plan ----------
function buildFloors() {
  const box = $("floors");
  box.innerHTML = "";
  const { width: W, height: H, nodes, edges } = S.geo;
  const Y = (y) => H - y;
  S.floors = [];
  S.edgeEls = new Array(edges.length).fill(null);
  S.connEls = new Map();
  for (let f = S.geo.floors - 1; f >= 0; f--) {
    const card = document.createElement("div");
    card.className = "floor";
    const h = document.createElement("h3");
    h.innerHTML = `Поверх ${f + 1}<span></span>`;
    card.appendChild(h);
    const svg = el("svg", { viewBox: `${-PAD} ${-PAD} ${W + 2 * PAD} ${H + 2 * PAD}`, role: "img",
                            "aria-label": `План поверху ${f + 1}` });
    card.appendChild(svg);
    box.appendChild(card);
    const layers = {};
    for (const k of ["halo", "edges", "nodes", "routes", "pins"]) layers[k] = el("g", {}, svg);
    S.floors[f] = { svg, layers, title: h.querySelector("span") };
    svg.addEventListener("click", (ev) => pick(ev, f));
  }
  for (const e of edges) {
    const a = nodes[e.u], b = nodes[e.v];
    if (a.floor !== b.floor) {  // vertical edge: shown through its connector symbols
      for (const n of [a, b]) {
        if (!S.connEls.has(n.id)) S.connEls.set(n.id, []);
        S.connEls.get(n.id).push(e.id);
      }
      continue;
    }
    if (a.x === b.x && a.y === b.y) continue;  // link edge to a connector
    const w = 0.8 + (e.type === "door" ? 2.5 : e.type === "spoke" ? 8 : e.type === "entrance" ? 5 : 6) * 0.22;
    S.edgeEls[e.id] = el("line", { x1: a.x, y1: Y(a.y), x2: b.x, y2: Y(b.y), class: "edge", "stroke-width": w },
                         S.floors[a.floor].layers.edges);
  }
  const sensors = new Set(S.geo.sensors);
  for (const n of nodes) {
    const L = S.floors[n.floor].layers.nodes, x = n.x, y = Y(n.y);
    let shape;
    if (CONNECTOR[n.type]) {
      shape = n.type === "lift_node" ? el("rect", { x: x - 3, y: y - 3, width: 6, height: 6, class: "conn" }, L)
        : n.type === "escalator_node" ? el("path", { d: `M${x} ${y - 4}L${x + 4} ${y}L${x} ${y + 4}L${x - 4} ${y}Z`, class: "conn" }, L)
        : el("path", { d: `M${x} ${y - 4}L${x + 4} ${y + 3}L${x - 4} ${y + 3}Z`, class: "conn" }, L);
      S.connEls.set(n.id, { shape, edges: S.connEls.get(n.id) || [] });
      el("title", {}, shape).textContent = `${CONNECTOR[n.type]} (вузол ${n.id})`;
    } else if (n.type === "store") {
      shape = el("rect", { x: x - 2.2, y: y - 2.2, width: 4.4, height: 4.4, class: "node-store" }, L);
    } else if (POI.has(n.type)) {
      shape = el("circle", { cx: x, cy: y, r: n.type === "atrium" ? 3.2 : 2.6, class: "node-poi" }, L);
    }
    if (shape && n.label) el("title", {}, shape).textContent = n.label;
    if (sensors.has(n.id)) el("circle", { cx: x, cy: y, r: 4.6, class: "sensor" }, L);
  }
}

function pick(ev, f) {
  const svg = S.floors[f].svg;
  const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const H = S.geo.height;
  let best = null, bd = Infinity;
  for (const n of S.geo.nodes) {
    if (n.floor !== f) continue;
    const d = Math.hypot(n.x - p.x, H - n.y - p.y);
    if (d < bd) { bd = d; best = n; }
  }
  if (!best || bd > 15) return;
  setPlace(S.pickNext, best.id);
  S.pickNext = S.pickNext === "source" ? "target" : "source";
  schedule(0);
}

function paint() {
  if (!S.state) return;
  const vals = S.view === "true" ? S.state.true_slowdown : S.state.pred_slowdown;
  const closed = new Set(S.state.closed);
  S.edgeEls.forEach((line, i) => {
    if (!line) return;
    line.classList.toggle("closed", closed.has(i));
    line.style.stroke = closed.has(i) ? "" : heat(vals[i]);
  });
  for (const { shape, edges } of S.connEls.values()) {
    const isClosed = edges.some((i) => closed.has(i));
    const s = Math.max(1, ...edges.filter((i) => !closed.has(i)).map((i) => vals[i]));
    shape.style.fill = isClosed ? "var(--jam)" : heat(s);
  }
  // halo around the sources of active events (simulator truth, shown only in the "as it is" view)
  for (const f of S.floors) f.layers.halo.innerHTML = "";
  if (S.view === "true" && S.dayInfo) {
    const now = timeToStep(S.state.time);
    for (const e of S.dayInfo.events) {
      if (now < timeToStep(e.start) || now > timeToStep(e.end) || CLOSURES.has(e.kind)) continue;
      for (const id of e.nodes) {
        const n = S.geo.nodes[id];
        el("circle", { cx: n.x, cy: S.geo.height - n.y, r: 11, fill: "var(--busy)", opacity: 0.22 }, S.floors[n.floor].layers.halo);
      }
    }
  }
}

function drawRoute(route, cls) {
  if (!route) return;
  const H = S.geo.height, path = route.path;
  let seg = [path[0]];
  const flush = () => {
    if (seg.length > 1) {
      el("polyline", { points: seg.map((n) => `${n.x},${H - n.y}`).join(" "), class: cls }, S.floors[seg[0].floor].layers.routes);
    }
  };
  for (let i = 1; i < path.length; i++) {
    const n = path[i], prev = path[i - 1];
    if (n.floor !== prev.floor) {
      flush();
      // badge on the floor being left: where the route goes next
      let j = i;
      while (j + 1 < path.length && path[j + 1].floor !== path[j].floor) j++;
      const to = path[j].floor;
      if (!(i > 1 && path[i - 2].floor !== prev.floor)) {
        const L = S.floors[prev.floor].layers.pins, ai = cls === "route-ai", dx = ai ? 8 : -8;
        el("circle", { cx: prev.x + dx, cy: H - prev.y - 8, r: 6, class: `flr-badge${ai ? "" : " classic"}` }, L);
        el("text", { x: prev.x + dx, y: H - prev.y - 4.8, "text-anchor": "middle", class: "flr-change" }, L)
          .textContent = `${to > prev.floor ? "↑" : "↓"}${to + 1}`;
      }
      seg = [n];
    } else {
      seg.push(n);
    }
  }
  flush();
}

function drawRoutes() {
  for (const f of S.floors) { f.layers.routes.innerHTML = ""; f.layers.pins.innerHTML = ""; }
  drawRoute(S.routes.ai, "route-ai");
  drawRoute(S.routes.classic, "route-classic");  // thin dashed line on top stays visible where routes overlap
  const H = S.geo.height;
  for (const [which, cls] of [["source", "start"], ["target", "goal"]]) {
    const n = S.geo.nodes[S[which]];
    if (n) el("circle", { cx: n.x, cy: H - n.y, r: 4.2, class: `pin ${cls}` }, S.floors[n.floor].layers.pins);
  }
}

// ---------- results ----------
function drawTable() {
  const { ai, classic } = S.routes;
  const body = $("compare").tBodies[0];
  body.innerHTML = "";
  const row = (label, a, c, better, lead) => {
    const tr = body.insertRow();
    if (lead) tr.className = "lead";
    tr.insertCell().textContent = label;
    const ta = tr.insertCell(), tc = tr.insertCell();
    ta.textContent = a; tc.textContent = c;
    if (better === "ai") ta.className = "better";
    if (better === "classic") tc.className = "better";
  };
  if (!ai || !classic) { row("Маршрут не знайдено", "—", "—"); return; }
  const cmp = (x, y) => (Math.abs(x - y) < 0.5 ? null : x < y ? "ai" : "classic");
  row("Фактичний час у дорозі", fmtDur(ai.simulated_true_time_s), fmtDur(classic.simulated_true_time_s),
      cmp(ai.simulated_true_time_s, classic.simulated_true_time_s), true);
  row("Оцінка сервісу", fmtDur(ai.estimated_time_s), fmtDur(classic.estimated_time_s));
  row("Втрата проти найкращого", `${(100 * ai.regret).toFixed(1)} %`, `${(100 * classic.regret).toFixed(1)} %`);
  row("Найкращий можливий", fmtDur(ai.simulated_optimal_time_s), fmtDur(classic.simulated_optimal_time_s));
  row("Розкрито вузлів", ai.expanded_nodes, classic.expanded_nodes);
  row("Відповідь сервісу", `${ai.total_ms.toFixed(1)} мс`, `${classic.total_ms.toFixed(1)} мс`);
  row("з них модель", ai.weights_cached ? "з кешу" : `${ai.inference_ms.toFixed(1)} мс`, "—");
  row("Ваги", ai.mode_used === "classic" ? "класичні (відкат)" : MODEL_NAMES[ai.mode_used], "без моделі");

  const b = $("banner");
  if (ai.fallback_reason) {
    b.hidden = false;
    b.textContent = `Відкат: ${REASONS[ai.fallback_reason] || ai.fallback_reason}. Маршрут побудовано класично, сервіс відповів без помилки.`;
  } else {
    b.hidden = true;
  }
}

function drawTimeline() {
  const tl = $("timeline");
  tl.innerHTML = "";
  const list = $("eventlist");
  list.innerHTML = "";
  for (const e of S.dayInfo.events) {
    const a = timeToStep(e.start), b = timeToStep(e.end);
    const d = document.createElement("div");
    d.className = `ev${CLOSURES.has(e.kind) ? " closure" : ""}`;
    d.style.left = `${(100 * a) / 144}%`;
    d.style.width = `${Math.max(1, (100 * (b - a)) / 144)}%`;
    tl.appendChild(d);
    const li = document.createElement("li");
    li.className = CLOSURES.has(e.kind) ? "closure" : "";
    li.dataset.a = a; li.dataset.b = b;
    li.append(`${e.label} `);
    const t = document.createElement("time");
    t.textContent = `${e.start}–${e.end}`;
    li.appendChild(t);
    list.appendChild(li);
  }
  if (!S.dayInfo.events.length) list.innerHTML = "<li>Подій немає, звичайний день.</li>";
  const now = document.createElement("div");
  now.className = "now";
  now.id = "now";
  tl.appendChild(now);
}

function updateClock() {
  const t = +$("time").value;
  $("clock").textContent = stepToTime(t);
  const now = $("now");
  if (now) now.style.left = `${(100 * t) / 144}%`;
  for (const li of $("eventlist").children) {
    if (li.dataset.a) li.classList.toggle("active", t >= +li.dataset.a && t <= +li.dataset.b);
  }
}

// ---------- requests ----------
function schedule(delay = 120) {
  clearTimeout(S.timer);
  S.timer = setTimeout(refresh, delay);
}

async function refresh() {
  const id = ++S.req;
  const mall = +$("mall").value, day = +$("day").value, events = $("events").value;
  const time = stepToTime(+$("time").value), model = $("model").value;
  const base = { mall_seed: mall, day, events, time, source: S.source, target: S.target,
                 accessible: $("accessible").checked, algorithm: $("algorithm").value };
  const post = (extra) => api("/api/route", { method: "POST", headers: { "Content-Type": "application/json" },
                                               body: JSON.stringify({ ...base, ...extra }) }).catch((e) => ({ error: e.message }));
  const [state, ai, classic] = await Promise.all([
    api(`/api/malls/${mall}/state?day=${day}&events=${events}&time=${time}&model=${model}`),
    post({ model, inject_fault: $("fault").value || null }),
    post({ model: "classic" }),
  ]);
  if (id !== S.req) return;  // a newer request is on its way
  S.state = state;
  S.routes = { ai: ai.error ? null : ai, classic: classic.error ? null : classic };
  paint();
  drawRoutes();
  drawTable();
  if (ai.error) { $("banner").hidden = false; $("banner").textContent = `Маршрут не побудовано: ${ai.error}`; }
}

function togglePlay() {
  const btn = $("play");
  if (S.playing) {
    clearInterval(S.playing); S.playing = null; btn.textContent = "Відтворити день"; return;
  }
  btn.textContent = "Зупинити";
  S.playing = setInterval(() => {
    const r = $("time");
    if (+r.value >= 143) { togglePlay(); return; }
    r.value = +r.value + 1;
    updateClock();
    refresh();
  }, 700);
}

init().catch((e) => { $("banner").hidden = false; $("banner").textContent = `Не вдалося завантажити дані: ${e.message}`; });
