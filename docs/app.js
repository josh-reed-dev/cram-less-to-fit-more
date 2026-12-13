// Viewer for precomputed runs in results.json (made by `python demo/run_grid.py export`).
"use strict";

const METHODS = [
  { id: "full", name: "Full data", slot: 1 },
  { id: "random", name: "Random prune", slot: 2 },
  { id: "lossh", name: "LossH", slot: 3 },
  { id: "losshf", name: "LossHF", slot: 4 },
];
const $ = (id) => document.getElementById(id);
let RUNS = [];

const css = (name) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
const color = (slot) => css(`--series-${slot}`);
const metricKey = () => ($("metric").value === "expected" ? "expected_correct" : "greedy_correct");
const fmt = (x) => Math.round(x).toLocaleString();
const uniq = (xs) => [...new Set(xs)].sort((a, b) => a - b);

const narrow = () => window.innerWidth < 700;

function baseLayout(xTitle, yTitle, extra = {}) {
  const axis = (title) => ({
    title: { text: title, font: { color: css("--text-secondary"), size: 13 } },
    gridcolor: css("--grid"), zerolinecolor: css("--grid"),
    tickfont: { color: css("--text-secondary") }, linecolor: css("--grid"),
  });
  return {
    paper_bgcolor: css("--surface-1"), plot_bgcolor: css("--surface-1"),
    font: { family: "system-ui, sans-serif", color: css("--text-primary") },
    margin: { l: 60, r: 20, t: narrow() ? 10 : 40, b: narrow() ? 120 : 50 },
    xaxis: { ...axis(xTitle), ...(extra.xaxis || {}) },
    yaxis: { ...axis(yTitle), rangemode: "tozero", ...(extra.yaxis || {}) },
    // Phones: legend under the plot so it can't cover the lines.
    legend: { orientation: "h", ...(narrow() ? { y: -0.3, yanchor: "top" } : { y: 1.02, yanchor: "bottom" }),
      font: { color: css("--text-primary") } },
    hovermode: extra.hovermode || "x unified",
    hoverlabel: { bgcolor: css("--surface-2"), font: { color: css("--text-primary") } },
    shapes: extra.shapes || [], annotations: extra.annotations || [],
  };
}
const CONFIG = { displayModeBar: false, responsive: true };

function line(m, x, y, extra = {}) {
  return {
    type: "scatter", mode: "lines+markers", name: m.name, x, y,
    line: { color: color(m.slot), width: 2 },
    marker: { color: color(m.slot), size: 8, line: { color: css("--surface-1"), width: 2 } },
    ...extra,
  };
}

function table(el, header, rows) {
  el.innerHTML = `<table><thead><tr>${header.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${
    rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function setOptions(sel, values, label = (v) => v, keep = true) {
  const prev = sel.value;
  sel.innerHTML = values.map((v) => `<option value="${v}">${label(v)}</option>`).join("");
  if (keep && values.map(String).includes(prev)) sel.value = prev;
}

const current = () => RUNS.filter((r) => r.size === $("size").value && r.beta === +$("beta").value);

function drawCapacity() {
  const r = RUNS.find((x) => x.size === $("size").value);
  $("capacity").innerHTML = `Model <strong>${r.size}</strong> has ${fmt(r.n_params)} parameters →
    2 × ${fmt(r.n_params)} ÷ 26.6 ≈ <span class="big">${fmt(r.capacity_facts)} facts</span>
    is the most it can store, in theory.`;
}

function drawCliff() {
  const runs = current(), key = metricKey();
  const facts = uniq(runs.map((r) => r.n_facts));
  const traces = [], rows = [];
  for (const m of METHODS) {
    const best = facts.map((n) => runs.filter((r) => r.method === m.id && r.n_facts === n)
      .sort((a, b) => b[key] - a[key])[0]);
    if (!best.some(Boolean)) continue;
    const pts = best.filter(Boolean);
    traces.push(line(m, pts.map((r) => r.n_facts), pts.map((r) => r[key]), {
      customdata: pts.map((r) => r.alpha),
      hovertemplate: m.id === "full" ? "%{y:,.0f}" : "%{y:,.0f} (best α = %{customdata})",
    }));
    pts.forEach((r) => rows.push([m.name, fmt(r.n_facts), m.id === "full" ? "-" : r.alpha, fmt(r[key])]));
  }
  const cap = runs[0].capacity_facts, xmax = Math.max(...facts);
  traces.push({ type: "scatter", mode: "lines", name: "every fact correct (y = x)", x: [0, cap * 1.15],
    y: [0, cap * 1.15], line: { color: css("--text-secondary"), width: 1, dash: "dot" }, hoverinfo: "skip" });
  Plotly.react("cliff", traces, baseLayout("Facts in the training set", "Facts answered correctly", {
    shapes: [{ type: "line", x0: 0, x1: xmax, y0: cap, y1: cap,
      line: { color: css("--text-secondary"), width: 1.5, dash: "dash" } }],
    annotations: [{ x: xmax, y: cap, xanchor: "right", yanchor: "bottom", showarrow: false,
      text: `capacity ≈ ${fmt(cap)}`, font: { color: css("--text-secondary"), size: 12 } }],
  }), CONFIG);
  table($("cliff-table"), ["Method", "Facts", "Best α", "Correct"], rows);
}

function drawAlpha() {
  const runs = current(), key = metricKey();
  setOptions($("facts-a"), uniq(runs.map((r) => r.n_facts)), fmt);
  if (!$("facts-a").dataset.touched) $("facts-a").value = uniq(runs.map((r) => r.n_facts)).at(-1);
  const n = +$("facts-a").value, here = runs.filter((r) => r.n_facts === n);
  const traces = [], rows = [], shapes = [], annotations = [];
  for (const m of METHODS.slice(1)) {
    const pts = here.filter((r) => r.method === m.id).sort((a, b) => a.alpha - b.alpha);
    if (!pts.length) continue;
    traces.push(line(m, pts.map((r) => r.alpha), pts.map((r) => r[key]), { hovertemplate: "%{y:,.0f}" }));
    pts.forEach((r) => rows.push([m.name, r.alpha, fmt(r[key])]));
  }
  const full = here.find((r) => r.method === "full");
  if (full) {
    shapes.push({ type: "line", x0: 0, x1: 1, y0: full[key], y1: full[key],
      line: { color: color(1), width: 2, dash: "dash" } });
    annotations.push({ x: 1, y: full[key], xanchor: "right", yanchor: "bottom", showarrow: false,
      text: `full data: ${fmt(full[key])}`, font: { color: css("--text-secondary"), size: 12 } });
    rows.push(["Full data", 1, fmt(full[key])]);
  }
  Plotly.react("alpha", traces, baseLayout("α (fraction of facts let through)", "Facts answered correctly",
    { xaxis: { range: [0, 1.02] }, shapes, annotations }), CONFIG);
  table($("alpha-table"), ["Method", "α", "Correct"], rows);
}

function drawRanks() {
  const runs = current();
  setOptions($("facts-r"), uniq(runs.map((r) => r.n_facts)), fmt);
  if (!$("facts-r").dataset.touched) $("facts-r").value = uniq(runs.map((r) => r.n_facts)).at(-1);
  const here = runs.filter((r) => r.n_facts === +$("facts-r").value);
  const choices = here.filter((r) => r.method !== "full")
    .map((r) => `${r.method}|${r.alpha}`);
  setOptions($("method-r"), choices, (v) => {
    const [id, a] = v.split("|");
    return `${METHODS.find((m) => m.id === id).name}, α = ${a}`;
  });
  const [mid, ma] = $("method-r").value.split("|");
  const pick = [here.find((r) => r.method === "full"),
    here.find((r) => r.method === mid && r.alpha === +ma)].filter(Boolean);
  const mid_x = (r) => r.rank_bin_edges.slice(0, -1).map((a, i) => Math.sqrt((a + 1) * r.rank_bin_edges[i + 1]))
    .filter((_, i) => r.rank_bin_edges[i + 1] > r.rank_bin_edges[i]);
  const mk = (field, scale) => pick.map((r) => {
    const m = METHODS.find((x) => x.id === r.method);
    return line(m, mid_x(r), r[field].map((v) => (v > 0 || field !== "usage_by_rank" ? v * scale : null)), {
      name: r.method === "full" ? m.name : `${m.name} α=${r.alpha}`, hovertemplate: "%{y:,.1f}" });
  });
  const logx = { type: "log", title: { text: "Fact frequency rank (1 = most common)" } };
  Plotly.react("usage", mk("usage_by_rank", 1),
    baseLayout("", "Times trained on (per fact)", { xaxis: logx, yaxis: { type: "log", rangemode: "normal" } }), CONFIG);
  Plotly.react("byrank", mk("greedy_by_rank", 100),
    baseLayout("", "% answered correctly", { xaxis: logx, yaxis: { range: [0, 102] } }), CONFIG);
}

function drawAll() {
  if (!RUNS.length) return;
  drawCapacity(); drawCliff(); drawAlpha(); drawRanks();
}

function refreshFilters() {
  setOptions($("size"), [...new Set(RUNS.map((r) => r.size))].sort((a, b) =>
    RUNS.find((r) => r.size === a).n_params - RUNS.find((r) => r.size === b).n_params));
  setOptions($("beta"), uniq(RUNS.filter((r) => r.size === $("size").value).map((r) => r.beta)),
    (b) => (b === 0 ? "0 (uniform)" : b === 1 ? "1 (very skewed)" : b));
}

async function init() {
  // Real results (from `run_grid.py export`) win; the stub (from `make_stub.py`) is a fallback.
  let data = null;
  for (const file of ["results.json", "results.stub.json"]) {
    try {
      const res = await fetch(file, { cache: "no-cache" });
      if (res.ok) { data = await res.json(); break; }
    } catch (e) { /* try the next file */ }
  }
  if (!data || !data.runs || !data.runs.length) {
    $("status").hidden = false;
    $("status").textContent = "Results haven't been generated yet. The training runs are in progress; check back soon.";
    return;
  }
  RUNS = data.runs;
  if (data.meta && data.meta.stub) {
    $("status").hidden = false;
    $("status").textContent = "Placeholder data: these numbers are fake, for building the page. " +
      "Real training results replace them when they're ready.";
  }
  // Hide the "still training" notes once the full preset's runs are exported.
  const sizes = new Set(RUNS.map((r) => r.size)), betas = new Set(RUNS.map((r) => r.beta));
  document.querySelectorAll(".pending-size").forEach((el) => { el.hidden = sizes.size > 1; });
  document.querySelectorAll(".pending-beta").forEach((el) => { el.hidden = betas.size > 1; });
  refreshFilters();
  $("size").onchange = () => { refreshFilters(); drawAll(); };
  for (const id of ["beta", "metric"]) $(id).onchange = drawAll;
  for (const id of ["facts-a", "facts-r"]) $(id).onchange = (e) => { e.target.dataset.touched = 1; drawAll(); };
  $("method-r").onchange = drawRanks;
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawAll);
  drawAll();
}
window.addEventListener("DOMContentLoaded", init);
