/* IntentSched Cloud Console Frontend */
const TAB_TITLES = {
  overview: ["Control Plane Overview", "Decoupled slow-loop intent validation & fast-loop SLO-constrained scheduling"],
  simulator: ["Interactive Cluster Simulator", "Live Pod placement, utilization-cap masking, and NodeScorer telemetry"],
  intent: ["Intent & Policy Engine", "Natural-language translation, Pydantic guardrails, and versioned audit log"],
  benchmarks: ["Benchmarks & Scalability", "5-to-50 node simulator scaling, Kind cluster runs, and latency optimization"],
  architecture: ["Kubernetes & Architecture", "Cluster connectivity, Kind manifests, and 12-feature NodeScorer structure"],
};

const state = {
  overview: null,
  benchmarks: null,
  simResult: null,
  playTimer: null,
  frameIdx: 0,
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

/* ---------- Navigation ---------- */
function switchTab(tab) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tab}`);
  });
  const [title, sub] = TAB_TITLES[tab] || ["IntentSched", ""];
  $("page-title").textContent = title;
  $("page-subtitle").textContent = sub;

  if (tab === "intent") loadIntentState();
  if (tab === "benchmarks" && !state.benchmarks) loadBenchmarks();
  if (tab === "architecture") loadK8sStatus();
}

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.querySelectorAll("[data-jump]").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.jump));
});

/* ---------- Overview & Sidebar ---------- */
function renderSidebarPolicy(pref) {
  if (!pref) return;
  $("sb-mode").textContent = pref.mode || "balanced";
  $("sb-version").textContent = `v${pref.version ?? 0}`;
  $("sb-cap").textContent = pref.max_node_utilization ? `${Math.round(pref.max_node_utilization * 100)}%` : "none";
  $("sb-rule").textContent = pref.rule_strength || "soft";

  const w = pref.weights || { energy: 0.34, latency: 0.33, balance: 0.33 };
  const rows = [
    ["Energy", w.energy, "#059669"],
    ["Latency", w.latency, "#2563eb"],
    ["Balance", w.balance, "#6366f1"],
  ];
  $("sb-weights").innerHTML = rows
    .map(
      ([lbl, val, color]) => `
      <div class="w-mini-row">
        <span>${lbl}</span>
        <div class="w-mini-track"><div class="w-mini-fill" style="width:${(val * 100).toFixed(0)}%;background:${color}"></div></div>
        <span class="mono">${val.toFixed(2)}</span>
      </div>`
    )
    .join("");
}

function drawCapCurve(rhoSelected = 0.75) {
  const W = 520, H = 215, pad = { l: 44, r: 18, t: 16, b: 32 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const xOf = (rho) => pad.l + ((rho - 0.30) / (0.95 - 0.30)) * iw;
  const yOf = (L) => pad.t + ih - (Math.min(L, 20) / 20) * ih;

  const pts = [];
  for (let r = 0.30; r <= 0.9501; r += 0.01) {
    const L = 1 / (1 - r);
    pts.push(`${xOf(r).toFixed(1)},${yOf(L).toFixed(1)}`);
  }

  const Lsel = 1 / (1 - rhoSelected);
  const cx = xOf(rhoSelected), cy = yOf(Lsel);
  const y4 = yOf(4.0);
  const badgeColor = Lsel <= 4.001 ? "#059669" : "#d97706";
  $("cap-curve-readout").innerHTML = `&rho; = ${rhoSelected.toFixed(2)} &rarr; L = ${Lsel.toFixed(2)}&times;`;

  $("cap-curve-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <rect x="${pad.l}" y="${y4}" width="${iw}" height="${pad.t + ih - y4}" fill="#ecfdf5" opacity="0.65" />
      <line x1="${pad.l}" y1="${y4}" x2="${W - pad.r}" y2="${y4}" stroke="#059669" stroke-dasharray="4 4" stroke-width="1.3"/>
      <text x="${pad.l + 6}" y="${y4 - 5}" font-size="10.5" fill="#047857" font-weight="600">SLO Target L = 4.0x (rho = 0.75)</text>

      ${[0.4, 0.5, 0.6, 0.75, 0.85, 0.95].map((r) => `
        <line x1="${xOf(r)}" y1="${pad.t}" x2="${xOf(r)}" y2="${pad.t + ih}" stroke="#e2e8f0" stroke-width="1"/>
        <text x="${xOf(r)}" y="${H - 10}" font-size="10.5" fill="#64748b" text-anchor="middle">${r.toFixed(2)}</text>
      `).join("")}

      ${[5, 10, 15, 20].map((v) => `
        <line x1="${pad.l}" y1="${yOf(v)}" x2="${W - pad.r}" y2="${yOf(v)}" stroke="#f1f5f9" stroke-width="1"/>
        <text x="${pad.l - 6}" y="${yOf(v) + 3}" font-size="10.5" fill="#64748b" text-anchor="end">${v}x</text>
      `).join("")}

      <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${pts.join(" ")}" />
      <line x1="${cx}" y1="${pad.t}" x2="${cx}" y2="${pad.t + ih}" stroke="${badgeColor}" stroke-width="1.4" stroke-dasharray="3 3"/>
      <circle cx="${cx}" cy="${cy}" r="5.5" fill="${badgeColor}" stroke="#fff" stroke-width="2"/>
    </svg>`;
}

async function loadOverview() {
  const data = await apiJson("/api/overview");
  state.overview = data;
  const pref = data.preference;
  renderSidebarPolicy(pref);

  $("ov-mode").textContent = `${pref.mode} (v${pref.version})`;
  $("ov-rationale").textContent = pref.rationale || "No rationale provided";
  $("ov-audit-count").textContent = `${data.audit_accepted} / ${data.audit_total}`;
  $("ov-audit-sub").textContent = "Accepted / total entries in audit_log.jsonl";

  const rows = (data.highlights?.scale_50 || []).sort((a, b) => a.energy_total - b.energy_total);
  const labelMap = {
    "scorer (new)": "IntentSched Scorer (node_scorer.pt)",
    greedy: "Greedy (same reward)",
    best_fit: "Best-Fit (cap 0.75)",
    least_loaded: "Least-Loaded (no cap)",
  };
  $("ov-scale50-table").querySelector("tbody").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${esc(labelMap[r.policy] || r.policy)}</strong></td>
        <td class="num mono">${fmtNum(r.energy_total, 0)}</td>
        <td class="num mono">${fmtNum(r.mean_awake_nodes, 2)}</td>
        <td class="num mono">${fmtNum(r.mean_latency_factor, 3)}&times;</td>
        <td class="num mono">${fmtNum(r.p95_latency_factor, 3)}&times;</td>
        <td class="num mono">${fmtNum(r.success_rate, 0)}%</td>
        <td class="num mono">${fmtNum(r.ms_mean, 3)} ms</td>
      </tr>`
    )
    .join("");
}

$("ov-cap-slider").addEventListener("input", (e) => {
  const val = parseFloat(e.target.value);
  $("ov-cap-val").textContent = val.toFixed(2);
  drawCapCurve(val);
});

/* ---------- Cluster Simulator ---------- */
function updateSimControlLabels() {
  const capMode = $("sim-cap-mode").value;
  $("sim-cap-wrap").style.opacity = capMode === "none" ? "0.45" : "1";
  $("sim-cap").disabled = capMode === "none";
  const rho = parseFloat($("sim-cap").value);
  const L = 1 / (1 - rho);
  $("sim-cap-badge").textContent = capMode === "none" ? "Disabled" : `${rho.toFixed(2)} (L <= ${L.toFixed(1)}x)`;

  ["energy", "latency", "balance"].forEach((k) => {
    $(`w-${k}-val`).textContent = parseFloat($(`w-${k}`).value).toFixed(2);
  });

  const nodes = parseInt($("sim-nodes").value, 10);
  const greedyOpt = $("sim-policy").querySelector('option[value="greedy"]');
  greedyOpt.disabled = nodes > 20;
  if (nodes > 20 && $("sim-policy").value === "greedy") {
    $("sim-policy").value = "scorer";
  }
}

["sim-nodes", "sim-policy", "sim-cap-mode", "sim-cap", "w-energy", "w-latency", "w-balance"].forEach((id) => {
  $(id).addEventListener("input", updateSimControlLabels);
});

function syncIntentToSim() {
  const pref = state.overview?.preference;
  if (!pref) return;
  const w = pref.weights || {};
  $("w-energy").value = Math.min(0.9, Math.max(0.05, w.energy ?? 0.34));
  $("w-latency").value = Math.min(0.9, Math.max(0.05, w.latency ?? 0.33));
  $("w-balance").value = Math.min(0.9, Math.max(0.05, w.balance ?? 0.33));
  if (pref.max_node_utilization) {
    $("sim-cap").value = pref.max_node_utilization;
    $("sim-cap-mode").value = pref.rule_strength === "hard" ? "hard" : "soft";
  } else {
    $("sim-cap-mode").value = "none";
  }
  updateSimControlLabels();
  $("sim-status").textContent = `Synced from active preference v${pref.version} (${pref.mode}).`;
}
$("btn-sync-intent").addEventListener("click", syncIntentToSim);

function renderFrame(idx) {
  const frames = state.simResult?.frames || [];
  if (!frames.length) return;
  state.frameIdx = Math.max(0, Math.min(idx, frames.length - 1));
  const fr = frames[state.frameIdx];
  $("frame-scrubber").value = state.frameIdx;
  $("frame-step-badge").textContent = `t = ${fr.t} / ${state.simResult.summary.num_pods}`;

  const pod = fr.pod;
  const placementText = pod.scheduled
    ? `Pod #${fr.t} (CPU ${(pod.cpu * 100).toFixed(1)}%, Mem ${(pod.mem * 100).toFixed(1)}%, dur ${pod.duration}) -> node-${pod.node}${pod.relaxed ? " [cap relaxed]" : ""}`
    : `Pod #${fr.t} deferred / rejected`;
  $("frame-caption").textContent = `${placementText} | Awake ${fr.awake}/${fr.nodes.length} | Power ${fr.power.toFixed(2)}`;

  $("node-grid").innerHTML = fr.nodes
    .map((n) => {
      const picked = pod.scheduled && pod.node === n.id;
      const cpuPct = Math.min(100, n.cpu * 100);
      const memPct = Math.min(100, n.mem * 100);
      const cpuColor = n.cpu > 0.75 ? "#dc2626" : n.cpu > 0.55 ? "#d97706" : "#2563eb";
      const cls = `node-tile ${n.awake ? "awake" : "sleeping"} ${picked ? "picked" : ""}`;
      return `
        <div class="${cls}">
          <div class="node-tile-head">
            <span class="mono">node-${n.id}</span>
            <span class="badge ${n.awake ? "badge-emerald" : "badge-neutral"}">${n.awake ? `${n.pods} pods` : "idle"}</span>
          </div>
          <div class="node-bar-row">
            <span>CPU</span>
            <div class="node-bar-track"><div class="node-bar-fill" style="width:${cpuPct.toFixed(1)}%;background:${cpuColor}"></div></div>
            <span class="mono">${cpuPct.toFixed(0)}%</span>
          </div>
          <div class="node-bar-row">
            <span>MEM</span>
            <div class="node-bar-track"><div class="node-bar-fill" style="width:${memPct.toFixed(1)}%;background:#6366f1"></div></div>
            <span class="mono">${memPct.toFixed(0)}%</span>
          </div>
          <div class="node-tile-foot">
            <span>Slowdown</span>
            <strong class="mono ${n.lat > 4 ? "text-rose" : ""}">${n.lat.toFixed(2)}&times;</strong>
          </div>
        </div>`;
    })
    .join("");
}

function drawLineChart(elId, series, field, color, refLine = null, unit = "") {
  if (!series.length) return;
  const W = 520, H = 210, pad = { l: 44, r: 16, t: 16, b: 28 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const vals = series.map((s) => s[field]);
  const maxY = Math.max(refLine || 0, ...vals, 1) * 1.1;
  const minY = 0;
  const xOf = (i) => pad.l + (i / Math.max(series.length - 1, 1)) * iw;
  const yOf = (v) => pad.t + ih - ((v - minY) / (maxY - minY || 1)) * ih;

  const pts = series.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s[field]).toFixed(1)}`).join(" ");
  const area = `${pad.l},${pad.t + ih} ${pts} ${xOf(series.length - 1).toFixed(1)},${pad.t + ih}`;

  $(elId).innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const y = pad.t + ih * (1 - f);
        const v = minY + (maxY - minY) * f;
        return `
          <line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
          <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${v.toFixed(1)}${unit}</text>`;
      }).join("")}
      ${refLine !== null ? `
        <line x1="${pad.l}" y1="${yOf(refLine)}" x2="${W - pad.r}" y2="${yOf(refLine)}" stroke="#dc2626" stroke-dasharray="4 4" stroke-width="1.3"/>
        <text x="${W - pad.r - 4}" y="${yOf(refLine) - 4}" font-size="10" fill="#dc2626" text-anchor="end">4.0x SLO bound</text>
      ` : ""}
      <polygon points="${area}" fill="${color}" opacity="0.09" />
      <polyline fill="none" stroke="${color}" stroke-width="2.2" points="${pts}" />
      <text x="${pad.l}" y="${H - 6}" font-size="10" fill="#64748b">t = ${series[0].t}</text>
      <text x="${W - pad.r}" y="${H - 6}" font-size="10" fill="#64748b" text-anchor="end">t = ${series[series.length - 1].t}</text>
    </svg>`;
}

function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  $("btn-play-pause").textContent = "Play";
}

$("btn-play-pause").addEventListener("click", () => {
  const frames = state.simResult?.frames || [];
  if (!frames.length) return;
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  if (state.frameIdx >= frames.length - 1) state.frameIdx = 0;
  $("btn-play-pause").textContent = "Pause";
  state.playTimer = setInterval(() => {
    if (state.frameIdx >= frames.length - 1) {
      stopPlayback();
      return;
    }
    renderFrame(state.frameIdx + 1);
  }, 110);
});

$("frame-scrubber").addEventListener("input", (e) => {
  stopPlayback();
  renderFrame(parseInt(e.target.value, 10));
});

async function runSimulation() {
  stopPlayback();
  $("btn-run-sim").disabled = true;
  $("sim-status").textContent = "Running simulation...";
  try {
    const capMode = $("sim-cap-mode").value;
    const body = {
      num_nodes: parseInt($("sim-nodes").value, 10),
      policy: $("sim-policy").value,
      seed: parseInt($("sim-seed").value, 10),
      weights: [
        parseFloat($("w-energy").value),
        parseFloat($("w-latency").value),
        parseFloat($("w-balance").value),
      ],
      util_cap: capMode === "none" ? null : parseFloat($("sim-cap").value),
      util_cap_hard: capMode === "hard",
    };
    const res = await apiJson("/api/sim/run", { method: "POST", body: JSON.stringify(body) });
    state.simResult = res;
    const s = res.summary;
    $("sk-success").textContent = `${s.success_rate}%`;
    $("sk-pods").textContent = `${s.scheduled}/${s.num_pods} scheduled (${s.num_nodes} nodes)`;
    $("sk-energy").textContent = fmtNum(s.energy_total, 1);
    $("sk-awake").textContent = `Mean awake: ${s.mean_awake_nodes}/${s.num_nodes} (${s.awake_pct}%)`;
    $("sk-lat").textContent = `${s.mean_latency_factor.toFixed(2)}× / ${s.p95_latency_factor.toFixed(2)}×`;
    $("sk-slo").textContent = `>4× rate: ${s.slo_violation_rate}%`;
    $("sk-ms").textContent = `${s.mean_decision_ms.toFixed(3)} ms`;
    $("sk-relax").textContent = `Cap relaxations: ${s.cap_relaxations}`;

    $("frame-scrubber").max = Math.max(0, res.frames.length - 1);
    $("frame-scrubber").disabled = res.frames.length === 0;
    $("btn-play-pause").disabled = res.frames.length === 0;
    renderFrame(res.frames.length - 1);

    drawLineChart("sim-power-chart", res.series, "power", "#2563eb");
    drawLineChart("sim-lat-chart", res.series, "latency", "#059669", 4.0, "x");
    $("sim-status").textContent = `Completed ${s.policy} on ${s.num_nodes} nodes (seed ${s.seed}).`;
  } catch (err) {
    $("sim-status").textContent = `Error: ${err.message}`;
  } finally {
    $("btn-run-sim").disabled = false;
  }
}

async function runComparePolicies() {
  $("btn-compare-sim").disabled = true;
  $("sim-status").textContent = "Comparing policies on identical workload...";
  try {
    const capMode = $("sim-cap-mode").value;
    const n = parseInt($("sim-nodes").value, 10);
    const body = {
      num_nodes: n,
      seed: parseInt($("sim-seed").value, 10),
      weights: [
        parseFloat($("w-energy").value),
        parseFloat($("w-latency").value),
        parseFloat($("w-balance").value),
      ],
      util_cap: capMode === "none" ? null : parseFloat($("sim-cap").value),
      util_cap_hard: capMode === "hard",
      include_greedy: n <= 20,
    };
    const data = await apiJson("/api/sim/compare", { method: "POST", body: JSON.stringify(body) });
    $("compare-card").style.display = "block";
    $("compare-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
    $("compare-table").querySelector("tbody").innerHTML = data.results
      .map(({ summary: s }) => `
        <tr>
          <td><strong>${esc(s.policy)}</strong></td>
          <td class="num mono">${s.util_cap === null ? "none" : s.util_cap.toFixed(2)}</td>
          <td class="num mono">${fmtNum(s.energy_total, 1)}</td>
          <td class="num mono">${fmtNum(s.mean_awake_nodes, 2)}</td>
          <td class="num mono">${s.mean_latency_factor.toFixed(3)}&times;</td>
          <td class="num mono">${s.p95_latency_factor.toFixed(3)}&times;</td>
          <td class="num mono">${s.slo_violation_rate}%</td>
          <td class="num mono">${s.mean_decision_ms.toFixed(3)} ms</td>
        </tr>`)
      .join("");
    $("sim-status").textContent = `Comparison complete across ${data.results.length} policies (seed ${body.seed}).`;
  } catch (err) {
    $("sim-status").textContent = `Compare failed: ${err.message}`;
  } finally {
    $("btn-compare-sim").disabled = false;
  }
}

$("btn-run-sim").addEventListener("click", runSimulation);
$("btn-compare-sim").addEventListener("click", runComparePolicies);
$("btn-quick-sim").addEventListener("click", () => {
  switchTab("simulator");
  runSimulation();
});

/* ---------- Intent & Policy Engine ---------- */
async function loadIntentState() {
  const data = await apiJson("/api/intent/state");
  renderSidebarPolicy(data.preference);
  $("current-pref-json").textContent = JSON.stringify(data.preference, null, 2);

  if (state.overview?.providers) {
    const hasGroq = state.overview.providers.groq;
    $("groq-status-badge").textContent = hasGroq ? "Rule + Groq + Ollama Ready" : "Rule + Ollama Ready (no GROQ_API_KEY)";
  }

  $("audit-table").querySelector("tbody").innerHTML = (data.audit || [])
    .map((a) => {
      const cfg = a.config || a.raw_output || {};
      const w = cfg.weights || {};
      const wTxt = w.energy !== undefined ? `${w.energy}/${w.latency}/${w.balance}` : "--";
      const capTxt = cfg.max_node_utilization ? `cap ${cfg.max_node_utilization}` : "no cap";
      const badge = a.accepted
        ? `<span class="badge badge-emerald">ACCEPTED v${a.version}</span>`
        : `<span class="badge badge-rose">REJECTED</span>`;
      const desc = a.intent || (a.reason ? a.reason.join("; ") : cfg.rationale || "");
      return `
        <tr>
          <td class="mono small">${esc((a.timestamp || "").slice(0, 19).replace("T", " "))}</td>
          <td class="mono small">${esc(a.provider)}</td>
          <td>${badge}</td>
          <td class="mono small">${esc(cfg.mode || "--")} | ${wTxt} | ${capTxt}</td>
          <td class="small">${esc(desc)}</td>
        </tr>`;
    })
    .join("");
}

document.querySelectorAll(".chip[data-intent]").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("intent-input").value = chip.dataset.intent;
    $("intent-provider").value = chip.dataset.raw ? "raw-json" : "rule";
  });
});

$("btn-translate-intent").addEventListener("click", async () => {
  const provider = $("intent-provider").value;
  const apply = $("intent-apply-mode").value === "apply";
  const text = $("intent-input").value.trim();
  const payload =
    provider === "raw-json"
      ? { intent: "", provider: "raw-json", raw_json: text, apply }
      : { intent: text, provider, apply };

  $("btn-translate-intent").disabled = true;
  try {
    const res = await apiJson("/api/intent/translate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    $("intent-result-box").style.display = "block";
    $("intent-result-badge").className = `badge ${res.accepted ? "badge-emerald" : "badge-rose"}`;
    $("intent-result-badge").textContent = res.accepted
      ? `${res.applied ? "APPLIED" : "VALIDATED"} v${res.version}`
      : "REJECTED";
    $("intent-result-provider").textContent = `provider: ${res.provider}${res.provider_error ? " (fallback)" : ""}`;
    $("intent-result-json").textContent = JSON.stringify(res, null, 2);
    if (res.applied) {
      await loadOverview();
      await loadIntentState();
    }
  } catch (err) {
    $("intent-result-box").style.display = "block";
    $("intent-result-badge").className = "badge badge-rose";
    $("intent-result-badge").textContent = "ERROR";
    $("intent-result-json").textContent = err.message;
  } finally {
    $("btn-translate-intent").disabled = false;
  }
});

/* ---------- Benchmarks & Scalability ---------- */
function drawGroupedBars(elId, groups, seriesKeys, colors, yLabel = "") {
  const W = 520, H = 225, pad = { l: 48, r: 16, t: 24, b: 34 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const maxVal = Math.max(1, ...groups.flatMap((g) => seriesKeys.map((k) => Number(g[k] || 0)))) * 1.15;
  const gw = iw / Math.max(groups.length, 1);
  const bw = Math.min(26, (gw - 12) / seriesKeys.length);

  const bars = groups
    .map((g, gi) => {
      const gx = pad.l + gi * gw + (gw - bw * seriesKeys.length) / 2;
      const inner = seriesKeys
        .map((k, si) => {
          const val = Number(g[k] || 0);
          const h = (val / maxVal) * ih;
          const x = gx + si * bw;
          const y = pad.t + ih - h;
          return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${colors[si]}">
            <title>${esc(g.label)} - ${k}: ${val}</title>
          </rect>`;
        })
        .join("");
      return `${inner}<text x="${(pad.l + gi * gw + gw / 2).toFixed(1)}" y="${H - 12}" font-size="10.5" fill="#475569" text-anchor="middle">${esc(g.label)}</text>`;
    })
    .join("");

  const legend = seriesKeys
    .map((k, i) => `<g transform="translate(${pad.l + i * 115}, 12)"><rect width="9" height="9" rx="2" fill="${colors[i]}"/><text x="13" y="8.5" font-size="10.5" fill="#475569">${esc(k)}</text></g>`)
    .join("");

  $(elId).innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${legend}
      ${[0, 0.5, 1].map((f) => {
        const y = pad.t + ih * (1 - f);
        return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
                <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${(maxVal * f).toFixed(1)}${yLabel}</text>`;
      }).join("")}
      ${bars}
    </svg>`;
}

async function loadBenchmarks() {
  const data = await apiJson("/api/benchmarks");
  state.benchmarks = data;

  const sizes = ["5", "10", "20", "50"];
  const scaleGroups = sizes.map((n) => {
    const findPol = (p) => data.scalability.find((r) => String(r.n) === n && r.policy === p);
    return {
      label: `N=${n}`,
      Scorer: findPol("scorer (new)")?.ms_mean ?? 0,
      Greedy: findPol("greedy")?.ms_mean ?? 0,
    };
  });
  drawGroupedBars("bench-latency-chart", scaleGroups, ["Scorer", "Greedy"], ["#2563eb", "#94a3b8"], " ms");

  const k10Groups = (data.k8s_10 || []).map((r) => ({
    label: r.config.replace("_", " "),
    Power: r.power,
    LatFactor: r.lat,
  }));
  drawGroupedBars("bench-k8s10-chart", k10Groups, ["Power", "LatFactor"], ["#059669", "#2563eb"]);

  const renderK8sTable = (id, rows) => {
    $(id).querySelector("tbody").innerHTML = (rows || [])
      .map(
        (r) => `
        <tr>
          <td class="mono">${esc(r.config)}</td>
          <td class="num mono">${fmtNum(r.awake, 2)}</td>
          <td class="num mono">${fmtNum(r.power, 3)}</td>
          <td class="num mono">${fmtNum(r.lat, 3)}&times;</td>
          <td class="num mono">${fmtNum(r.over4, 1)}%</td>
          <td class="num mono">${fmtNum(r.dec, 2)}</td>
        </tr>`
      )
      .join("");
  };
  renderK8sTable("k8s5-table", data.k8s_5);
  renderK8sTable("k8s10-table", data.k8s_10);

  $("latency-ab-table").querySelector("tbody").innerHTML = (data.latency_ab || [])
    .map(
      (r) => `
      <tr>
        <td class="mono"><strong>${esc(r.config)}</strong></td>
        <td class="num mono">${r.pods}</td>
        <td class="num mono">${fmtNum(r.decision_ms, 2)}</td>
        <td class="num mono">${fmtNum(r.state_ms, 2)}</td>
        <td class="num mono">${fmtNum(r.policy_ms, 2)}</td>
        <td class="num mono">${fmtNum(r.bind_ms, 2)}</td>
      </tr>`
    )
    .join("");

  $("plots-gallery").innerHTML = (data.plots || [])
    .map(
      (p) => `
      <div class="plot-card" data-src="${esc(p.src)}" data-title="${esc(p.title)}">
        <img src="${esc(p.src)}" alt="${esc(p.title)}" loading="lazy" />
        <div class="plot-card-title">${esc(p.title)}</div>
      </div>`
    )
    .join("");

  document.querySelectorAll(".plot-card").forEach((card) => {
    card.addEventListener("click", () => {
      $("lightbox-title").textContent = card.dataset.title;
      $("lightbox-img").src = card.dataset.src;
      $("lightbox").style.display = "grid";
    });
  });
}

["lightbox-close", "lightbox-btn-close"].forEach((id) => {
  $(id).addEventListener("click", () => ($("lightbox").style.display = "none"));
});

/* ---------- Kubernetes & Architecture ---------- */
async function loadK8sStatus() {
  const data = await apiJson("/api/k8s/status");
  $("yaml-kind5").textContent = data.kind_configs.kind_5workers;
  $("yaml-kind10").textContent = data.kind_configs.kind_10workers;

  if (data.live.connected) {
    $("k8s-live-status").innerHTML = `
      <div class="badge badge-emerald">Connected (${data.live.nodes.length} nodes)</div>
      <div class="node-grid" style="margin-top:12px;">
        ${data.live.nodes
          .map(
            (n) => `
          <div class="node-tile awake">
            <div class="node-tile-head">
              <span class="mono small">${esc(n.name)}</span>
              <span class="badge ${n.ready ? "badge-emerald" : "badge-rose"}">${n.ready ? "Ready" : "NotReady"}</span>
            </div>
            <div class="muted small">${esc(n.role)}</div>
          </div>`
          )
          .join("")}
      </div>`;
  } else {
    $("k8s-live-status").innerHTML = `
      <div class="badge badge-amber">Kind / Cluster Not Running (${esc(data.live.error || "offline")})</div>
      <p class="muted" style="margin-top:10px;">
        Start a local cluster with <code class="mono">kind create cluster --config kubernetes/kind/kind-10workers.yaml</code>
        and run <code class="mono">intentsched_scheduler.py</code> to inspect live Kubernetes nodes here.
      </p>`;
  }
}

$("btn-check-k8s").addEventListener("click", loadK8sStatus);
$("btn-refresh-state").addEventListener("click", () => {
  loadOverview();
  if ($("tab-intent").classList.contains("active")) loadIntentState();
});

/* ---------- Boot ---------- */
drawCapCurve(0.75);
updateSimControlLabels();
loadOverview();
