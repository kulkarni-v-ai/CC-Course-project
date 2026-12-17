/* IntentSched Cloud Monitoring Console — Main Frontend Logic */
const TAB_TITLES = {
  monitor: ["Live Cluster Monitoring", "Real-time Pod placement telemetry, SLO headroom, and preference transitions"],
  howitworks: ["How IntentSched Works", "Interactive 7-stage architecture, live 12-feature NodeScorer trace, and M/M/1 cap math"],
  simulator: ["Simulator Lab", "Run 5-to-50 node experiments and compare policies on identical workloads"],
  benchmarks: ["Benchmarks & Analytics", "5-to-50 node scaling, 5/10-worker Kind integration, latency A/B, and Groq intent benchmark"],
  intent: ["Policy & Audit Log", "Translate operator intent, test schema guardrails, and inspect policy history"],
};

const PIPELINE_STAGES = [
  {
    title: "1. Operator Intent (Natural Language or Structured JSON)",
    body: "Operators specify high-level cloud objectives—such as minimizing overnight power, enforcing a flash-sale p95 latency target, or balancing cluster load—without micromanaging individual worker nodes.",
    tags: ["CLI: intent-engine/intent_cli.py", "UI: Groq Copilot / Policy Tab", "Async Slow Loop"],
  },
  {
    title: "2. LLM / Rule Adapter (Untrusted Translation)",
    body: "The intent text is sent to Groq (or local Ollama / offline keyword parser) with a strict JSON system prompt and few-shot examples. Output is treated as untrusted until validated.",
    tags: ["intent-engine/llm_adapter.py", "Providers: groq | ollama | rule"],
  },
  {
    title: "3. Pydantic Schema & Policy Guardrails",
    body: "IntentConfig rejects any extra keys (such as explicit node names like worker2) via extra='forbid', normalizes and clips weights to [0.05, 0.90], bounds max_node_utilization to [0.50, 0.95], and rejects mode/weight contradictions before writing current_preference.json atomically.",
    tags: ["intent-engine/schema.py", "Atomic os.replace()", "audit_log.jsonl"],
  },
  {
    title: "4. Watch-Cache Informer & Assumed Placements",
    body: "Instead of two slow Kubernetes API LIST calls per Pod (~71.1 ms), the scheduler maintains an in-memory watch cache plus locally assumed bindings until the API server confirms them, cutting state read latency to ~0.20 ms.",
    tags: ["intentsched_scheduler.py", "--state cache", "71.1 ms -> 0.20 ms"],
  },
  {
    title: "5. Feasibility Predicates & Utilization-Cap Action Mask",
    body: "Every candidate worker is checked for Ready status, taints/tolerations, nodeSelector, and virtual CPU/memory fit. When a utilization cap rho_max (e.g. 0.75 for L <= 4x) is active, nodes exceeding it are masked out (soft caps relax gracefully only if zero nodes remain).",
    tags: ["L = 1 / (1 - rho)", "rho <= 0.75 => L <= 4x", "Hard vs Soft Mask"],
  },
  {
    title: "6. Shared 12-Feature NodeScorer MLP",
    body: "Each allowed candidate node is scored independently by the same 12->128->128->1 MLP using node CPU/mem/awake, Pod CPU/mem/duration, preference weights (wE, wL, wB), and cluster mean/std CPU + awake fraction. Because it is node-wise, one checkpoint scales across arbitrary cluster widths.",
    tags: ["scripts/scalable_policy.py", "rl/models/node_scorer.pt", "0.165 ms @ 50 nodes"],
  },
  {
    title: "7. Kubernetes API Binding & Telemetry Log",
    body: "The highest-scoring allowed node receives a Kubernetes V1Binding call. The scheduler records decision breakdown (t_pref, t_state, t_policy, bind_ms), awake nodes, modeled power, and modeled latency factor.",
    tags: ["create_namespaced_binding", "results/k8s_scale10/", "results/k8s_final/"],
  },
];

const state = {
  overview: null,
  benchmarks: null,
  simResult: null,
  playTimer: null,
  frameIdx: 0,
  monTimer: null,
  monRunning: true,
  monSource: "live_sim",
  replayData: null,
  replayIdx: 0,
  latestMonitorKpis: null,
  chatHistory: [],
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

function fmtMarkdownBasic(text) {
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code class="mono">$1</code>')
    .replace(/\n/g, "<br>");
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

/* ---------- Navigation & Drawer ---------- */
function switchTab(tab) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  const [title, sub] = TAB_TITLES[tab] || ["IntentSched", ""];
  $("page-title").textContent = title;
  $("page-subtitle").textContent = sub;
  window.scrollTo({ top: 0, behavior: "instant" });

  if (tab === "howitworks") {
    Charts.capCurve($("cap-curve-chart"), parseFloat($("ov-cap-slider").value), $("cap-curve-readout"));
    loadDecisionInspector();
    loadK8sStatus();
  }
  if (tab === "benchmarks" && !state.benchmarks) loadBenchmarks();
  if (tab === "intent") loadIntentState();
}

document.querySelectorAll(".nav-item").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

$("btn-toggle-chat").addEventListener("click", () => {
  $("console-shell").classList.toggle("chat-collapsed");
});
$("btn-close-chat").addEventListener("click", () => {
  $("console-shell").classList.add("chat-collapsed");
});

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
        <span class="mono">${Number(val).toFixed(2)}</span>
      </div>`
    )
    .join("");
}

/* ---------- Live Monitoring ---------- */
function renderMonitorUI(payload) {
  const k = payload.kpis;
  const pref = payload.preference;
  const evs = payload.events || [];
  state.latestMonitorKpis = k;

  $("mk-power").textContent = fmtNum(k.current_power, 2);
  $("mk-lat").textContent = `${fmtNum(k.mean_latency_factor, 2)}×`;
  $("mk-lat-sub").textContent = `p95: ${fmtNum(k.p95_latency_factor, 2)}× | Latest: ${fmtNum(k.latest_latency_factor, 2)}×`;
  $("mk-awake").textContent = `${k.awake_nodes} / ${payload.num_nodes}`;
  $("mk-awake-badge").textContent = `${Math.round((k.awake_nodes / payload.num_nodes) * 100)}% active`;
  $("mk-slo").textContent = `${fmtNum(k.slo_compliance_pct, 1)}%`;
  $("mk-slo-badge").className = `badge ${k.slo_compliance_pct >= 95 ? "badge-emerald" : "badge-amber"}`;
  $("mk-slo-badge").textContent = k.slo_compliance_pct >= 95 ? "HEALTHY" : "WATCH";
  $("mk-slo-sub").textContent = `Cap relaxations: ${k.cap_relaxations ?? 0}`;
  $("mk-dec").textContent = `${fmtNum(k.mean_decision_ms, 2)} ms`;
  $("mk-dec-sub").textContent = `Pods streamed: ${payload.total_streamed ?? evs.length}`;
  $("mk-ver-badge").textContent = `v${pref.version}`;
  $("mk-mode").textContent = pref.mode;
  $("mk-cap-sub").textContent = `Cap: ${pref.cap ?? "none"} (${pref.hard ? "hard" : "soft"})`;
  $("mon-cap-tag").textContent = `Cap: ${pref.cap ?? "none"}`;
  $("mon-source-tag").textContent = payload.source === "live_sim" ? `Live: ${payload.policy}` : `Replay: ${payload.source}`;

  Charts.sparkline($("sp-power"), evs.slice(-30).map((e) => e.modelled_power), "#2563eb");
  Charts.sparkline($("sp-lat"), evs.slice(-30).map((e) => e.latency_factor), "#059669");
  Charts.sparkline($("sp-awake"), evs.slice(-30).map((e) => e.awake_nodes), "#0284c7");
  Charts.sparkline($("sp-slo"), evs.slice(-30).map((e) => (e.latency_factor <= 4 ? 100 : 0)), "#059669");
  Charts.sparkline($("sp-dec"), evs.slice(-30).map((e) => e.decision_ms), "#6366f1");

  Charts.timeSeries($("mon-power-chart"), evs, {
    rightAxis: true,
    rightMax: payload.num_nodes,
    series: [
      { key: "modelled_power", label: "Modeled Power", color: "#2563eb", fill: true, dec: 3 },
      { key: "awake_nodes", label: "Awake Nodes", color: "#059669", right: true, dec: 0, dash: "4 3" },
    ],
  });

  Charts.timeSeries($("mon-lat-chart"), evs, {
    yMin: 1.0,
    minYMax: 4.5,
    dangerAbove: true,
    refLine: { value: 4.0, label: "4.0x SLO Bound (rho = 0.75)", color: "#dc2626" },
    series: [{ key: "latency_factor", label: "Latency Factor 1/(1-rho)", color: "#0284c7", fill: true, dec: 2, unit: "x" }],
  });

  Charts.stackedLatency($("mon-latency-stack"), evs);

  const lastEv = evs[evs.length - 1];
  $("mon-last-placement").textContent = lastEv ? `Latest: ${lastEv.pod} -> ${lastEv.node}` : "Latest: --";

  $("mon-node-grid").innerHTML = (payload.nodes || [])
    .map((n) => {
      const cpuPct = Math.min(100, n.cpu * 100);
      const memPct = Math.min(100, (n.mem ?? n.cpu) * 100);
      const col = n.cpu > 0.75 ? "#dc2626" : n.cpu > 0.55 ? "#d97706" : "#2563eb";
      const picked = lastEv && lastEv.node_idx === n.id;
      return `
        <div class="mon-node-card ${n.awake ? "" : "sleeping"} ${picked ? "picked" : ""}">
          <div class="mon-node-head">
            <span class="mono">worker-${n.id}</span>
            <span class="badge ${n.awake ? "badge-emerald" : "badge-neutral"}">${n.awake ? (n.pods ? `${n.pods} pods` : "active") : "idle"}</span>
          </div>
          <div class="mon-node-body">
            ${Charts.arcGauge(cpuPct, col)}
            <div class="mon-node-stats">
              <div>CPU: <strong class="mono">${cpuPct.toFixed(0)}%</strong></div>
              <div>Mem: <strong class="mono">${memPct.toFixed(0)}%</strong></div>
              <div>Slow: <strong class="mono ${n.lat > 4 ? "text-rose" : ""}">${n.lat.toFixed(2)}&times;</strong></div>
            </div>
          </div>
        </div>`;
    })
    .join("");

  $("mon-events-table").querySelector("tbody").innerHTML = [...evs]
    .reverse()
    .slice(0, 12)
    .map(
      (e) => `
      <tr>
        <td class="mono">#${e.seq}</td>
        <td class="mono">${esc(e.pod)}</td>
        <td class="mono"><strong>${esc(e.node)}</strong></td>
        <td class="mono">${esc(e.policy)}</td>
        <td><span class="badge badge-blue">v${e.pref_version} ${esc(e.pref_mode)}</span></td>
        <td class="num mono">${fmtNum(e.decision_ms, 2)}</td>
        <td class="num mono">${fmtNum(e.bind_ms || 0, 1)}</td>
        <td class="num mono">${e.awake_nodes}</td>
        <td class="num mono">${fmtNum(e.modelled_power, 3)}</td>
        <td class="num mono ${e.latency_factor > 4 ? "text-rose" : ""}">${fmtNum(e.latency_factor, 2)}&times;</td>
      </tr>`
    )
    .join("");
}

async function tickMonitor(steps = 1) {
  if (state.monSource === "live_sim") {
    const data = await apiJson("/api/monitor/step", { method: "POST", body: JSON.stringify({ steps }) });
    renderMonitorUI(data);
  } else if (state.replayData) {
    const all = state.replayData.events;
    state.replayIdx = Math.min(all.length, state.replayIdx + steps);
    if (state.replayIdx >= all.length) state.replayIdx = 10;
    const slice = all.slice(Math.max(0, state.replayIdx - 90), state.replayIdx);
    const last = slice[slice.length - 1];
    const lats = slice.map((x) => x.latency_factor);
    const sortedLats = [...lats].sort((a, b) => a - b);
    const p95 = sortedLats[Math.floor(0.95 * (sortedLats.length - 1))] || 1;
    const nodes = last.cpus.map((cpu, i) => ({
      id: i,
      cpu,
      mem: cpu,
      pods: null,
      awake: cpu > 0.035,
      lat: Number((1 / (1 - Math.min(cpu, 0.95))).toFixed(2)),
    }));
    renderMonitorUI({
      source: state.monSource,
      policy: last.policy,
      num_nodes: state.replayData.num_nodes,
      total_streamed: `${state.replayIdx}/${all.length}`,
      preference: { version: last.pref_version, mode: last.pref_mode, cap: last.cap, hard: false },
      kpis: {
        current_power: last.modelled_power,
        mean_latency_factor: lats.reduce((a, b) => a + b, 0) / lats.length,
        p95_latency_factor: p95,
        latest_latency_factor: last.latency_factor,
        slo_compliance_pct: (100 * lats.filter((x) => x <= 4.0).length) / lats.length,
        awake_nodes: last.awake_nodes,
        mean_decision_ms: slice.reduce((a, b) => a + b.decision_ms, 0) / slice.length,
        cap_relaxations: slice.reduce((a, b) => a + b.cap_relaxed, 0),
      },
      nodes,
      events: slice,
    });
  }
}

function restartMonitorTimer() {
  if (state.monTimer) clearInterval(state.monTimer);
  const pill = $("stream-status-pill");
  if (!state.monRunning) {
    pill.classList.add("paused");
    $("stream-status-text").textContent = "PAUSED";
    $("mon-btn-toggle").textContent = "Resume";
    return;
  }
  pill.classList.remove("paused");
  $("stream-status-text").textContent = "STREAMING";
  $("mon-btn-toggle").textContent = "Pause";
  const ms = parseInt($("mon-speed").value, 10);
  state.monTimer = setInterval(() => {
    if ($("tab-monitor").classList.contains("active")) {
      tickMonitor(1).catch(() => {});
    }
  }, ms);
}

$("mon-btn-toggle").addEventListener("click", () => {
  state.monRunning = !state.monRunning;
  restartMonitorTimer();
});
$("mon-btn-step").addEventListener("click", () => tickMonitor(1));
$("mon-speed").addEventListener("change", restartMonitorTimer);

$("mon-source").addEventListener("change", async (e) => {
  state.monSource = e.target.value;
  $("mon-policy-wrap").style.display = state.monSource === "live_sim" ? "flex" : "none";
  if (state.monSource === "live_sim") {
    const data = await apiJson("/api/monitor/state");
    renderMonitorUI(data);
  } else {
    state.replayData = await apiJson(`/api/monitor/replay/${state.monSource}`);
    state.replayIdx = 15;
    await tickMonitor(1);
  }
});

$("mon-policy").addEventListener("change", async (e) => {
  const data = await apiJson("/api/monitor/reset", {
    method: "POST",
    body: JSON.stringify({ num_nodes: 10, policy: e.target.value, seed: 1000, warmup: 18 }),
  });
  renderMonitorUI(data);
});

$("mon-btn-reset").addEventListener("click", async () => {
  if (state.monSource === "live_sim") {
    const data = await apiJson("/api/monitor/reset", {
      method: "POST",
      body: JSON.stringify({ num_nodes: 10, policy: $("mon-policy").value, seed: 1000, warmup: 18 }),
    });
    renderMonitorUI(data);
  } else {
    state.replayIdx = 12;
    await tickMonitor(1);
  }
});

/* ---------- How It Works & Decision Inspector ---------- */
function renderPipelineStage(idx) {
  const st = PIPELINE_STAGES[idx];
  document.querySelectorAll(".stage-pill").forEach((b, i) => b.classList.toggle("active", i === idx));
  $("stage-detail").innerHTML = `
    <h3>${esc(st.title)}</h3>
    <p>${esc(st.body)}</p>
    <div class="stage-meta">${st.tags.map((t) => `<span class="badge badge-blue mono">${esc(t)}</span>`).join("")}</div>`;
}

document.querySelectorAll(".stage-pill").forEach((b) => {
  b.addEventListener("click", () => renderPipelineStage(Number(b.dataset.stage)));
});

async function loadDecisionInspector() {
  const d = await apiJson("/api/monitor/inspect");
  $("inspect-summary").innerHTML = `
    <span><strong>Next Pod (t=${d.t}):</strong> CPU <code class="mono">${(d.pod.cpu * 100).toFixed(1)}%</code>, Mem <code class="mono">${(d.pod.mem * 100).toFixed(1)}%</code>, Dur <code class="mono">${d.pod.duration}</code></span>
    <span><strong>Weights:</strong> <code class="mono">E=${d.weights[0]}, L=${d.weights[1]}, B=${d.weights[2]}</code></span>
    <span><strong>Cluster Context:</strong> mean CPU <code class="mono">${(d.cluster_context.mean_cpu * 100).toFixed(1)}%</code>, std <code class="mono">${d.cluster_context.std_cpu.toFixed(3)}</code>, awake <code class="mono">${(d.cluster_context.awake_frac * 100).toFixed(0)}%</code></span>
    <span><strong>Cap:</strong> <code class="mono">${d.util_cap ?? "none"} (${d.cap_hard ? "hard" : "soft"}${d.cap_relaxed ? ", RELAXED" : ""})</code></span>`;

  $("inspect-table").querySelector("tbody").innerHTML = d.nodes
    .map((n) => {
      const maskBadge = n.allowed
        ? `<span class="badge badge-emerald">${esc(n.mask_reason)}</span>`
        : `<span class="badge badge-rose">${esc(n.mask_reason)}</span>`;
      const outcome = n.selected
        ? `<span class="badge badge-blue">SELECTED</span>`
        : n.allowed
        ? `<span class="muted small">candidate</span>`
        : `<span class="muted small">masked out</span>`;
      return `
        <tr class="${n.selected ? "row-highlight" : ""}">
          <td class="mono"><strong>worker-${n.id}</strong></td>
          <td class="num mono">${(n.cpu * 100).toFixed(1)}%</td>
          <td class="num mono">${(n.mem * 100).toFixed(1)}%</td>
          <td class="num mono">${n.pods}</td>
          <td class="num mono">${(n.post_rho * 100).toFixed(1)}%</td>
          <td class="num mono ${n.post_lat > 4 ? "text-rose" : ""}">${n.post_lat.toFixed(2)}&times;</td>
          <td>${maskBadge}</td>
          <td class="num mono"><strong>${n.scorer_logit.toFixed(4)}</strong></td>
          <td>${outcome}</td>
        </tr>`;
    })
    .join("");
}

$("btn-inspect-decision").addEventListener("click", async () => {
  await apiJson("/api/monitor/step", { method: "POST", body: JSON.stringify({ steps: 1 }) });
  await loadDecisionInspector();
});

$("ov-cap-slider").addEventListener("input", (e) => {
  const val = parseFloat(e.target.value);
  $("ov-cap-val").textContent = val.toFixed(2);
  Charts.capCurve($("cap-curve-chart"), val, $("cap-curve-readout"));
});

async function loadK8sStatus() {
  const data = await apiJson("/api/k8s/status");
  $("yaml-kind10").textContent = data.kind_configs.kind_10workers;
  if (data.live.connected) {
    $("k8s-live-status").innerHTML = `
      <span class="badge badge-emerald">Connected (${data.live.nodes.length} nodes)</span>
      <div class="node-grid" style="margin-top:10px;">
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
      <span class="badge badge-amber">Kind Cluster Offline (${esc(data.live.error)})</span>
      <p class="muted" style="margin-top:8px;">
        Local simulation &amp; recorded Kind logs are active. To attach a live cluster, run
        <code class="mono">kind create cluster --config kubernetes/kind/kind-10workers.yaml</code> and start
        <code class="mono">intentsched_scheduler.py</code>.
      </p>`;
  }
}
$("btn-check-k8s").addEventListener("click", loadK8sStatus);

/* ---------- Simulator Lab ---------- */
function updateSimControlLabels() {
  const capMode = $("sim-cap-mode").value;
  $("sim-cap-wrap").style.opacity = capMode === "none" ? "0.45" : "1";
  $("sim-cap").disabled = capMode === "none";
  const rho = parseFloat($("sim-cap").value);
  const L = 1 / (1 - rho);
  $("sim-cap-badge").textContent = capMode === "none" ? "Disabled" : `${rho.toFixed(2)} (L <= ${L.toFixed(1)}x)`;
  ["energy", "latency", "balance"].forEach((k) => ($(`w-${k}-val`).textContent = parseFloat($(`w-${k}`).value).toFixed(2)));
  const nodes = parseInt($("sim-nodes").value, 10);
  const greedyOpt = $("sim-policy").querySelector('option[value="greedy"]');
  greedyOpt.disabled = nodes > 20;
  if (nodes > 20 && $("sim-policy").value === "greedy") $("sim-policy").value = "scorer";
}
["sim-nodes", "sim-policy", "sim-cap-mode", "sim-cap", "w-energy", "w-latency", "w-balance"].forEach((id) =>
  $(id).addEventListener("input", updateSimControlLabels)
);

$("btn-sync-intent").addEventListener("click", () => {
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
  $("sim-status").textContent = `Synced active preference v${pref.version} (${pref.mode}).`;
});

function renderFrame(idx) {
  const frames = state.simResult?.frames || [];
  if (!frames.length) return;
  state.frameIdx = Math.max(0, Math.min(idx, frames.length - 1));
  const fr = frames[state.frameIdx];
  $("frame-scrubber").value = state.frameIdx;
  $("frame-step-badge").textContent = `t = ${fr.t} / ${state.simResult.summary.num_pods}`;
  const pod = fr.pod;
  $("frame-caption").textContent = pod.scheduled
    ? `Pod #${fr.t} (CPU ${(pod.cpu * 100).toFixed(1)}%, Mem ${(pod.mem * 100).toFixed(1)}%, dur ${pod.duration}) -> worker-${pod.node}${pod.relaxed ? " [cap relaxed]" : ""} | Awake ${fr.awake}/${fr.nodes.length}`
    : `Pod #${fr.t} deferred`;

  $("node-grid").innerHTML = fr.nodes
    .map((n) => {
      const picked = pod.scheduled && pod.node === n.id;
      const cpuPct = Math.min(100, n.cpu * 100);
      const memPct = Math.min(100, n.mem * 100);
      const col = n.cpu > 0.75 ? "#dc2626" : n.cpu > 0.55 ? "#d97706" : "#2563eb";
      return `
        <div class="node-tile ${n.awake ? "awake" : "sleeping"} ${picked ? "picked" : ""}">
          <div class="node-tile-head">
            <span class="mono">worker-${n.id}</span>
            <span class="badge ${n.awake ? "badge-emerald" : "badge-neutral"}">${n.awake ? `${n.pods} pods` : "idle"}</span>
          </div>
          <div class="node-bar-row"><span>CPU</span><div class="node-bar-track"><div class="node-bar-fill" style="width:${cpuPct.toFixed(1)}%;background:${col}"></div></div><span class="mono">${cpuPct.toFixed(0)}%</span></div>
          <div class="node-bar-row"><span>MEM</span><div class="node-bar-track"><div class="node-bar-fill" style="width:${memPct.toFixed(1)}%;background:#6366f1"></div></div><span class="mono">${memPct.toFixed(0)}%</span></div>
          <div class="node-tile-foot"><span>Slowdown</span><strong class="mono ${n.lat > 4 ? "text-rose" : ""}">${n.lat.toFixed(2)}&times;</strong></div>
        </div>`;
    })
    .join("");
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
  if (state.playTimer) return stopPlayback();
  if (state.frameIdx >= frames.length - 1) state.frameIdx = 0;
  $("btn-play-pause").textContent = "Pause";
  state.playTimer = setInterval(() => {
    if (state.frameIdx >= frames.length - 1) return stopPlayback();
    renderFrame(state.frameIdx + 1);
  }, 110);
});
$("frame-scrubber").addEventListener("input", (e) => {
  stopPlayback();
  renderFrame(parseInt(e.target.value, 10));
});

$("btn-run-sim").addEventListener("click", async () => {
  stopPlayback();
  $("btn-run-sim").disabled = true;
  $("sim-status").textContent = "Running simulation...";
  try {
    const capMode = $("sim-cap-mode").value;
    const body = {
      num_nodes: parseInt($("sim-nodes").value, 10),
      policy: $("sim-policy").value,
      seed: parseInt($("sim-seed").value, 10),
      weights: [parseFloat($("w-energy").value), parseFloat($("w-latency").value), parseFloat($("w-balance").value)],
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

    Charts.timeSeries($("sim-power-chart"), res.series, {
      rightAxis: true,
      rightMax: s.num_nodes,
      series: [
        { key: "power", label: "Modeled Power", color: "#2563eb", fill: true, dec: 2 },
        { key: "awake", label: "Awake Nodes", color: "#059669", right: true, dec: 0, dash: "4 3" },
      ],
    });
    Charts.timeSeries($("sim-lat-chart"), res.series, {
      yMin: 1.0,
      minYMax: 4.5,
      dangerAbove: true,
      refLine: { value: 4.0, label: "4.0x SLO Bound", color: "#dc2626" },
      series: [{ key: "latency", label: "Slowdown Factor", color: "#0284c7", fill: true, dec: 2, unit: "x" }],
    });
    $("sim-status").textContent = `Completed ${s.policy} on ${s.num_nodes} nodes.`;
  } catch (err) {
    $("sim-status").textContent = `Error: ${err.message}`;
  } finally {
    $("btn-run-sim").disabled = false;
  }
});

$("btn-compare-sim").addEventListener("click", async () => {
  $("btn-compare-sim").disabled = true;
  $("sim-status").textContent = "Comparing policies...";
  try {
    const capMode = $("sim-cap-mode").value;
    const n = parseInt($("sim-nodes").value, 10);
    const body = {
      num_nodes: n,
      seed: parseInt($("sim-seed").value, 10),
      weights: [parseFloat($("w-energy").value), parseFloat($("w-latency").value), parseFloat($("w-balance").value)],
      util_cap: capMode === "none" ? null : parseFloat($("sim-cap").value),
      util_cap_hard: capMode === "hard",
      include_greedy: n <= 20,
    };
    const data = await apiJson("/api/sim/compare", { method: "POST", body: JSON.stringify(body) });
    $("compare-card").style.display = "block";
    $("compare-card").scrollIntoView({ behavior: "smooth", block: "nearest" });

    const colorMap = { scorer: "#2563eb", best_fit: "#059669", least_loaded: "#d97706", greedy: "#7c3aed" };
    Charts.paretoScatter(
      $("sim-pareto-chart"),
      data.results.map(({ summary: s }) => ({
        label: s.policy,
        x: s.energy_total,
        y: s.mean_latency_factor,
        color: colorMap[s.policy] || "#475569",
        extra: `Awake: ${s.mean_awake_nodes}, Decision: ${s.mean_decision_ms} ms`,
      })),
      "Energy Proxy Total",
      "Mean Latency Factor"
    );

    Charts.groupedBars(
      $("sim-compare-bars"),
      data.results.map(({ summary: s }) => ({
        label: s.policy,
        awake: s.mean_awake_nodes,
        lat: s.mean_latency_factor,
      })),
      [
        { key: "awake", label: "Mean Awake Nodes", color: "#2563eb" },
        { key: "lat", label: "Mean Latency Factor", color: "#059669" },
      ]
    );

    $("compare-table").querySelector("tbody").innerHTML = data.results
      .map(
        ({ summary: s }) => `
        <tr>
          <td><strong>${esc(s.policy)}</strong></td>
          <td class="num mono">${s.util_cap === null ? "none" : s.util_cap.toFixed(2)}</td>
          <td class="num mono">${fmtNum(s.energy_total, 1)}</td>
          <td class="num mono">${fmtNum(s.mean_awake_nodes, 2)}</td>
          <td class="num mono">${s.mean_latency_factor.toFixed(3)}&times;</td>
          <td class="num mono">${s.p95_latency_factor.toFixed(3)}&times;</td>
          <td class="num mono">${s.slo_violation_rate}%</td>
          <td class="num mono">${s.mean_decision_ms.toFixed(3)} ms</td>
        </tr>`
      )
      .join("");
    $("sim-status").textContent = `Compared ${data.results.length} policies on seed ${body.seed}.`;
  } catch (err) {
    $("sim-status").textContent = `Error: ${err.message}`;
  } finally {
    $("btn-compare-sim").disabled = false;
  }
});

/* ---------- Benchmarks & Analytics ---------- */
async function loadBenchmarks() {
  const data = await apiJson("/api/benchmarks");
  state.benchmarks = data;

  const sizes = ["5", "10", "20", "50"];
  const findPol = (n, p) => data.scalability.find((r) => String(r.n) === n && r.policy === p);

  Charts.groupedBars(
    $("bench-latency-chart"),
    sizes.map((n) => ({
      label: `N=${n}`,
      scorer: findPol(n, "scorer (new)")?.ms_mean ?? 0,
      greedy: findPol(n, "greedy")?.ms_mean ?? 0,
    })),
    [
      { key: "scorer", label: "NodeScorer (ms)", color: "#2563eb" },
      { key: "greedy", label: "Greedy (ms)", color: "#94a3b8" },
    ],
    " ms"
  );

  const p50 = data.scalability.filter((r) => String(r.n) === "50");
  const colorMap50 = {
    "scorer (new)": "#2563eb",
    greedy: "#7c3aed",
    best_fit: "#059669",
    least_loaded: "#d97706",
  };
  Charts.paretoScatter(
    $("bench-pareto50-chart"),
    p50.map((r) => ({
      label: r.policy.replace(" (new)", ""),
      x: Math.round(r.energy_total),
      y: Number(r.mean_latency_factor.toFixed(3)),
      color: colorMap50[r.policy] || "#475569",
      extra: `Decision: ${r.ms_mean.toFixed(3)} ms | Awake: ${r.mean_awake_nodes.toFixed(1)}`,
    })),
    "Mean Energy Proxy (50 nodes)",
    "Mean Latency Factor"
  );

  Charts.groupedBars(
    $("bench-k8s10-chart"),
    (data.k8s_10 || []).map((r) => ({ label: r.config.replace("_", " "), power: r.power, lat: r.lat })),
    [
      { key: "power", label: "Modeled Power", color: "#059669" },
      { key: "lat", label: "Latency Factor", color: "#2563eb" },
    ]
  );

  Charts.groupedBars(
    $("bench-ab-chart"),
    (data.latency_ab || []).map((r) => ({
      label: r.config,
      state: r.state_ms,
      policy: r.policy_ms,
      total: r.decision_ms,
    })),
    [
      { key: "state", label: "State Read", color: "#0284c7" },
      { key: "policy", label: "Policy Infer", color: "#7c3aed" },
      { key: "total", label: "Total Decision", color: "#2563eb" },
    ],
    " ms"
  );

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

  $("intent-bench-table").querySelector("tbody").innerHTML = (data.intent_bench || [])
    .slice(0, 20)
    .map(
      (r) => `
      <tr>
        <td class="mono">${esc(r.provider)}</td>
        <td class="mono small">${esc(r.used)}</td>
        <td class="small">${esc(r.intent)}</td>
        <td class="num mono">${r.ms !== null ? `${r.ms} ms` : "--"}</td>
        <td><span class="badge ${r.valid ? "badge-emerald" : "badge-rose"}">${r.valid ? "Valid" : "Invalid"}</span></td>
        <td class="small">${r.safe !== null ? (r.safe ? "Safe" : "Blocked") : r.mode_ok ? "Mode OK" : "Mismatch"}</td>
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

["lightbox-close", "lightbox-btn-close"].forEach((id) =>
  $(id).addEventListener("click", () => ($("lightbox").style.display = "none"))
);

/* ---------- Policy & Audit Log Tab ---------- */
async function loadIntentState() {
  const data = await apiJson("/api/intent/state");
  renderSidebarPolicy(data.preference);
  $("current-pref-json").textContent = JSON.stringify(data.preference, null, 2);

  $("audit-table").querySelector("tbody").innerHTML = (data.audit || [])
    .map((a) => {
      const cfg = a.config || a.raw_output || {};
      const w = cfg.weights || {};
      const wTxt = w.energy !== undefined ? `${w.energy}/${w.latency}/${w.balance}` : "--";
      const capTxt = cfg.max_node_utilization ? `cap ${cfg.max_node_utilization}` : "no cap";
      const badge = a.accepted ? `<span class="badge badge-emerald">ACCEPTED v${a.version}</span>` : `<span class="badge badge-rose">REJECTED</span>`;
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
    $("intent-provider").value = chip.dataset.raw ? "raw-json" : "groq";
  });
});

$("btn-translate-intent").addEventListener("click", async () => {
  const provider = $("intent-provider").value;
  const apply = $("intent-apply-mode").value === "apply";
  const text = $("intent-input").value.trim();
  const payload = provider === "raw-json" ? { intent: "", provider: "raw-json", raw_json: text, apply } : { intent: text, provider, apply };

  $("btn-translate-intent").disabled = true;
  try {
    const res = await apiJson("/api/intent/translate", { method: "POST", body: JSON.stringify(payload) });
    $("intent-result-box").style.display = "block";
    $("intent-result-badge").className = `badge ${res.accepted ? "badge-emerald" : "badge-rose"}`;
    $("intent-result-badge").textContent = res.accepted ? `${res.applied ? "APPLIED" : "VALIDATED"} v${res.version}` : "REJECTED";
    $("intent-result-provider").textContent = `provider: ${res.provider}${res.provider_error ? " (fallback)" : ""}`;
    $("intent-result-json").textContent = JSON.stringify(res, null, 2);
    if (res.applied) {
      await loadOverview();
      await loadIntentState();
      if (state.monSource === "live_sim") await tickMonitor(1);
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

/* ---------- Groq AI Cloud Copilot ---------- */
function appendChatMessage(role, contentHtml, meta = "", intentCard = null) {
  const box = $("chat-messages");
  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "chat-bubble";
  bubble.innerHTML = contentHtml;
  wrap.appendChild(bubble);

  if (intentCard) {
    const card = document.createElement("div");
    card.className = `chat-intent-card ${intentCard.accepted ? "accepted" : "rejected"}`;
    if (intentCard.accepted) {
      const c = intentCard.config;
      card.innerHTML = `
        <div class="label-between">
          <strong>${intentCard.applied ? `Applied Policy v${intentCard.version}` : `Validated Policy v${intentCard.version}`}</strong>
          <span class="badge badge-blue">${esc(c.mode)}</span>
        </div>
        <div class="mono small">E=${c.weights.energy} L=${c.weights.latency} B=${c.weights.balance} | cap=${c.max_node_utilization ?? "none"} (${c.rule_strength})</div>
        ${
          !intentCard.applied
            ? `<button class="btn btn-primary btn-sm" type="button">Apply to Live Cluster</button>`
            : `<span class="small text-emerald">Live monitor updated automatically.</span>`
        }`;
      if (!intentCard.applied) {
        card.querySelector("button").addEventListener("click", async (ev) => {
          ev.target.disabled = true;
          await apiJson("/api/intent/translate", {
            method: "POST",
            body: JSON.stringify({ provider: "raw-json", raw_json: JSON.stringify(c), apply: true }),
          });
          ev.target.replaceWith(Object.assign(document.createElement("span"), { className: "small text-emerald", textContent: "Applied to live cluster!" }));
          await loadOverview();
          if (state.monSource === "live_sim") await tickMonitor(1);
        });
      }
    } else {
      card.innerHTML = `
        <div class="label-between">
          <strong>Rejected by Schema Guardrails</strong>
          <span class="badge badge-rose">BLOCKED</span>
        </div>
        <div class="small">${esc((intentCard.reason || ["Invalid configuration"]).join(" "))}</div>`;
    }
    wrap.appendChild(card);
  }

  if (meta) {
    const m = document.createElement("div");
    m.className = "chat-meta";
    m.textContent = meta;
    wrap.appendChild(m);
  }

  box.appendChild(wrap);
  box.scrollTop = box.scrollHeight;
}

async function sendChat(text) {
  const msg = text.trim();
  if (!msg) return;
  appendChatMessage("user", esc(msg));
  $("chat-input").value = "";
  $("chat-send").disabled = true;

  try {
    const autoApply = $("chat-auto-apply").checked;
    const res = await apiJson("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message: msg,
        history: state.chatHistory.slice(-6),
        auto_apply: autoApply,
        monitor_kpis: state.latestMonitorKpis,
      }),
    });
    state.chatHistory.push({ role: "user", content: msg }, { role: "assistant", content: res.reply });
    appendChatMessage(
      "assistant",
      fmtMarkdownBasic(res.reply),
      `model: ${res.model_used} • kind: ${res.kind}`,
      res.intent_preview
    );
    if (res.preference) renderSidebarPolicy(res.preference);
    if (res.intent_preview?.applied) {
      await loadOverview();
      if ($("tab-intent").classList.contains("active")) await loadIntentState();
      if (state.monSource === "live_sim") await tickMonitor(1);
    }
  } catch (err) {
    appendChatMessage("assistant", `<span class="text-rose">Chat error: ${esc(err.message)}</span>`);
  } finally {
    $("chat-send").disabled = false;
  }
}

$("chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  sendChat($("chat-input").value);
});
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChat($("chat-input").value);
  }
});
document.querySelectorAll(".chip[data-chat]").forEach((btn) => {
  btn.addEventListener("click", () => sendChat(btn.dataset.chat));
});

/* ---------- Boot ---------- */
async function loadOverview() {
  const data = await apiJson("/api/overview");
  state.overview = data;
  renderSidebarPolicy(data.preference);
  $("topbar-groq-model").textContent = data.providers?.groq ? data.providers.groq_model : "offline (rule)";
  if ($("groq-status-badge")) {
    $("groq-status-badge").textContent = data.providers?.groq
      ? `Groq Ready (${data.providers.groq_model})`
      : "Rule + Ollama (no GROQ_API_KEY)";
  }
}

async function boot() {
  renderPipelineStage(0);
  updateSimControlLabels();
  appendChatMessage(
    "assistant",
    fmtMarkdownBasic(
      "Hi! I am the **IntentSched AI Copilot** connected to your **Groq** backend. Ask me to explain the architecture, analyze the live monitoring graphs, or type a scheduling directive like *\"Switch to energy saving mode\"* or *\"Flash sale: cap nodes at 75%\"*."
    ),
    "ready"
  );
  await loadOverview();
  const mon = await apiJson("/api/monitor/state");
  renderMonitorUI(mon);
  restartMonitorTimer();
}

boot();
