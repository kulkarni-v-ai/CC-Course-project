/* Interactive Cloud Monitoring SVG Charting Engine (zero external deps) */
window.Charts = (() => {
  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function ensureTooltip(container) {
    let tip = container.querySelector(".chart-tooltip");
    if (!tip) {
      container.style.position = "relative";
      tip = document.createElement("div");
      tip.className = "chart-tooltip";
      tip.style.display = "none";
      container.appendChild(tip);
    }
    return tip;
  }

  function sparkline(el, values, color = "#2563eb") {
    if (!el) return;
    if (!values || values.length < 2) {
      el.innerHTML = "";
      return;
    }
    const W = 120, H = 30, p = 2;
    const min = Math.min(...values), max = Math.max(...values);
    const span = max - min || 1;
    const pts = values.map((v, i) => {
      const x = p + (i / (values.length - 1)) * (W - 2 * p);
      const y = H - p - ((v - min) / span) * (H - 2 * p);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const area = `${p},${H - p} ${pts.join(" ")} ${W - p},${H - p}`;
    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="spark-svg">
        <polygon points="${area}" fill="${color}" opacity="0.14"/>
        <polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" points="${pts.join(" ")}"/>
      </svg>`;
  }

  function arcGauge(pct, color = "#2563eb", label = "") {
    const clamped = Math.max(0, Math.min(100, pct));
    const r = 22, c = 2 * Math.PI * r;
    const offset = c * (1 - clamped / 100);
    return `
      <svg viewBox="0 0 56 56" class="gauge-svg">
        <circle cx="28" cy="28" r="${r}" fill="none" stroke="#e2e8f0" stroke-width="5.5"/>
        <circle cx="28" cy="28" r="${r}" fill="none" stroke="${color}" stroke-width="5.5"
                stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
                stroke-linecap="round" transform="rotate(-90 28 28)"/>
        <text x="28" y="31.5" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a" font-family="var(--font-mono)">${Math.round(clamped)}%</text>
      </svg>`;
  }

  function timeSeries(container, rows, cfg) {
    if (!container) return;
    if (!rows || !rows.length) {
      container.innerHTML = `<div class="chart-empty">Waiting for telemetry samples...</div>`;
      return;
    }

    const W = 560, H = 225;
    const pad = { l: 46, r: cfg.rightAxis ? 42 : 16, t: 26, b: 28 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

    const primary = cfg.series.filter((s) => !s.right);
    const secondary = cfg.series.filter((s) => s.right);

    const pVals = primary.flatMap((s) => rows.map((r) => Number(r[s.key] ?? 0)));
    const pMax = Math.max(cfg.minYMax || 1, cfg.refLine?.value || 0, ...pVals) * 1.12;
    const pMin = cfg.yMin ?? 0;

    const sVals = secondary.flatMap((s) => rows.map((r) => Number(r[s.key] ?? 0)));
    const sMax = Math.max(cfg.rightMax || 1, ...sVals) * 1.12;

    const xOf = (i) => pad.l + (i / Math.max(rows.length - 1, 1)) * iw;
    const yPrimary = (v) => pad.t + ih - ((v - pMin) / (pMax - pMin || 1)) * ih;
    const ySecondary = (v) => pad.t + ih - (v / (sMax || 1)) * ih;

    // Detect preference version transitions
    const markers = [];
    for (let i = 1; i < rows.length; i++) {
      if (rows[i].pref_version !== undefined && rows[i].pref_version !== rows[i - 1].pref_version) {
        markers.push({ idx: i, ver: rows[i].pref_version, mode: rows[i].pref_mode });
      }
    }

    let dangerBand = "";
    let refSvg = "";
    if (cfg.refLine) {
      const ry = yPrimary(cfg.refLine.value);
      if (cfg.dangerAbove && ry > pad.t) {
        dangerBand = `<rect x="${pad.l}" y="${pad.t}" width="${iw}" height="${Math.max(0, ry - pad.t)}" fill="#fef2f2" opacity="0.65"/>`;
      }
      refSvg = `
        <line x1="${pad.l}" y1="${ry}" x2="${W - pad.r}" y2="${ry}" stroke="${cfg.refLine.color || "#dc2626"}" stroke-dasharray="4 4" stroke-width="1.4"/>
        <text x="${W - pad.r - 4}" y="${Math.max(pad.t + 10, ry - 4)}" font-size="10" font-weight="600" fill="${cfg.refLine.color || "#dc2626"}" text-anchor="end">${esc(cfg.refLine.label)}</text>`;
    }

    const seriesSvg = cfg.series
      .map((s) => {
        const yFn = s.right ? ySecondary : yPrimary;
        const pts = rows.map((r, i) => `${xOf(i).toFixed(1)},${yFn(Number(r[s.key] ?? 0)).toFixed(1)}`).join(" ");
        const area = s.fill
          ? `<polygon points="${pad.l},${pad.t + ih} ${pts} ${xOf(rows.length - 1).toFixed(1)},${pad.t + ih}" fill="${s.color}" opacity="0.10"/>`
          : "";
        return `${area}<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2.1}" stroke-dasharray="${s.dash || ""}" points="${pts}"/>`;
      })
      .join("");

    const markerSvg = markers
      .map((m) => {
        const mx = xOf(m.idx);
        return `
          <line x1="${mx}" y1="${pad.t}" x2="${mx}" y2="${pad.t + ih}" stroke="#7c3aed" stroke-dasharray="3 3" stroke-width="1.4"/>
          <rect x="${Math.min(W - pad.r - 58, Math.max(pad.l, mx - 24))}" y="${pad.t + 2}" width="54" height="15" rx="4" fill="#f5f3ff" stroke="#c4b5fd"/>
          <text x="${Math.min(W - pad.r - 31, Math.max(pad.l + 27, mx + 3))}" y="${pad.t + 12.5}" font-size="9.5" font-weight="700" fill="#6d28d9" text-anchor="middle">v${m.ver}</text>`;
      })
      .join("");

    const legend = cfg.series
      .map(
        (s, i) =>
          `<g transform="translate(${pad.l + i * 135}, 12)">
            <rect width="10" height="4" y="3" rx="2" fill="${s.color}"/>
            <text x="14" y="8" font-size="10.5" fill="#475569" font-weight="500">${esc(s.label)}</text>
          </g>`
      )
      .join("");

    const xFirst = rows[0].seq ?? rows[0].t ?? 1;
    const xLast = rows[rows.length - 1].seq ?? rows[rows.length - 1].t ?? rows.length;

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="interactive-svg">
        ${dangerBand}
        ${legend}
        ${[0, 0.25, 0.5, 0.75, 1]
          .map((f) => {
            const y = pad.t + ih * (1 - f);
            const v = pMin + (pMax - pMin) * f;
            return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
                    <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${v.toFixed(1)}${cfg.unit || ""}</text>`;
          })
          .join("")}
        ${cfg.rightAxis
          ? [0, 0.5, 1]
              .map((f) => {
                const y = pad.t + ih * (1 - f);
                const v = sMax * f;
                return `<text x="${W - pad.r + 6}" y="${y + 3}" font-size="10" fill="#64748b">${Math.round(v)}</text>`;
              })
              .join("")
          : ""}
        ${refSvg}
        ${seriesSvg}
        ${markerSvg}
        <text x="${pad.l}" y="${H - 7}" font-size="10" fill="#64748b">Pod #${xFirst}</text>
        <text x="${W - pad.r}" y="${H - 7}" font-size="10" fill="#64748b" text-anchor="end">Pod #${xLast}</text>
        <line class="crosshair" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + ih}" stroke="#94a3b8" stroke-dasharray="2 2" style="display:none;"/>
        <rect class="hover-zone" x="${pad.l}" y="${pad.t}" width="${iw}" height="${ih}" fill="transparent" style="cursor:crosshair"/>
      </svg>`;

    const svg = container.querySelector("svg");
    const zone = svg.querySelector(".hover-zone");
    const ch = svg.querySelector(".crosshair");
    const tip = ensureTooltip(container);

    zone.addEventListener("mousemove", (e) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - pad.l) / iw));
      const idx = Math.round(frac * (rows.length - 1));
      const row = rows[idx];
      if (!row) return;
      const cx = xOf(idx);
      ch.setAttribute("x1", cx);
      ch.setAttribute("x2", cx);
      ch.style.display = "block";

      const lines = cfg.series
        .map((s) => `<div><span class="tip-dot" style="background:${s.color}"></span>${esc(s.label)}: <strong class="mono">${Number(row[s.key] ?? 0).toFixed(s.dec ?? 2)}${s.unit || ""}</strong></div>`)
        .join("");
      const extra = row.pod ? `<div class="tip-head">${esc(row.pod)} &rarr; ${esc(row.node)} (${esc(row.pref_mode || "")} v${row.pref_version ?? ""})</div>` : `<div class="tip-head">Step ${row.t ?? idx + 1}</div>`;
      tip.innerHTML = `${extra}${lines}`;
      tip.style.display = "block";
      const leftPx = ((cx / W) * rect.width);
      tip.style.left = `${Math.min(rect.width - 190, Math.max(8, leftPx + 10))}px`;
      tip.style.top = `14px`;
    });

    zone.addEventListener("mouseleave", () => {
      ch.style.display = "none";
      tip.style.display = "none";
    });
  }

  function stackedLatency(container, events) {
    if (!container) return;
    const rows = (events || []).slice(-36);
    if (!rows.length) {
      container.innerHTML = `<div class="chart-empty">Waiting for scheduler latency samples...</div>`;
      return;
    }
    const W = 560, H = 205, pad = { l: 44, r: 16, t: 26, b: 26 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const totals = rows.map((r) => (r.t_pref_ms || 0) + (r.t_state_ms || 0) + (r.t_policy_ms || 0) + (r.bind_ms || 0));
    const maxY = Math.max(2, ...totals) * 1.15;
    const bw = Math.max(4, iw / rows.length - 2);
    const parts = [
      ["t_pref_ms", "#94a3b8", "Pref"],
      ["t_state_ms", "#0284c7", "State"],
      ["t_policy_ms", "#2563eb", "Scorer"],
      ["bind_ms", "#059669", "K8s Bind"],
    ];

    const bars = rows
      .map((r, i) => {
        const x = pad.l + i * (iw / rows.length) + 1;
        let yCur = pad.t + ih;
        return parts
          .map(([k, col]) => {
            const val = Number(r[k] || 0);
            const h = (val / maxY) * ih;
            yCur -= h;
            return `<rect x="${x.toFixed(1)}" y="${yCur.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="${col}" data-idx="${i}"/>`;
          })
          .join("");
      })
      .join("");

    const legend = parts
      .map(([, col, lbl], i) => `<g transform="translate(${pad.l + i * 95}, 12)"><rect width="9" height="9" rx="2" fill="${col}"/><text x="13" y="8.5" font-size="10.5" fill="#475569">${lbl}</text></g>`)
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="interactive-svg">
        ${legend}
        ${[0, 0.5, 1]
          .map((f) => {
            const y = pad.t + ih * (1 - f);
            return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
                    <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${(maxY * f).toFixed(1)}ms</text>`;
          })
          .join("")}
        ${bars}
        <text x="${pad.l}" y="${H - 6}" font-size="10" fill="#64748b">Last ${rows.length} Pods</text>
        <text x="${W - pad.r}" y="${H - 6}" font-size="10" fill="#64748b" text-anchor="end">Latest: ${esc(rows[rows.length - 1].pod)}</text>
      </svg>`;

    const tip = ensureTooltip(container);
    const svg = container.querySelector("svg");
    svg.querySelectorAll("rect[data-idx]").forEach((el) => {
      el.addEventListener("mousemove", (e) => {
        const r = rows[Number(el.dataset.idx)];
        const rect = svg.getBoundingClientRect();
        tip.innerHTML = `
          <div class="tip-head">${esc(r.pod)} &rarr; ${esc(r.node)}</div>
          <div>Pref Read: <strong class="mono">${Number(r.t_pref_ms || 0).toFixed(2)} ms</strong></div>
          <div>State Cache: <strong class="mono">${Number(r.t_state_ms || 0).toFixed(2)} ms</strong></div>
          <div>Policy Infer: <strong class="mono">${Number(r.t_policy_ms || 0).toFixed(2)} ms</strong></div>
          <div>K8s Bind: <strong class="mono">${Number(r.bind_ms || 0).toFixed(2)} ms</strong></div>`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(rect.width - 175, Math.max(8, e.clientX - rect.left + 12))}px`;
        tip.style.top = `12px`;
      });
      el.addEventListener("mouseleave", () => (tip.style.display = "none"));
    });
  }

  function groupedBars(container, groups, series, yUnit = "") {
    if (!container || !groups.length) return;
    const W = 540, H = 230, pad = { l: 50, r: 16, t: 28, b: 34 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const maxVal = Math.max(1, ...groups.flatMap((g) => series.map((s) => Number(g[s.key] || 0)))) * 1.16;
    const gw = iw / groups.length;
    const bw = Math.min(28, (gw - 14) / series.length);

    const bars = groups
      .map((g, gi) => {
        const gx = pad.l + gi * gw + (gw - bw * series.length) / 2;
        const inner = series
          .map((s, si) => {
            const val = Number(g[s.key] || 0);
            const h = (val / maxVal) * ih;
            const x = gx + si * bw;
            const y = pad.t + ih - h;
            return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${s.color}" data-gi="${gi}" data-si="${si}"/>`;
          })
          .join("");
        return `${inner}<text x="${(pad.l + gi * gw + gw / 2).toFixed(1)}" y="${H - 11}" font-size="10.5" fill="#475569" text-anchor="middle">${esc(g.label)}</text>`;
      })
      .join("");

    const legend = series
      .map((s, i) => `<g transform="translate(${pad.l + i * 115}, 12)"><rect width="9" height="9" rx="2" fill="${s.color}"/><text x="13" y="8.5" font-size="10.5" fill="#475569">${esc(s.label)}</text></g>`)
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="interactive-svg">
        ${legend}
        ${[0, 0.5, 1]
          .map((f) => {
            const y = pad.t + ih * (1 - f);
            return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
                    <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${(maxVal * f).toFixed(1)}${yUnit}</text>`;
          })
          .join("")}
        ${bars}
      </svg>`;

    const tip = ensureTooltip(container);
    const svg = container.querySelector("svg");
    svg.querySelectorAll("rect[data-gi]").forEach((el) => {
      el.addEventListener("mousemove", (e) => {
        const g = groups[Number(el.dataset.gi)];
        const s = series[Number(el.dataset.si)];
        const rect = svg.getBoundingClientRect();
        tip.innerHTML = `<div class="tip-head">${esc(g.label)}</div><div><span class="tip-dot" style="background:${s.color}"></span>${esc(s.label)}: <strong class="mono">${Number(g[s.key]).toFixed(3)}${yUnit}</strong></div>`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(rect.width - 170, Math.max(8, e.clientX - rect.left + 12))}px`;
        tip.style.top = `12px`;
      });
      el.addEventListener("mouseleave", () => (tip.style.display = "none"));
    });
  }

  function paretoScatter(container, points, xLabel = "Energy / Power Proxy", yLabel = "Mean Latency Factor") {
    if (!container || !points.length) return;
    const W = 540, H = 235, pad = { l: 48, r: 22, t: 22, b: 36 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const minX = Math.min(...xs) * 0.9, maxX = Math.max(...xs) * 1.08;
    const minY = Math.max(1.0, Math.min(...ys) * 0.85), maxY = Math.max(4.3, ...ys) * 1.08;
    const xOf = (x) => pad.l + ((x - minX) / (maxX - minX || 1)) * iw;
    const yOf = (y) => pad.t + ih - ((y - minY) / (maxY - minY || 1)) * ih;

    const y4 = yOf(4.0);
    const dots = points
      .map((p, idx) => {
        const cx = xOf(p.x), cy = yOf(p.y);
        return `
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="${p.color}" stroke="#fff" stroke-width="2" data-pi="${idx}" style="cursor:pointer"/>
          <text x="${(cx + 9).toFixed(1)}" y="${(cy + 3).toFixed(1)}" font-size="10.5" font-weight="600" fill="#334155">${esc(p.label)}</text>`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="interactive-svg">
        <line x1="${pad.l}" y1="${y4}" x2="${W - pad.r}" y2="${y4}" stroke="#dc2626" stroke-dasharray="4 4" stroke-width="1.2"/>
        <text x="${W - pad.r - 4}" y="${y4 - 4}" font-size="9.5" fill="#dc2626" text-anchor="end">4.0x SLO bound</text>
        ${[0, 0.5, 1]
          .map((f) => {
            const x = pad.l + f * iw;
            const xv = minX + f * (maxX - minX);
            const y = pad.t + (1 - f) * ih;
            const yv = minY + f * (maxY - minY);
            return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#f1f5f9"/>
                    <text x="${pad.l - 6}" y="${y + 3}" font-size="10" fill="#64748b" text-anchor="end">${yv.toFixed(2)}x</text>
                    <text x="${x}" y="${H - 14}" font-size="10" fill="#64748b" text-anchor="middle">${xv >= 100 ? Math.round(xv) : xv.toFixed(2)}</text>`;
          })
          .join("")}
        <text x="${pad.l + iw / 2}" y="${H - 2}" font-size="10" fill="#64748b" text-anchor="middle">${esc(xLabel)}</text>
        ${dots}
      </svg>`;

    const tip = ensureTooltip(container);
    const svg = container.querySelector("svg");
    svg.querySelectorAll("circle[data-pi]").forEach((el) => {
      el.addEventListener("mousemove", (e) => {
        const p = points[Number(el.dataset.pi)];
        const rect = svg.getBoundingClientRect();
        tip.innerHTML = `<div class="tip-head">${esc(p.label)}</div><div>${esc(xLabel)}: <strong class="mono">${p.x}</strong></div><div>${esc(yLabel)}: <strong class="mono">${p.y}x</strong></div>${p.extra ? `<div>${esc(p.extra)}</div>` : ""}`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(rect.width - 175, Math.max(8, e.clientX - rect.left + 12))}px`;
        tip.style.top = `12px`;
      });
      el.addEventListener("mouseleave", () => (tip.style.display = "none"));
    });
  }

  function capCurve(container, rhoSelected = 0.75, readoutEl = null) {
    if (!container) return;
    const W = 540, H = 220, pad = { l: 44, r: 18, t: 16, b: 32 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const xOf = (rho) => pad.l + ((rho - 0.30) / (0.95 - 0.30)) * iw;
    const yOf = (L) => pad.t + ih - (Math.min(L, 20) / 20) * ih;

    const pts = [];
    for (let r = 0.30; r <= 0.9501; r += 0.01) {
      pts.push(`${xOf(r).toFixed(1)},${yOf(1 / (1 - r)).toFixed(1)}`);
    }

    const Lsel = 1 / (1 - rhoSelected);
    const cx = xOf(rhoSelected), cy = yOf(Lsel), y4 = yOf(4.0);
    const badgeColor = Lsel <= 4.001 ? "#059669" : "#d97706";
    if (readoutEl) {
      readoutEl.innerHTML = `&rho; = ${rhoSelected.toFixed(2)} &rarr; L = ${Lsel.toFixed(2)}&times;`;
    }

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${pad.l}" y="${y4}" width="${iw}" height="${pad.t + ih - y4}" fill="#ecfdf5" opacity="0.65" />
        <line x1="${pad.l}" y1="${y4}" x2="${W - pad.r}" y2="${y4}" stroke="#059669" stroke-dasharray="4 4" stroke-width="1.3"/>
        <text x="${pad.l + 6}" y="${y4 - 5}" font-size="10.5" fill="#047857" font-weight="600">SLO Target L = 4.0x (rho = 0.75)</text>
        ${[0.4, 0.5, 0.6, 0.75, 0.85, 0.95]
          .map(
            (r) => `
          <line x1="${xOf(r)}" y1="${pad.t}" x2="${xOf(r)}" y2="${pad.t + ih}" stroke="#e2e8f0" stroke-width="1"/>
          <text x="${xOf(r)}" y="${H - 10}" font-size="10.5" fill="#64748b" text-anchor="middle">${r.toFixed(2)}</text>`
          )
          .join("")}
        ${[5, 10, 15, 20]
          .map(
            (v) => `
          <line x1="${pad.l}" y1="${yOf(v)}" x2="${W - pad.r}" y2="${yOf(v)}" stroke="#f1f5f9" stroke-width="1"/>
          <text x="${pad.l - 6}" y="${yOf(v) + 3}" font-size="10.5" fill="#64748b" text-anchor="end">${v}x</text>`
          )
          .join("")}
        <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${pts.join(" ")}" />
        <line x1="${cx}" y1="${pad.t}" x2="${cx}" y2="${pad.t + ih}" stroke="${badgeColor}" stroke-width="1.4" stroke-dasharray="3 3"/>
        <circle cx="${cx}" cy="${cy}" r="5.5" fill="${badgeColor}" stroke="#fff" stroke-width="2"/>
      </svg>`;
  }

  return { sparkline, arcGauge, timeSeries, stackedLatency, groupedBars, paretoScatter, capCurve };
})();
