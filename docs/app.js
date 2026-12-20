/* ==========================================================================
   SiliconLLM — Self-Contained Apple-Styled Interactive Telemetry Engine
   Zero external CDN dependencies · Pure HiDPI SVG · Backed by ./data.json
   ========================================================================== */

(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    data: null,
    hcView: "llama70b",
    scView: "v31_push",
    paretoView: "scatter",
    abMetric: "ppl",
    aneView: "m5_max",
    explorerCat: "All",
    explorerQuery: "",
  };

  const tooltip = document.getElementById("chart-tooltip");

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function accentColor(key) {
    const map = {
      blue: "--accent-blue",
      green: "--accent-green",
      indigo: "--accent-indigo",
      teal: "--accent-teal",
      orange: "--accent-orange",
      baseline: "--ink-tertiary",
      rdma: "--accent-blue",
      spec: "--accent-indigo",
      optimized: "--accent-green",
      peak: "--accent-blue",
      native: "--accent-teal",
      "Llama-3.3-70B": "--accent-blue",
      "Qwen3-235B": "--accent-indigo",
      "Qwen3-30B": "--accent-green",
      SiliconNativeLM: "--accent-teal",
      "2× M5 Pro Pod": "--accent-orange",
      "MacBook Neo": "--accent-green",
      orange: "--accent-orange",
    };
    return cssVar(map[key] || "--accent-blue");
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  function showTooltip(evt, title, rows) {
    if (!tooltip) return;
    tooltip.innerHTML =
      `<div class="tt-title">${escapeHtml(title)}</div>` +
      rows
        .map(
          ([k, v]) =>
            `<div class="tt-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`
        )
        .join("");
    tooltip.classList.add("visible");
    tooltip.setAttribute("aria-hidden", "false");
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    if (!tooltip) return;
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY - rect.height - pad;
    if (x + rect.width > window.innerWidth - 12) x = evt.clientX - rect.width - pad;
    if (y < 12) y = evt.clientY + pad;
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    if (!tooltip) return;
    tooltip.classList.remove("visible");
    tooltip.setAttribute("aria-hidden", "true");
  }

  function bindTooltip(el, title, rows) {
    el.addEventListener("mouseenter", (e) => showTooltip(e, title, rows));
    el.addEventListener("mousemove", moveTooltip);
    el.addEventListener("mouseleave", hideTooltip);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, decimals = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toLocaleString(undefined, {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  // ── Theme Control (System | Light | Dark) ─────────────────────────────────
  function initTheme() {
    const saved = localStorage.getItem("siliconllm-theme") || "system";
    applyTheme(saved);
    document.querySelectorAll("[data-theme-set]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.themeSet;
        localStorage.setItem("siliconllm-theme", next);
        applyTheme(next);
        if (state.data) renderAllCharts();
      });
    });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if ((localStorage.getItem("siliconllm-theme") || "system") === "system" && state.data) {
        renderAllCharts();
      }
    });
  }

  function applyTheme(mode) {
    document.documentElement.setAttribute("data-theme", mode);
    document.querySelectorAll("[data-theme-set]").forEach((btn) => {
      const active = btn.dataset.themeSet === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", String(active));
    });
  }

  // ── Scroll-Spy Navigation (Strictly One Active Pill) ─────────────────────
  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll(".nav-link"));
    const items = links
      .map((link) => ({ link, el: document.getElementById(link.dataset.section) }))
      .filter((x) => x.el);

    let ticking = false;
    function updateActive() {
      ticking = false;
      const offset = 120;
      const atBottom =
        window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;

      let activeId = items[0]?.link.dataset.section;
      if (atBottom && items.length) {
        activeId = items[items.length - 1].link.dataset.section;
      } else {
        for (const { link, el } of items) {
          const top = el.getBoundingClientRect().top;
          if (top <= offset) {
            activeId = link.dataset.section;
          }
        }
      }
      links.forEach((l) => l.classList.toggle("active", l.dataset.section === activeId));
    }

    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(updateActive);
        }
      },
      { passive: true }
    );
    updateActive();
  }

  // ── Hero & Meta ───────────────────────────────────────────────────────────
  function renderHero() {
    const { meta, hero_tiles } = state.data;
    document.getElementById("nav-release").textContent = meta.release;
    document.getElementById("hero-hardware").textContent = meta.hardware;
    document.getElementById("badge-tests").textContent = meta.verification_badge;
    document.getElementById("badge-sources").textContent = `${meta.source_files.length} Empirical JSON Reports`;
    const heroRel = document.getElementById("hero-release-link");
    if (heroRel) {
      heroRel.href = meta.release_url;
      heroRel.textContent = `Release ${meta.release} ↗`;
    }
    const footRel = document.getElementById("footer-release-link");
    if (footRel) {
      footRel.href = meta.release_url;
      footRel.textContent = `${meta.release} Release Notes`;
    }
    const footTests = document.getElementById("footer-tests");
    if (footTests) footTests.textContent = meta.verification_badge;
    document.getElementById("footer-generated").textContent = `Generated ${meta.generated_at} · ${meta.source_files.length} JSON sources`;

    const bento = document.getElementById("hero-bento");
    bento.innerHTML = hero_tiles
      .map(
        (t) => `
      <article class="card hero-tile">
        <div>
          <p class="tile-eyebrow">${escapeHtml(t.eyebrow)}</p>
          <div class="tile-metric">
            <span class="tile-value accent-${escapeHtml(t.accent)}">${escapeHtml(t.value)}</span>
            <span class="tile-unit">${escapeHtml(t.unit)}</span>
          </div>
          <p class="tile-headline">${escapeHtml(t.headline)}</p>
        </div>
        <p class="tile-sub">${escapeHtml(t.sub)}</p>
      </article>`
      )
      .join("");
  }

  // ── Chart 1: End-to-End Hill-Climb Progression ────────────────────────────
  function renderHillClimb() {
    const container = document.getElementById("chart-hillclimb");
    const dataset = state.data.hillclimb[state.hcView];
    document.getElementById("hc-chart-title").textContent = dataset.title;
    document.getElementById("hc-subtitle").textContent = dataset.subtitle;

    container.innerHTML = "";

    if (state.hcView === "enterprise") {
      renderEnterpriseGrouped(container, dataset);
      return;
    }

    const stages = dataset.stages;
    const W = 1040;
    const rowH = 48;
    const padL = 228;
    const padR = 175;
    const padT = 14;
    const padB = 26;
    const H = padT + stages.length * rowH + padB;
    const maxVal = Math.max(...stages.map((s) => s.tps)) * 1.06;
    const plotW = W - padL - padR;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": dataset.title });

    // Vertical gridlines
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (plotW * i) / 4;
      const val = (maxVal * i) / 4;
      svg.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg.appendChild(
        svgEl("text", { x: gx, y: H - 6, "text-anchor": "middle", "font-size": 11, class: "svg-mono-muted" }, `${Math.round(val)}`)
      );
    }

    stages.forEach((s, idx) => {
      const y = padT + idx * rowH;
      const barY = y + 9;
      const barH = 26;
      const barW = Math.max(6, (s.tps / maxVal) * plotW);
      const fill = accentColor(s.category);

      svg.appendChild(
        svgEl("text", { x: padL - 14, y: barY + 12, "text-anchor": "end", "font-size": 13, "font-weight": 600, class: "svg-label" }, s.stage)
      );
      svg.appendChild(
        svgEl("text", { x: padL - 14, y: barY + 26, "text-anchor": "end", "font-size": 11, class: "svg-sub" }, s.detail)
      );

      // Track
      svg.appendChild(svgEl("rect", { x: padL, y: barY, width: plotW, height: barH, rx: 7, fill: cssVar("--bg-bar-track") }));

      // Bar
      const rect = svgEl("rect", { x: padL, y: barY, width: barW, height: barH, rx: 7, fill, class: "svg-bar" });
      bindTooltip(rect, s.stage, [
        ["Throughput", `${fmtNum(s.tps, 2)} tok/s`],
        ["Speedup", s.delta],
        ["Energy", s.mj ? `${fmtNum(s.mj, 1)} mJ/tok` : "—"],
        ["Config", s.detail],
      ]);
      svg.appendChild(rect);

      // Right numeric value + delta badge
      svg.appendChild(
        svgEl("text", { x: padL + barW + 10, y: barY + 17, "font-size": 13, "font-weight": 600, class: "svg-mono" }, `${fmtNum(s.tps, 1)} tok/s`)
      );
      svg.appendChild(
        svgEl("text", { x: W - 8, y: barY + 17, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill, class: "svg-mono" }, s.delta)
      );
    });

    container.appendChild(svg);
  }

  function renderEnterpriseGrouped(container, dataset) {
    const tasks = dataset.tasks;
    const W = 1040;
    const H = 320;
    const padL = 62;
    const padR = 24;
    const padT = 34;
    const padB = 56;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const series = [
      { key: "llama70_1n", name: "Llama-70B 1-Node", color: accentColor("baseline") },
      { key: "llama70_k14", name: "Llama-70B 2N K=14", color: accentColor("blue") },
      { key: "qwen235_spec", name: "Qwen3-235B Spec", color: accentColor("indigo") },
      { key: "qwen30_spec", name: "Qwen3-30B Spec", color: accentColor("green") },
    ];
    const maxVal = Math.max(...tasks.flatMap((t) => series.map((s) => t[s.key] || 0))) * 1.12;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": dataset.title });

    // Legend top
    series.forEach((s, i) => {
      const lx = padL + i * 210;
      svg.appendChild(svgEl("rect", { x: lx, y: 6, width: 10, height: 10, rx: 3, fill: s.color }));
      svg.appendChild(svgEl("text", { x: lx + 16, y: 15, "font-size": 12, class: "svg-sub" }, s.name));
    });

    for (let i = 0; i <= 4; i++) {
      const y = padT + plotH - (plotH * i) / 4;
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "svg-grid" }));
      svg.appendChild(svgEl("text", { x: padL - 10, y: y + 4, "text-anchor": "end", "font-size": 11, class: "svg-mono-muted" }, `${Math.round((maxVal * i) / 4)}`));
    }

    const groupW = plotW / tasks.length;
    const barW = Math.min(34, (groupW - 44) / series.length);

    tasks.forEach((t, gi) => {
      const gx = padL + gi * groupW + (groupW - barW * series.length - 12) / 2;
      series.forEach((s, si) => {
        const val = t[s.key] || 0;
        const bh = (val / maxVal) * plotH;
        const bx = gx + si * (barW + 4);
        const by = padT + plotH - bh;
        const rect = svgEl("rect", { x: bx, y: by, width: barW, height: Math.max(2, bh), rx: 5, fill: s.color, class: "svg-bar" });
        const rows = [
          ["Model", s.name],
          ["Decode Speed", `${fmtNum(val, 2)} tok/s`],
        ];
        if (s.key === "llama70_k14") {
          rows.push(["Accepted/Sweep", `${fmtNum(t.llama70_k14_tok_sw, 2)} tok/sw`]);
          rows.push(["Cluster Energy", `${fmtNum(t.llama70_k14_mj, 1)} mJ/tok`]);
        }
        bindTooltip(rect, t.label, rows);
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: bx + barW / 2, y: by - 5, "text-anchor": "middle", "font-size": 10.5, class: "svg-mono" }, `${Math.round(val)}`));
      });
      svg.appendChild(
        svgEl("text", { x: padL + gi * groupW + groupW / 2, y: H - 22, "text-anchor": "middle", "font-size": 12.5, "font-weight": 600, class: "svg-label" }, t.label)
      );
      svg.appendChild(
        svgEl("text", { x: padL + gi * groupW + groupW / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: accentColor("green"), class: "svg-mono" }, "PASS · 100%")
      );
    });

    container.appendChild(svg);
  }

  // ── Chart 2: Apple Silicon Utilization Scorecard ──────────────────────────
  function renderScorecard() {
    const container = document.getElementById("chart-scorecard");
    const sc = state.data.scorecard;
    const mode = sc.modes[state.scView];
    document.getElementById("sc-desc").textContent = mode.desc;
    document.getElementById("sc-chart-title").textContent =
      mode.chart_title || `Apple Silicon Subsystem Utilization — ${mode.label}`;
    const capEl = document.getElementById("sc-chart-caption");
    if (capEl) {
      capEl.textContent =
        mode.caption || "DRAM 536 GB/s/n · SLC 854 GB/s · NAX 121.8 TFLOPS · 3× TB5 27.71 GB/s";
    }

    container.innerHTML = "";
    const subs = sc.subsystems;
    const valMap = Object.fromEntries(mode.values.map((v) => [v.id, v]));

    const W = 1040;
    const rowH = 48;
    const padL = 230;
    const padR = 230;
    const padT = 10;
    const padB = 22;
    const H = padT + subs.length * rowH + padB;
    const plotW = W - padL - padR;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Apple Silicon Utilization Scorecard" });

    [0, 25, 50, 75, 100].forEach((p) => {
      const gx = padL + (plotW * p) / 100;
      svg.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg.appendChild(svgEl("text", { x: gx, y: H - 4, "text-anchor": "middle", "font-size": 11, class: "svg-mono-muted" }, `${p}%`));
    });

    const palette = ["blue", "teal", "green", "indigo", "indigo", "blue", "orange"];

    subs.forEach((sub, idx) => {
      const item = valMap[sub.id] || { pct: 0, measured: "—" };
      const ceilingText = item.ceiling || sub.ceiling;
      const y = padT + idx * rowH;
      const barY = y + 10;
      const barH = 22;
      const pct = Math.max(0, Math.min(100, item.pct));
      const bw = (pct / 100) * plotW;
      const fill = pct === 0 ? cssVar("--ink-tertiary") : accentColor(palette[idx % palette.length]);

      svg.appendChild(svgEl("text", { x: padL - 14, y: barY + 11, "text-anchor": "end", "font-size": 13, "font-weight": 600, class: "svg-label" }, sub.name));
      svg.appendChild(svgEl("text", { x: padL - 14, y: barY + 25, "text-anchor": "end", "font-size": 11, class: "svg-mono-muted" }, `Ceiling: ${ceilingText}`));

      svg.appendChild(svgEl("rect", { x: padL, y: barY, width: plotW, height: barH, rx: 11, fill: cssVar("--bg-bar-track") }));

      const rect = svgEl("rect", { x: padL, y: barY, width: Math.max(pct > 0 ? 8 : 0, bw), height: barH, rx: 11, fill, class: "svg-bar" });
      bindTooltip(rect, sub.name, [
        ["Hardware / Regime", mode.label],
        ["Utilization", `${fmtNum(pct, 1)}%`],
        ["Measured", item.measured],
        ["Physical Ceiling", ceilingText],
      ]);
      svg.appendChild(rect);

      svg.appendChild(
        svgEl("text", { x: padL + plotW + 14, y: barY + 12, "font-size": 12.5, "font-weight": 600, fill, class: "svg-mono" }, `${fmtNum(pct, 1)}%`)
      );
      svg.appendChild(
        svgEl("text", { x: padL + plotW + 66, y: barY + 12, "font-size": 11.5, class: "svg-sub" }, item.measured)
      );
    });

    container.appendChild(svg);
  }

  // ── Chart 3: Speed vs. Energy Pareto Frontier ─────────────────────────────
  function renderPareto() {
    const container = document.getElementById("chart-pareto");
    const legendEl = document.getElementById("pareto-legend");
    const pts = state.data.pareto;
    const families = [
      "Llama-3.3-70B",
      "Qwen3-235B",
      "Qwen3-30B",
      "SiliconNativeLM",
      "2× M5 Pro Pod",
      "MacBook Neo",
    ];

    legendEl.innerHTML = families
      .map(
        (f) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${accentColor(f)}"></span>${escapeHtml(f)}</span>`
      )
      .join("");

    container.innerHTML = "";

    if (state.paretoView === "bars") {
      document.getElementById("pareto-title").textContent = "Hardware Energy Efficiency (mJ/token · Lower is Better)";
      const sorted = [...pts].sort((a, b) => a.mj - b.mj);
      const W = 1040;
      const rowH = 38;
      const padL = 235;
      const padR = 175;
      const padT = 10;
      const padB = 24;
      const H = padT + sorted.length * rowH + padB;
      const plotW = W - padL - padR;
      const maxMj = Math.max(...sorted.map((p) => p.mj)) * 1.08;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Energy Efficiency mJ per token" });

      for (let i = 0; i <= 4; i++) {
        const gx = padL + (plotW * i) / 4;
        svg.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
        svg.appendChild(svgEl("text", { x: gx, y: H - 4, "text-anchor": "middle", "font-size": 11, class: "svg-mono-muted" }, `${Math.round((maxMj * i) / 4)} mJ`));
      }

      sorted.forEach((p, i) => {
        const y = padT + i * rowH;
        const barY = y + 7;
        const barH = 22;
        const bw = Math.max(6, (p.mj / maxMj) * plotW);
        const fill = accentColor(p.family);

        svg.appendChild(svgEl("text", { x: padL - 12, y: barY + 15, "text-anchor": "end", "font-size": 12.5, "font-weight": 500, class: "svg-label" }, p.label));
        svg.appendChild(svgEl("rect", { x: padL, y: barY, width: plotW, height: barH, rx: 6, fill: cssVar("--bg-bar-track") }));
        const rect = svgEl("rect", { x: padL, y: barY, width: bw, height: barH, rx: 6, fill, class: "svg-bar" });
        bindTooltip(rect, p.label, [
          ["Energy", `${fmtNum(p.mj, 1)} mJ/tok`],
          ["Speed", `${fmtNum(p.tps, 2)} tok/s`],
          ["GPU Power", `${fmtNum(p.watts, 1)} W`],
          ["Note", p.tag],
        ]);
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: padL + bw + 8, y: barY + 15, "font-size": 12, "font-weight": 600, class: "svg-mono" }, `${fmtNum(p.mj, 1)} mJ · ${fmtNum(p.tps, 0)} tok/s`));
      });
      container.appendChild(svg);
      return;
    }

    // Interactive Scatter Pareto (Collision-Free Label Placement)
    document.getElementById("pareto-title").textContent = "Throughput (tok/s) vs. Hardware Energy (mJ/token) — Lower-Right is Optimal";
    const W = 1040;
    const H = 395;
    const padL = 76;
    const padR = 40;
    const padT = 26;
    const padB = 54;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxTps = 560;
    const maxMj = 2400;

    const labelOffsets = {
      llama70_l1: { dx: 14, dy: 4, anchor: "start" },
      qwen235_base: { dx: 14, dy: -6, anchor: "start" },
      llama70_k5: { dx: 14, dy: -4, anchor: "start" },
      qwen235_metal4: { dx: 14, dy: 6, anchor: "start" },
      llama70_k14_mean: { dx: 14, dy: -4, anchor: "start" },
      llama70_k14_peak: { dx: -16, dy: 16, anchor: "end", leader: true },
      qwen235_b32: { dx: 0, dy: -22, anchor: "middle", leader: true },
      qwen30_l1: { dx: -16, dy: 5, anchor: "end" },
      qwen30_spec: { dx: 16, dy: 10, anchor: "start", leader: true },
      sn235_b32: { dx: 20, dy: -16, anchor: "start", leader: true },
      sn70_mtp15: { dx: 20, dy: 16, anchor: "start", leader: true },
      sn70_b32: { dx: -16, dy: -16, anchor: "end", leader: true },
      m5pro_70b_hipaa: { dx: -14, dy: -18, anchor: "end", leader: true },
      m5pro_sn70_b128: { dx: -16, dy: -18, anchor: "end", leader: true },
      neo_05b_2b: { dx: 0, dy: -18, anchor: "middle", leader: true },
      neo_4b_3b: { dx: 16, dy: -8, anchor: "start", leader: true },
    };

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Speed vs Energy Pareto Scatter" });

    // Optimal corner highlight
    svg.appendChild(
      svgEl("rect", {
        x: padL + plotW * 0.54,
        y: padT + plotH * 0.6,
        width: plotW * 0.46,
        height: plotH * 0.4,
        rx: 14,
        fill: cssVar("--accent-green-soft"),
        opacity: 0.55,
      })
    );
    svg.appendChild(
      svgEl("text", { x: padL + plotW - 12, y: padT + plotH - 10, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill: accentColor("green"), class: "svg-label" }, "Pareto Optimal Zone (High tok/s, Low mJ/tok)")
    );

    for (let i = 0; i <= 4; i++) {
      const y = padT + plotH - (plotH * i) / 4;
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "svg-grid" }));
      svg.appendChild(svgEl("text", { x: padL - 10, y: y + 4, "text-anchor": "end", "font-size": 11, class: "svg-mono-muted" }, `${Math.round((maxMj * i) / 4)}`));
    }
    for (let i = 0; i <= 5; i++) {
      const x = padL + (plotW * i) / 5;
      svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, class: "svg-grid" }));
      svg.appendChild(svgEl("text", { x, y: H - 26, "text-anchor": "middle", "font-size": 11, class: "svg-mono-muted" }, `${Math.round((maxTps * i) / 5)}`));
    }

    svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, class: "svg-sub" }, "Throughput (tokens / second →)"));
    svg.appendChild(
      svgEl("text", { x: 18, y: padT + plotH / 2, "text-anchor": "middle", "font-size": 12, class: "svg-sub", transform: `rotate(-90 18 ${padT + plotH / 2})` }, "GPU Energy (mJ / token ↓)")
    );

    pts.forEach((p) => {
      const cx = padL + (Math.min(p.tps, maxTps) / maxTps) * plotW;
      const cy = padT + plotH - (Math.min(p.mj, maxMj) / maxMj) * plotH;
      const r = 6 + Math.min(7, (p.watts || 60) / 26);
      const fill = accentColor(p.family);
      const pos = labelOffsets[p.id] || { dx: cx > W - 190 ? -14 : 14, dy: 4, anchor: cx > W - 190 ? "end" : "start" };

      const g = svgEl("g", { class: "svg-bar" });
      if (pos.leader) {
        g.appendChild(
          svgEl("line", {
            x1: cx,
            y1: cy,
            x2: cx + pos.dx * 0.78,
            y2: cy + pos.dy * 0.78,
            stroke: cssVar("--hairline-strong"),
            "stroke-width": 1,
          })
        );
      }
      g.appendChild(svgEl("circle", { cx, cy, r: r + 4, fill, opacity: 0.16 }));
      g.appendChild(svgEl("circle", { cx, cy, r, fill, stroke: cssVar("--bg-surface"), "stroke-width": 2 }));
      g.appendChild(
        svgEl("text", { x: cx + pos.dx, y: cy + pos.dy, "text-anchor": pos.anchor, "font-size": 11, "font-weight": 500, class: "svg-label" }, p.label)
      );

      bindTooltip(g, p.label, [
        ["Family / Tier", p.family],
        ["Throughput", `${fmtNum(p.tps, 2)} tok/s`],
        ["Energy", `${fmtNum(p.mj, 1)} mJ/tok`],
        ["GPU Power", `${fmtNum(p.watts, 1)} W`],
        ["Highlight", p.tag],
      ]);
      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  // ── Chart 4: 3x TB5 RDMA Scaling & Local DDP Training ─────────────────────
  function renderRdmaDdp() {
    const rdma = state.data.rdma_ddp;

    // 4A: Cable Scaling
    const c1 = document.getElementById("chart-rdma-cables");
    c1.innerHTML = "";
    const cables = rdma.cable_scaling;
    const W = 520;
    const H = 250;
    const padL = 148;
    const padR = 78;
    const padT = 10;
    const padB = 26;
    const rowH = (H - padT - padB) / cables.length;
    const plotW = W - padL - padR;
    const maxBw = 30;
    const svg1 = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "TB5 RDMA Cable Bandwidth Scaling" });

    [0, 10, 20, 30].forEach((v) => {
      const gx = padL + (v / maxBw) * plotW;
      svg1.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg1.appendChild(svgEl("text", { x: gx, y: H - 6, "text-anchor": "middle", "font-size": 10.5, class: "svg-mono-muted" }, `${v} GB/s`));
    });

    cables.forEach((c, i) => {
      const y = padT + i * rowH + 6;
      const barH = 24;
      const bw = (c.gbs / maxBw) * plotW;
      const fill = i === cables.length - 1 ? accentColor("blue") : i === 0 ? accentColor("baseline") : accentColor("teal");

      svg1.appendChild(svgEl("text", { x: padL - 10, y: y + 16, "text-anchor": "end", "font-size": 12, "font-weight": 600, class: "svg-label" }, c.label));
      svg1.appendChild(svgEl("rect", { x: padL, y, width: plotW, height: barH, rx: 6, fill: cssVar("--bg-bar-track") }));
      const rect = svgEl("rect", { x: padL, y, width: bw, height: barH, rx: 6, fill, class: "svg-bar" });
      bindTooltip(rect, c.label, [
        ["256 MB all_sum BW", `${fmtNum(c.gbs, 2)} GB/s`],
        ["4 KB Latency", `${fmtNum(c.lat_4k_us, 2)} µs`],
        ["Notes", c.note],
      ]);
      svg1.appendChild(rect);
      svg1.appendChild(svgEl("text", { x: padL + bw + 8, y: y + 16, "font-size": 12, "font-weight": 600, class: "svg-mono" }, `${fmtNum(c.gbs, 2)}`));
    });
    c1.appendChild(svg1);

    document.getElementById("rdma-tax-strip").innerHTML = rdma.rdma_tax
      .map(
        (t) => `
      <div class="mini-stat">
        <div class="mini-stat-label">xctrace RDMA Tax · ${escapeHtml(t.model)}</div>
        <div class="mini-stat-val accent-${t.tax_pct === 0 ? "green" : "blue"}">${fmtNum(t.tax_pct, 1)}% <span class="mono-caption">(${t.barriers} syncs)</span></div>
        <div class="mini-stat-note">${escapeHtml(t.note)}</div>
      </div>`
      )
      .join("");

    // 4B: DDP Training 1-Node vs 2-Node
    const c2 = document.getElementById("chart-ddp");
    c2.innerHTML = "";
    const ddp = rdma.ddp_training;
    const svg2 = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "1-Node vs 2-Node DDP Training Scaling" });
    const cardW = (W - 24) / 2;

    ddp.forEach((d, idx) => {
      const x0 = idx * (cardW + 24);
      const maxT = d.two_node_tps * 1.18;
      const bTop = 44;
      const bH = 148;
      const bw = 62;

      svg2.appendChild(svgEl("text", { x: x0 + cardW / 2, y: 18, "text-anchor": "middle", "font-size": 12.5, "font-weight": 600, class: "svg-label" }, d.model));
      svg2.appendChild(svgEl("text", { x: x0 + cardW / 2, y: 34, "text-anchor": "middle", "font-size": 11, fill: accentColor("green"), class: "svg-mono" }, `${fmtNum(d.scaling_x, 2)}× (${fmtNum(d.efficiency_pct, 1)}% linear)`));

      const h1 = (d.single_node_tps / maxT) * bH;
      const h2 = (d.two_node_tps / maxT) * bH;
      const bx1 = x0 + cardW / 2 - bw - 10;
      const bx2 = x0 + cardW / 2 + 10;

      const r1 = svgEl("rect", { x: bx1, y: bTop + bH - h1, width: bw, height: h1, rx: 8, fill: accentColor("baseline"), class: "svg-bar" });
      const r2 = svgEl("rect", { x: bx2, y: bTop + bH - h2, width: bw, height: h2, rx: 8, fill: idx === 0 ? accentColor("green") : accentColor("teal"), class: "svg-bar" });

      bindTooltip(r1, `${d.model} (1-Node)`, [["Throughput", `${fmtNum(d.single_node_tps, 1)} tok/s`]]);
      bindTooltip(r2, `${d.model} (2-Node 3× TB5)`, [
        ["Throughput", `${fmtNum(d.two_node_tps, 1)} tok/s`],
        ["Scaling", `${fmtNum(d.scaling_x, 2)}× (${fmtNum(d.efficiency_pct, 1)}%)`],
        ["Sustained RDMA", `${fmtNum(d.rdma_gbs, 2)} GB/s (${fmtNum(d.rdma_sync_ms, 1)} ms)`],
        ["Cluster NAX", `${fmtNum(d.cluster_tflops, 1)} TFLOPS · ${fmtNum(d.cluster_watts, 1)} W`],
      ]);

      svg2.appendChild(r1);
      svg2.appendChild(r2);
      svg2.appendChild(svgEl("text", { x: bx1 + bw / 2, y: bTop + bH - h1 - 6, "text-anchor": "middle", "font-size": 11, class: "svg-mono" }, fmtNum(d.single_node_tps, 0)));
      svg2.appendChild(svgEl("text", { x: bx2 + bw / 2, y: bTop + bH - h2 - 6, "text-anchor": "middle", "font-size": 11, "font-weight": 600, class: "svg-mono" }, fmtNum(d.two_node_tps, 0)));
      svg2.appendChild(svgEl("text", { x: bx1 + bw / 2, y: bTop + bH + 18, "text-anchor": "middle", "font-size": 11, class: "svg-sub" }, "1-Node"));
      svg2.appendChild(svgEl("text", { x: bx2 + bw / 2, y: bTop + bH + 18, "text-anchor": "middle", "font-size": 11, class: "svg-sub" }, "2-Node TB5"));
    });
    c2.appendChild(svg2);

    document.getElementById("ddp-metrics-strip").innerHTML = ddp
      .map(
        (d) => `
      <div class="mini-stat">
        <div class="mini-stat-label">${escapeHtml(d.model)}</div>
        <div class="mini-stat-val accent-green">${fmtNum(d.rdma_gbs, 2)} GB/s <span class="mono-caption">(${fmtNum(d.bucket_mib, 0)} MiB)</span></div>
        <div class="mini-stat-note">${fmtNum(d.cluster_tflops, 1)} TFLOPS · ${fmtNum(d.rdma_sync_pct, 2)}% sync time</div>
      </div>`
      )
      .join("");
  }

  // ── Chart 5: SiliconNativeLM Ablation & NAX Roofline ──────────────────────
  function renderAblation() {
    const ab = state.data.ablation;
    const isPpl = state.abMetric === "ppl";
    document.getElementById("ablation-left-title").textContent = isPpl
      ? "Held-Out Byte Perplexity (Lower is Better)"
      : "Held-Out Bits Per Byte (Lower is Better)";

    // 5A: Ablation bars
    const c1 = document.getElementById("chart-ablation");
    c1.innerHTML = "";
    const arms = ab.arms;
    const W = 520;
    const H = 260;
    const padL = 175;
    const padR = 72;
    const padT = 12;
    const padB = 26;
    const rowH = (H - padT - padB) / arms.length;
    const plotW = W - padL - padR;
    const vals = arms.map((a) => (isPpl ? a.heldout_byte_ppl : a.heldout_bpb));
    const maxV = Math.max(...vals) * 1.12;
    const svg1 = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "SiliconNativeLM Training Ablation" });

    for (let i = 0; i <= 4; i++) {
      const gx = padL + (plotW * i) / 4;
      svg1.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg1.appendChild(svgEl("text", { x: gx, y: H - 6, "text-anchor": "middle", "font-size": 10.5, class: "svg-mono-muted" }, fmtNum((maxV * i) / 4, isPpl ? 1 : 2)));
    }

    arms.forEach((a, i) => {
      const v = isPpl ? a.heldout_byte_ppl : a.heldout_bpb;
      const y = padT + i * rowH + 10;
      const barH = 26;
      const bw = (v / maxV) * plotW;
      const fill = i === 0 ? accentColor("baseline") : i === 1 ? accentColor("green") : i === 2 ? accentColor("blue") : accentColor("teal");

      svg1.appendChild(svgEl("text", { x: padL - 10, y: y + 12, "text-anchor": "end", "font-size": 12, "font-weight": 600, class: "svg-label" }, a.label));
      svg1.appendChild(svgEl("text", { x: padL - 10, y: y + 25, "text-anchor": "end", "font-size": 10.5, class: "svg-mono-muted" }, `${a.effective_depth}L eff · ${a.rdma_barriers} RDMA`));
      svg1.appendChild(svgEl("rect", { x: padL, y, width: plotW, height: barH, rx: 6, fill: cssVar("--bg-bar-track") }));
      const rect = svgEl("rect", { x: padL, y, width: bw, height: barH, rx: 6, fill, class: "svg-bar" });
      const rows = [
        ["Held-Out Byte PPL", fmtNum(a.heldout_byte_ppl, 2)],
        ["Held-Out BPB", fmtNum(a.heldout_bpb, 3)],
        ["Effective Depth", `${a.effective_depth}L (${a.params_m}M params)`],
        ["TP=2 RDMA Barriers", `${a.rdma_barriers}/step`],
      ];
      if (a.mtp_tok_sw) rows.push(["Native MTP-4", `${a.mtp_tok_sw} tok/sw · exact=${a.exact_parity}`]);
      bindTooltip(rect, a.label, rows);
      svg1.appendChild(rect);
      svg1.appendChild(svgEl("text", { x: padL + bw + 8, y: y + 17, "font-size": 12, "font-weight": 600, class: "svg-mono" }, fmtNum(v, isPpl ? 2 : 3)));
    });
    c1.appendChild(svg1);

    // 5B: NAX Roofline Utilization
    const c2 = document.getElementById("chart-nax");
    c2.innerHTML = "";
    const nax = ab.nax_roofline;
    const rowH2 = (H - padT - padB) / nax.length;
    const svg2 = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Frontier 70B Cluster NAX Compute Utilization" });

    [0, 20, 40, 60].forEach((p) => {
      const gx = padL + (p / 65) * plotW;
      svg2.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg2.appendChild(svgEl("text", { x: gx, y: H - 6, "text-anchor": "middle", "font-size": 10.5, class: "svg-mono-muted" }, `${p}%`));
    });

    nax.forEach((n, i) => {
      const y = padT + i * rowH2 + 8;
      const barH = 22;
      const bw = Math.max(6, (n.nax_pct / 65) * plotW);
      const fill = i === 0 ? accentColor("baseline") : i === 1 ? accentColor("blue") : accentColor("teal");

      svg2.appendChild(svgEl("text", { x: padL - 10, y: y + 15, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, class: "svg-label" }, n.label));
      svg2.appendChild(svgEl("rect", { x: padL, y, width: plotW, height: barH, rx: 6, fill: cssVar("--bg-bar-track") }));
      const rect = svgEl("rect", { x: padL, y, width: bw, height: barH, rx: 6, fill, class: "svg-bar" });
      bindTooltip(rect, n.label, [
        ["Cluster NAX Util", `${fmtNum(n.nax_pct, 1)}% (${fmtNum(n.tflops, 1)} TFLOPS)`],
        ["Throughput", `${fmtNum(n.tps, 1)} tok/s`],
        ["Cluster Energy", `${fmtNum(n.mj, 1)} mJ/tok`],
        ["RDMA Barriers", `${n.barriers}/sweep`],
      ]);
      svg2.appendChild(rect);
      svg2.appendChild(svgEl("text", { x: padL + bw + 8, y: y + 15, "font-size": 11.5, "font-weight": 600, class: "svg-mono" }, `${fmtNum(n.nax_pct, 1)}%`));
    });
    c2.appendChild(svg2);
  }

  // ── Chart 6: Heterogeneous 16-Core ANE + Metal 4 GPU Overlap & EAGLE ─────
  function renderAneGpu() {
    const { overlap, tiers, eagle_models, silicon_native_chat } = state.data.ane_gpu;
    const tier = (tiers && tiers[state.aneView]) || null;
    const W = 520;
    const H = 260;

    if (tier) {
      const descEl = document.getElementById("ane-section-desc");
      const titleEl = document.getElementById("ane-chart-title");
      const capEl = document.getElementById("ane-chart-caption");
      if (descEl) descEl.textContent = tier.desc;
      if (titleEl) titleEl.textContent = tier.title;
      if (capEl) capEl.textContent = tier.caption;
    }

    // 6A: Solo vs Concurrent TFLOPS
    const c1 = document.getElementById("chart-ane-overlap");
    c1.innerHTML = "";
    const bars = tier
      ? tier.bars.map((b) => ({ label: b.label, val: b.val, color: accentColor(b.color), note: b.note }))
      : [
          { label: "GPU Solo (Node)", val: overlap.gpu_solo_tflops, color: accentColor("blue"), note: `${overlap.gpu_solo_ms} ms/step` },
          { label: "ANE Solo (Node)", val: overlap.ane_solo_tflops, color: accentColor("indigo"), note: `${overlap.ane_solo_ms} ms/step` },
          { label: "GPU+ANE Concurrent (Node)", val: overlap.node_combined_tflops, color: accentColor("teal"), note: `${overlap.gpu_concurrent_tflops} + ${overlap.ane_concurrent_tflops} TFLOPS` },
          { label: "2-Node Cluster Combined", val: overlap.cluster_combined_tflops, color: accentColor("green"), note: `${overlap.wall_overlap_speedup}× wall-clock overlap` },
        ];
    const padL = 178;
    const padR = 84;
    const padT = 14;
    const padB = 26;
    const plotW = W - padL - padR;
    const maxV = tier ? tier.max_tflops : 150;
    const rowH = (H - padT - padB) / bars.length;
    const svg1 = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "ANE and Metal 4 GPU Concurrent TFLOPS" });

    const ticks = maxV <= 10 ? [0, 2, 4, 6] : maxV <= 80 ? [0, 25, 50, 75] : [0, 50, 100, 150];
    ticks.forEach((v) => {
      const gx = padL + (v / maxV) * plotW;
      svg1.appendChild(svgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "svg-grid" }));
      svg1.appendChild(svgEl("text", { x: gx, y: H - 6, "text-anchor": "middle", "font-size": 10.5, class: "svg-mono-muted" }, `${v} TF`));
    });

    const gpuRet = tier ? tier.gpu_retention_pct : overlap.gpu_retention_pct;
    const aneRet = tier ? tier.ane_retention_pct : overlap.ane_retention_pct;
    bars.forEach((b, i) => {
      const y = padT + i * rowH + 10;
      const barH = 26;
      const bw = Math.min(plotW, (b.val / maxV) * plotW);
      svg1.appendChild(svgEl("text", { x: padL - 10, y: y + 16, "text-anchor": "end", "font-size": 12, "font-weight": 600, class: "svg-label" }, b.label));
      svg1.appendChild(svgEl("rect", { x: padL, y, width: plotW, height: barH, rx: 6, fill: cssVar("--bg-bar-track") }));
      const rect = svgEl("rect", { x: padL, y, width: bw, height: barH, rx: 6, fill: b.color, class: "svg-bar" });
      bindTooltip(rect, b.label, [
        ["Compute", `${fmtNum(b.val, 2)} TFLOPS`],
        ["Detail", b.note],
        ["GPU Retention", `${gpuRet}%`],
        ["ANE Retention", `${aneRet}%`],
      ]);
      svg1.appendChild(rect);
      svg1.appendChild(svgEl("text", { x: padL + bw + 8, y: y + 17, "font-size": 12, "font-weight": 600, class: "svg-mono" }, `${fmtNum(b.val, 2)} TF`));
    });
    c1.appendChild(svg1);

    // 6B: Compiled EAGLE ANE Drafters
    const c2 = document.getElementById("chart-eagle");
    c2.innerHTML = `
      <div class="inline-metrics" style="margin-top:0;padding-top:0;border-top:none;">
        ${eagle_models
          .map(
            (m) => `
          <div class="mini-stat">
            <div class="mini-stat-label">${escapeHtml(m.model)} (H=${m.hidden_size})</div>
            <div class="mini-stat-val accent-indigo">${fmtNum(m.ane_step_ms, 3)} ms <span class="mono-caption">(${fmtNum(m.ane_draft_tps, 0)} draft tok/s)</span></div>
            <div class="mini-stat-note">Mean FP16 err: <code>${m.mean_err}</code> · Top-5: ${fmtNum(m.top5_pct, 1)}% · Lossless: <strong>${m.exact_parity ? "100%" : "—"}</strong></div>
          </div>`
          )
          .join("")}
      </div>
      <div class="mini-stat" style="margin-top:12px;">
        <div class="mini-stat-label">SiliconNativeLM-Chat Self-Speculative BPE (${escapeHtml(silicon_native_chat.base_model)})</div>
        <div class="mini-stat-val accent-teal">${fmtNum(silicon_native_chat.peak_tps, 1)} tok/s <span class="mono-caption">· ${fmtNum(silicon_native_chat.top3_pct, 1)}% Top-3 agreement in ${fmtNum(silicon_native_chat.head_train_sec, 1)}s training</span></div>
        <div class="mini-stat-note">Zero external draft model · 0.00 PPL degradation · 100% lossless Python &amp; JSON parity</div>
      </div>
    `;
  }

  // ── Optional v3.1 / Next-Gen Silicon Push Section ─────────────────────────
  function renderNextGenTracks() {
    const tracks = state.data.next_gen_tracks || [];
    const sec = document.getElementById("nextgen");
    const grid = document.getElementById("nextgen-grid");
    if (!tracks.length) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    grid.innerHTML = tracks
      .map(
        (t) => `
      <article class="card">
        <div class="card-top" style="margin-bottom:6px;">
          <h3 class="card-title accent-${escapeHtml(t.accent)}">${escapeHtml(t.title)}</h3>
          <span class="source-pill" title="${escapeHtml(t.file)}">${escapeHtml(t.file.replace(/_report\.json$/, ".json"))}</span>
        </div>
        ${t.headline ? `<div class="tile-value accent-${escapeHtml(t.accent)}" style="font-size:26px;margin:4px 0 4px;">${escapeHtml(t.headline)}</div>` : ""}
        ${t.subtitle ? `<p class="tile-sub" style="margin-bottom:12px;">${escapeHtml(t.subtitle)}</p>` : ""}
        <div class="track-kv-list">
          ${t.highlights
            .map(
              (h) => `
            <div class="track-kv">
              <div class="track-k">${escapeHtml(h.key)}</div>
              <div class="track-v">${escapeHtml(String(h.value))}</div>
            </div>`
            )
            .join("")}
        </div>
      </article>`
      )
      .join("");
  }

  // ── Benchmark Data Explorer Table ─────────────────────────────────────────
  function renderExplorer() {
    const tbody = document.getElementById("explorer-tbody");
    const q = state.explorerQuery.trim().toLowerCase();
    const rows = state.data.explorer.filter((r) => {
      const catOk = state.explorerCat === "All" || r.category === state.explorerCat;
      const text = `${r.category} ${r.model} ${r.config} ${r.quality} ${r.source}`.toLowerCase();
      return catOk && (!q || text.includes(q));
    });

    tbody.innerHTML = rows
      .map((r) => {
        const catSlug = String(r.category).replace(/[^a-zA-Z0-9]/g, "");
        const catClass = `cat-${catSlug}`;
        const shortSource = r.source.replace(/_report\.json$/, ".json");
        return `
        <tr>
          <td><span class="cat-badge ${catClass}">${escapeHtml(r.category)}</span></td>
          <td><strong>${escapeHtml(r.model)}</strong></td>
          <td>${escapeHtml(r.config)}</td>
          <td class="num">${r.tps !== null ? fmtNum(r.tps, 1) : "—"}</td>
          <td class="num">${r.energy_mj !== null ? fmtNum(r.energy_mj, 1) : "—"}</td>
          <td class="num">${r.watts !== null ? fmtNum(r.watts, 1) : "—"}</td>
          <td>${escapeHtml(r.quality)}</td>
          <td><span class="source-pill" title="${escapeHtml(r.source)}">${escapeHtml(shortSource)}</span></td>
        </tr>`;
      })
      .join("");
  }

  function bindControls() {
    document.querySelectorAll("[data-hc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.hcView = btn.dataset.hc;
        document.querySelectorAll("[data-hc]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderHillClimb();
      });
    });

    document.querySelectorAll("[data-sc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scView = btn.dataset.sc;
        document.querySelectorAll("[data-sc]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderScorecard();
      });
    });

    document.querySelectorAll("[data-pareto]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoView = btn.dataset.pareto;
        document.querySelectorAll("[data-pareto]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderPareto();
      });
    });

    document.querySelectorAll("[data-ab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.abMetric = btn.dataset.ab;
        document.querySelectorAll("[data-ab]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderAblation();
      });
    });

    document.querySelectorAll("[data-ane]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.aneView = btn.dataset.ane;
        document.querySelectorAll("[data-ane]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderAneGpu();
      });
    });

    document.querySelectorAll("[data-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.explorerCat = btn.dataset.cat;
        document.querySelectorAll("[data-cat]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderExplorer();
      });
    });

    const search = document.getElementById("explorer-search");
    if (search) {
      search.addEventListener("input", (e) => {
        state.explorerQuery = e.target.value;
        renderExplorer();
      });
    }
  }

  function renderAllCharts() {
    renderHillClimb();
    renderScorecard();
    renderPareto();
    renderRdmaDdp();
    renderAblation();
    renderAneGpu();
  }

  async function init() {
    initTheme();
    initScrollSpy();
    bindControls();

    try {
      const res = await fetch("./data.json", { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.data = await res.json();
      renderHero();
      renderAllCharts();
      renderNextGenTracks();
      renderExplorer();
    } catch (err) {
      const bento = document.getElementById("hero-bento");
      if (bento) {
        bento.innerHTML = `<div class="card" style="grid-column:1/-1;"><strong>Unable to load ./data.json</strong><p class="tile-sub" style="margin-top:6px;">Serve <code>docs/</code> over HTTP (e.g. <code>python3 -m http.server -d docs 8080</code>) or GitHub Pages HTTPS. Error: ${escapeHtml(err.message)}</p></div>`;
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
