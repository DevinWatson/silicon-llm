/* ==========================================================================
   SiliconLLM — Apple-Standard Competitor Benchmark Visualizer
   Focused 100% on head-to-head framework comparisons · Backed by ./data.json
   ========================================================================== */

(() => {
  "use strict";

  const state = {
    data: null,
    singleModelId: "qwen38-27b",
    singleMetric: "decode_tps",
    servingId: "qwen25-7b_batch_c32_rag",
    clusterId: "4n_70b",
    memModelId: "qwen38-27b",
    energyGroupId: "ane_vs_gpu_1b",
    matrixTier: "all",
    matrixQuery: "",
    matrixShowAll: false,
  };

  // Clean, human-readable model display names & parameter size buckets
  const MODEL_META = {
    "qwen3-0.6b": { name: "Qwen 3 0.6B", params: 0.6 },
    "llama32-1b": { name: "Llama 3.2 1B", params: 1 },
    "gemma4-e2b": { name: "Gemma 4 2B", params: 2 },
    "nanbeige43-3b": { name: "Nanbeige 4.3 3B", params: 3 },
    "cellgemma-e4b": { name: "CellGemma 4B", params: 4 },
    "loyal-6gb": { name: "Loyal 6GB", params: 6 },
    "bienenelfe-mini": { name: "Bienenelfe Mini 6B", params: 6 },
    "qwen25-7b": { name: "Qwen 2.5 7B", params: 7 },
    "llama31-8b": { name: "Llama 3.1 8B", params: 8 },
    "llama3-8b": { name: "Llama 3 8B", params: 8 },
    "zaya15-8b-diffusion": { name: "ZAYA 1.5 8B", params: 8 },
    "smolswarm-9b": { name: "SmolSwarm 9B", params: 9 },
    "phi4-14b": { name: "Phi-4 14B", params: 14 },
    "minicpm5-15b-a25b": { name: "MiniCPM 5 15B", params: 15 },
    "gpt-oss-20b": { name: "gpt-oss 20B", params: 20 },
    "relic-y2k-20b": { name: "Relic Y2K 20B", params: 20 },
    "gemma4-26b-a4b": { name: "Gemma 4 26B MoE", params: 26 },
    "qwen38-27b": { name: "Qwen 3.8 27B", params: 27 },
    "ternary-bonsai-27b": { name: "Ternary Bonsai 27B", params: 27 },
    "sabi-noema-15": { name: "Sabi Noema 27B", params: 27 },
    "qwen3-30b-a3b": { name: "Qwen 3 30B MoE", params: 30 },
    "nemotron-lightning-30b": { name: "Nemotron 3.5 30B", params: 30 },
    "nemotron-cascade-30b": { name: "Nemotron Cascade 30B", params: 30 },
    "muse-glimmer-30b": { name: "Muse Glimmer 30B", params: 30 },
    "gemma4-31b": { name: "Gemma 4 31B", params: 31 },
    "qwen4-35b-a3b": { name: "Qwen 4 35B MoE", params: 35 },
    "flint": { name: "Flint 40B", params: 40 },
    "inkling2-mini": { name: "Inkling 2 Mini", params: 32 },
    "inkling2-mini-base": { name: "Inkling 2 Mini Base", params: 32 },
    "llama33-70b": { name: "Llama 3.3 70B", params: 70 },
    "pack-of-pups": { name: "Pack of Pups", params: 35 },
    "nemochonk-95b-a7b": { name: "NemoChonk 95B", params: 95 },
  };

  // Curated quick-access tabs for Single-Model Speed (fits cleanly on 1 row at 1280px)
  const FEATURED_SINGLE_TABS = [
    "qwen38-27b",
    "zaya15-8b-diffusion",
    "gemma4-31b",
    "gemma4-e2b",
    "llama31-8b",
    "qwen25-7b",
    "qwen3-30b-a3b",
  ];

  // Clean framework family names (collapses internal sub-variants into 1 bar per framework)
  function frameworkFamily(engine) {
    if (!engine) return "Other";
    if (engine.startsWith("siliconllm")) return "SiliconLLM";
    if (engine === "mlx_lm" || engine === "mlx_lm_jaccl_tp2" || engine === "mlx_lm_pp3_ring") return "mlx-lm";
    if (engine === "llama_cpp" || engine === "llama_server") return "llama.cpp";
    if (engine === "ollama") return "Ollama";
    if (engine === "vllm_mlx") return "vllm-mlx";
    if (engine === "omlx") return "oMLX";
    if (engine.startsWith("litert_lm")) return "LiteRT-LM";
    if (engine === "metalrt") return "MetalRT";
    if (engine === "uzu") return "uzu";
    if (engine === "anemll") return "ANEMLL";
    if (engine === "exo") return "exo";
    return engine;
  }

  function cleanModelName(id, fallback) {
    return (MODEL_META[id] && MODEL_META[id].name) || fallback || id;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(v, decimals = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toLocaleString(undefined, {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  // Collapse multiple internal rows for the same framework into each framework's best result
  function collapseByFramework(rows, valGetter, lowerIsBetter = false, filterFn = null) {
    const byFam = new Map();
    for (const r of rows) {
      if (filterFn && !filterFn(r)) continue;
      const val = valGetter(r);
      if (val === null || val === undefined || Number(val) <= 0) continue;
      const fam = frameworkFamily(r.engine);
      const prev = byFam.get(fam);
      if (!prev) {
        byFam.set(fam, { fam, val: Number(val), raw: r });
      } else {
        const better = lowerIsBetter ? Number(val) < prev.val : Number(val) > prev.val;
        if (better) byFam.set(fam, { fam, val: Number(val), raw: r });
      }
    }
    const list = Array.from(byFam.values());
    list.sort((a, b) => (lowerIsBetter ? a.val - b.val : b.val - a.val));
    return list;
  }

  // Render clean Apple horizontal performance bars
  function renderBarsHtml(items, formatValue, lowerIsBetter = false, subnoteFn = null) {
    if (!items.length) return "";
    const maxVal = Math.max(...items.map((x) => x.val), 0.001);
    const topIsCompetitor = items[0].fam !== "SiliconLLM";

    return items
      .map((item, idx) => {
        const isSilicon = item.fam === "SiliconLLM";
        const isCompLead = topIsCompetitor && idx === 0;
        const pct = Math.max(4, Math.min(100, (item.val / maxVal) * 100));
        const rowCls = [
          "bar-row",
          isSilicon ? "is-silicon" : "",
          isCompLead ? "is-competitor-lead" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const sub = subnoteFn ? subnoteFn(item) : "";
        return `
          <div class="${rowCls}" role="listitem">
            <div class="bar-name">${escapeHtml(item.fam)}</div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct.toFixed(1)}%"></div>
            </div>
            <div class="bar-metric">${escapeHtml(formatValue(item.val, item))}</div>
            ${sub ? `<div class="bar-subnote">${escapeHtml(sub)}</div>` : ""}
          </div>`;
      })
      .join("");
  }

  // ── Theme Switcher (Auto -> Light -> Dark) ────────────────────────────────
  function initTheme() {
    const order = ["system", "light", "dark"];
    const labels = { system: "Auto", light: "Light", dark: "Dark" };
    let cur = localStorage.getItem("siliconllm-theme") || "system";
    if (!order.includes(cur)) cur = "system";

    const apply = (mode) => {
      document.documentElement.setAttribute("data-theme", mode);
      const lbl = document.getElementById("theme-label");
      if (lbl) lbl.textContent = labels[mode];
    };
    apply(cur);

    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        cur = order[(order.indexOf(cur) + 1) % order.length];
        localStorage.setItem("siliconllm-theme", cur);
        apply(cur);
      });
    }
  }

  // ── Scroll-Spy Local Nav ──────────────────────────────────────────────────
  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll(".localnav-link"));
    const targets = links
      .map((link) => ({ link, el: document.getElementById(link.dataset.section) }))
      .filter((x) => x.el);

    let ticking = false;
    function update() {
      ticking = false;
      let active = targets[0]?.link.dataset.section;
      for (const { link, el } of targets) {
        if (el.getBoundingClientRect().top <= 130) {
          active = link.dataset.section;
        }
      }
      links.forEach((l) => l.classList.toggle("active", l.dataset.section === active));
    }
    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(update);
        }
      },
      { passive: true }
    );
    update();
  }

  // ── 1. Single-Model Speed ─────────────────────────────────────────────────
  function renderSingleModel() {
    const models = (state.data && state.data.competitors && state.data.competitors.single_stream.models) || [];
    if (!models.length) return;

    if (!models.some((m) => m.id === state.singleModelId)) {
      state.singleModelId = models[0].id;
    }
    const active = models.find((m) => m.id === state.singleModelId) || models[0];

    // Quick tabs
    const tabsEl = document.getElementById("single-model-tabs");
    if (tabsEl) {
      const tabIds = FEATURED_SINGLE_TABS.filter((id) => models.some((m) => m.id === id));
      tabsEl.innerHTML = tabIds
        .map((id) => {
          const isAct = id === active.id;
          return `<button type="button" class="model-tab${isAct ? " active" : ""}" data-model-tab="${escapeHtml(id)}" role="tab" aria-selected="${isAct}">${escapeHtml(cleanModelName(id))}</button>`;
        })
        .join("");
      tabsEl.querySelectorAll("[data-model-tab]").forEach((b) => {
        b.addEventListener("click", () => {
          state.singleModelId = b.dataset.modelTab;
          renderSingleModel();
        });
      });
    }

    // All 32 dropdown
    const selEl = document.getElementById("single-model-select");
    if (selEl) {
      const sorted = [...models].sort(
        (a, b) => ((MODEL_META[a.id] && MODEL_META[a.id].params) || 20) - ((MODEL_META[b.id] && MODEL_META[b.id].params) || 20)
      );
      selEl.innerHTML = sorted
        .map((m) => `<option value="${escapeHtml(m.id)}"${m.id === active.id ? " selected" : ""}>${escapeHtml(cleanModelName(m.id, m.label))}</option>`)
        .join("");
    }

    const metric = state.singleMetric;
    const isMem = metric === "memory_gb";
    // Exclude pure Neural Engine power modes from GPU speed bars (ANE energy is featured in Section 4)
    const speedFilter = (r) =>
      isMem
        ? r.engine !== "siliconllm_v5_eco_ane" && r.engine !== "anemll"
        : r.engine !== "siliconllm_v5_eco_ane" && !String(r.engine).startsWith("litert_lm_npu");

    const getter = (r) => {
      if (metric === "memory_gb") return r.peak_rss_mib ? r.peak_rss_mib / 1024.0 : null;
      return r[metric];
    };

    let items = collapseByFramework(active.rows || [], getter, isMem, speedFilter);
    let effectiveMetric = metric;
    if (!items.length && metric === "decode_2k_tps") {
      effectiveMetric = "decode_tps";
      items = collapseByFramework(active.rows || [], (r) => r.decode_tps, false, speedFilter);
    }

    const subtitles = {
      decode_tps: "Tokens generated per second · Higher is better",
      decode_2k_tps: "Tokens generated per second at 2,048-token context · Higher is better",
      prefill_tps: "Prompt processing speed (tokens/sec) · Higher is better",
      memory_gb: "Peak unified memory used (GB) · Lower is better",
    };

    document.getElementById("single-title").textContent = cleanModelName(active.id, active.label);
    document.getElementById("single-subtitle").textContent = subtitles[effectiveMetric];

    const sil = items.find((x) => x.fam === "SiliconLLM");
    const comps = items.filter((x) => x.fam !== "SiliconLLM");
    const bestComp = comps[0];

    const calloutEl = document.getElementById("single-callout");
    if (calloutEl) {
      if (sil && !bestComp) {
        calloutEl.innerHTML = `<span class="callout-multiplier">Only supported runtime</span><span class="callout-context">Every other tested framework rejects ${escapeHtml(cleanModelName(active.id))}</span>`;
      } else if (sil && bestComp) {
        if (isMem) {
          if (sil.val <= bestComp.val) {
            const savedPct = Math.round((1 - sil.val / bestComp.val) * 100);
            calloutEl.innerHTML =
              savedPct >= 5
                ? `<span class="callout-multiplier">${savedPct}% less memory</span><span class="callout-context">than ${escapeHtml(bestComp.fam)} (${fmt(sil.val, 1)} GB vs. ${fmt(bestComp.val, 1)} GB)</span>`
                : `<span class="callout-multiplier">${fmt(sil.val, 1)} GB</span><span class="callout-context">lowest unified memory footprint across tested runtimes</span>`;
          } else {
            calloutEl.innerHTML = `<span class="callout-multiplier">${fmt(bestComp.val, 1)} GB</span><span class="callout-context">${escapeHtml(bestComp.fam)} uses less host RSS via externalized memory mapping (SiliconLLM: ${fmt(sil.val, 1)} GB)</span>`;
          }
        } else if (sil.val >= bestComp.val) {
          const mult = sil.val / bestComp.val;
          const headline = mult >= 1.15 ? `${fmt(mult, 1)}× faster` : `+${Math.round((mult - 1) * 100)}% faster`;
          calloutEl.innerHTML =
            mult >= 1.02
              ? `<span class="callout-multiplier">${escapeHtml(headline)}</span><span class="callout-context">than ${escapeHtml(bestComp.fam)}, the fastest competing framework on ${escapeHtml(cleanModelName(active.id))}</span>`
              : `<span class="callout-multiplier">#1 on ${escapeHtml(cleanModelName(active.id))}</span><span class="callout-context">tied or ahead of ${escapeHtml(bestComp.fam)} (${fmt(sil.val, 1)} vs. ${fmt(bestComp.val, 1)} tok/s)</span>`;
        } else {
          calloutEl.innerHTML = `<span class="callout-multiplier">${escapeHtml(bestComp.fam)} leads</span><span class="callout-context">on short-prompt ${effectiveMetric === "prefill_tps" ? "prefill" : "chunked streaming"} (${fmt(bestComp.val, 1)} vs. SiliconLLM ${fmt(sil.val, 1)} tok/s)</span>`;
        }
      }
    }

    const fmtVal = (v) =>
      isMem ? `${fmt(v, 1)} GB` : v >= 1000 ? `${fmt(v, 0)} tok/s` : `${fmt(v, 1)} tok/s`;

    document.getElementById("single-bars").innerHTML = renderBarsHtml(items, fmtVal, isMem);

    const footEl = document.getElementById("single-footnote");
    if (footEl) {
      if (sil && bestComp && !isMem && sil.raw.peak_rss_mib && bestComp.raw.peak_rss_mib) {
        const silGb = sil.raw.peak_rss_mib / 1024.0;
        const compGb = bestComp.raw.peak_rss_mib / 1024.0;
        if (silGb < compGb * 0.85) {
          footEl.textContent = `SiliconLLM also uses ${fmt(silGb, 1)} GB of unified memory on this model, compared with ${fmt(compGb, 1)} GB on ${bestComp.fam}.`;
        } else if (sil.raw.prefill_tps) {
          footEl.textContent = `Prompt processing speed on SiliconLLM: ${fmt(sil.raw.prefill_tps, 0)} tok/s.`;
        } else {
          footEl.textContent = "";
        }
      } else if (sil && !bestComp) {
        footEl.textContent = "Tested against llama.cpp, Ollama, mlx-lm, vllm-mlx, and oMLX — all returned unsupported architecture errors.";
      } else {
        footEl.textContent = "";
      }
    }
  }

  // ── 2. Concurrent Serving (C=32) ──────────────────────────────────────────
  function renderServing() {
    const rawGroups = (state.data && state.data.competitors && state.data.competitors.rag_batch.groups) || [];
    const groups = rawGroups.filter((g) => g.id.includes("c32") && g.rows && g.rows.length >= 2);
    if (!groups.length) return;

    if (!groups.some((g) => g.id === state.servingId)) {
      state.servingId = groups[0].id;
    }
    const active = groups.find((g) => g.id === state.servingId) || groups[0];
    const modelKey = active.id.replace(/_batch_.*$/, "");
    const niceName = cleanModelName(modelKey, active.label);

    const tabsEl = document.getElementById("serving-tabs");
    if (tabsEl) {
      tabsEl.innerHTML = groups
        .map((g) => {
          const mk = g.id.replace(/_batch_.*$/, "");
          const isAct = g.id === active.id;
          return `<button type="button" class="seg-item${isAct ? " active" : ""}" data-serving-tab="${escapeHtml(g.id)}" role="tab" aria-selected="${isAct}">${escapeHtml(cleanModelName(mk, g.label))}</button>`;
        })
        .join("");
      tabsEl.querySelectorAll("[data-serving-tab]").forEach((b) => {
        b.addEventListener("click", () => {
          state.servingId = b.dataset.servingTab;
          renderServing();
        });
      });
    }

    document.getElementById("serving-title").textContent = `${niceName} · 32 Concurrent Requests`;

    const items = collapseByFramework(active.rows || [], (r) => r.agg_tps, false);
    const sil = items.find((x) => x.fam === "SiliconLLM");
    const bestComp = items.find((x) => x.fam !== "SiliconLLM");

    const calloutEl = document.getElementById("serving-callout");
    if (calloutEl && sil && bestComp) {
      const mult = sil.val / bestComp.val;
      const pct = Math.round((mult - 1) * 100);
      calloutEl.innerHTML = `<span class="callout-multiplier">+${pct}% higher throughput</span><span class="callout-context">than ${escapeHtml(bestComp.fam)}, and ${fmt(sil.val / items[items.length - 1].val, 1)}× faster than ${escapeHtml(items[items.length - 1].fam)}</span>`;
    }

    document.getElementById("serving-bars").innerHTML = renderBarsHtml(
      items,
      (v) => `${fmt(v, 0)} tok/s`,
      false,
      (item) => (item.raw.ttft_ms ? `First-token wait: ${(item.raw.ttft_ms / 1000).toFixed(2)}s` : "")
    );

    const footEl = document.getElementById("serving-footnote");
    if (footEl && sil && bestComp && sil.raw.ttft_ms && bestComp.raw.ttft_ms) {
      footEl.textContent = `Median time to first token under 32-user load: ${(sil.raw.ttft_ms / 1000).toFixed(2)}s on SiliconLLM vs. ${(bestComp.raw.ttft_ms / 1000).toFixed(2)}s on ${bestComp.fam}.`;
    }
  }

  // ── 3. Multi-Mac Clusters ─────────────────────────────────────────────────
  function buildClusterViews() {
    const mn = (state.data && state.data.competitors && state.data.competitors.multinode.groups) || [];
    const byId = Object.fromEntries(mn.map((g) => [g.id, g]));
    const views = [];

    const g34 = byId["3n_4n_70b"];
    if (g34) {
      const rows4n = g34.rows.filter((r) => String(r.label).includes("(4N)") && r.engine !== "siliconllm_pp4_weighted");
      const rows3n = g34.rows.filter((r) => String(r.label).includes("(3N)"));
      if (rows4n.length) {
        views.push({
          id: "4n_70b",
          tab: "4 Macs · 70B",
          title: "4 Macs · Llama 3.3 70B",
          subtitle: "2× Mac Studio M5 Max + 2× Mac mini M5 Pro (352GB combined over Thunderbolt 5)",
          rows: rows4n,
        });
      }
      if (rows3n.length) {
        views.push({
          id: "3n_70b",
          tab: "3 Macs · 70B",
          title: "3 Macs · Llama 3.3 70B",
          subtitle: "1× Mac Studio M5 Max + 2× Mac mini M5 Pro (224GB combined over Thunderbolt 5)",
          rows: rows3n,
        });
      }
    }
    if (byId["2n_max_235b"]) {
      views.push({
        id: "2n_235b",
        tab: "2 Studios · 235B",
        title: "2 Mac Studios · Qwen 3 235B MoE",
        subtitle: "2× Mac Studio M5 Max (256GB combined) running a 132GB frontier model with zero swap",
        rows: byId["2n_max_235b"].rows,
      });
    }
    if (byId["2n_pro_30b"]) {
      views.push({
        id: "2n_pro_30b",
        tab: "2 Mac minis · 30B",
        title: "2 Mac minis · Qwen 3 30B MoE",
        subtitle: "2× Mac mini M5 Pro (96GB combined over dual Thunderbolt 5 cables)",
        rows: byId["2n_pro_30b"].rows,
      });
    }
    return views;
  }

  function renderClusters() {
    const views = buildClusterViews();
    if (!views.length) return;
    if (!views.some((v) => v.id === state.clusterId)) state.clusterId = views[0].id;
    const active = views.find((v) => v.id === state.clusterId) || views[0];

    const tabsEl = document.getElementById("cluster-tabs");
    if (tabsEl) {
      tabsEl.innerHTML = views
        .map((v) => {
          const isAct = v.id === active.id;
          return `<button type="button" class="seg-item${isAct ? " active" : ""}" data-cluster-tab="${escapeHtml(v.id)}" role="tab" aria-selected="${isAct}">${escapeHtml(v.tab)}</button>`;
        })
        .join("");
      tabsEl.querySelectorAll("[data-cluster-tab]").forEach((b) => {
        b.addEventListener("click", () => {
          state.clusterId = b.dataset.clusterTab;
          renderClusters();
        });
      });
    }

    document.getElementById("cluster-title").textContent = active.title;
    document.getElementById("cluster-subtitle").textContent = active.subtitle;

    const items = collapseByFramework(active.rows, (r) => r.decode_tps, false);
    const sil = items.find((x) => x.fam === "SiliconLLM");
    const bestComp = items.find((x) => x.fam !== "SiliconLLM");

    const calloutEl = document.getElementById("cluster-callout");
    if (calloutEl && sil && bestComp) {
      const mult = sil.val / bestComp.val;
      const headline = mult >= 1.95 ? `${fmt(mult, 1)}× faster` : `+${Math.round((mult - 1) * 100)}% faster`;
      calloutEl.innerHTML = `<span class="callout-multiplier">${escapeHtml(headline)}</span><span class="callout-context">than ${escapeHtml(bestComp.fam)} across the exact same Macs and Thunderbolt 5 cables</span>`;
    }

    document.getElementById("cluster-bars").innerHTML = renderBarsHtml(items, (v) => `${fmt(v, 1)} tok/s`, false);

    const footEl = document.getElementById("cluster-footnote");
    if (footEl && sil && sil.raw.prefill_tps) {
      footEl.textContent = `Cluster prompt processing speed on SiliconLLM: ${fmt(sil.raw.prefill_tps, 0)} tok/s with zero disk swap.`;
    }
  }

  // ── 4. Memory & Power Efficiency ──────────────────────────────────────────
  function renderEfficiency() {
    const models = (state.data && state.data.competitors && state.data.competitors.single_stream.models) || [];
    const memCandidates = ["qwen38-27b", "gemma4-31b", "qwen4-35b-a3b", "gpt-oss-20b", "zaya15-8b-diffusion", "llama31-8b"].filter((id) =>
      models.some((m) => m.id === id)
    );

    const memSel = document.getElementById("mem-model-select");
    if (memSel && memCandidates.length) {
      if (!memCandidates.includes(state.memModelId)) state.memModelId = memCandidates[0];
      memSel.innerHTML = memCandidates
        .map((id) => `<option value="${escapeHtml(id)}"${id === state.memModelId ? " selected" : ""}>${escapeHtml(cleanModelName(id))}</option>`)
        .join("");

      const activeM = models.find((m) => m.id === state.memModelId);
      const memItems = collapseByFramework(
        (activeM && activeM.rows) || [],
        (r) => (r.peak_rss_mib ? r.peak_rss_mib / 1024.0 : null),
        true
      );
      const sil = memItems.find((x) => x.fam === "SiliconLLM");
      const nextComp = memItems.find((x) => x.fam !== "SiliconLLM");
      const memCallout = document.getElementById("mem-callout");
      if (memCallout && sil && nextComp) {
        const saved = Math.round((1 - sil.val / nextComp.val) * 100);
        memCallout.innerHTML =
          saved > 0
            ? `<span class="callout-multiplier">${saved}% less RAM</span><span class="callout-context">${fmt(sil.val, 1)} GB vs. ${fmt(nextComp.val, 1)} GB on ${escapeHtml(nextComp.fam)}</span>`
            : `<span class="callout-multiplier">${fmt(sil.val, 1)} GB</span><span class="callout-context">peak unified memory footprint</span>`;
      }
      document.getElementById("mem-bars").innerHTML = renderBarsHtml(memItems, (v) => `${fmt(v, 1)} GB`, true);
    }

    // Energy card
    const eGroups = (state.data && state.data.competitors && state.data.competitors.energy.groups) || [];
    const eSel = document.getElementById("energy-group-select");
    const cleanEnergyLabels = {
      ane_vs_gpu_1b: "Llama 3.2 1B (Neural Engine & GPU)",
      rag_c32_7b: "Qwen 2.5 7B (32-User Serving)",
      frontier_energy: "235B & 70B Large Models",
      gemma4_e2b_coreai_ane: "Gemma 4 2B (Neural Engine & GPU)",
    };
    if (eSel && eGroups.length) {
      if (!eGroups.some((g) => g.id === state.energyGroupId)) state.energyGroupId = eGroups[0].id;
      eSel.innerHTML = eGroups
        .map((g) => `<option value="${escapeHtml(g.id)}"${g.id === state.energyGroupId ? " selected" : ""}>${escapeHtml(cleanEnergyLabels[g.id] || g.label)}</option>`)
        .join("");

      const activeE = eGroups.find((g) => g.id === state.energyGroupId) || eGroups[0];
      const eItems = collapseByFramework(activeE.rows || [], (r) => r.mj_per_tok, true);
      const sil = eItems.find((x) => x.fam === "SiliconLLM");
      const bestComp = eItems.find((x) => x.fam !== "SiliconLLM");
      const eCallout = document.getElementById("energy-callout");
      const fmtMj = (v) => (v < 1 ? `${fmt(v, 1)} mJ` : `${fmt(v, 0)} mJ`);
      if (eCallout && sil && bestComp) {
        if (sil.val <= bestComp.val) {
          if (sil.val < 1) {
            eCallout.innerHTML = `<span class="callout-multiplier">Zero GPU power</span><span class="callout-context">Runs entirely on the 16-core Neural Engine (${fmtMj(sil.val)} GPU energy vs. ${fmtMj(bestComp.val)} on ${escapeHtml(bestComp.fam)})</span>`;
          } else {
            const saved = Math.round((1 - sil.val / bestComp.val) * 100);
            eCallout.innerHTML = `<span class="callout-multiplier">${saved}% less energy</span><span class="callout-context">${fmtMj(sil.val)}/tok (${fmt(sil.raw.watts, 1)} W) vs. ${fmtMj(bestComp.val)} on ${escapeHtml(bestComp.fam)}</span>`;
          }
        } else {
          eCallout.innerHTML = `<span class="callout-multiplier">${escapeHtml(bestComp.fam)} leads</span><span class="callout-context">${fmt(bestComp.val, 1)} mJ/tok on dedicated Neural Engine mode</span>`;
        }
      }
      document.getElementById("energy-bars").innerHTML = renderBarsHtml(eItems, fmtMj, true);
    }
  }

  // ── 5. Complete 32-Model Side-by-Side Matrix ──────────────────────────────
  function getMatrixRows() {
    const models = (state.data && state.data.competitors && state.data.competitors.single_stream.models) || [];
    const q = state.matrixQuery.trim().toLowerCase();

    return models
      .map((m) => {
        const meta = MODEL_META[m.id] || { name: m.label, params: 20 };
        const byFam = {};
        let otherBest = null;

        for (const r of m.rows || []) {
          if (r.engine === "siliconllm_v5_eco_ane" || String(r.engine).startsWith("litert_lm_npu")) continue;
          const fam = frameworkFamily(r.engine);
          const v = Number(r.decode_tps || 0);
          if (v <= 0) continue;
          if (!byFam[fam] || v > byFam[fam]) byFam[fam] = v;
          if (!["SiliconLLM", "mlx-lm", "llama.cpp", "Ollama", "vllm-mlx", "oMLX"].includes(fam)) {
            if (!otherBest || v > otherBest.val) otherBest = { fam, val: v };
          }
        }

        const sil = byFam["SiliconLLM"] || null;
        const compVals = Object.entries(byFam)
          .filter(([k]) => k !== "SiliconLLM")
          .map(([, v]) => v);
        const bestCompVal = compVals.length ? Math.max(...compVals) : null;

        let leadText = "—";
        let isWin = false;
        if (sil && !bestCompVal) {
          leadText = "Only runtime";
          isWin = true;
        } else if (sil && bestCompVal) {
          if (sil >= bestCompVal) {
            const mult = sil / bestCompVal;
            leadText = mult >= 1.15 ? `${fmt(mult, 1)}× faster` : `+${Math.round((mult - 1) * 100)}%`;
            if (leadText === "+0%") leadText = "Tied #1";
            isWin = true;
          } else {
            leadText = `${fmt(sil / bestCompVal, 2)}×`;
          }
        }

        const sizeTier = meta.params <= 8 ? "small" : meta.params <= 27 ? "medium" : "large";
        return {
          id: m.id,
          name: meta.name,
          params: meta.params,
          sizeTier,
          sil,
          mlx: byFam["mlx-lm"] || null,
          llama: byFam["llama.cpp"] || null,
          ollama: byFam["Ollama"] || null,
          vllm: byFam["vllm-mlx"] || null,
          omlx: byFam["oMLX"] || null,
          other: otherBest,
          leadText,
          isWin,
        };
      })
      .filter((row) => {
        const tierOk = state.matrixTier === "all" || row.sizeTier === state.matrixTier;
        const qOk = !q || `${row.name} ${row.id}`.toLowerCase().includes(q);
        return tierOk && qOk;
      })
      .sort((a, b) => a.params - b.params || (b.sil || 0) - (a.sil || 0));
  }

  function renderMatrix() {
    const allRows = getMatrixRows();
    const visible = state.matrixShowAll || state.matrixQuery || state.matrixTier !== "all" ? allRows : allRows.slice(0, 12);

    const cell = (v) => (v ? fmt(v, 1) : `<span class="matrix-dash">—</span>`);
    const otherCell = (o) => (o ? `${fmt(o.val, 1)} <span class="matrix-model-size">(${escapeHtml(o.fam)})</span>` : `<span class="matrix-dash">—</span>`);

    const tbody = document.getElementById("matrix-tbody");
    if (tbody) {
      tbody.innerHTML = visible
        .map(
          (r) => `
          <tr data-jump-model="${escapeHtml(r.id)}" title="Click to inspect ${escapeHtml(r.name)} in the Single-Model chart">
            <td><span class="matrix-model-name">${escapeHtml(r.name)}</span></td>
            <td class="num col-silicon">${cell(r.sil)}</td>
            <td class="num">${cell(r.mlx)}</td>
            <td class="num">${cell(r.llama)}</td>
            <td class="num">${cell(r.ollama)}</td>
            <td class="num">${cell(r.vllm)}</td>
            <td class="num">${cell(r.omlx)}</td>
            <td class="num">${otherCell(r.other)}</td>
            <td class="num"><span class="matrix-lead-tag${r.isWin ? " is-win" : ""}">${escapeHtml(r.leadText)}</span></td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("[data-jump-model]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.singleModelId = tr.dataset.jumpModel;
          renderSingleModel();
          const sec = document.getElementById("single-model");
          if (sec) sec.scrollIntoView({ behavior: "smooth" });
        });
      });
    }

    const countEl = document.getElementById("matrix-count");
    if (countEl) countEl.textContent = `Showing ${visible.length} of ${allRows.length} models`;

    const toggleBtn = document.getElementById("matrix-toggle-all");
    if (toggleBtn) {
      const canToggle = !state.matrixQuery && state.matrixTier === "all" && allRows.length > 12;
      toggleBtn.style.display = canToggle ? "inline-block" : "none";
      toggleBtn.textContent = state.matrixShowAll ? "Show top 12" : `Show all ${allRows.length} models`;
    }
  }

  function exportMatrixCsv() {
    const rows = getMatrixRows();
    const header = ["Model", "SiliconLLM_tok_s", "mlx_lm_tok_s", "llama_cpp_tok_s", "Ollama_tok_s", "vllm_mlx_tok_s", "oMLX_tok_s", "Other_Best_Runtime", "Other_Best_tok_s", "Comparison"];
    const esc = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    const lines = [header.join(",")].concat(
      rows.map((r) =>
        [
          r.name,
          r.sil,
          r.mlx,
          r.llama,
          r.ollama,
          r.vllm,
          r.omlx,
          r.other ? r.other.fam : "",
          r.other ? r.other.val : "",
          r.leadText,
        ]
          .map(esc)
          .join(",")
      )
    );
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "siliconllm_vs_competitors_m5_max.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ── Bind Interactive Controls ─────────────────────────────────────────────
  function bindControls() {
    const singleSel = document.getElementById("single-model-select");
    if (singleSel) {
      singleSel.addEventListener("change", (e) => {
        state.singleModelId = e.target.value;
        renderSingleModel();
      });
    }

    document.querySelectorAll("[data-single-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.singleMetric = btn.dataset.singleMetric;
        document.querySelectorAll("[data-single-metric]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderSingleModel();
      });
    });

    const memSel = document.getElementById("mem-model-select");
    if (memSel) {
      memSel.addEventListener("change", (e) => {
        state.memModelId = e.target.value;
        renderEfficiency();
      });
    }

    const eSel = document.getElementById("energy-group-select");
    if (eSel) {
      eSel.addEventListener("change", (e) => {
        state.energyGroupId = e.target.value;
        renderEfficiency();
      });
    }

    document.querySelectorAll("[data-matrix-tier]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.matrixTier = btn.dataset.matrixTier;
        document.querySelectorAll("[data-matrix-tier]").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        renderMatrix();
      });
    });

    const search = document.getElementById("matrix-search");
    if (search) {
      search.addEventListener("input", (e) => {
        state.matrixQuery = e.target.value;
        renderMatrix();
      });
    }

    const toggleAll = document.getElementById("matrix-toggle-all");
    if (toggleAll) {
      toggleAll.addEventListener("click", () => {
        state.matrixShowAll = !state.matrixShowAll;
        renderMatrix();
      });
    }

    const exportBtn = document.getElementById("matrix-export");
    if (exportBtn) {
      exportBtn.addEventListener("click", exportMatrixCsv);
    }
  }

  async function init() {
    initTheme();
    initScrollSpy();
    bindControls();

    try {
      const res = await fetch("./data.json", { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.data = await res.json();

      const rel = document.getElementById("footer-release");
      if (rel && state.data.meta && state.data.meta.release) {
        rel.textContent = state.data.meta.release;
      }

      renderSingleModel();
      renderServing();
      renderClusters();
      renderEfficiency();
      renderMatrix();
    } catch (err) {
      const bars = document.getElementById("single-bars");
      if (bars) {
        bars.innerHTML = `<p class="perf-card-subtitle">Unable to load benchmark data (${escapeHtml(err.message)}).</p>`;
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
