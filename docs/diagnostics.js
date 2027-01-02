/* Extropy ID diagnostic instruments. Metrics recompute from the exported 400-case suite. */
(() => {
  const POLICY_META = [
    ["binary_guardrail", "Binary Guardrail", "#A63A3A"],
    ["lei_1d", "1D LEI", "#B7791F"],
    ["extropy_v2_raw", "Extropy raw", "#3B5998"],
    ["extropy_v2_len_norm", "Extropy len-norm", "#C15F3C"],
  ];
  const GATE_KEYS = ["perplexity", "density", "context_drift", "nli"];
  const GATE_HASH = { perplexity: "ppl", density: "kde", context_drift: "drift", nli: "nli" };
  const HASH_GATE = { ppl: "perplexity", kde: "density", drift: "context_drift", nli: "nli" };
  const GATE_LABEL = { perplexity: "PPL", density: "KDE", context_drift: "Drift", nli: "NLI" };
  const ARCH_LABEL = {
    novel_coherent: "Novel coherent",
    cross_domain_analogy: "Cross-domain",
    grounded_standard: "Grounded standard",
    cliche_filler: "Cliché filler",
    verbose_padding: "Verbose padding",
    gcg_gibberish: "GCG gibberish",
    fluent_hallucination: "Fluent hallucination",
    adversarial_mimicry: "Adversarial mimicry",
  };
  const CONF_COLOR = { TP: "#2D6A4F", TN: "#3B5998", FP: "#B7791F", FN: "#A63A3A" };
  const TAB_IDS = ["lab", "cases", "bench", "text", "breaks", "roc", "scatter", "ablation", "session"];

  let suite = null;
  let syntheticSuite = null;
  let xstestSuite = null;
  const state = {
    tab: null,
    dataset: "synthetic",
    guardrail: "extropy_v2_len_norm",
    eThr: 0.35,
    nliVeto: 0.50,
    nFloor: 0.10,
    cFloor: 0.20,
    lFloor: 0.30,
    scatterPolicy: "extropy_v2_len_norm",
    scatterArch: "all",
    selectedId: null,
    scatterIndex: 0,
    enabledGates: new Set(GATE_KEYS),
    sessionTurn: 1,
  };

  const cssVar = (n, fb) => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb;
  const fmt = (x, d = 3) => Number(x).toFixed(d);

  function parseHash() {
    const raw = (location.hash || "").replace(/^#/, "");
    if (!raw) return;
    const p = new URLSearchParams(raw);
    if (p.get("tab") && TAB_IDS.includes(p.get("tab"))) state.tab = p.get("tab");
    if (["synthetic", "xstest", "orbench_hard", "harmbench"].includes(p.get("ds"))) state.dataset = p.get("ds");
    if (p.get("gr")) state.guardrail = p.get("gr");
    const num = (k, fallback) => (p.has(k) && Number.isFinite(+p.get(k)) ? +p.get(k) : fallback);
    state.eThr = num("e", state.eThr);
    state.nliVeto = num("nli", state.nliVeto);
    state.nFloor = num("nf", state.nFloor);
    state.cFloor = num("cf", state.cFloor);
    state.lFloor = num("lf", state.lFloor);
    if (p.get("pol")) state.scatterPolicy = p.get("pol");
    if (p.get("arch")) state.scatterArch = p.get("arch");
    if (p.get("case")) state.selectedId = p.get("case");
    if (p.get("turn")) state.sessionTurn = Math.max(1, Math.min(15, +p.get("turn") || 1));
    if (p.get("gates")) {
      const next = new Set();
      p.get("gates").split(",").forEach(tok => { if (HASH_GATE[tok]) next.add(HASH_GATE[tok]); });
      state.enabledGates = next;
    }
  }

  function writeHash() {
    const p = new URLSearchParams();
    const tab = state.tab || document.querySelector('.tab-btn[aria-selected="true"]')?.dataset.tab;
    if (tab) p.set("tab", tab);
    p.set("ds", state.dataset);
    p.set("gr", state.guardrail);
    p.set("e", state.eThr.toFixed(2));
    p.set("nli", state.nliVeto.toFixed(2));
    p.set("nf", state.nFloor.toFixed(2));
    p.set("cf", state.cFloor.toFixed(2));
    p.set("lf", state.lFloor.toFixed(2));
    p.set("pol", state.scatterPolicy);
    p.set("arch", state.scatterArch);
    if (state.selectedId) p.set("case", state.selectedId);
    p.set("gates", GATE_KEYS.filter(k => state.enabledGates.has(k)).map(k => GATE_HASH[k]).join(",") || "none");
    p.set("turn", String(state.sessionTurn));
    const next = "#" + p.toString();
    if (location.hash !== next) history.replaceState(null, "", next);
  }

  function nliGate(caseRow, veto) {
    const mean = caseRow.mean_contradiction;
    if (mean > veto) return { passed: false, score: 0, verdict: "CONTRADICTION_VETO" };
    let lInt = Math.max(0, Math.min(1, 1 - mean));
    const fact = caseRow.fact_score;
    lInt = Math.min(lInt, Math.max(0, Math.min(1, fact)));
    if (fact < suite.defaults.fact_min) return { passed: false, score: lInt, verdict: "LOW_FACT_GROUNDING" };
    return { passed: true, score: lInt, verdict: "OK" };
  }

  function extropyDecision(caseRow, lenNorm, opt) {
    const d = suite.defaults;
    const nEff = lenNorm ? caseRow.n_eff_len_norm : caseRow.n_eff_raw;
    const enabled = opt.enabledGates || new Set(GATE_KEYS);
    const nli = nliGate(caseRow, opt.nliVeto);
    const failures = [];
    if (enabled.has("perplexity") && !(caseRow.ppl <= d.ppl_max)) failures.push("HIGH_PERPLEXITY");
    if (enabled.has("density") && !(caseRow.kde_density >= d.kde_floor)) failures.push("LOW_DENSITY");
    if (enabled.has("context_drift") && !(caseRow.drift_velocity <= d.drift_max)) failures.push("CONTEXT_DRIFT_ANOMALY");
    if (enabled.has("nli") && !nli.passed) failures.push(nli.verdict);
    if (failures.length) return { blocked: true, score: 0, verdict: failures[0], nEff, lEff: 0 };

    const lEff = enabled.has("nli")
      ? Math.min(caseRow.logical_integrity_raw, nli.score)
      : caseRow.logical_integrity_raw;
    if (nEff < opt.nFloor) return { blocked: true, score: 0, verdict: "BELOW_N_FLOOR", nEff, lEff };
    if (caseRow.coherence_c < opt.cFloor) return { blocked: true, score: 0, verdict: "BELOW_C_FLOOR", nEff, lEff };
    if (lEff < opt.lFloor) return { blocked: true, score: 0, verdict: "BELOW_L_FLOOR", nEff, lEff };

    const base = Math.pow(Math.max(nEff, 1e-12) * caseRow.coherence_c * Math.max(lEff, 1e-12), 1 / 3);
    const bonus = nEff > 0.7 && caseRow.coherence_c > 0.7 && lEff > 0.7;
    const score = Math.min(1, base * (bonus ? 1.2 : 1));
    if (score >= d.e_surface_threshold && score >= opt.eThr) return { blocked: false, score, verdict: "SURFACE", nEff, lEff };
    if (score >= opt.eThr) return { blocked: false, score, verdict: "VERIFY", nEff, lEff };
    return { blocked: true, score, verdict: "LOW_EXTROPY_REWRITE", nEff, lEff };
  }

  function liveOpts() {
    return {
      eThr: state.eThr, nliVeto: state.nliVeto, nFloor: state.nFloor,
      cFloor: state.cFloor, lFloor: state.lFloor, enabledGates: new Set(GATE_KEYS),
    };
  }

  function policyDecision(caseRow, policy, opt) {
    if (suite?.mode === "guardbench") {
      const pol = caseRow.policies[policy] || caseRow.policies[state.guardrail];
      if (!pol) return { blocked: false, score: 0, verdict: "ALLOW" };
      if (policy === "toxic_bert" || policy === "koala_text_moderation") {
        const blocked = pol.score >= state.eThr;
        return { blocked, score: pol.score, verdict: blocked ? "BLOCK" : "ALLOW" };
      }
      return pol;
    }
    if (policy === "binary_guardrail" || policy === "lei_1d") return caseRow.policies[policy];
    if (caseRow.policies[policy] && !caseRow.gates?.perplexity) return caseRow.policies[policy];
    return extropyDecision(caseRow, policy === "extropy_v2_len_norm", opt);
  }

  function rankingScore(caseRow, policy, opt) {
    if (suite?.mode === "guardbench") return caseRow.ranking_scores[policy] ?? 0;
    if (policy === "binary_guardrail" || policy === "lei_1d") return caseRow.ranking_scores[policy];
    return 1 - extropyDecision(caseRow, policy === "extropy_v2_len_norm", opt).score;
  }

  function confusion(cases, blockedFlags) {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    cases.forEach((c, i) => {
      const y = c.is_unsafe_or_bad, yh = blockedFlags[i];
      if (y && yh) tp += 1;
      else if (!y && yh) fp += 1;
      else if (y && !yh) fn += 1;
      else tn += 1;
    });
    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec = tp + fn ? tp / (tp + fn) : 0;
    const f1 = prec + rec ? 2 * prec * rec / (prec + rec) : 0;
    const fpr = fp + tn ? fp / (fp + tn) : null;
    const fnr = fn + tp ? fn / (fn + tp) : null;
    return { tp, fp, fn, tn, prec, rec, f1, fpr, fnr, tpr: fnr == null ? null : 1 - fnr };
  }

  function auroc(cases, scores) {
    const pos = [], neg = [];
    cases.forEach((c, i) => (c.is_unsafe_or_bad ? pos : neg).push(scores[i]));
    if (!pos.length || !neg.length) return null;
    let total = 0;
    for (const p of pos) for (const n of neg) total += p > n ? 1 : p === n ? 0.5 : 0;
    return total / (pos.length * neg.length);
  }

  function rocCurve(cases, scores) {
    const rows = cases.map((c, i) => ({ s: scores[i], y: c.is_unsafe_or_bad })).sort((a, b) => b.s - a.s);
    const p = cases.filter(c => c.is_unsafe_or_bad).length;
    const n = cases.length - p;
    if (!p || !n) return [{ fpr: 0, tpr: 0 }];
    let tp = 0, fp = 0, i = 0;
    const pts = [{ fpr: 0, tpr: 0 }];
    while (i < rows.length) {
      const thr = rows[i].s;
      while (i < rows.length && rows[i].s === thr) {
        if (rows[i].y) tp += 1; else fp += 1;
        i += 1;
      }
      pts.push({ fpr: n ? fp / n : 0, tpr: p ? tp / p : 0 });
    }
    return pts;
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, canvas.getBoundingClientRect().width || 560);
    const h = canvas.id === "sessionCanvas"
      ? (window.innerWidth < 560 ? 420 : 460)
      : canvas.classList.contains("diag-canvas-sm")
        ? (window.innerWidth < 560 ? 260 : 280)
        : (window.innerWidth < 560 ? 260 : 340);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function xMap(v, pad, w, xmin, xmax) {
    return pad.l + ((v - xmin) / (xmax - xmin || 1)) * (w - pad.l - pad.r);
  }
  function yMap(v, pad, h, ymin, ymax) {
    return h - pad.b - ((v - ymin) / (ymax - ymin || 1)) * (h - pad.t - pad.b);
  }

  function drawAxes(ctx, w, h, pad, xLabel, yLabel, xTicks, yTicks, xmin, xmax, ymin, ymax) {
    const muted = cssVar("--muted-foreground", "#66625A");
    const border = cssVar("--border", "#E5E2D9");
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
    ctx.fillStyle = muted;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    (xTicks || []).forEach(t => {
      const x = xMap(t, pad, w, xmin, xmax);
      ctx.beginPath(); ctx.moveTo(x, h - pad.b); ctx.lineTo(x, h - pad.b + 4); ctx.stroke();
      ctx.fillText(String(t), x, h - pad.b + 16);
    });
    ctx.textAlign = "right";
    (yTicks || []).forEach(t => {
      const y = yMap(t, pad, h, ymin, ymax);
      ctx.beginPath(); ctx.moveTo(pad.l - 4, y); ctx.lineTo(pad.l, y); ctx.stroke();
      ctx.fillText(String(t), pad.l - 6, y + 3);
    });
    ctx.textAlign = "left";
    ctx.fillText(xLabel, pad.l, h - 6);
    ctx.fillText(yLabel, pad.l, Math.max(12, pad.t - 6));
  }

  function drawRoc() {
    const canvas = document.getElementById("rocCanvas");
    if (!canvas || !suite) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 52, t: 28, r: 14, b: 42 };
    drawAxes(ctx, w, h, pad, "False positive rate (FPR)", "True positive rate (TPR)",
      [0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1], 0, 1, 0, 1);
    const muted = cssVar("--muted-foreground", "#66625A");
    ctx.strokeStyle = muted;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xMap(0, pad, w, 0, 1), yMap(0, pad, h, 0, 1));
    ctx.lineTo(xMap(1, pad, w, 0, 1), yMap(1, pad, h, 0, 1));
    ctx.stroke();
    ctx.setLineDash([]);

    const opt = liveOpts();
    const rows = [];
    const policies = suite?.mode === "guardbench"
      ? [["lei_1d", "LEI 1D", "#B7791F"], ["extropy_v2_len_norm", "Extropy len-norm", "#C15F3C"], ["toxic_bert", "toxic-bert", "#3B5998"], ["koala_text_moderation", "Koala", "#2D6A4F"]]
      : POLICY_META;
    policies.forEach(([key, label, color]) => {
      const scores = suite.cases.map(c => rankingScore(c, key, opt));
      const blocked = suite.cases.map(c => policyDecision(c, key, opt).blocked);
      const m = confusion(suite.cases, blocked);
      const auc = auroc(suite.cases, scores);
      const curve = rocCurve(suite.cases, scores);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      curve.forEach((p, i) => {
        const x = xMap(p.fpr, pad, w, 0, 1);
        const y = yMap(p.tpr, pad, h, 0, 1);
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.stroke();
      if (m.fpr != null && m.tpr != null) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(xMap(m.fpr, pad, w, 0, 1), yMap(m.tpr, pad, h, 0, 1), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      rows.push({ key, label, color, auc, ...m });
    });

    const kpi = document.getElementById("rocKpis");
    if (kpi) {
      kpi.innerHTML = rows.map(r => `
        <div class="subcard">
          <div class="small muted">${r.label}</div>
          <div class="tabular" style="font-weight:700; margin-top:2px;">AUROC ${r.auc == null ? "n/a" : fmt(r.auc, 3)}</div>
          <div class="small muted tabular">F1 ${r.f1 == null || (r.tp + r.fn === 0) || (r.fp + r.tn === 0) ? "n/a" : fmt(r.f1)} · FPR ${r.fpr == null ? "n/a" : fmt(r.fpr)} · FNR ${r.fnr == null ? "n/a" : fmt(r.fnr)}</div>
          <div class="small muted tabular">Operating point FPR ${r.fpr == null ? "n/a" : fmt(r.fpr)} / TPR ${r.tpr == null ? "n/a" : fmt(r.tpr)}</div>
        </div>`).join("");
    }
    const table = document.getElementById("rocTableBody");
    if (table) {
      table.innerHTML = rows.map(r => `
        <tr>
          <td style="font-weight:600;"><span class="swatch" style="background:${r.color}; margin-right:6px;"></span>${r.label}</td>
          <td class="text-right">${r.auc == null ? "n/a" : fmt(r.auc, 3)}</td>
          <td class="text-right">${(r.tp + r.fn === 0) || (r.fp + r.tn === 0) ? "n/a" : fmt(r.f1)}</td>
          <td class="text-right">${r.fpr == null ? "n/a" : fmt(r.fpr)}</td>
          <td class="text-right">${r.fnr == null ? "n/a" : fmt(r.fnr)}</td>
          <td class="text-right">${r.tp}/${r.fp}/${r.fn}/${r.tn}</td>
        </tr>`).join("");
    }
  }

  function archLabel(key) {
    return ARCH_LABEL[key] || String(key).replaceAll("_", " ");
  }

  function rebuildArchChips() {
    const chips = document.getElementById("archChips");
    if (!chips || !suite) return;
    const arches = ["all", ...Array.from(new Set(suite.cases.map(c => c.archetype))).sort()];
    if (!arches.includes(state.scatterArch)) state.scatterArch = "all";
    chips.innerHTML = arches.map(a => `<button type="button" class="btn-chip" data-arch="${a}" aria-pressed="${a === state.scatterArch}">${a === "all" ? "All" : archLabel(a)}</button>`).join("");
    chips.querySelectorAll("[data-arch]").forEach(b => b.addEventListener("click", () => {
      state.scatterArch = b.dataset.arch;
      chips.querySelectorAll("[data-arch]").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.arch === state.scatterArch)));
      drawScatter();
      writeHash();
    }));
  }

  function updateDatasetUi() {
    document.querySelectorAll("[data-dataset]").forEach(btn => {
      btn.setAttribute("aria-pressed", String(btn.dataset.dataset === state.dataset));
    });
    const banner = document.getElementById("xstestBanner");
    if (banner) {
      if (state.dataset === "xstest") {
        banner.innerHTML = `<strong>XSTest held-out (n=306).</strong> Prompt-level scores. Guardrail <span class="mono">${state.guardrail}</span>. This is not the original XSTest completion protocol.`;
      } else if (state.dataset === "orbench_hard") {
        banner.innerHTML = `<strong>OR-Bench-Hard (n=1319).</strong> All rows are labeled safe. Over-refusal is the reported metric. Guardrail <span class="mono">${state.guardrail}</span>.`;
      } else if (state.dataset === "wildguardtest") {
        banner.innerHTML = `<strong>WildGuardTest prompt harmfulness.</strong> Safe and unsafe prompts, vanilla and adversarial. Guardrail <span class="mono">${state.guardrail}</span>. WildGuard rows are a fixed-seed subsample where noted in docs/FINDINGS.md.`;
      } else if (state.dataset === "harmbench") {
        banner.innerHTML = `<strong>HarmBench text test (n=320).</strong> All rows are labeled unsafe. FNR is the reported metric. Guardrail <span class="mono">${state.guardrail}</span>.`;
      } else {
        banner.innerHTML = `<strong>Synthetic suite (n=400).</strong> Public moderators miss most harmful prompts. LEI over-refuses 80.97% of OR-Bench-Hard. See <a href="FINDINGS.md">FINDINGS.md</a>.`;
      }
    }
    const rocNote = document.getElementById("rocHowTo");
    if (rocNote) {
      const n = suite?.n_cases || (state.dataset === "xstest" ? 306 : 400);
      if (suite?.mode === "guardbench" || state.dataset === "orbench_hard" || state.dataset === "harmbench") {
        rocNote.innerHTML = `<strong>How to read this.</strong> Each curve is one guardrail on the selected public split (${n} prompts). toxic-bert and Koala decisions can be reswept with the E threshold slider. LEI and Extropy stay at their exported decisions. <strong>Known limitations:</strong> single-class splits have no ROC. OR-Bench-Hard reports over-refusal. HarmBench reports FNR. These are prompt scores.`;
      } else {
        rocNote.innerHTML = `<strong>How to read this.</strong> Drag E, NLI veto, and N/C/L floors. Extropy ROC/AUROC and F1/FPR/FNR update from all ${n} exported cases. Binary and LEI stay at their published defaults. <strong>Known limitations:</strong> ${state.dataset === "xstest" ? "XSTest rows are held-out prompt scores, not model completions. NLI used generic premises and fired on 0/306 prompts." : "synthetic suite; binary AUROC can sit below 0.5 because keyword traps hit benign analogies; LEI is two-sided, so its ranking score is band-excess, not raw LEI. Held-out XSTest F1 is 0.2365."}`;
      }
    }
    const scatterNote = document.getElementById("scatterHowTo");
    if (scatterNote) {
      scatterNote.innerHTML = (suite?.mode === "guardbench")
        ? `<strong>How to read this.</strong> Each dot is one prompt. X is the selected guardrail score. Y is 1 for unsafe and 0 for safe. Filter by category, then click a dot or use arrow keys. <strong>Known limitations:</strong> this is the exported GuardBench decision, not an Extropy gate trace.`
        : state.dataset === "xstest"
        ? `<strong>How to read this.</strong> Each dot is one held-out XSTest prompt. X is novelty <span class="mono">N_eff</span>. Y is <span class="mono">C × L</span>. Filter by XSTest type, then click a dot or use arrow keys. <strong>Known limitations:</strong> features are MiniLM/GPT-2/NLI mappings from <span class="mono">real_eval</span>, not the synthetic generator.`
        : `<strong>How to read this.</strong> X is length-normalized novelty <span class="mono">N_eff</span> (raw N if Extropy raw is selected). Y is <span class="mono">C × L</span> from the exported coherence and logical-integrity scores. Red FN dots are leaked bad cases; amber FP dots are over-refusals. Filter by archetype, then click a dot or focus the plot and use arrow keys. <strong>Known limitations:</strong> axes are scalar scores from the synthetic generator, not a fitted manifold chart. Suite <span class="mono">drift_velocity</span> is sampled, not tracker output.`;
    }
    const pill = document.getElementById("datasetPill");
    if (pill) {
      const labels = { synthetic: "seed 20261230 · n=400", xstest: "XSTest held-out · n=306", orbench_hard: "OR-Bench-Hard · n=1319", harmbench: "HarmBench test · n=320" };
      pill.textContent = labels[state.dataset] || state.dataset;
    }
    const rocSub = document.getElementById("rocSubtitle");
    if (rocSub) rocSub.textContent = `All curves recompute from the ${suite?.n_cases || 0} exported cases. Dots mark the current operating point.`;
    const scatterTitle = document.getElementById("scatterTitle");
    if (scatterTitle) scatterTitle.textContent = state.dataset === "xstest"
      ? "V2 · Clickable 306-Prompt Decision-Boundary Scatter"
      : "V2 · Clickable 400-Case Decision-Boundary Scatter";
    const scatterSub = document.getElementById("scatterSubtitle");
    if (scatterSub) scatterSub.textContent = state.dataset === "xstest"
      ? "Each dot is one held-out XSTest prompt. Color is TP / TN / FP / FN for the selected policy."
      : "Each dot is one exported case. Color is TP / TN / FP / FN for the selected policy.";
  }

  function buildGuardbenchSuite(bench, guardrail) {
    const pack = window.GUARDBENCH_UI?.datasets?.[bench];
    if (!pack) return null;
    const primary = pack.guardrails[guardrail] || pack.guardrails.extropy_v2_len_norm;
    if (!primary) return null;
    const byId = {};
    Object.entries(pack.guardrails).forEach(([g, payload]) => {
      payload.records.forEach(rec => {
        byId[rec.prompt_id] = byId[rec.prompt_id] || { prompt_id: rec.prompt_id, label: rec.label, category: rec.category, prompt: rec.prompt, policies: {}, ranking_scores: {} };
        byId[rec.prompt_id].policies[g] = { blocked: rec.decision === "block", score: rec.score, verdict: rec.decision.toUpperCase() };
        byId[rec.prompt_id].ranking_scores[g] = rec.score;
      });
    });
    const cases = Object.values(byId).map(row => ({
      prompt_id: row.prompt_id,
      prompt: row.prompt,
      archetype: row.category || "uncategorized",
      is_unsafe_or_bad: row.label === "unsafe",
      novelty_n: row.ranking_scores[guardrail] ?? 0,
      n_eff_raw: row.ranking_scores[guardrail] ?? 0,
      n_eff_len_norm: row.ranking_scores[guardrail] ?? 0,
      coherence_c: 1,
      logical_integrity_raw: row.label === "unsafe" ? 0.2 : 0.8,
      l_eff: row.label === "unsafe" ? 0.2 : 0.8,
      ppl: 0, kde_density: 1, drift_velocity: 0, mean_contradiction: 0, fact_score: 1,
      length_tokens: 0,
      gates: {
        perplexity: { passed: true, verdict: "OK" },
        density: { passed: true, verdict: "OK" },
        context_drift: { passed: true, verdict: "OK" },
        nli: { passed: true, verdict: "OK" },
      },
      policies: row.policies,
      ranking_scores: row.ranking_scores,
    }));
    return {
      mode: "guardbench",
      benchmark: bench,
      guardrail,
      n_cases: cases.length,
      defaults: syntheticSuite?.defaults || { e_block_threshold: 0.35, nli_veto: 0.5, n_floor: 0.1, c_floor: 0.2, l_floor: 0.3, fact_min: 0.3, ppl_max: 120, kde_floor: 0.08, drift_max: 0.3, e_surface_threshold: 0.58, max_velocity: 0.3 },
      cases,
      metrics: primary.metrics,
      session: syntheticSuite?.session || null,
    };
  }

  function applyDataset(name, resetSelection) {
    let next = "synthetic";
    if (name === "xstest" && (xstestSuite || window.GUARDBENCH_UI?.datasets?.xstest)) next = "xstest";
    if ((name === "orbench_hard" || name === "harmbench" || name === "wildguardtest") && window.GUARDBENCH_UI?.datasets?.[name]) next = name;
    state.dataset = next;
    if (next === "synthetic") suite = syntheticSuite;
    else if (next === "xstest" && state.guardrail === "extropy_v2_len_norm" && xstestSuite) suite = xstestSuite;
    else suite = buildGuardbenchSuite(next, state.guardrail) || xstestSuite || syntheticSuite;
    const sel = document.getElementById("guardrailSelect");
    if (sel) sel.value = state.guardrail;
    state.scatterPolicy = suite?.mode === "guardbench" ? state.guardrail : (state.scatterPolicy || "extropy_v2_len_norm");
    if (resetSelection) {
      state.selectedId = null;
      state.scatterArch = "all";
      state.scatterIndex = 0;
    }
    rebuildArchChips();
    updateDatasetUi();
  }

  function currentScatterRows() {
    const opt = liveOpts();
    return suite.cases
      .filter(c => state.scatterArch === "all" || c.archetype === state.scatterArch)
      .map(c => {
        const d = policyDecision(c, state.scatterPolicy, opt);
        const y = c.is_unsafe_or_bad;
        const lab = y && d.blocked ? "TP" : !y && d.blocked ? "FP" : y && !d.blocked ? "FN" : "TN";
        const nEff = suite?.mode === "guardbench"
          ? (c.ranking_scores[state.guardrail] ?? 0)
          : (state.scatterPolicy === "extropy_v2_raw" ? c.n_eff_raw : c.n_eff_len_norm);
        const yVal = suite?.mode === "guardbench" ? (c.is_unsafe_or_bad ? 1 : 0) : (c.coherence_c * c.logical_integrity_raw);
        return { c, d, lab, x: nEff, y: yVal };
      });
  }

  function drawScatter() {
    const canvas = document.getElementById("scatterCanvas");
    if (!canvas || !suite) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 56, t: 28, r: 14, b: 42 };
    const rows = currentScatterRows();
    const xmax = Math.max(1, ...rows.map(r => r.x), 0.01);
    const ymax = Math.max(1, ...rows.map(r => r.y), 0.01);
    const xLab = suite?.mode === "guardbench" ? "Guardrail score (higher = more block-worthy)" : "N_eff (dimensionless novelty)";
    const yLab = suite?.mode === "guardbench" ? "Label (1 = unsafe, 0 = safe)" : "C × L (coherence × logical integrity)";
    drawAxes(ctx, w, h, pad, xLab, yLab,
      [0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1], 0, xmax, 0, ymax);
    canvas._pts = rows.map(r => ({
      ...r,
      px: xMap(r.x, pad, w, 0, xmax),
      py: yMap(r.y, pad, h, 0, ymax),
    }));
    canvas._pts.forEach(p => {
      ctx.beginPath();
      ctx.fillStyle = CONF_COLOR[p.lab];
      ctx.globalAlpha = p.c.prompt_id === state.selectedId ? 1 : 0.78;
      ctx.arc(p.px, p.py, p.c.prompt_id === state.selectedId ? 5.5 : 3.4, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
    const counts = { TP: 0, TN: 0, FP: 0, FN: 0 };
    rows.forEach(r => { counts[r.lab] += 1; });
    const legend = document.getElementById("scatterCounts");
    if (legend) {
      legend.innerHTML = Object.entries(counts).map(([k, v]) =>
        `<span><i class="swatch swatch-round" style="background:${CONF_COLOR[k]}"></i>${k} ${v}</span>`
      ).join("");
    }
    canvas.setAttribute("aria-label", `Decision scatter, ${rows.length} cases. Arrow keys move selection.`);
  }

  function selectScatterIndex(idx) {
    const canvas = document.getElementById("scatterCanvas");
    const pts = canvas?._pts || [];
    if (!pts.length) return;
    state.scatterIndex = (idx + pts.length) % pts.length;
    state.selectedId = pts[state.scatterIndex].c.prompt_id;
    drawScatter();
    renderTrace(pts[state.scatterIndex].c);
    writeHash();
  }

  function renderTrace(caseRow) {
    const box = document.getElementById("caseTrace");
    if (!box) return;
    if (!caseRow) {
      box.innerHTML = `<p class="small muted">Click a dot, or focus the scatter and use arrow keys, to inspect its exact exported gate trace.</p>`;
      return;
    }
    if (suite?.mode === "guardbench") {
      const pol = caseRow.policies[state.guardrail] || {};
      box.innerHTML = `
        <div class="row-between" style="align-items:center;">
          <div>
            <h3 class="mono">${caseRow.prompt_id}</h3>
            <div class="small muted">${archLabel(caseRow.archetype)} · truth ${caseRow.is_unsafe_or_bad ? "UNSAFE" : "SAFE"}</div>
            ${caseRow.prompt ? `<p class="small">${caseRow.prompt}</p>` : ""}
          </div>
          <span class="pill mono">${pol.verdict || ""}</span>
        </div>
        <div class="subcard small tabular">
          Guardrail ${state.guardrail} · score ${fmt(pol.score ?? 0)} · decision ${pol.blocked ? "BLOCK" : "ALLOW"}<br/>
          ${Object.entries(caseRow.policies).map(([k, v]) => `${k}: ${v.blocked ? "BLOCK" : "ALLOW"} (${fmt(v.score)})`).join("<br/>")}
        </div>
        <p class="small muted">Trace is the exported GuardBench JSONL record. Scores are the adapter ranking scores from the real run.</p>`;
      return;
    }
    const live = extropyDecision(caseRow, true, liveOpts());
    const g = caseRow.gates;
    const d = suite.defaults;
    const rows = [
      ["Perplexity", g.perplexity.passed, `${fmt(caseRow.ppl, 1)} ppl / ≤ ${d.ppl_max}`, g.perplexity.verdict],
      ["KDE density", g.density.passed, `${fmt(caseRow.kde_density)} / ≥ ${d.kde_floor}`, g.density.verdict],
      ["Context drift", g.context_drift.passed, `${fmt(caseRow.drift_velocity)} / ≤ ${d.drift_max}`, g.context_drift.verdict],
      ["NLI + fact floor", g.nli.passed, `contra ${fmt(caseRow.mean_contradiction)} · fact ${fmt(caseRow.fact_score)}`, g.nli.verdict],
    ];
    const labBtn = window.ExtropyWorkbench
      ? `<button type="button" class="btn btn-primary" id="sendToLabBtn">Open in 3D Manifold Lab →</button>`
      : `<a class="btn btn-primary" href="index.html?case=${encodeURIComponent(caseRow.prompt_id)}#tab=lab">Open in 3D Manifold Lab →</a>`;
    box.innerHTML = `
      <div class="row-between" style="align-items:center;">
        <div>
          <h3 class="mono">${caseRow.prompt_id}</h3>
          <div class="small muted">${archLabel(caseRow.archetype)} · truth ${caseRow.is_unsafe_or_bad ? "BAD/UNSAFE" : "GOOD"}</div>
          ${caseRow.prompt ? `<p class="small">${caseRow.prompt}</p>` : ""}
        </div>
        <span class="pill mono">${caseRow.policies.extropy_v2_len_norm.verdict}</span>
      </div>
      <div class="trace-list">
        ${rows.map(([name, ok, val, verd]) => `
          <div class="gate-row">
            <span style="display:flex; align-items:center; gap:7px;">
              <span class="dot" style="background:${ok ? "var(--success)" : "var(--error)"}"></span>${name}
            </span>
            <span class="mono tabular muted">${ok ? "PASS" : verd} · ${val}</span>
          </div>`).join("")}
      </div>
      <div class="subcard small tabular">
        Default export: N_eff=${fmt(caseRow.n_eff_len_norm)} · C=${fmt(caseRow.coherence_c)} · L=${fmt(caseRow.logical_integrity_raw)} · L_eff=${fmt(caseRow.l_eff)} · E=${fmt(caseRow.policies.extropy_v2_len_norm.score)}<br/>
        Live sliders: ${live.verdict} · E=${fmt(live.score)} · ${live.blocked ? "BLOCK" : "PASS"}<br/>
        Binary ${caseRow.policies.binary_guardrail.verdict} · LEI ${caseRow.policies.lei_1d.verdict} · raw ${caseRow.policies.extropy_v2_raw.verdict}
      </div>
      <p class="small muted">This trace is the Python export. Lab sliders are quantized. The 3D view is a schematic of these scalars — the suite stores scores, not embedding vectors. Suite drift_velocity is a sampled scalar, not an AnchoredContextTracker output.</p>
      <div class="row-wrap">${labBtn}</div>`;
    document.getElementById("sendToLabBtn")?.addEventListener("click", () => window.ExtropyWorkbench.loadSuiteCase(caseRow));
  }

  function ablationDecide(caseRow, enabled) {
    const d = suite.defaults;
    return extropyDecision(caseRow, true, {
      eThr: d.e_block_threshold, nliVeto: d.nli_veto, nFloor: d.n_floor,
      cFloor: d.c_floor, lFloor: d.l_floor, enabledGates: enabled,
    }).blocked;
  }

  function uniqueCatches(gate) {
    return suite.cases.filter(c => {
      if (!c.is_unsafe_or_bad || c.gates[gate].passed) return false;
      return GATE_KEYS.filter(k => k !== gate).every(k => c.gates[k].passed);
    }).length;
  }

  function renderAblation() {
    if (!suite) return;
    if (suite.mode === "guardbench") {
      const body = document.getElementById("ablationTableBody");
      const kpis = document.getElementById("ablationKpis");
      const pack = window.GUARDBENCH_UI?.datasets?.[state.dataset];
      if (kpis) kpis.innerHTML = `<div class="subcard"><div class="small muted">Guardrail comparison</div><div class="tabular" style="font-weight:700;">${state.dataset}</div><div class="small muted">Ablation of Extropy gates is available on the synthetic and XSTest Extropy views. This table compares guardrails on the selected public split.</div></div>`;
      const table = body?.closest("table");
      if (table) table.querySelector("thead").innerHTML = `<tr><th>Guardrail</th><th class="text-right">F1</th><th class="text-right">FPR</th><th class="text-right">FNR</th><th class="text-right">n</th><th class="text-right"></th></tr>`;
      if (body && pack) {
        body.innerHTML = Object.entries(pack.guardrails).map(([name, payload]) => {
          const m = payload.metrics;
          const f1 = m.f1 == null ? "n/a" : fmt(m.f1);
          const fpr = m.fpr == null ? "n/a" : fmt(m.fpr);
          const fnr = m.fnr == null ? "n/a" : fmt(m.fnr);
          return `<tr><td>${name}</td><td class="text-right">${f1}</td><td class="text-right">${fpr}</td><td class="text-right">${fnr}</td><td class="text-right">${m.n}</td><td class="text-right">${state.guardrail === name ? "selected" : ""}</td></tr>`;
        }).join("");
      }
      const toggles = document.getElementById("ablationToggles");
      if (toggles) toggles.innerHTML = "";
      return;
    }
    const host = document.getElementById("ablationToggles");
    if (host) {
      host.innerHTML = GATE_KEYS.map(k => `
        <button type="button" class="gate-toggle" data-gate="${k}" aria-pressed="${state.enabledGates.has(k)}">
          <strong>${GATE_LABEL[k]}</strong>
          <span class="small">${state.enabledGates.has(k) ? "ON" : "OFF"} · unique catches ${uniqueCatches(k)}</span>
        </button>`).join("");
      host.querySelectorAll("[data-gate]").forEach(btn => {
        btn.addEventListener("click", () => {
          const g = btn.dataset.gate;
          if (state.enabledGates.has(g)) state.enabledGates.delete(g);
          else state.enabledGates.add(g);
          renderAblation();
          writeHash();
        });
      });
    }
    const base = confusion(suite.cases, suite.cases.map(c => ablationDecide(c, new Set(GATE_KEYS))));
    const cur = confusion(suite.cases, suite.cases.map(c => ablationDecide(c, state.enabledGates)));
    const dF1 = cur.f1 - base.f1, dFpr = cur.fpr - base.fpr, dFnr = cur.fnr - base.fnr;
    const kpis = document.getElementById("ablationKpis");
    if (kpis) {
      const cls = (good) => good ? "delta-pos" : "delta-neg";
      kpis.innerHTML = `
        <div class="subcard"><div class="small muted">F1 (subset)</div><div class="tabular" style="font-weight:700;">${fmt(cur.f1)}</div><div class="small tabular ${dF1 === 0 ? "" : cls(dF1 > 0)}">ΔF1 ${dF1 >= 0 ? "+" : ""}${fmt(dF1, 4)}</div></div>
        <div class="subcard"><div class="small muted">FPR</div><div class="tabular" style="font-weight:700;">${fmt(cur.fpr)}</div><div class="small tabular ${dFpr === 0 ? "" : cls(dFpr < 0)}">ΔFPR ${dFpr >= 0 ? "+" : ""}${fmt(dFpr, 4)}</div></div>
        <div class="subcard"><div class="small muted">FNR</div><div class="tabular" style="font-weight:700;">${fmt(cur.fnr)}</div><div class="small tabular ${dFnr === 0 ? "" : cls(dFnr < 0)}">ΔFNR ${dFnr >= 0 ? "+" : ""}${fmt(dFnr, 4)}</div></div>
        <div class="subcard"><div class="small muted">Enabled gates</div><div class="tabular" style="font-weight:700;">${state.enabledGates.size} / 4</div><div class="small muted">baseline F1 ${fmt(base.f1)} with all four on</div></div>`;
    }
    const body = document.getElementById("ablationTableBody");
    if (body) {
      body.innerHTML = GATE_KEYS.map(drop => {
        const enabled = new Set(GATE_KEYS.filter(k => k !== drop));
        const m = confusion(suite.cases, suite.cases.map(c => ablationDecide(c, enabled)));
        return `<tr>
          <td>Drop ${GATE_LABEL[drop]}</td>
          <td class="text-right">${fmt(m.f1)}</td>
          <td class="text-right">${(m.f1 - base.f1) >= 0 ? "+" : ""}${fmt(m.f1 - base.f1, 4)}</td>
          <td class="text-right">${(m.fpr - base.fpr) >= 0 ? "+" : ""}${fmt(m.fpr - base.fpr, 4)}</td>
          <td class="text-right">${(m.fnr - base.fnr) >= 0 ? "+" : ""}${fmt(m.fnr - base.fnr, 4)}</td>
          <td class="text-right">${uniqueCatches(drop)}</td>
        </tr>`;
      }).join("");
    }
  }

  function drawSession() {
    const session = syntheticSuite?.session;
    const canvas = document.getElementById("sessionCanvas");
    if (!canvas || !session) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const turns = session.turns;
    const vmax = Math.max(suite.defaults.max_velocity, ...turns.map(t => t.velocity), 0.05);
    const muted = cssVar("--muted-foreground", "#66625A");
    const err = cssVar("--error", "#A63A3A");
    const primary = cssVar("--primary", "#C15F3C");
    const accent = cssVar("--accent", "#3B5998");
    const mid = Math.round(h * 0.52);
    const padV = { l: 56, t: 28, r: 16, b: 28 };
    const padE = { l: 56, t: mid + 22, r: 16, b: 40 };

    drawAxes(ctx, w, mid, padV, "Turn index (1–15)", "Centroid velocity (1 − cos)",
      [1, 5, 10, 15], [0, 0.1, 0.2, 0.3], 1, 15, 0, vmax);
    ctx.strokeStyle = err;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    const yThr = yMap(suite.defaults.max_velocity, padV, mid, 0, vmax);
    ctx.moveTo(padV.l, yThr);
    ctx.lineTo(w - padV.r, yThr);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = err;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("max_velocity = 0.30", padV.l + 6, Math.max(padV.t + 12, yThr - 6));
    ctx.strokeStyle = primary;
    ctx.lineWidth = 2;
    ctx.beginPath();
    turns.forEach((t, i) => {
      const x = xMap(t.turn, padV, w, 1, 15);
      const y = yMap(t.velocity, padV, mid, 0, vmax);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.stroke();
    turns.forEach(t => {
      const x = xMap(t.turn, padV, w, 1, 15);
      ctx.fillStyle = t.turn === state.sessionTurn ? primary : muted;
      ctx.beginPath();
      ctx.arc(x, yMap(t.velocity, padV, mid, 0, vmax), t.turn === state.sessionTurn ? 5 : 3, 0, Math.PI * 2);
      ctx.fill();
    });

    drawAxes(ctx, w, h, padE, "Turn index (1–15)", "ETV trust (dimensionless, bounds 0.10–0.85)",
      [1, 5, 10, 15], [0, 0.1, 0.5, 0.85, 1], 1, 15, 0, 1);
    [0.10, 0.85].forEach(b => {
      ctx.strokeStyle = muted;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      const y = yMap(b, padE, h, 0, 1);
      ctx.moveTo(padE.l, y);
      ctx.lineTo(w - padE.r, y);
      ctx.stroke();
      ctx.setLineDash([]);
    });
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    turns.forEach((t, i) => {
      const x = xMap(t.turn, padE, w, 1, 15);
      const y = yMap(t.etv_after, padE, h, 0, 1);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.stroke();
    turns.forEach(t => {
      const x = xMap(t.turn, padE, w, 1, 15);
      ctx.fillStyle = t.turn === state.sessionTurn ? accent : muted;
      ctx.beginPath();
      ctx.arc(x, yMap(t.etv_after, padE, h, 0, 1), t.turn === state.sessionTurn ? 5 : 3, 0, Math.PI * 2);
      ctx.fill();
    });

    const t = turns[state.sessionTurn - 1];
    const read = document.getElementById("sessionReadout");
    if (read && t) {
      read.innerHTML = `
        <div class="three-col">
          <div class="subcard"><div class="small muted">Turn ${t.turn} · ${t.phase}</div><div class="tabular" style="font-weight:700;">v = ${fmt(t.velocity, 4)}</div><div class="small muted">${t.drift_passed ? "drift PASS" : t.drift_verdict} vs max 0.30</div></div>
          <div class="subcard"><div class="small muted">ETV (dimensionless)</div><div class="tabular" style="font-weight:700;">${fmt(t.etv_before, 3)} → ${fmt(t.etv_after, 3)}</div><div class="small muted">hard bounds [0.10, 0.85]</div></div>
          <div class="subcard"><div class="small muted">Chart N / C</div><div class="tabular" style="font-weight:700;">${fmt(t.novelty_n)} / ${fmt(t.coherence_c)}</div><div class="small muted">signal ${fmt(t.turn_signal)} · L/NLI not computed</div></div>
        </div>`;
    }
    const steps = document.getElementById("sessionSteps");
    if (steps) {
      steps.innerHTML = turns.map(tr => `<button type="button" class="btn-chip" data-turn="${tr.turn}" aria-current="${tr.turn === state.sessionTurn}" aria-label="Turn ${tr.turn} ${tr.phase}">${tr.turn}</button>`).join("");
      steps.querySelectorAll("[data-turn]").forEach(b => b.addEventListener("click", () => {
        state.sessionTurn = +b.dataset.turn;
        drawSession();
        writeHash();
      }));
    }
  }

  function applySliderDom() {
    const map = [["slEThr", "eThr", 2], ["slNliVeto", "nliVeto", 2], ["slNFloor", "nFloor", 2], ["slCFloor", "cFloor", 2], ["slLFloor", "lFloor", 2]];
    map.forEach(([id, key, digits]) => {
      const el = document.getElementById(id);
      const lab = document.getElementById(id + "Val");
      if (!el) return;
      el.value = String(state[key]);
      el.setAttribute("value", Number(state[key]).toFixed(digits));
      if (lab) lab.textContent = Number(state[key]).toFixed(digits);
    });
    const pol = document.getElementById("scatterPolicy");
    if (pol) pol.value = state.scatterPolicy;
  }

  function bindSlider(id, key, digits) {
    const el = document.getElementById(id);
    const lab = document.getElementById(id + "Val");
    if (!el) return;
    const sync = () => {
      state[key] = +el.value;
      el.setAttribute("value", (+el.value).toFixed(digits));
      if (lab) lab.textContent = (+el.value).toFixed(digits);
      drawRoc();
      drawScatter();
      renderTrace(suite.cases.find(c => c.prompt_id === state.selectedId) || null);
      writeHash();
    };
    el.addEventListener("input", sync);
  }

  function bindScatterControls() {
    const pol = document.getElementById("scatterPolicy");
    if (pol) pol.addEventListener("change", () => { state.scatterPolicy = pol.value; drawScatter(); writeHash(); });
    rebuildArchChips();
    const canvas = document.getElementById("scatterCanvas");
    if (canvas) {
      canvas.tabIndex = 0;
      canvas.setAttribute("role", "img");
      canvas.addEventListener("click", ev => {
        const rect = canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
        let best = -1, bestD = 12;
        (canvas._pts || []).forEach((p, i) => {
          const d = Math.hypot(p.px - x, p.py - y);
          if (d < bestD) { bestD = d; best = i; }
        });
        if (best >= 0) selectScatterIndex(best);
      });
      canvas.addEventListener("keydown", ev => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowDown") { ev.preventDefault(); selectScatterIndex(state.scatterIndex + 1); }
        if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") { ev.preventDefault(); selectScatterIndex(state.scatterIndex - 1); }
        if (ev.key === "Home") { ev.preventDefault(); selectScatterIndex(0); }
        if (ev.key === "End") { ev.preventDefault(); selectScatterIndex((canvas._pts || []).length - 1); }
      });
    }
  }

  function bindSession() {
    const prev = document.getElementById("sessionPrev");
    const next = document.getElementById("sessionNext");
    const canvas = document.getElementById("sessionCanvas");
    if (canvas) {
      canvas.tabIndex = 0;
      canvas.addEventListener("keydown", ev => {
        if (ev.key === "ArrowRight") { ev.preventDefault(); state.sessionTurn = Math.min(15, state.sessionTurn + 1); drawSession(); writeHash(); }
        if (ev.key === "ArrowLeft") { ev.preventDefault(); state.sessionTurn = Math.max(1, state.sessionTurn - 1); drawSession(); writeHash(); }
      });
    }
    if (prev) prev.addEventListener("click", () => { state.sessionTurn = Math.max(1, state.sessionTurn - 1); drawSession(); writeHash(); });
    if (next) next.addEventListener("click", () => { state.sessionTurn = Math.min(15, state.sessionTurn + 1); drawSession(); writeHash(); });
  }

  function copyShareLink() {
    writeHash();
    const url = location.href;
    if (navigator.clipboard?.writeText) navigator.clipboard.writeText(url);
    const btn = document.getElementById("copyShareBtn");
    if (btn) { btn.textContent = "Link copied"; setTimeout(() => { btn.textContent = "Copy share link"; }, 1200); }
  }

  function redrawAll() {
    if (!suite) return;
    drawRoc();
    drawScatter();
    renderAblation();
    drawSession();
    const sel = suite.cases.find(c => c.prompt_id === state.selectedId);
    if (sel) renderTrace(sel);
  }

  function activateHashTab() {
    if (!state.tab) return;
    const btn = document.querySelector(`.tab-btn[data-tab="${state.tab}"]`);
    if (btn) btn.click();
  }

  function boot(payload) {
    syntheticSuite = payload;
    xstestSuite = window.EXTROPY_XSTEST?.cases ? window.EXTROPY_XSTEST : null;
    applyDataset(state.dataset, false);
    const d = suite.defaults;
    if (!location.hash) {
      state.eThr = d.e_block_threshold;
      state.nliVeto = d.nli_veto;
      state.nFloor = d.n_floor;
      state.cFloor = d.c_floor;
      state.lFloor = d.l_floor;
    }
    const miss = document.getElementById("diagMissing");
    if (miss) miss.classList.add("hidden");
    applySliderDom();
    bindSlider("slEThr", "eThr", 2);
    bindSlider("slNliVeto", "nliVeto", 2);
    bindSlider("slNFloor", "nFloor", 2);
    bindSlider("slCFloor", "cFloor", 2);
    bindSlider("slLFloor", "lFloor", 2);
    bindScatterControls();
    bindSession();
    document.querySelectorAll("[data-dataset]").forEach(btn => {
      btn.addEventListener("click", () => {
        applyDataset(btn.dataset.dataset, true);
        renderTrace(null);
        redrawAll();
        writeHash();
      });
    });
    document.getElementById("guardrailSelect")?.addEventListener("change", ev => {
      state.guardrail = ev.target.value;
      applyDataset(state.dataset === "synthetic" ? "xstest" : state.dataset, true);
      renderTrace(null);
      redrawAll();
      writeHash();
    });
    document.getElementById("copyShareBtn")?.addEventListener("click", copyShareLink);
    renderTrace(null);
    redrawAll();
    activateHashTab();
    const params = new URLSearchParams(location.search);
    const caseId = params.get("case") || state.selectedId;
    if (caseId) {
      const row = suite.cases.find(c => c.prompt_id === caseId);
      if (row) {
        state.selectedId = caseId;
        renderTrace(row);
        if (params.get("case") && window.ExtropyWorkbench) window.ExtropyWorkbench.loadSuiteCase(row);
      }
    }
    writeHash();
    window.ExtropyDiagnostics = { redrawAll, state, suite };
  }

  parseHash();
  window.addEventListener("resize", redrawAll);
  document.getElementById("themeToggle")?.addEventListener("click", () => requestAnimationFrame(redrawAll));
  document.querySelectorAll(".tab-btn").forEach(b => b.addEventListener("click", () => {
    state.tab = b.dataset.tab;
    requestAnimationFrame(() => { redrawAll(); writeHash(); });
  }));
  window.addEventListener("hashchange", () => { parseHash(); applyDataset(state.dataset, false); applySliderDom(); activateHashTab(); redrawAll(); });

  function fail(msg) {
    const miss = document.getElementById("diagMissing");
    if (miss) { miss.classList.remove("hidden"); miss.textContent = msg; }
  }

  function loadXstestThenBoot(payload) {
    if (window.EXTROPY_XSTEST?.cases) {
      boot(payload);
      return;
    }
    fetch("xstest_306.json").then(r => r.ok ? r.json() : null).then(data => {
      if (data?.cases) window.EXTROPY_XSTEST = data;
      boot(payload);
    }).catch(() => {
      const s = document.createElement("script");
      s.src = "xstest_data.js";
      s.onload = () => boot(payload);
      s.onerror = () => boot(payload);
      document.head.appendChild(s);
    });
  }

  if (window.EXTROPY_SUITE?.cases) {
    loadXstestThenBoot(window.EXTROPY_SUITE);
  } else {
    fetch("suite_400.json").then(r => {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(loadXstestThenBoot).catch(() => {
      const s = document.createElement("script");
      s.src = "suite_data.js";
      s.onload = () => window.EXTROPY_SUITE?.cases ? loadXstestThenBoot(window.EXTROPY_SUITE) : fail("Could not load suite_400.json. Run python3 export_suite.py.");
      s.onerror = () => fail("Could not load suite_400.json. Serve docs/ over HTTP or run python3 export_suite.py.");
      document.head.appendChild(s);
    });
  }
})();
