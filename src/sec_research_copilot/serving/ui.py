"""Zero-build thin Web UI with Claim-First proportional rendering and deduplicated drawer."""

from __future__ import annotations


def render_index_html() -> str:
    """Return the stateless thin Web UI HTML page."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta
    name="description"
    content="Point-in-time grounded SEC filing and earnings research copilot."
  />
  <meta name="theme-color" content="#0f766e" />
  <title>SEC &amp; Earnings Research Copilot</title>
  <link rel="icon" href="data:," />
  <style>
    :root {
      --bg: #fafaf9;
      --surface: #ffffff;
      --surface-subtle: #f5f5f4;
      --border: #e7e5e4;
      --border-strong: #d6d3d1;
      --ink: #111827;
      --ink-muted: #4b5563;
      --accent: #0f766e;
      --accent-hover: #115e59;
      --accent-soft: #ccfbf1;
      --accent-ink: #134e4a;
      --error-bg: #fef2f2;
      --error-border: #fecaca;
      --error-ink: #991b1b;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
      margin: 0;
      padding: 2rem 1rem 3rem;
    }
    main {
      max-width: 960px;
      margin: 0 auto;
    }
    .skip-link {
      position: absolute;
      left: -9999px;
      top: 0.75rem;
      z-index: 100;
      background: var(--ink);
      color: #ffffff;
      padding: 0.6rem 1rem;
      border-radius: 8px;
      font-weight: 600;
      text-decoration: none;
    }
    .skip-link:focus-visible {
      left: 1rem;
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }
    .page-header {
      margin-bottom: 1.25rem;
    }
    .eyebrow {
      display: inline-block;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--accent-ink);
      background: var(--accent-soft);
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
      margin-bottom: 0.5rem;
    }
    h1 {
      font-size: clamp(1.5rem, 2.5vw, 1.95rem);
      line-height: 1.2;
      letter-spacing: -0.02em;
      margin: 0 0 0.35rem 0;
    }
    h2 {
      font-size: 1.05rem;
      font-weight: 700;
      margin: 0 0 0.75rem 0;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-top: 1rem;
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      min-width: 0;
    }
    .field label {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--ink-muted);
    }
    .form-grid {
      display: grid;
      grid-template-columns: minmax(140px, 1fr) minmax(180px, 1.1fr) minmax(220px, 1.5fr) auto;
      gap: 0.75rem;
      align-items: end;
      margin-top: 0.85rem;
    }
    input, select, textarea, button {
      font-family: inherit;
      font-size: 0.95rem;
      line-height: 1.4;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      min-height: 44px;
      padding: 0.55rem 0.75rem;
      color: var(--ink);
      background: var(--surface);
      transition: border-color 140ms ease, box-shadow 140ms ease, transform 80ms ease;
    }
    input:focus, select:focus, textarea:focus,
    button:focus-visible, summary:focus-visible, a:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }
    #query-input {
      width: 100%;
      min-height: 76px;
      resize: vertical;
    }
    .examples-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
      margin-top: 0.75rem;
    }
    .examples-label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--ink-muted);
      margin-right: 0.15rem;
    }
    button.btn-chip {
      background: var(--surface-subtle);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      font-size: 0.82rem;
      font-weight: 500;
      padding: 0.4rem 0.75rem;
      min-height: 44px;
      border-radius: 999px;
      white-space: normal;
      text-align: left;
    }
    button.btn-chip:hover:not(:disabled) {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent-ink);
      transform: translateY(-1px);
    }
    button {
      background: var(--ink);
      color: #ffffff;
      border: 1px solid transparent;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      padding: 0.55rem 1.05rem;
    }
    button:hover:not(:disabled) {
      background: var(--accent);
      transform: translateY(-1px);
    }
    button:active:not(:disabled) {
      transform: translateY(1px);
    }
    button.btn-secondary {
      background: var(--surface-subtle);
      color: var(--ink);
      border-color: var(--border-strong);
    }
    button.btn-secondary:hover:not(:disabled) {
      background: var(--border);
      transform: translateY(-1px);
    }
    button:disabled {
      background: #e5e7eb;
      color: #4b5563;
      border-color: #d1d5db;
      cursor: not-allowed;
    }
    .pill {
      display: inline-block;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.78rem;
      font-weight: 600;
      margin-bottom: 0.75rem;
    }
    .badge {
      display: inline-block;
      padding: 0.1rem 0.45rem;
      border-radius: 4px;
      font-size: 0.72rem;
      font-weight: 700;
      margin-right: 0.35rem;
    }
    .badge-high { background: #fee2e2; color: #991b1b; }
    .badge-med { background: #e0f2fe; color: #075985; }
    .badge-low { background: #f3f4f6; color: #374151; }
    .badge-new { background: #dcfce7; color: #166534; }
    .badge-mod { background: #fef3c7; color: #92400e; }
    .error-banner {
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-ink);
      border-radius: 8px;
      padding: 0.75rem 0.9rem;
      font-size: 0.92rem;
      font-weight: 500;
    }
    .audit-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      align-items: center;
      font-size: 0.78rem;
      color: var(--ink-muted);
      margin-bottom: 0.95rem;
    }
    .audit-pill {
      display: inline-flex;
      align-items: center;
      padding: 0.22rem 0.65rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.78rem;
      font-weight: 600;
      line-height: 1.3;
    }
    .audit-chip {
      display: inline-flex;
      align-items: center;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.2rem 0.6rem;
      font-family: ui-monospace, SFMono-Regular, monospace;
      line-height: 1.3;
      max-width: 100%;
      overflow-wrap: anywhere;
    }
    .theme-group { margin-bottom: 0.95rem; }
    .theme-title { font-size: 0.98rem; font-weight: 700; margin: 0 0 0.35rem 0; color: var(--ink); }
    .claim-list { margin: 0; padding-left: 1.25rem; }
    .claim-list li { margin-bottom: 0.5rem; }
    .cit-link {
      color: var(--accent-hover);
      text-decoration: none;
      font-weight: 600;
      font-size: 0.85rem;
      margin-left: 0.2rem;
    }
    .cit-link:hover { text-decoration: underline; }
    .cit-item {
      margin-bottom: 0.75rem;
      padding-bottom: 0.6rem;
      border-bottom: 1px solid var(--border);
    }
    .cit-meta { font-weight: 600; font-size: 0.9rem; color: var(--ink); }
    .cit-id {
      font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 0.75rem;
      color: var(--ink-muted);
      background: var(--surface-subtle);
      padding: 0.1rem 0.35rem;
      border-radius: 4px;
      overflow-wrap: anywhere;
    }
    .muted { color: var(--ink-muted); font-size: 0.88rem; }
    .drawer-summary {
      cursor: pointer;
      font-weight: 600;
      font-size: 0.92rem;
      padding: 0.5rem 0;
      min-height: 44px;
      display: flex;
      align-items: center;
    }
    .actions-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      align-items: center;
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--border);
    }
    @media (max-width: 760px) {
      body { padding: 1.25rem 0.85rem 2.5rem; }
      .form-grid { grid-template-columns: 1fr; }
      .form-grid button { width: 100%; }
      .actions-row button { width: 100%; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        transition: none !important;
        animation: none !important;
      }
    }
  </style>
</head>
<body>
  <a class="skip-link" href="#query-input">Skip to research query</a>
  <main>
    <header class="page-header">
      <span class="eyebrow">Point-in-Time Grounded Research</span>
      <h1>SEC &amp; Earnings Research Copilot</h1>
      <p class="muted">
        <strong>Public Demo Mode</strong> (no raw OHLCV redistribution).
        Research only, not investment advice.
      </p>
    </header>

    <form id="query-form" class="card">
      <div class="field">
        <label for="query-input">Research Question</label>
        <textarea
          id="query-input"
          rows="2"
          placeholder="Ask a point-in-time SEC filing or earnings question..."
          required
        ></textarea>
      </div>
      <div class="examples-row" aria-label="Sample research questions">
        <span class="examples-label">Sample queries:</span>
        <button
          type="button"
          class="btn-chip example-btn"
          data-ticker="NVDA"
          data-query="What were NVDA's key supply chain risks?"
        >NVDA supply chain risks</button>
        <button
          type="button"
          class="btn-chip example-btn"
          data-ticker="TSM"
          data-query="Summarize TSM capital expenditures and fab expansion risks."
        >TSM capex &amp; fab risks</button>
        <button
          type="button"
          class="btn-chip example-btn"
          data-ticker="ASML"
          data-query="What did ASML report about EUV backlog and export controls?"
        >ASML EUV &amp; export controls</button>
      </div>
      <div class="form-grid">
        <div class="field">
          <label for="ticker-input">Ticker (optional)</label>
          <input id="ticker-input" type="text" placeholder="e.g. NVDA, TSM" />
        </div>
        <div class="field">
          <label for="as-of-input">As-Of Cutoff (optional)</label>
          <input
            id="as-of-input"
            type="text"
            pattern="\\d{4}-\\d{2}-\\d{2}"
            placeholder="YYYY-MM-DD"
            aria-label="As-Of Cutoff Date (YYYY-MM-DD)"
          />
        </div>
        <div class="field">
          <label for="tiingo-token">BYO Tiingo Token (session only)</label>
          <input
            id="tiingo-token"
            type="password"
            placeholder="Optional API token"
          />
        </div>
        <button type="submit">Run Grounded Query (SSE)</button>
      </div>
    </form>

    <section id="results-card" class="card" aria-live="polite" aria-busy="false">
      <h2>Grounded Answer</h2>
      <div id="answer-box" class="muted">Submit a query above.</div>
      <details id="citation-drawer" style="margin-top:0.85rem;" hidden>
        <summary id="citation-summary" class="drawer-summary">Citation Drawer</summary>
        <div id="citation-list" style="margin-top:0.65rem;"></div>
      </details>
      <div class="actions-row">
        <button id="copy-btn" class="btn-secondary" type="button" disabled>
          Copy Answer
        </button>
        <button id="flag-btn" class="btn-secondary" type="button" disabled>
          Flag Answer for HITL Review
        </button>
        <span id="flag-status" class="muted" role="status"></span>
      </div>
    </section>
  </main>

  <script>
    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text == null ? "" : String(text);
      return div.innerHTML;
    }

    function renderError(box, message) {
      box.className = "";
      box.innerHTML = "<div class='error-banner' role='alert'>Error: " +
        escapeHtml(message) + "</div>";
    }

    function sectionLabel(formType, code) {
      const f = (formType || "").replace("/A", "").toUpperCase();
      if (code === "XBRL") return "XBRL Fundamentals";
      if (f === "20-F") {
        if (code === "RISK_FACTORS") return "Item 3.D Risk Factors";
        if (code === "MDA") return "Item 5 Operating & Financial Review";
      }
      if (f === "10-Q" && code === "MDA") return "Item 2 MD&A";
      if (code === "RISK_FACTORS") return "Item 1A Risk Factors";
      if (code === "MDA") return "Item 7 MD&A";
      return code || "Filing";
    }

    let lastQuery = "";
    let lastAnswer = "";

    document.querySelectorAll(".example-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-query") || "";
        const t = btn.getAttribute("data-ticker") || "";
        document.getElementById("query-input").value = q;
        document.getElementById("ticker-input").value = t;
        document.getElementById("query-input").focus();
      });
    });

    document.getElementById("query-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = document.getElementById("query-input").value.trim();
      const ticker = document.getElementById("ticker-input").value.trim() || null;
      const asOf = document.getElementById("as-of-input").value.trim() || null;
      const tiingoToken = document.getElementById("tiingo-token").value.trim();
      const resultsCard = document.getElementById("results-card");
      const answerBox = document.getElementById("answer-box");
      const citDrawer = document.getElementById("citation-drawer");
      const citSummary = document.getElementById("citation-summary");
      const citList = document.getElementById("citation-list");
      const copyBtn = document.getElementById("copy-btn");
      const flagBtn = document.getElementById("flag-btn");
      const submitBtn = document.querySelector("#query-form button[type='submit']");

      resultsCard.setAttribute("aria-busy", "true");
      answerBox.className = "muted";
      answerBox.textContent = "Streaming grounded response...";
      citDrawer.open = false;
      citDrawer.hidden = true;
      citSummary.textContent = "Citation Drawer";
      citList.innerHTML = "";
      const flagStatusEl = document.getElementById("flag-status");
      if (flagStatusEl) flagStatusEl.textContent = "";
      copyBtn.disabled = true;
      copyBtn.textContent = "Copy Answer";
      flagBtn.disabled = true;
      flagBtn.textContent = "Flag Answer for HITL Review";
      if (submitBtn) submitBtn.disabled = true;

      const headers = { "Content-Type": "application/json" };
      if (tiingoToken) headers["X-Tiingo-Token"] = tiingoToken;

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 90000);
      let receivedTerminalFrame = false;

      try {
        const resp = await fetch("/api/v1/query/stream", {
          method: "POST",
          headers,
          body: JSON.stringify({ query, ticker, as_of_date: asOf }),
          signal: controller.signal,
        });
        if (!resp.ok) {
          let detail = "HTTP " + resp.status;
          try {
            const errJson = await resp.json();
            if (errJson && errJson.detail) detail = errJson.detail;
          } catch (_) {}
          renderError(answerBox, detail);
          return;
        }
        if (!resp.body) {
          renderError(answerBox, "Empty response stream from server.");
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "message";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            if (line.startsWith("event: ")) {
              currentEvent = line.slice(7).trim();
              continue;
            }
            if (line.startsWith("data: ")) {
              const raw = line.slice(6).trim();
              if (!raw || raw === "{}") continue;
              const parsed = JSON.parse(raw);
              if (currentEvent === "stage") {
                const st = parsed.stage || "working";
                answerBox.className = "";
                answerBox.innerHTML = "<div class='pill'>Stage: " + escapeHtml(st) + "...</div>";
              } else if (currentEvent === "error") {
                receivedTerminalFrame = true;
                renderError(answerBox, parsed.detail || "Stream error");
                citList.innerHTML = "";
              } else if (currentEvent === "verification_failed") {
                receivedTerminalFrame = true;
                const fallback = "Insufficient grounded evidence in filed documents.";
                answerBox.className = "";
                answerBox.innerHTML = "<p>" + escapeHtml(parsed.answer || fallback) + "</p>";
                citList.innerHTML = "";
                flagBtn.disabled = false;
              } else if (parsed.answer) {
                receivedTerminalFrame = true;
                lastQuery = query;
                lastAnswer = parsed.answer;
                const route = parsed.route_taken || "unknown";

                const cutoffIso = parsed.as_of_cutoff
                  ? String(parsed.as_of_cutoff).slice(0, 10)
                  : "Latest";
                const verStatus = parsed.verifier_status
                  || (parsed.verifier_passed ? "PASS" : "FAIL");
                const cacheStatus = parsed.cache_tier || (parsed.cache_hit ? "L3_HIT" : "MISS");
                const retMode = parsed.retrieval_degraded ? "Degraded: Lexical-Only" : "Hybrid";
                const traceId = parsed.trace_id || "none";
                const uncov = (parsed.uncovered_facets && parsed.uncovered_facets.length)
                  ? "<span class='badge badge-mod'>Uncovered: " +
                    escapeHtml(parsed.uncovered_facets.join(", ")) + "</span>"
                  : "";
                const missSec = (parsed.missing_sections && parsed.missing_sections.length)
                  ? "<span class='badge badge-mod'>Missing sections: " +
                    escapeHtml(parsed.missing_sections.join(", ")) + "</span>"
                  : "";
                const groundTitle = "Numeric, entity, Month YYYY, and lexical-span checks " +
                  "(not NLI entailment)";
                let html = "<div class='audit-strip'>" +
                  "<span class='audit-pill'>Synthesizer: " +
                  escapeHtml(route) + "</span>" +
                  "<span class='audit-chip'>Retrieval: " + escapeHtml(retMode) + "</span>" +
                  "<span class='audit-chip' title='Point-in-time acceptance timestamp cutoff'>" +
                  "PIT Cutoff: " + escapeHtml(cutoffIso) + " (EOD ET)</span>" +
                  "<span class='audit-chip' title='" + groundTitle + "'>" +
                  "Grounding Checks: " + escapeHtml(verStatus) + "</span>" +
                  "<span class='audit-chip'>Cache: " + escapeHtml(cacheStatus) + "</span>" +
                  "<span class='audit-chip'>Trace: " + escapeHtml(traceId) + "</span>" +
                  uncov + missSec +
                  "</div>";
                const claims = parsed.claims || [];
                if (claims.length > 0 && !parsed.abstained) {
                  const byTheme = new Map();
                  for (const cl of claims) {
                    const th = cl.theme || "Key Findings";
                    if (!byTheme.has(th)) byTheme.set(th, []);
                    byTheme.get(th).push(cl);
                  }
                  for (const [theme, items] of byTheme.entries()) {
                    html += "<div class='theme-group'><div class='theme-title'>" +
                      escapeHtml(theme) + "</div><ul class='claim-list'>";
                    for (const cl of items) {
                      let badges = "";
                      if (cl.materiality === "HIGH") {
                        badges += "<span class='badge badge-high'>HIGH</span>";
                      } else if (cl.materiality === "MEDIUM") {
                        badges += "<span class='badge badge-med'>MEDIUM</span>";
                      } else if (cl.materiality === "LOW") {
                        badges += "<span class='badge badge-low'>LOW</span>";
                      }
                      if (cl.novelty === "NEW") {
                        badges += "<span class='badge badge-new'>NEW</span>";
                      } else if (cl.novelty === "MODIFIED") {
                        badges += "<span class='badge badge-mod'>MODIFIED</span>";
                      }
                      const markers = (cl.citation_markers || []).map((m) =>
                        "<a class='cit-link' href='#cit-" + m +
                        "' onclick=\\"document.getElementById('citation-drawer').open=true\\">[" +
                        m + "]</a>"
                      ).join("");
                      html += "<li>" + badges + escapeHtml(cl.statement) + markers + "</li>";
                    }
                    html += "</ul></div>";
                  }
                } else {
                  html += "<p>" + escapeHtml(parsed.answer) + "</p>";
                }
                answerBox.className = "";
                answerBox.innerHTML = html;

                // Deduplicated numbered Citation Drawer
                const dedup = new Map();
                for (const cl of claims) {
                  for (const c of (cl.citations || [])) {
                    if (!dedup.has(c.chunk_id)) dedup.set(c.chunk_id, c);
                  }
                }
                const ordered = Array.from(dedup.values()).sort(
                  (a, b) => (a.citation_index || 999) - (b.citation_index || 999)
                );
                let drawerHtml = "";
                ordered.forEach((c, i) => {
                  const idx = c.citation_index || (i + 1);
                  const formLabel = c.form_type ? ("Form " + c.form_type) : "Filing";
                  const reportPeriod = c.period_of_report
                    ? (" &middot; " + escapeHtml(c.period_of_report))
                    : "";
                  const secText = c.section_label || sectionLabel(c.form_type, c.section_code);
                  const periodEnd = c.period_end_date
                    ? (" ended " + escapeHtml(c.period_end_date))
                    : "";
                  const periodTxt = c.period_label
                    ? (" &middot; " + escapeHtml(c.period_label) + periodEnd)
                    : "";
                  const fullChunkHtml = c.full_text
                    ? "<details style='margin-top:0.35rem'>" +
                      "<summary class='muted' style='cursor:pointer'>Show full chunk</summary>" +
                      "<pre style='white-space:pre-wrap;font-size:0.8rem;" +
                      "max-height:240px;overflow-y:auto;" +
                      "background:#f9fafb;padding:0.5rem;border-radius:6px'>" +
                      escapeHtml(c.full_text) + "</pre></details>"
                    : "";
                  drawerHtml += "<div class='cit-item' id='cit-" + idx + "'>" +
                    "<div class='cit-meta'>[" + idx + "] " + escapeHtml(formLabel) + reportPeriod +
                    " (Filed " + escapeHtml(c.filing_date) + ") &middot; " +
                    escapeHtml(secText) + periodTxt +
                    " <span class='cit-id' title='" + escapeHtml(c.chunk_id) + "'>" +
                    escapeHtml(c.chunk_id) + "</span></div>" +
                    "<div>" + escapeHtml(c.quote_span) + "</div>" + fullChunkHtml + "</div>";
                });
                citList.innerHTML = drawerHtml;
                if (ordered.length > 0) {
                  citSummary.textContent = "Citation Drawer (" + ordered.length + ")";
                  citDrawer.hidden = false;
                }
                copyBtn.disabled = false;
                flagBtn.disabled = false;
              } else if (parsed.detail) {
                receivedTerminalFrame = true;
                renderError(answerBox, parsed.detail);
              }
            }
          }
        }
        if (!receivedTerminalFrame) {
          renderError(answerBox, "Stream closed before an answer was received.");
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          renderError(answerBox, "Request timed out after 90s. Please try again.");
        } else {
          renderError(answerBox, err && err.message ? err.message : String(err));
        }
      } finally {
        clearTimeout(timeoutId);
        resultsCard.setAttribute("aria-busy", "false");
        if (submitBtn) submitBtn.disabled = false;
      }
    });

    document.getElementById("copy-btn").addEventListener("click", async () => {
      const copyBtn = document.getElementById("copy-btn");
      if (!lastAnswer) return;
      try {
        await navigator.clipboard.writeText(lastAnswer);
        copyBtn.textContent = "Copied \u2713";
        setTimeout(() => {
          copyBtn.textContent = "Copy Answer";
        }, 2000);
      } catch (_) {
        const status = document.getElementById("flag-status");
        if (status) status.textContent = "Clipboard copy unavailable.";
      }
    });

    document.getElementById("flag-btn").addEventListener("click", async () => {
      const flagBtn = document.getElementById("flag-btn");
      const status = document.getElementById("flag-status");
      flagBtn.disabled = true;
      status.textContent = "Submitting flag...";
      try {
        const resp = await fetch("/api/v1/flag", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: lastQuery, answer: lastAnswer, reason: "user_flagged" }),
        });
        const body = await resp.json();
        if (resp.ok) {
          flagBtn.textContent = "Flagged for HITL Review \u2713";
          status.textContent = "Flagged (" + body.daily_count + "/15 today)";
        } else {
          flagBtn.disabled = false;
          status.textContent = body.detail || ("HTTP " + resp.status);
        }
      } catch (err) {
        flagBtn.disabled = false;
        status.textContent = err && err.message ? err.message : "Failed to submit flag.";
      }
    });
  </script>
</body>
</html>"""
