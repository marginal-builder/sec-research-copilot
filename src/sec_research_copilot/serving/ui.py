"""Zero-build thin Web UI with Claim-First proportional rendering and deduplicated drawer."""

from __future__ import annotations


def render_index_html() -> str:
    """Return the stateless thin Web UI HTML page."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SEC &amp; Earnings Research Copilot</title>
  <script src="https://unpkg.com/htmx.org@2.0.4" defer></script>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 900px;
      margin: 2rem auto;
      padding: 0 1rem;
      color: #111827;
      line-height: 1.55;
    }
    .card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 1.15rem; margin-top: 1rem; }
    .row { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-bottom: 0.75rem; }
    input, select, textarea, button {
      padding: 0.55rem 0.65rem; font-size: 0.95rem;
      border-radius: 6px; border: 1px solid #d1d5db;
    }
    button { background: #111827; color: #fff; border: none; cursor: pointer; }
    button:disabled { background: #9ca3af; cursor: not-allowed; }
    #query-input { width: 100%; box-sizing: border-box; resize: vertical; }
    .pill {
      display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
      background: #eef2ff; color: #3730a3; font-size: 0.78rem; font-weight: 600;
      margin-bottom: 0.75rem;
    }
    .badge {
      display: inline-block; padding: 0.08rem 0.4rem; border-radius: 4px;
      font-size: 0.72rem; font-weight: 700; margin-right: 0.35rem;
    }
    .badge-high { background: #fee2e2; color: #991b1b; }
    .badge-med { background: #e0f2fe; color: #075985; }
    .badge-low { background: #f3f4f6; color: #374151; }
    .badge-new { background: #dcfce7; color: #166534; }
    .badge-mod { background: #fef3c7; color: #92400e; }
    .audit-strip {
      display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center;
      font-size: 0.78rem; color: #374151; margin-bottom: 0.85rem;
    }
    .audit-chip {
      background: #f3f4f6; border: 1px solid #e5e7eb; border-radius: 999px;
      padding: 0.15rem 0.55rem; font-family: ui-monospace, SFMono-Regular, monospace;
    }
    .theme-group { margin-bottom: 0.9rem; }
    .theme-title { font-size: 0.98rem; font-weight: 700; margin: 0 0 0.35rem 0; color: #1f2937; }
    .claim-list { margin: 0; padding-left: 1.25rem; }
    .claim-list li { margin-bottom: 0.45rem; }
    .cit-link {
      color: #2563eb; text-decoration: none; font-weight: 600; font-size: 0.85rem;
      margin-left: 0.2rem;
    }
    .cit-link:hover { text-decoration: underline; }
    .cit-item { margin-bottom: 0.75rem; padding-bottom: 0.5rem; border-bottom: 1px solid #f3f4f6; }
    .cit-meta { font-weight: 600; font-size: 0.9rem; color: #1f2937; }
    .cit-id {
      font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.75rem;
      color: #6b7280; background: #f3f4f6; padding: 0.1rem 0.35rem; border-radius: 4px;
    }
    .muted { color: #6b7280; font-size: 0.85rem; }
  </style>
</head>
<body>
  <main>
    <h1>SEC &amp; Earnings Research Copilot</h1>
    <p class="muted">
      <strong>Public Demo Mode</strong> (no raw OHLCV redistribution).
      Research only, not investment advice.
    </p>

    <form id="query-form" class="card">
      <div class="row">
        <textarea
          id="query-input"
          rows="2"
          placeholder="Ask a point-in-time SEC question..."
          required
        ></textarea>
      </div>
      <div class="row">
        <input id="ticker-input" type="text" placeholder="Ticker (e.g. NVDA, TSM)" size="16" />
        <input
          id="as-of-input"
          type="text"
          pattern="\\d{4}-\\d{2}-\\d{2}"
          placeholder="YYYY-MM-DD (As-Of Cutoff)"
          aria-label="As-Of Cutoff Date (YYYY-MM-DD)"
          size="22"
        />
        <input
          id="tiingo-token"
          type="password"
          placeholder="Optional BYO Tiingo Token (session only)"
          size="32"
        />
        <button type="submit">Run Grounded Query (SSE)</button>
      </div>
    </form>

    <section class="card" aria-live="polite">
      <h2>Grounded Answer</h2>
      <div id="answer-box" class="muted">Submit a query above.</div>
      <details id="citation-drawer" style="margin-top:0.85rem;">
        <summary>Citation Drawer</summary>
        <div id="citation-list" style="margin-top:0.65rem;"></div>
      </details>
      <div style="margin-top:0.85rem;">
        <button id="flag-btn" type="button" disabled>Flag Answer for HITL Review</button>
        <span id="flag-status" class="muted"></span>
      </div>
    </section>
  </main>

  <script>
    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text == null ? "" : String(text);
      return div.innerHTML;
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

    document.getElementById("query-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = document.getElementById("query-input").value.trim();
      const ticker = document.getElementById("ticker-input").value.trim() || null;
      const asOf = document.getElementById("as-of-input").value || null;
      const tiingoToken = document.getElementById("tiingo-token").value.trim();
      const answerBox = document.getElementById("answer-box");
      const citList = document.getElementById("citation-list");
      const flagBtn = document.getElementById("flag-btn");
      const submitBtn = document.querySelector("#query-form button[type='submit']");

      answerBox.textContent = "Streaming grounded response...";
      citList.innerHTML = "";
      const flagStatusEl = document.getElementById("flag-status");
      if (flagStatusEl) flagStatusEl.textContent = "";
      flagBtn.disabled = true;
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
          answerBox.textContent = "Error: " + detail;
          return;
        }
        if (!resp.body) {
          answerBox.textContent = "Error: Empty response stream from server.";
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
                answerBox.innerHTML = "<div class='pill'>Stage: " + escapeHtml(st) + "...</div>";
              } else if (currentEvent === "error") {
                receivedTerminalFrame = true;
                answerBox.textContent = "Error: " + (parsed.detail || "Stream error");
                citList.innerHTML = "";
              } else if (currentEvent === "verification_failed") {
                receivedTerminalFrame = true;
                const fallback = "Insufficient grounded evidence in filed documents.";
                answerBox.innerHTML = "<p>" + escapeHtml(parsed.answer || fallback) + "</p>";
                citList.innerHTML = "";
                flagBtn.disabled = false;
              } else if (parsed.answer) {
                receivedTerminalFrame = true;
                lastQuery = query;
                lastAnswer = parsed.answer;
                const route = parsed.route_taken || "unknown";
                const errs = parsed.provider_errors && Object.keys(parsed.provider_errors).length
                  ? " (" + Object.entries(parsed.provider_errors)
                      .map(([k, v]) => k + ":" + v).join(", ") + ")"
                  : "";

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
                  "<span class='pill' style='margin-bottom:0'>Synthesizer: " +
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
                flagBtn.disabled = false;
              } else if (parsed.detail) {
                receivedTerminalFrame = true;
                answerBox.textContent = "Error: " + parsed.detail;
              }
            }
          }
        }
        if (!receivedTerminalFrame) {
          answerBox.textContent = "Error: Stream closed before an answer was received.";
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          answerBox.textContent = "Error: Request timed out after 90s. Please try again.";
        } else {
          answerBox.textContent = "Error: " + (err && err.message ? err.message : String(err));
        }
      } finally {
        clearTimeout(timeoutId);
        if (submitBtn) submitBtn.disabled = false;
      }
    });

    document.getElementById("flag-btn").addEventListener("click", async () => {
      const status = document.getElementById("flag-status");
      const resp = await fetch("/api/v1/flag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: lastQuery, answer: lastAnswer, reason: "user_flagged" }),
      });
      const body = await resp.json();
      status.textContent = resp.ok ? "Flagged (" + body.daily_count + "/15 today)" : body.detail;
    });
  </script>
</body>
</html>"""
