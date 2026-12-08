"""Zero-build thin Web UI with POST fetch()+ReadableStream SSE and XSS-safe rendering."""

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
      font-family: system-ui, sans-serif;
      max-width: 880px;
      margin: 2rem auto;
      padding: 0 1rem;
      color: #111;
    }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
    .row { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-bottom: 0.75rem; }
    input, select, textarea, button { padding: 0.5rem; font-size: 0.95rem; }
    #query-input { width: 100%; box-sizing: border-box; resize: vertical; }
    .pill {
      display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px;
      background: #eef2ff; color: #3730a3; font-size: 0.8rem; margin-bottom: 0.5rem;
    }
    pre { white-space: pre-wrap; background: #f7f7f7; padding: 0.75rem; border-radius: 6px; }
    .muted { color: #555; font-size: 0.85rem; }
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
        <input id="ticker-input" type="text" placeholder="Ticker (e.g. NVDA, TSM)" size="14" />
        <input id="as-of-input" type="date" aria-label="As-Of Cutoff Date" />
      </div>
      <div class="row">
        <input
          id="tiingo-token"
          type="password"
          placeholder="Optional BYO Tiingo Token (session only)"
          size="34"
        />
        <button type="submit">Run Grounded Query (SSE)</button>
      </div>
    </form>

    <section class="card" aria-live="polite">
      <h2>Grounded Answer</h2>
      <div id="answer-box" class="muted">Submit a query above.</div>
      <details id="citation-drawer" style="margin-top:0.75rem;">
        <summary>Citation Drawer</summary>
        <ul id="citation-list"></ul>
      </details>
      <div style="margin-top:0.75rem;">
        <button id="flag-btn" type="button" disabled>Flag Answer for HITL Review</button>
        <span id="flag-status" class="muted"></span>
      </div>
    </section>
  </main>

  <script>
    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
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

      answerBox.textContent = "Streaming grounded response...";
      citList.innerHTML = "";
      flagBtn.disabled = true;

      const headers = { "Content-Type": "application/json" };
      if (tiingoToken) headers["X-Tiingo-Token"] = tiingoToken;

      const resp = await fetch("/api/v1/query/stream", {
        method: "POST",
        headers,
        body: JSON.stringify({ query, ticker, as_of_date: asOf }),
      });

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\\n");
        buffer = lines.pop() || "";
        let currentEvent = "message";
        for (const line of lines) {
          if (line.startsWith("event: ")) {
            currentEvent = line.slice(7).trim();
            continue;
          }
          if (line.startsWith("data: ")) {
            const raw = line.slice(6).trim();
            if (!raw || raw === "{}") continue;
            const parsed = JSON.parse(raw);
            if (currentEvent === "verification_failed") {
              const fallback = "Insufficient grounded evidence in filed documents.";
              answerBox.innerHTML = "<pre>" + escapeHtml(parsed.answer || fallback) + "</pre>";
              citList.innerHTML = "";
              flagBtn.disabled = false;
            } else if (parsed.answer) {
              lastQuery = query;
              lastAnswer = parsed.answer;
              const route = parsed.route_taken || "unknown";
              const errs = parsed.provider_errors && Object.keys(parsed.provider_errors).length
                ? " (" + Object.entries(parsed.provider_errors)
                    .map(([k, v]) => k + ":" + v).join(", ") + ")"
                : "";
              answerBox.innerHTML =
                "<div class='pill'>Synthesizer: " + escapeHtml(route + errs) + "</div>" +
                "<pre>" + escapeHtml(parsed.answer) + "</pre>";
              (parsed.claims || []).forEach((claim) => {
                (claim.citations || []).forEach((c) => {
                  const li = document.createElement("li");
                  li.textContent = c.chunk_id + " (" + c.filing_date + "): " + c.quote_span;
                  citList.appendChild(li);
                });
              });
              flagBtn.disabled = false;
            } else if (parsed.detail) {
              answerBox.textContent = "Error: " + parsed.detail;
            }
          }
        }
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
