const statusEl = document.querySelector("#status");
const countsEl = document.querySelector("#counts");
const episodesEl = document.querySelector("#episodes");
const messagesEl = document.querySelector("#messages");
const detailEl = document.querySelector("#episode-detail");

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}

function addMessage(kind, html) {
  const node = document.createElement("div");
  node.className = `message ${kind}`;
  node.innerHTML = html;
  messagesEl.appendChild(node);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function rowsTable(rows) {
  if (!rows || rows.length === 0) return "";
  const columns = Object.keys(rows[0]).slice(0, 8);
  const head = columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("");
  const body = rows
    .slice(0, 20)
    .map((row) => `<tr>${columns.map((col) => `<td>${escapeHtml(row[col] ?? "")}</td>`).join("")}</tr>`)
    .join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function barChart(rows, chart) {
  if (!rows || !chart || chart.type !== "bar") return "";
  const max = Math.max(...rows.map((row) => Number(row[chart.y]) || 0), 1);
  const bars = rows
    .map((row) => {
      const value = Number(row[chart.y]) || 0;
      const width = Math.max(2, (value / max) * 100);
      const label = chart.y.includes("average") ? `${Math.round(value * 100)}%` : value.toFixed(1);
      return `
        <div class="bar-row">
          <span>${escapeHtml(row[chart.x] ?? "")}</span>
          <span class="bar-track"><span class="bar-fill" style="width:${width}%"></span></span>
          <strong>${escapeHtml(label)}</strong>
        </div>`;
    })
    .join("");
  return `<div class="bars">${bars}</div>`;
}

function plannerBlock(planner) {
  if (!planner) return "";
  const modeLabel = {
    llm: "LLM planner",
    heuristic_fallback: "Heuristic fallback",
    heuristic: "Heuristic planner",
  }[planner.mode] || planner.mode;
  const error = planner.error ? `<div class="muted">${escapeHtml(planner.error)}</div>` : "";
  return `
    <div class="planner ${escapeHtml(planner.mode || "")}">
      <strong>${escapeHtml(modeLabel)}</strong>
      <span>${escapeHtml(planner.runtime || "none")} · ${escapeHtml(planner.model || "none")} · ${escapeHtml(planner.status || "")}</span>
      <p>${escapeHtml(planner.message || "")}</p>
      ${error}
    </div>`;
}

function compactList(items) {
  if (!items || items.length === 0) return "";
  return items
    .map((item) => {
      const text = String(item);
      if (!text.includes("\n")) return `<li>${escapeHtml(text)}</li>`;
      const [label, ...rest] = text.split("\n");
      return `<li>${escapeHtml(label)}<pre class="flow-sql">${escapeHtml(rest.join("\n"))}</pre></li>`;
    })
    .join("");
}

function flowSection(title, items) {
  const body = compactList(items);
  if (!body) return "";
  return `
    <div class="flow-section">
      <b>${escapeHtml(title)}</b>
      <ul>${body}</ul>
    </div>`;
}

function flowDiagram(diagram) {
  if (!diagram || !diagram.nodes) return "";
  const nodes = diagram.nodes
    .map(
      (node, index) => `
        <article class="flow-node">
          <div class="flow-head">
            <span class="flow-step">${index + 1}</span>
            <div>
              <strong>${escapeHtml(node.label)}</strong>
              <small>${escapeHtml(node.detail || "")}</small>
            </div>
          </div>
          ${flowSection("Plan", node.plan)}
          ${node.plan && node.plan.length ? "" : flowSection("Inputs", node.inputs)}
          ${node.plan && node.plan.length ? "" : flowSection("Outputs", node.outputs)}
          ${flowSection("Checks", node.checks)}
          ${node.interrupt ? `<p class="flow-interrupt">${escapeHtml(node.interrupt)}</p>` : ""}
        </article>`
    )
    .join("");
  return `<div class="flowchart">${nodes}</div>`;
}

function planDetails(plan) {
  const checks = (plan.safety_checks || [])
    .map((check) => `<li>${escapeHtml(check)}</li>`)
    .join("");
  const tables = (plan.tables || []).map((table) => `<code>${escapeHtml(table)}</code>`).join(" ");
  return `
    <div class="plan-details">
      <h2>${escapeHtml(plan.title || "Investigation Plan")}</h2>
      <p>${escapeHtml(plan.summary || "")}</p>
      <dl>
        <dt>Intent</dt><dd>${escapeHtml(plan.intent || "")}</dd>
        <dt>Query type</dt><dd>${escapeHtml(plan.query_type || "")}</dd>
        <dt>Tables</dt><dd>${tables || "none"}</dd>
      </dl>
      <h2>Safety Checks</h2>
      <ul>${checks}</ul>
    </div>`;
}

function renderPlanReview(payload, container) {
  const initialPlanJson = JSON.stringify(payload.plan, null, 2);
  container.innerHTML = `
    <p><strong>Investigation plan ready.</strong> Review the plan, then run or stop it.</p>
    ${plannerBlock(payload.planner)}
    ${flowDiagram(payload.diagram)}
    ${planDetails(payload.plan)}
    <details class="edit-plan">
      <summary>Edit plan JSON</summary>
      <textarea spellcheck="false">${escapeHtml(initialPlanJson)}</textarea>
    </details>
    <div class="plan-actions">
      <button data-action="run">Run Plan</button>
      <button data-action="stop" class="secondary">Stop</button>
    </div>
  `;
  const runButton = container.querySelector('[data-action="run"]');
  const stopButton = container.querySelector('[data-action="stop"]');
  const textarea = container.querySelector("textarea");
  runButton.addEventListener("click", async () => {
    runButton.disabled = true;
    runButton.textContent = "Running...";
    try {
      let editedPlan = null;
      if (textarea && textarea.value.trim() !== initialPlanJson) {
        editedPlan = JSON.parse(textarea.value);
      }
      const result = await api("/api/run-plan", {
        method: "POST",
        body: JSON.stringify({ plan_id: payload.plan_id, plan: editedPlan }),
      });
      container.innerHTML = `
        <p>${escapeHtml(result.answer)}</p>
        ${plannerBlock(result.planner)}
        ${barChart(result.rows, result.chart)}
        ${result.sql ? `<h2>SQL</h2><pre>${escapeHtml(result.sql)}</pre>` : ""}
        ${rowsTable(result.rows)}
      `;
      refresh();
    } catch (error) {
      runButton.disabled = false;
      runButton.textContent = "Run Plan";
      addMessage("assistant", escapeHtml(error.message));
    }
  });
  stopButton.addEventListener("click", async () => {
    stopButton.disabled = true;
    try {
      await api("/api/stop-plan", {
        method: "POST",
        body: JSON.stringify({ plan_id: payload.plan_id }),
      });
      container.innerHTML += `<p class="muted">Plan stopped. No query was executed.</p>`;
    } catch (error) {
      stopButton.disabled = false;
      addMessage("assistant", escapeHtml(error.message));
    }
  });
}

async function refresh() {
  const status = await api("/api/status");
  statusEl.textContent = `${status.model.runtime}: ${status.model.status} | workspace ${status.workspace}`;
  countsEl.innerHTML = Object.entries(status.counts)
    .map(([key, value]) => `<span>${escapeHtml(key)}</span><strong>${value}</strong>`)
    .join("");
  const episodes = await api("/api/episodes");
  episodesEl.innerHTML = episodes.rows
    .slice(0, 12)
    .map(
      (ep) => `
      <div class="episode" data-episode-id="${escapeHtml(ep.id)}">
        <strong>${escapeHtml(ep.id)}</strong>
        <span>${escapeHtml(ep.task_name || "")} · ${escapeHtml(ep.outcome || "")}</span>
        <div class="muted">${escapeHtml(ep.robot || "")} · policy ${escapeHtml(ep.policy_version || "")}</div>
      </div>`
    )
    .join("");
  episodesEl.querySelectorAll(".episode").forEach((node) => {
    node.addEventListener("click", () => showEpisode(node.dataset.episodeId));
  });
}

async function showEpisode(episodeId) {
  detailEl.textContent = "Loading episode...";
  const data = await api(`/api/episodes/${encodeURIComponent(episodeId)}`);
  const metrics = rowsTable(data.metrics || []);
  const events = (data.events || [])
    .slice(0, 8)
    .map((event) => `<div class="episode"><strong>${escapeHtml(event.event_type)}</strong><span>${escapeHtml(event.message || "")}</span></div>`)
    .join("");
  const artifacts = (data.artifacts || [])
    .slice(0, 12)
    .map((artifact) => {
      const href = `/api/artifacts/${encodeURIComponent(artifact.id)}/content`;
      if (artifact.artifact_type === "image") {
        return `<a href="${href}" target="_blank"><img src="${href}" alt="${escapeHtml(artifact.id)}" /></a>`;
      }
      return `<a class="artifact-link" href="${href}" target="_blank">${escapeHtml(artifact.artifact_type)} · ${escapeHtml(artifact.id)}</a>`;
    })
    .join("");
  detailEl.className = "episode-detail";
  detailEl.innerHTML = `
    <strong>${escapeHtml(episodeId)}</strong>
    <h2>Events</h2>${events || '<p class="muted">No events.</p>'}
    <h2>Metrics</h2>${metrics || '<p class="muted">No metrics.</p>'}
    <h2>Artifacts</h2><div class="artifact-grid">${artifacts || '<p class="muted">No artifacts.</p>'}</div>
  `;
}

document.querySelector("#chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#question");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  addMessage("user", escapeHtml(question));
  addMessage("assistant", "Planning locally...");
  const pending = messagesEl.lastElementChild;
  try {
    const result = await api("/api/plan", {
      method: "POST",
      body: JSON.stringify({ question }),
    });
    renderPlanReview(result, pending);
  } catch (error) {
    pending.textContent = error.message;
  }
});

document.querySelector("#index-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const path = document.querySelector("#path").value.trim();
  if (!path) return;
  try {
    const result = await api("/api/index", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
    addMessage("assistant", `<p>Indexed ${escapeHtml(JSON.stringify(result.indexed))}</p>`);
    await refresh();
  } catch (error) {
    addMessage("assistant", escapeHtml(error.message));
  }
});

document.querySelector("#refresh").addEventListener("click", refresh);

addMessage(
  "assistant",
  "Ask a local log question, or index a folder first. Try: compare grasp success rates between policy v2.1 and v2.3."
);
refresh().catch((error) => {
  statusEl.textContent = error.message;
});
