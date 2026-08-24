from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template_string, request
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from benchmark.config import get_sql_url, load_config, resolve_path
from benchmark.rag.chroma_client import create_persistent_client
from benchmark.rag.embeddings import create_embedder
from benchmark.tools.registry import load_and_validate_tool_specs

DEFAULT_LIMIT = 50
MAX_LIMIT = 500
RETRIEVAL_DEFAULT_LIMIT = 10
RETRIEVAL_MAX_LIMIT = 50

INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Benchmark Explorer</title>
  <style>
    :root {
      --bg-a: #f3efe6;
      --bg-b: #dbe7dc;
      --ink: #16211c;
      --muted: #4d5f56;
      --panel: rgba(255, 255, 255, 0.78);
      --line: rgba(22, 33, 28, 0.18);
      --accent: #0b7d4f;
      --accent-soft: #d5f2e1;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background:
        radial-gradient(1200px 500px at 110% -10%, #ffdca6 0%, transparent 60%),
        radial-gradient(800px 400px at -10% 110%, #b7d7ff 0%, transparent 70%),
        linear-gradient(130deg, var(--bg-a), var(--bg-b));
      min-height: 100vh;
    }
    .shell {
      width: min(1200px, 94vw);
      margin: 24px auto 40px;
      display: grid;
      gap: 14px;
    }
    .hero {
      padding: 16px 18px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      backdrop-filter: blur(6px);
    }
    .hero-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 6px;
    }
    .hero h1 {
      margin: 0;
      font-size: 1.32rem;
      letter-spacing: 0.02em;
    }
    .hero p {
      margin: 0;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
    }
    @media (min-width: 960px) {
      .grid { grid-template-columns: 1.45fr 1fr; }
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px;
      backdrop-filter: blur(6px);
      overflow: hidden;
    }
    .panel h2 {
      margin: 0 0 10px;
      font-size: 1rem;
      letter-spacing: 0.02em;
      text-transform: uppercase;
    }
    .section-intro {
      background: rgba(255, 255, 255, 0.66);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px 14px;
    }
    .section-intro h2 { margin: 0 0 4px; font-size: 1rem; }
    .section-intro p { margin: 0; color: var(--muted); font-size: 0.86rem; line-height: 1.4; }
    .requirement-badge {
      display: inline-block;
      margin-left: 6px;
      padding: 2px 6px;
      border: 1px solid rgba(142, 36, 20, 0.24);
      border-radius: 999px;
      color: #7a2f21;
      background: #fff0ec;
      font-size: 0.68rem;
      font-weight: 600;
      text-transform: none;
      letter-spacing: 0;
      vertical-align: 1px;
    }
    .controls {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }
    label {
      display: grid;
      gap: 4px;
      font-size: 0.82rem;
      color: var(--muted);
    }
    select, input, button {
      height: 34px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 0 10px;
      font: inherit;
      color: var(--ink);
      background: #fff;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
    }
    button {
      cursor: pointer;
      background: var(--accent-soft);
      border-color: rgba(11, 125, 79, 0.25);
      font-weight: 600;
    }
    .meta {
      color: var(--muted);
      font-size: 0.86rem;
      margin-bottom: 10px;
    }
    .table-wrap {
      overflow: auto;
      max-height: 56vh;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: rgba(255, 255, 255, 0.9);
    }
    table {
      border-collapse: collapse;
      width: 100%;
      min-width: 680px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 8px 9px;
      text-align: left;
      vertical-align: top;
      font-size: 0.83rem;
      max-width: 320px;
      white-space: nowrap;
      text-overflow: ellipsis;
      overflow: hidden;
    }
    th {
      position: sticky;
      top: 0;
      background: #edf5f0;
      font-size: 0.76rem;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .list {
      border: 1px solid var(--line);
      border-radius: 10px;
      max-height: 56vh;
      overflow: auto;
      background: rgba(255, 255, 255, 0.9);
    }
    .item {
      border-bottom: 1px solid var(--line);
      padding: 10px;
    }
    .item:last-child { border-bottom: 0; }
    .item strong { display: block; margin-bottom: 4px; }
    .mono {
      font-family: "IBM Plex Mono", "Consolas", monospace;
      font-size: 0.78rem;
      color: #1c2d26;
      background: #f2f8f4;
      border: 1px solid #d7e8dc;
      border-radius: 7px;
      padding: 5px 7px;
      display: inline-block;
    }
    .error {
      border: 1px solid #e3ada3;
      color: #8e2414;
      background: #ffe9e5;
      border-radius: 8px;
      padding: 8px;
      font-size: 0.84rem;
      margin-top: 8px;
      display: none;
    }
    .chain-layout {
      display: grid;
      gap: 12px;
      grid-template-columns: 1fr;
    }
    .chain-layout > div {
      min-width: 0;
    }
    @media (min-width: 980px) {
      .chain-layout {
        grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
      }
    }
    .summary-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }
    .summary-card {
      border: 1px solid var(--line);
      border-radius: 10px;
      background: rgba(255,255,255,0.92);
      padding: 8px 10px;
    }
    .summary-card strong {
      display: block;
      font-size: 0.96rem;
    }
    .summary-card span {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .split {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
    }
    @media (min-width: 1200px) {
      .split {
        grid-template-columns: 1fr 1fr;
      }
    }
    .pre-wrap {
      border: 1px solid var(--line);
      border-radius: 10px;
      background: rgba(255,255,255,0.92);
      padding: 8px;
      overflow: auto;
      max-height: 40vh;
      font-family: "IBM Plex Mono", "Consolas", monospace;
      font-size: 0.76rem;
      white-space: pre-wrap;
      line-height: 1.35;
    }
    .qa-box {
      min-height: 110px;
      max-height: 22vh;
    }
    .instance-list {
      border: 1px solid var(--line);
      border-radius: 10px;
      max-height: 52vh;
      overflow: auto;
      background: rgba(255,255,255,0.92);
      min-width: 0;
    }
    .instance-row {
      border-bottom: 1px solid var(--line);
      padding: 8px;
      cursor: pointer;
      overflow: hidden;
    }
    .instance-row:last-child { border-bottom: 0; }
    .instance-row.active {
      background: #e9f7ef;
      outline: 1px solid rgba(11, 125, 79, 0.25);
    }
    .instance-row .top {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: start;
      gap: 8px;
      font-size: 0.76rem;
      color: var(--muted);
      margin-bottom: 4px;
      min-width: 0;
    }
    .instance-row .top span {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .instance-row .q {
      font-size: 0.83rem;
      color: var(--ink);
      white-space: normal;
      overflow-x: hidden;
      overflow-y: auto;
      overflow-wrap: anywhere;
      word-break: break-word;
      line-height: 1.3;
      max-height: 4.6em;
      scrollbar-gutter: stable;
    }
    .usage-list {
      border: 1px solid var(--line);
      border-radius: 10px;
      max-height: 30vh;
      overflow: auto;
      background: rgba(255,255,255,0.92);
      margin-top: 8px;
    }
    .usage-item {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      border-bottom: 1px solid var(--line);
      padding: 7px 9px;
      font-family: "IBM Plex Mono", "Consolas", monospace;
      font-size: 0.75rem;
    }
    .usage-item:last-child { border-bottom: 0; }
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="hero-head">
        <h1>Benchmark Explorer</h1>
      </div>
      <p>Explore the authoritative final-v3 questions, expected answers, and logic chains. Optional local database tools are available below when the generated SQL and Chroma stores have been supplied.</p>
    </section>

    <section class="panel">
      <h2>V3 Task and Chain Explorer</h2>
      <div class="meta">Portable release functionality · works directly from the distributed final-v3 task files</div>
      <div class="controls">
        <label>Source File
          <select id="chainSourceSelect"></select>
        </label>
        <label>Group
          <select id="chainGroupSelect">
            <option value="all">all</option>
          </select>
        </label>
        <label>Template
          <select id="chainTemplateSelect">
            <option value="all">all</option>
          </select>
        </label>
        <label>Has Question
          <select id="chainQuestionFilterSelect">
            <option value="all">all</option>
            <option value="yes">yes</option>
            <option value="no">no</option>
          </select>
        </label>
        <label>Has Variant
          <select id="chainVariantFilterSelect">
            <option value="all">all</option>
            <option value="yes">yes</option>
            <option value="no">no</option>
          </select>
        </label>
        <label>Page Size
          <input id="chainLimit" type="number" min="1" max="500" value="20" />
        </label>
      </div>
      <div class="actions">
        <button id="chainReloadBtn">Reload</button>
        <button id="chainPrevBtn">Prev</button>
        <button id="chainNextBtn">Next</button>
      </div>
      <div class="summary-grid" id="chainSummaryCards"></div>
      <div class="chain-layout">
        <div>
          <div class="meta" id="chainMeta">Loading chain instances...</div>
          <div class="instance-list" id="chainInstanceList"></div>
          <div class="error" id="chainError"></div>
        </div>
        <div>
          <div class="meta" id="chainDetailMeta">Select an instance</div>
          <div class="split">
            <div class="pre-wrap qa-box" id="chainQuestionBox"></div>
            <div class="pre-wrap qa-box" id="chainVariantBox"></div>
          </div>
          <div class="pre-wrap qa-box" id="chainAnswerBox" style="margin-top:8px;"></div>
          <div class="pre-wrap" id="chainInputsBox" style="margin-top:8px;"></div>
          <div class="pre-wrap" id="chainLogicBox" style="margin-top:8px;"></div>
          <div class="usage-list" id="chainUsageList"></div>
        </div>
      </div>
    </section>

    <section class="section-intro">
      <h2>Local database tools</h2>
      <p>These optional inspectors require user-supplied <code>data/benchmark.db</code> and/or <code>data/chroma/</code>. They inspect backing data and retrieval behavior; they do not run the benchmark experiments.</p>
    </section>

    <section class="grid">
      <section class="panel">
        <h2>SQL Tables <span class="requirement-badge">benchmark.db required</span></h2>
        <div class="controls">
          <label>Database
            <select id="dbSelect"></select>
          </label>
          <label>Table
            <select id="tableSelect"></select>
          </label>
          <label>Page Size
            <input id="sqlLimit" type="number" min="1" max="500" value="50" />
          </label>
        </div>
        <div class="actions">
          <button id="sqlReloadBtn">Reload</button>
          <button id="sqlPrevBtn">Prev</button>
          <button id="sqlNextBtn">Next</button>
        </div>
        <div class="meta" id="sqlMeta">Loading SQL metadata...</div>
        <div class="table-wrap">
          <table id="sqlTable">
            <thead></thead>
            <tbody></tbody>
          </table>
        </div>
        <div class="error" id="sqlError"></div>
      </section>

      <section class="panel">
        <h2>Chroma Collections <span class="requirement-badge">Chroma required</span></h2>
        <div class="controls">
          <label>Collection
            <select id="chromaCollectionSelect"></select>
          </label>
          <label>Page Size
            <input id="chromaLimit" type="number" min="1" max="500" value="20" />
          </label>
        </div>
        <div class="actions">
          <button id="chromaReloadBtn">Reload</button>
          <button id="chromaPrevBtn">Prev</button>
          <button id="chromaNextBtn">Next</button>
        </div>
        <div class="meta" id="chromaMeta">Loading collections...</div>
        <div class="list" id="chromaList"></div>
        <div class="error" id="chromaError"></div>
      </section>
    </section>

    <section class="panel">
      <h2>Retrieval Sandbox <span class="requirement-badge">database stores required</span></h2>
      <div class="controls">
        <label>Target
          <select id="retrievalTargetSelect"></select>
        </label>
        <label>Query
          <input id="retrievalQueryInput" type="text" placeholder="Enter query text to test retrieval..." />
        </label>
        <label>Category Code (optional, Chroma)
          <input id="retrievalCategoryInput" type="text" placeholder="electronics / home_kitchen / office_products" />
        </label>
        <label>Page Size
          <input id="retrievalLimit" type="number" min="1" max="50" value="10" />
        </label>
      </div>
      <div class="actions">
        <button id="retrievalSearchBtn">Search</button>
        <button id="retrievalPrevBtn">Prev</button>
        <button id="retrievalNextBtn">Next</button>
      </div>
      <div class="meta" id="retrievalMeta">Loading retrieval targets...</div>
      <div class="list" id="retrievalList"></div>
      <div class="error" id="retrievalError"></div>
    </section>
  </main>

  <script>
    const sqlState = { offset: 0, total: 0 };
    const chromaState = { offset: 0, total: 0 };
    const chainState = { offset: 0, total: 0, items: [], selectedId: null, summary: null };
    const retrievalState = { offset: 0, total: 0 };

    const dbSelect = document.getElementById("dbSelect");
    const tableSelect = document.getElementById("tableSelect");
    const sqlLimitInput = document.getElementById("sqlLimit");
    const sqlMeta = document.getElementById("sqlMeta");
    const sqlError = document.getElementById("sqlError");
    const sqlTableHead = document.querySelector("#sqlTable thead");
    const sqlTableBody = document.querySelector("#sqlTable tbody");

    const chromaSelect = document.getElementById("chromaCollectionSelect");
    const chromaLimitInput = document.getElementById("chromaLimit");
    const chromaMeta = document.getElementById("chromaMeta");
    const chromaList = document.getElementById("chromaList");
    const chromaError = document.getElementById("chromaError");

    const chainSourceSelect = document.getElementById("chainSourceSelect");
    const chainGroupSelect = document.getElementById("chainGroupSelect");
    const chainTemplateSelect = document.getElementById("chainTemplateSelect");
    const chainQuestionFilterSelect = document.getElementById("chainQuestionFilterSelect");
    const chainVariantFilterSelect = document.getElementById("chainVariantFilterSelect");
    const chainLimitInput = document.getElementById("chainLimit");
    const chainMeta = document.getElementById("chainMeta");
    const chainError = document.getElementById("chainError");
    const chainSummaryCards = document.getElementById("chainSummaryCards");
    const chainInstanceList = document.getElementById("chainInstanceList");
    const chainDetailMeta = document.getElementById("chainDetailMeta");
    const chainQuestionBox = document.getElementById("chainQuestionBox");
    const chainVariantBox = document.getElementById("chainVariantBox");
    const chainAnswerBox = document.getElementById("chainAnswerBox");
    const chainInputsBox = document.getElementById("chainInputsBox");
    const chainLogicBox = document.getElementById("chainLogicBox");
    const chainUsageList = document.getElementById("chainUsageList");
    const retrievalTargetSelect = document.getElementById("retrievalTargetSelect");
    const retrievalQueryInput = document.getElementById("retrievalQueryInput");
    const retrievalCategoryInput = document.getElementById("retrievalCategoryInput");
    const retrievalLimitInput = document.getElementById("retrievalLimit");
    const retrievalMeta = document.getElementById("retrievalMeta");
    const retrievalList = document.getElementById("retrievalList");
    const retrievalError = document.getElementById("retrievalError");

    function clampInt(value, fallback) {
      const n = Number.parseInt(value, 10);
      if (Number.isNaN(n)) return fallback;
      return Math.min(Math.max(n, 1), 500);
    }

    function showError(node, message) {
      if (!message) {
        node.style.display = "none";
        node.textContent = "";
        return;
      }
      node.style.display = "block";
      node.textContent = message;
    }

    function escapeHtml(value) {
      const raw = String(value === null || value === undefined ? "" : value);
      return raw
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
    }

    async function fetchJson(url, options = undefined) {
      const response = await fetch(url, options);
      const raw = await response.text();
      let payload = null;
      try {
        payload = raw ? JSON.parse(raw) : {};
      } catch (_error) {
        payload = null;
      }
      if (!response.ok) {
        const fallback = raw ? raw.slice(0, 180) : `Request failed: ${response.status}`;
        const msg = payload && payload.error ? payload.error : fallback;
        throw new Error(msg);
      }
      if (payload === null) {
        throw new Error(`Invalid JSON response from ${url}`);
      }
      return payload;
    }

    function setSelectOptions(selectNode, values, currentValue) {
      const previous = currentValue === null || currentValue === undefined ? selectNode.value : currentValue;
      selectNode.innerHTML = "";
      for (const value of values) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = value;
        selectNode.appendChild(opt);
      }
      if (values.includes(previous)) {
        selectNode.value = previous;
      } else if (values.length > 0) {
        selectNode.value = values[0];
      }
    }

    async function loadDatabases() {
      showError(sqlError, "");
      const payload = await fetchJson("/api/sql/databases");
      dbSelect.innerHTML = "";
      for (const db of payload.databases) {
        const opt = document.createElement("option");
        opt.value = db.id;
        opt.textContent = `${db.label}${db.available ? "" : " (missing)"}`;
        opt.disabled = !db.available;
        dbSelect.appendChild(opt);
      }
      if (!dbSelect.value) {
        sqlMeta.textContent = "No available SQL database found.";
        return;
      }
      await loadTables();
    }

    async function loadTables() {
      showError(sqlError, "");
      sqlState.offset = 0;
      const dbId = dbSelect.value;
      const payload = await fetchJson(`/api/sql/databases/${encodeURIComponent(dbId)}/tables`);
      tableSelect.innerHTML = "";
      for (const table of payload.tables) {
        const opt = document.createElement("option");
        opt.value = table.name;
        opt.textContent = `${table.name} (${table.row_count} rows)`;
        tableSelect.appendChild(opt);
      }
      if (!tableSelect.value) {
        sqlMeta.textContent = `Database ${dbId} has no tables.`;
        sqlTableHead.innerHTML = "";
        sqlTableBody.innerHTML = "";
        return;
      }
      await loadTableRows();
    }

    async function loadTableRows() {
      showError(sqlError, "");
      const dbId = dbSelect.value;
      const tableName = tableSelect.value;
      const limit = clampInt(sqlLimitInput.value, 50);
      sqlLimitInput.value = String(limit);

      const url = `/api/sql/databases/${encodeURIComponent(dbId)}/tables/${encodeURIComponent(tableName)}?limit=${limit}&offset=${sqlState.offset}`;
      const payload = await fetchJson(url);
      sqlState.total = payload.total_rows;

      sqlMeta.textContent = `${payload.database.label} :: ${payload.table} | showing ${payload.rows.length} rows | offset ${payload.offset} | total ${payload.total_rows}`;

      sqlTableHead.innerHTML = `<tr>${payload.columns.map((c) => `<th>${escapeHtml(c.name)}</th>`).join("")}</tr>`;
      sqlTableBody.innerHTML = payload.rows.map((row) => {
        const cells = payload.columns.map((c) => `<td title="${escapeHtml(row[c.name])}">${escapeHtml(row[c.name])}</td>`).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
    }

    async function loadCollections() {
      showError(chromaError, "");
      chromaState.offset = 0;
      const payload = await fetchJson("/api/chroma/collections");
      chromaSelect.innerHTML = "";
      for (const coll of payload.collections) {
        const opt = document.createElement("option");
        opt.value = coll.name;
        opt.textContent = `${coll.name} (${coll.count})`;
        chromaSelect.appendChild(opt);
      }
      if (!chromaSelect.value) {
        chromaMeta.textContent = "No Chroma collections found.";
        chromaList.innerHTML = "";
        return;
      }
      await loadCollectionDocs();
    }

    async function loadCollectionDocs() {
      showError(chromaError, "");
      const name = chromaSelect.value;
      const limit = clampInt(chromaLimitInput.value, 20);
      chromaLimitInput.value = String(limit);

      const url = `/api/chroma/collections/${encodeURIComponent(name)}?limit=${limit}&offset=${chromaState.offset}`;
      const payload = await fetchJson(url);
      chromaState.total = payload.total_docs;
      chromaMeta.textContent = `${payload.collection} | showing ${payload.items.length} docs | offset ${payload.offset} | total ${payload.total_docs}`;

      chromaList.innerHTML = payload.items.map((item) => {
        const metadata = escapeHtml(JSON.stringify(item.metadata || {}, null, 2));
        return `
          <div class="item">
            <strong>${escapeHtml(item.id)}</strong>
            <div>${escapeHtml(item.document || "")}</div>
            <div style="margin-top:6px;"><span class="mono">${metadata}</span></div>
          </div>
        `;
      }).join("");
    }

    async function loadRetrievalTargets() {
      showError(retrievalError, "");
      retrievalState.offset = 0;
      const payload = await fetchJson("/api/retrieval/targets");
      retrievalTargetSelect.innerHTML = "";
      for (const target of payload.targets || []) {
        const opt = document.createElement("option");
        opt.value = target.id;
        opt.textContent = `${target.label}${target.available ? "" : " (unavailable)"}`;
        opt.disabled = !target.available;
        retrievalTargetSelect.appendChild(opt);
      }
      if (!retrievalTargetSelect.value) {
        retrievalMeta.textContent = "No retrieval targets available.";
        retrievalList.innerHTML = "";
        return;
      }
      await loadRetrievalResults();
    }

    function renderRetrievalItems(items) {
      retrievalList.innerHTML = (items || []).map((item) => {
        const title = item && item.id ? String(item.id) : (item && item.review_id ? String(item.review_id) : "result");
        const snippet = item && item.document
          ? String(item.document)
          : (item && item.summary ? String(item.summary) : JSON.stringify(item || {}, null, 2));
        const metadata = escapeHtml(JSON.stringify(item && item.metadata ? item.metadata : item, null, 2));
        return `
          <div class="item">
            <strong>${escapeHtml(title)}</strong>
            <div>${escapeHtml(snippet)}</div>
            <div style="margin-top:6px;"><span class="mono">${metadata}</span></div>
          </div>
        `;
      }).join("");
      if ((items || []).length === 0) {
        retrievalList.innerHTML = `<div class="item"><strong>No matches</strong><div>Try another query or target.</div></div>`;
      }
    }

    async function loadRetrievalResults() {
      showError(retrievalError, "");
      const target = retrievalTargetSelect.value;
      const query = (retrievalQueryInput.value || "").trim();
      const categoryCode = (retrievalCategoryInput.value || "").trim();
      const limit = Math.min(clampInt(retrievalLimitInput.value, 10), 50);
      retrievalLimitInput.value = String(limit);

      const params = new URLSearchParams();
      params.set("target", target);
      params.set("limit", String(limit));
      params.set("offset", String(retrievalState.offset));
      if (query) {
        params.set("query", query);
      }
      if (categoryCode) {
        params.set("category_code", categoryCode);
      }

      const payload = await fetchJson(`/api/retrieval/search?${params.toString()}`);
      retrievalState.total = Number(payload.total_items || 0);
      retrievalMeta.textContent = `${payload.target_label || payload.target} | showing ${(payload.items || []).length} results | offset ${payload.offset} | total ${payload.total_items}`;
      renderRetrievalItems(payload.items || []);
    }

    function renderChainSummary(summary) {
      const templateCount = Object.keys(summary.template_counts || {}).length;
      const unusedSql = (summary.unused_sql_sources || []).length;
      chainSummaryCards.innerHTML = `
        <div class="summary-card"><span>Total</span><strong>${summary.total_instances}</strong></div>
        <div class="summary-card"><span>With Questions</span><strong>${summary.with_questions}</strong></div>
        <div class="summary-card"><span>With Variants</span><strong>${summary.with_question_variants || 0}</strong></div>
        <div class="summary-card"><span>No Questions</span><strong>${summary.without_questions}</strong></div>
        <div class="summary-card"><span>No Variants</span><strong>${summary.without_question_variants || 0}</strong></div>
        <div class="summary-card"><span>Templates</span><strong>${templateCount}</strong></div>
        <div class="summary-card"><span>Unused SQL Tables</span><strong>${unusedSql}</strong></div>
      `;

      const usage = summary.sql_source_coverage || [];
      chainUsageList.innerHTML = usage.map((row) => {
        const source = escapeHtml(row.source);
        const cnt = Number(row.instance_count || 0);
        const cls = cnt === 0 ? ' style="color:#8e2414;background:#ffe9e5;"' : "";
        return `<div class="usage-item"${cls}><span>${source}</span><span>${cnt}</span></div>`;
      }).join("");
      if (usage.length === 0) {
        chainUsageList.innerHTML = `<div class="usage-item"><span>No SQL coverage data</span><span>0</span></div>`;
      }
    }

    function renderChainDetail(item) {
      if (!item) {
        chainDetailMeta.textContent = "Select an instance";
        chainQuestionBox.textContent = "Question: (none)";
        chainVariantBox.textContent = "Conversational Variant: (none)";
        chainAnswerBox.textContent = "Final Answer: (none)";
        chainInputsBox.textContent = "Start Inputs: (none)";
        chainLogicBox.textContent = "Logic Chain: (none)";
        return;
      }

      chainDetailMeta.textContent = `${item.instance_id} | ${item.template_id} | hop=${item.hop_count} | category=${item.category_code || "n/a"}`;
      chainQuestionBox.textContent = `Question:\n${item.question || "(missing question)"}`;
      chainVariantBox.textContent = `Conversational Variant:\n${item.question_variant || "(missing variant)"}`;
      chainAnswerBox.textContent = `Final Answer:\n${JSON.stringify(item.final_answer || {}, null, 2)}`;
      chainInputsBox.textContent = `Start Inputs:\n${JSON.stringify(item.start_inputs || {}, null, 2)}\n\nTables Used:\n${JSON.stringify(item.tables_used || [], null, 2)}`;
      chainLogicBox.textContent = `Logic Chain:\n${JSON.stringify(item.logic_chain || [], null, 2)}`;
    }

    function renderChainItems(items) {
      chainInstanceList.innerHTML = items.map((item) => {
        const active = item.instance_id === chainState.selectedId ? " active" : "";
        const question = item.question || item.question_variant || "(missing question)";
        const category = item.category_code || "n/a";
        return `
          <div class="instance-row${active}" data-id="${escapeHtml(item.instance_id)}">
            <div class="top">
              <span>${escapeHtml(item.instance_id)}</span>
              <span>${escapeHtml(item.template_id)} | ${escapeHtml(category)}</span>
            </div>
            <div class="q">${escapeHtml(question)}</div>
          </div>
        `;
      }).join("");

      for (const node of chainInstanceList.querySelectorAll(".instance-row")) {
        node.addEventListener("click", () => {
          const id = node.getAttribute("data-id");
          chainState.selectedId = id;
          renderChainItems(chainState.items);
          const selected = chainState.items.find((row) => row.instance_id === id) || null;
          renderChainDetail(selected);
        });
      }
    }

    async function loadChainSources() {
      showError(chainError, "");
      const payload = await fetchJson("/api/tasks/chain/sources");
      const values = (payload.sources || []).map((row) => row.path);
      if (values.length === 0 && payload.default_source) {
        values.push(payload.default_source);
      }
      setSelectOptions(chainSourceSelect, values, payload.default_source || values[0]);
      await loadChainData(true);
    }

    async function loadChainData(resetOffset = false) {
      showError(chainError, "");
      if (resetOffset) {
        chainState.offset = 0;
      }
      const source = chainSourceSelect.value;
      const group = chainGroupSelect.value || "all";
      const templateId = chainTemplateSelect.value || "all";
      const hasQuestion = chainQuestionFilterSelect.value || "all";
      const hasVariant = chainVariantFilterSelect.value || "all";
      const limit = clampInt(chainLimitInput.value, 20);
      chainLimitInput.value = String(limit);

      const summaryUrl = `/api/tasks/chain/summary?source=${encodeURIComponent(source)}`;
      const itemsUrl = `/api/tasks/chain/items?source=${encodeURIComponent(source)}&group=${encodeURIComponent(group)}&template_id=${encodeURIComponent(templateId)}&has_question=${encodeURIComponent(hasQuestion)}&has_variant=${encodeURIComponent(hasVariant)}&limit=${limit}&offset=${chainState.offset}`;
      const [summaryPayload, itemsPayload] = await Promise.all([fetchJson(summaryUrl), fetchJson(itemsUrl)]);

      chainState.summary = summaryPayload;
      chainState.total = itemsPayload.total_items;
      chainState.items = itemsPayload.items || [];

      const availableFilters = itemsPayload.available_filters || {};
      const groupsRaw = availableFilters.groups || [];
      const templatesRaw = availableFilters.template_ids || [];
      const groupOptions = ["all"].concat(groupsRaw.filter((v) => v !== "all"));
      const templateOptions = ["all"].concat(templatesRaw.filter((v) => v !== "all"));
      setSelectOptions(chainGroupSelect, groupOptions, group);
      setSelectOptions(chainTemplateSelect, templateOptions, templateId);

      renderChainSummary(summaryPayload);
      chainMeta.textContent = `${itemsPayload.source_file} | showing ${chainState.items.length} rows | offset ${itemsPayload.offset} | total ${itemsPayload.total_items}`;

      if (chainState.items.length > 0) {
        if (!chainState.selectedId || !chainState.items.some((row) => row.instance_id === chainState.selectedId)) {
          chainState.selectedId = chainState.items[0].instance_id;
        }
      } else {
        chainState.selectedId = null;
      }
      renderChainItems(chainState.items);
      renderChainDetail(chainState.items.find((row) => row.instance_id === chainState.selectedId) || null);
    }

    async function safeLoad(loader, errorNode) {
      try {
        await loader();
      } catch (error) {
        showError(errorNode, error && error.message ? error.message : String(error));
      }
    }

    function reportFatalError(error) {
      const msg = error && error.message ? error.message : String(error);
      sqlMeta.textContent = "Frontend initialization failed.";
      chromaMeta.textContent = "Frontend initialization failed.";
      chainMeta.textContent = "Frontend initialization failed.";
      retrievalMeta.textContent = "Frontend initialization failed.";
      showError(sqlError, msg);
      showError(chromaError, msg);
      showError(chainError, msg);
      showError(retrievalError, msg);
    }

    async function bootstrap() {
      document.getElementById("sqlReloadBtn").addEventListener("click", loadTableRows);
      document.getElementById("sqlPrevBtn").addEventListener("click", async () => {
        const limit = clampInt(sqlLimitInput.value, 50);
        sqlState.offset = Math.max(sqlState.offset - limit, 0);
        await loadTableRows();
      });
      document.getElementById("sqlNextBtn").addEventListener("click", async () => {
        const limit = clampInt(sqlLimitInput.value, 50);
        sqlState.offset = Math.min(sqlState.offset + limit, sqlState.total);
        await loadTableRows();
      });
      dbSelect.addEventListener("change", loadTables);
      tableSelect.addEventListener("change", () => {
        sqlState.offset = 0;
        loadTableRows();
      });

      document.getElementById("chromaReloadBtn").addEventListener("click", loadCollectionDocs);
      document.getElementById("chromaPrevBtn").addEventListener("click", async () => {
        const limit = clampInt(chromaLimitInput.value, 20);
        chromaState.offset = Math.max(chromaState.offset - limit, 0);
        await loadCollectionDocs();
      });
      document.getElementById("chromaNextBtn").addEventListener("click", async () => {
        const limit = clampInt(chromaLimitInput.value, 20);
        chromaState.offset = Math.min(chromaState.offset + limit, chromaState.total);
        await loadCollectionDocs();
      });
      chromaSelect.addEventListener("change", () => {
        chromaState.offset = 0;
        loadCollectionDocs();
      });

      document.getElementById("chainReloadBtn").addEventListener("click", () => loadChainData(false));
      document.getElementById("chainPrevBtn").addEventListener("click", async () => {
        const limit = clampInt(chainLimitInput.value, 20);
        chainState.offset = Math.max(chainState.offset - limit, 0);
        await loadChainData(false);
      });
      document.getElementById("chainNextBtn").addEventListener("click", async () => {
        const limit = clampInt(chainLimitInput.value, 20);
        chainState.offset = Math.min(chainState.offset + limit, chainState.total);
        await loadChainData(false);
      });
      chainSourceSelect.addEventListener("change", () => loadChainData(true));
      chainGroupSelect.addEventListener("change", () => loadChainData(true));
      chainTemplateSelect.addEventListener("change", () => loadChainData(true));
      chainQuestionFilterSelect.addEventListener("change", () => loadChainData(true));
      chainVariantFilterSelect.addEventListener("change", () => loadChainData(true));

      document.getElementById("retrievalSearchBtn").addEventListener("click", async () => {
        retrievalState.offset = 0;
        await loadRetrievalResults();
      });
      document.getElementById("retrievalPrevBtn").addEventListener("click", async () => {
        const limit = Math.min(clampInt(retrievalLimitInput.value, 10), 50);
        retrievalState.offset = Math.max(retrievalState.offset - limit, 0);
        await loadRetrievalResults();
      });
      document.getElementById("retrievalNextBtn").addEventListener("click", async () => {
        const limit = Math.min(clampInt(retrievalLimitInput.value, 10), 50);
        retrievalState.offset = Math.min(retrievalState.offset + limit, retrievalState.total);
        await loadRetrievalResults();
      });
      retrievalTargetSelect.addEventListener("change", async () => {
        retrievalState.offset = 0;
        await loadRetrievalResults();
      });

      await Promise.all([
        safeLoad(loadDatabases, sqlError),
        safeLoad(loadCollections, chromaError),
        safeLoad(loadChainSources, chainError),
        safeLoad(loadRetrievalTargets, retrievalError),
      ]);
    }

    window.addEventListener("error", (evt) => {
      reportFatalError(evt && evt.error ? evt.error : evt.message);
    });

    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", () => {
        bootstrap().catch(reportFatalError);
      });
    } else {
      bootstrap().catch(reportFatalError);
    }
  </script>
</body>
</html>
"""


def _split_index_html_script(html: str) -> tuple[str, str]:
    open_tag = "<script>"
    close_tag = "</script>"
    start = html.rfind(open_tag)
    end = html.rfind(close_tag)
    if start < 0 or end < 0 or end < start:
        raise ValueError("INDEX_HTML is missing an inline <script> block")

    script = html[start + len(open_tag) : end].strip()
    html_no_script = (
        html[:start]
        + '  <script src="/boot.js"></script>\n'
        + html[end + len(close_tag) :]
    )
    return html_no_script, script


INDEX_HTML_NO_SCRIPT, APP_JS = _split_index_html_script(INDEX_HTML)

BOOT_JS = r"""
(function () {
  function report(message) {
    var msg = String(message || "unknown");
    var encoded = encodeURIComponent(msg.slice(0, 400));
    var img = new Image();
    img.src = "/api/web/client-error?message=" + encoded;
  }

  function setFatal(message) {
    var msg = String(message || "unknown frontend error");
    var metaIds = ["sqlMeta", "chromaMeta", "chainMeta", "retrievalMeta"];
    var errorIds = ["sqlError", "chromaError", "chainError", "retrievalError"];
    for (var i = 0; i < metaIds.length; i++) {
      var metaNode = document.getElementById(metaIds[i]);
      if (metaNode) {
        metaNode.textContent = "Frontend initialization failed.";
      }
    }
    for (var j = 0; j < errorIds.length; j++) {
      var errorNode = document.getElementById(errorIds[j]);
      if (errorNode) {
        errorNode.style.display = "block";
        errorNode.textContent = msg;
      }
    }
    report(msg);
  }

  window.onerror = function (message, source, lineno, colno) {
    var detail = String(message || "script error");
    if (source) {
      detail += " @" + source + ":" + String(lineno || 0) + ":" + String(colno || 0);
    }
    setFatal(detail);
    return false;
  };

  var script = document.createElement("script");
  script.src = "/app.js?v=" + String(Date.now());
  script.async = false;
  script.onerror = function () {
    setFatal("Failed to load /app.js");
  };
  (document.body || document.head || document.documentElement).appendChild(script);
})();
""".strip()


@dataclass(frozen=True)
class SqlDatabaseTarget:
    id: str
    label: str
    url: str
    path: Path | None = None


def _sqlite_path_from_url(url: str) -> Path | None:
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return None
    return Path(url[len(prefix) :]).resolve()


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _build_targets(config: dict[str, Any], base_dir: Path) -> list[SqlDatabaseTarget]:
    primary_url = get_sql_url(config, base_dir)
    primary_path = _sqlite_path_from_url(primary_url)
    targets = [
        SqlDatabaseTarget(
            id="benchmark",
            label="Benchmark SQL",
            url=primary_url,
            path=primary_path,
        )
    ]

    chroma_dir = resolve_path(config.get("chroma", {}).get("persist_dir", "data/chroma"), base_dir)
    chroma_sqlite = (chroma_dir / "chroma.sqlite3").resolve()
    chroma_url = f"sqlite:///{chroma_sqlite.as_posix()}"

    if primary_url != chroma_url:
        targets.append(
            SqlDatabaseTarget(
                id="chroma_meta",
                label="Chroma SQLite Metadata",
                url=chroma_url,
                path=chroma_sqlite,
            )
        )
    return targets


def _parse_positive_int(raw: str | None, *, default: int, maximum: int = MAX_LIMIT) -> int:
    if raw is None:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError("must be >= 1")
    return min(value, maximum)


def _parse_nonnegative_int(raw: str | None, *, default: int, maximum: int) -> int:
    if raw is None:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError("must be >= 0")
    return min(value, maximum)


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
            else:
                raise ValueError(f"Invalid JSON object at {path}:{line_number}")
    return rows


def _is_under(root: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _is_chain_pilot_file(path: Path) -> bool:
    return "pilot" in path.stem.lower()


def _list_chain_source_files(tasks_dir: Path) -> list[Path]:
    if not tasks_dir.exists():
        return []

    return sorted(
        path
        for path in tasks_dir.rglob("*_v3.jsonl")
        if path.is_file() and not _is_chain_pilot_file(path)
    )


def create_app(
    *,
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> Flask:
    root = Path(base_dir or ".").resolve()
    app_config = config if config is not None else load_config(config_path=config_path, base_dir=root)

    app = Flask(__name__)
    targets = _build_targets(config=app_config, base_dir=root)
    engines: dict[str, Engine] = {}
    target_map = {target.id: target for target in targets}
    chroma_dir = resolve_path(app_config.get("chroma", {}).get("persist_dir", "data/chroma"), root)
    chroma_prefix = str(app_config.get("chroma", {}).get("collection_prefix", ""))
    tasks_dir = (root / "data" / "tasks").resolve()
    retrieval_targets = {
        "chroma_long_reviews": {
            "label": "Chroma Long Reviews (Semantic)",
            "backend": "chroma",
            "collection": f"{chroma_prefix}long_reviews",
        },
        "chroma_product_descriptions": {
            "label": "Chroma Product Descriptions (Semantic)",
            "backend": "chroma",
            "collection": f"{chroma_prefix}product_descriptions",
        },
        "sql_reviews_office_products": {
            "label": "SQL Reviews Office Products (Keyword)",
            "backend": "sql",
            "table": "reviews_office_products",
        },
    }
    def get_target(database_id: str) -> SqlDatabaseTarget | None:
        return target_map.get(database_id)

    def get_engine(target: SqlDatabaseTarget) -> Engine:
        cached = engines.get(target.id)
        if cached is not None:
            return cached
        engine = create_engine(target.url, future=True)
        engines[target.id] = engine
        return engine

    def default_chain_source_path() -> Path:
        candidates = _list_chain_source_files(tasks_dir)
        for preferred in (tasks_dir / "in_domain" / "sql_chains_v3.jsonl",):
            if preferred in candidates:
                return preferred
        if candidates:
            return candidates[0]
        return tasks_dir / "in_domain" / "sql_chains_v3.jsonl"

    def resolve_chain_source_path(source_raw: str | None) -> Path:
        if source_raw and str(source_raw).strip():
            candidate = (root / str(source_raw)).resolve()
            if not _is_under(tasks_dir, candidate):
                raise ValueError("source must be under data/tasks")
            return candidate
        return default_chain_source_path()

    def display_rel_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
        except ValueError:
            return str(path.resolve())

    @app.get("/")
    def index():
        return render_template_string(INDEX_HTML_NO_SCRIPT)

    @app.get("/app.js")
    def app_js():
        return Response(
            APP_JS,
            mimetype="application/javascript",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/boot.js")
    def boot_js():
        return Response(
            BOOT_JS,
            mimetype="application/javascript",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/web/client-error")
    def client_error():
        message = str(request.args.get("message", "unknown client error"))
        print(f"[web-client-error] {message}")
        return ("", 204)

    @app.get("/api/sql/databases")
    def list_sql_databases():
        payload: list[dict[str, Any]] = []
        for target in targets:
            available = True
            if target.path is not None and not target.path.exists():
                available = False

            row: dict[str, Any] = {
                "id": target.id,
                "label": target.label,
                "url": target.url,
                "path": str(target.path) if target.path else None,
                "available": available,
            }

            if available:
                try:
                    table_names = sorted(inspect(get_engine(target)).get_table_names())
                    row["table_count"] = len(table_names)
                except SQLAlchemyError as exc:
                    row["available"] = False
                    row["error"] = str(exc)
            payload.append(row)

        return jsonify({"databases": payload})

    @app.get("/api/sql/databases/<database_id>/tables")
    def list_tables(database_id: str):
        target = get_target(database_id)
        if target is None:
            return _error(f"Unknown database id: {database_id}", 404)
        if target.path is not None and not target.path.exists():
            return _error(f"Database file not found: {target.path}", 404)

        try:
            engine = get_engine(target)
            inspector = inspect(engine)
            table_names = sorted(inspector.get_table_names())
            tables: list[dict[str, Any]] = []
            with engine.connect() as connection:
                for table_name in table_names:
                    quoted = _quote_identifier(table_name)
                    count = int(connection.exec_driver_sql(f"SELECT COUNT(*) FROM {quoted}").scalar_one())
                    column_names = [column["name"] for column in inspector.get_columns(table_name)]
                    tables.append(
                        {
                            "name": table_name,
                            "row_count": count,
                            "columns": column_names,
                        }
                    )
        except SQLAlchemyError as exc:
            return _error(str(exc), 500)

        return jsonify({"database": {"id": target.id, "label": target.label}, "tables": tables})

    @app.get("/api/sql/databases/<database_id>/tables/<table_name>")
    def inspect_table(database_id: str, table_name: str):
        target = get_target(database_id)
        if target is None:
            return _error(f"Unknown database id: {database_id}", 404)
        if target.path is not None and not target.path.exists():
            return _error(f"Database file not found: {target.path}", 404)

        try:
            limit = _parse_positive_int(request.args.get("limit"), default=DEFAULT_LIMIT)
            offset = _parse_nonnegative_int(request.args.get("offset"), default=0, maximum=10_000_000)
        except ValueError:
            return _error("Query params limit must be >= 1 and offset must be >= 0.", 400)

        try:
            engine = get_engine(target)
            inspector = inspect(engine)
            table_names = set(inspector.get_table_names())
            if table_name not in table_names:
                return _error(f"Unknown table: {table_name}", 404)

            quoted = _quote_identifier(table_name)
            columns = inspector.get_columns(table_name)
            with engine.connect() as connection:
                total_rows = int(connection.exec_driver_sql(f"SELECT COUNT(*) FROM {quoted}").scalar_one())
                result = connection.exec_driver_sql(
                    f"SELECT * FROM {quoted} LIMIT :limit OFFSET :offset",
                    {"limit": limit, "offset": offset},
                )
                column_names = list(result.keys())
                rows: list[dict[str, Any]] = []
                for result_row in result:
                    rows.append(
                        {
                            column_names[idx]: _json_safe(value)
                            for idx, value in enumerate(result_row)
                        }
                    )
        except SQLAlchemyError as exc:
            return _error(str(exc), 500)

        return jsonify(
            {
                "database": {"id": target.id, "label": target.label},
                "table": table_name,
                "columns": [
                    {
                        "name": column["name"],
                        "type": str(column.get("type", "")),
                        "nullable": bool(column.get("nullable", True)),
                    }
                    for column in columns
                ],
                "rows": rows,
                "offset": offset,
                "limit": limit,
                "total_rows": total_rows,
            }
        )

    @app.get("/api/chroma/collections")
    def list_chroma_collections():
        if not chroma_dir.exists():
            return _error(f"Chroma persist directory not found: {chroma_dir}", 404)
        try:
            client = create_persistent_client(chroma_dir)
            collections: list[dict[str, Any]] = []
            for item in client.list_collections():
                name = item if isinstance(item, str) else str(item.name)
                collection = client.get_collection(name=name)
                collections.append({"name": name, "count": int(collection.count())})
        except Exception as exc:
            return _error(str(exc), 500)

        collections.sort(key=lambda row: row["name"])
        return jsonify({"collections": collections})

    @app.get("/api/chroma/collections/<path:collection_name>")
    def inspect_chroma_collection(collection_name: str):
        if not chroma_dir.exists():
            return _error(f"Chroma persist directory not found: {chroma_dir}", 404)

        try:
            limit = _parse_positive_int(request.args.get("limit"), default=20)
            offset = _parse_nonnegative_int(request.args.get("offset"), default=0, maximum=10_000_000)
        except ValueError:
            return _error("Query params limit must be >= 1 and offset must be >= 0.", 400)

        try:
            client = create_persistent_client(chroma_dir)
            collection = client.get_collection(name=collection_name)
            payload = collection.get(
                limit=limit,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = payload.get("ids") or []
            documents = payload.get("documents") or []
            metadatas = payload.get("metadatas") or []
            total_docs = int(collection.count())

            items: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(ids):
                doc = documents[idx] if idx < len(documents) else None
                metadata = metadatas[idx] if idx < len(metadatas) else {}
                items.append(
                    {
                        "id": str(doc_id),
                        "document": _json_safe(doc),
                        "metadata": _json_safe(metadata),
                    }
                )
        except Exception as exc:
            return _error(str(exc), 500)

        return jsonify(
            {
                "collection": collection_name,
                "offset": offset,
                "limit": limit,
                "total_docs": total_docs,
                "items": items,
            }
        )

    @app.get("/api/retrieval/targets")
    def retrieval_targets_endpoint():
        targets_payload: list[dict[str, Any]] = []

        chroma_collections: set[str] = set()
        chroma_client = None
        chroma_error: str | None = None
        if chroma_dir.exists():
            try:
                chroma_client = create_persistent_client(chroma_dir)
                for item in chroma_client.list_collections():
                    name = item if isinstance(item, str) else str(item.name)
                    chroma_collections.add(name)
            except Exception as exc:
                chroma_error = str(exc)
        else:
            chroma_error = f"Chroma persist directory not found: {chroma_dir}"

        benchmark_tables: set[str] = set()
        benchmark_error: str | None = None
        benchmark_target = target_map.get("benchmark")
        if benchmark_target is not None and (benchmark_target.path is None or benchmark_target.path.exists()):
            try:
                benchmark_tables = set(inspect(get_engine(benchmark_target)).get_table_names())
            except SQLAlchemyError as exc:
                benchmark_error = str(exc)

        for target_id, meta in retrieval_targets.items():
            backend = str(meta.get("backend"))
            available = False
            row_count: int | None = None
            error_text: str | None = None
            source_name: str | None = None

            if backend == "chroma":
                source_name = str(meta.get("collection"))
                if chroma_client is None:
                    available = False
                    error_text = chroma_error
                elif source_name in chroma_collections:
                    available = True
                    try:
                        row_count = int(chroma_client.get_collection(name=source_name).count())
                    except Exception as exc:
                        available = False
                        error_text = str(exc)
                else:
                    error_text = f"Collection not found: {source_name}"
            else:
                source_name = str(meta.get("table"))
                if source_name in benchmark_tables:
                    available = True
                    try:
                        with get_engine(benchmark_target).connect() as connection:  # type: ignore[arg-type]
                            row_count = int(
                                connection.exec_driver_sql(
                                    f"SELECT COUNT(*) FROM {_quote_identifier(source_name)}"
                                ).scalar_one()
                            )
                    except SQLAlchemyError as exc:
                        available = False
                        error_text = str(exc)
                else:
                    error_text = benchmark_error or f"Table not found: {source_name}"

            targets_payload.append(
                {
                    "id": target_id,
                    "label": meta.get("label"),
                    "backend": backend,
                    "source": source_name,
                    "available": available,
                    "row_count": row_count,
                    "error": error_text,
                }
            )

        default_target = next((row["id"] for row in targets_payload if row.get("available")), None)
        if default_target is None and targets_payload:
            default_target = str(targets_payload[0].get("id"))
        return jsonify(
            {
                "targets": targets_payload,
                "default_target": default_target,
            }
        )

    @app.get("/api/retrieval/search")
    def retrieval_search_endpoint():
        target_id = str(request.args.get("target") or "").strip()
        query = str(request.args.get("query") or "").strip()
        category_code = str(request.args.get("category_code") or "").strip()

        if target_id not in retrieval_targets:
            return _error(f"Unknown retrieval target: {target_id}", 404)
        if not query:
            return _error("query is required.", 400)

        try:
            limit = _parse_positive_int(
                request.args.get("limit"),
                default=RETRIEVAL_DEFAULT_LIMIT,
                maximum=RETRIEVAL_MAX_LIMIT,
            )
            offset = _parse_nonnegative_int(request.args.get("offset"), default=0, maximum=10_000)
        except ValueError:
            return _error("Query params limit must be >= 1 and offset must be >= 0.", 400)

        meta = retrieval_targets[target_id]
        backend = str(meta.get("backend"))

        if backend == "chroma":
            if not chroma_dir.exists():
                return _error(f"Chroma persist directory not found: {chroma_dir}", 404)
            if query_embedder is None:
                return _error(
                    f"Semantic query embedder is unavailable: {query_embedder_error or 'unknown error'}",
                    500,
                )

            collection_name = str(meta.get("collection"))
            where = {"category_code": category_code} if category_code else None
            try:
                client = create_persistent_client(chroma_dir)
                collection = client.get_collection(name=collection_name)
                total_docs = int(collection.count())
                n_results = min(max(offset + limit, limit), 500)
                query_vector = query_embedder.embed_documents([query])[0]
                payload = collection.query(
                    query_embeddings=[query_vector],
                    n_results=n_results,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )

                ids_matrix = payload.get("ids") or []
                docs_matrix = payload.get("documents") or []
                metadata_matrix = payload.get("metadatas") or []
                distance_matrix = payload.get("distances") or []

                ids = ids_matrix[0] if ids_matrix else []
                docs = docs_matrix[0] if docs_matrix else []
                metadatas = metadata_matrix[0] if metadata_matrix else []
                distances = distance_matrix[0] if distance_matrix else []
                start = min(offset, len(ids))
                end = min(start + limit, len(ids))
                page_items: list[dict[str, Any]] = []
                for idx in range(start, end):
                    page_items.append(
                        {
                            "rank": idx + 1,
                            "id": str(ids[idx]),
                            "document": _json_safe(docs[idx] if idx < len(docs) else None),
                            "metadata": _json_safe(metadatas[idx] if idx < len(metadatas) else {}),
                            "distance": _json_safe(distances[idx] if idx < len(distances) else None),
                        }
                    )

                maybe_more = len(ids) >= (offset + limit)
                estimated_total = max(offset + len(page_items), offset + limit + 1 if maybe_more else 0)
                return jsonify(
                    {
                        "target": target_id,
                        "target_label": meta.get("label"),
                        "backend": backend,
                        "source": collection_name,
                        "query": query,
                        "category_code": category_code or None,
                        "offset": offset,
                        "limit": limit,
                        "total_items": estimated_total,
                        "collection_total_docs": total_docs,
                        "items": page_items,
                    }
                )
            except Exception as exc:
                return _error(str(exc), 500)

        table_name = str(meta.get("table"))
        benchmark_target = target_map.get("benchmark")
        if benchmark_target is None:
            return _error("Benchmark SQL target not available.", 500)
        if benchmark_target.path is not None and not benchmark_target.path.exists():
            return _error(f"Benchmark database file not found: {benchmark_target.path}", 404)

        pattern = f"%{query.lower()}%"
        sql = (
            f"SELECT review_id, product_id, user_id, rating, summary, created_at "
            f"FROM {_quote_identifier(table_name)} "
            "WHERE LOWER(COALESCE(summary, '')) LIKE :pattern "
            "OR LOWER(review_id) LIKE :pattern "
            "OR LOWER(product_id) LIKE :pattern "
            "OR LOWER(user_id) LIKE :pattern "
            "ORDER BY created_at DESC "
            "LIMIT :limit OFFSET :offset"
        )
        count_sql = (
            f"SELECT COUNT(*) FROM {_quote_identifier(table_name)} "
            "WHERE LOWER(COALESCE(summary, '')) LIKE :pattern "
            "OR LOWER(review_id) LIKE :pattern "
            "OR LOWER(product_id) LIKE :pattern "
            "OR LOWER(user_id) LIKE :pattern"
        )

        try:
            engine = get_engine(benchmark_target)
            inspector = inspect(engine)
            if table_name not in set(inspector.get_table_names()):
                return _error(f"Unknown SQL table: {table_name}", 404)
            with engine.connect() as connection:
                total_rows = int(
                    connection.exec_driver_sql(
                        count_sql,
                        {"pattern": pattern},
                    ).scalar_one()
                )
                result = connection.exec_driver_sql(
                    sql,
                    {"pattern": pattern, "limit": limit, "offset": offset},
                )
                rows = [dict(zip(result.keys(), [_json_safe(value) for value in row])) for row in result]
        except SQLAlchemyError as exc:
            return _error(str(exc), 500)

        return jsonify(
            {
                "target": target_id,
                "target_label": meta.get("label"),
                "backend": backend,
                "source": table_name,
                "query": query,
                "offset": offset,
                "limit": limit,
                "total_items": total_rows,
                "items": rows,
            }
        )

    @app.get("/api/tasks/chain/sources")
    def list_chain_sources():
        files: list[dict[str, Any]] = []
        for path in _list_chain_source_files(tasks_dir):
            files.append(
                {
                    "path": display_rel_path(path),
                    "name": path.name,
                    "size_bytes": int(path.stat().st_size),
                }
            )

        default_path = default_chain_source_path()
        return jsonify(
            {
                "sources": files,
                "default_source": display_rel_path(default_path),
            }
        )

    @app.get("/api/tasks/chain/summary")
    def chain_summary():
        source_raw = request.args.get("source")
        try:
            source_path = resolve_chain_source_path(source_raw)
        except ValueError as exc:
            return _error(str(exc), 400)

        if not source_path.exists():
            return _error(f"Chain instances file not found: {display_rel_path(source_path)}", 404)

        try:
            rows = _read_jsonl_rows(source_path)
        except (ValueError, json.JSONDecodeError) as exc:
            return _error(str(exc), 400)

        group_counts: dict[str, int] = {}
        hop_counts: dict[str, int] = {}
        template_counts: dict[str, int] = {}
        datasource_instance_counts: dict[str, int] = {}
        datasource_step_counts: dict[str, int] = {}
        with_questions = 0
        with_variants = 0
        with_errors = 0
        with_variant_errors = 0

        for row in rows:
            group = str(row.get("group") or "unknown")
            group_counts[group] = group_counts.get(group, 0) + 1

            hop = str(row.get("hop_count") if row.get("hop_count") is not None else "unknown")
            hop_counts[hop] = hop_counts.get(hop, 0) + 1

            template = str(row.get("template_id") or "unknown")
            template_counts[template] = template_counts.get(template, 0) + 1

            question = row.get("question")
            if isinstance(question, str) and question.strip():
                with_questions += 1
            question_variant = row.get("question_variant")
            if isinstance(question_variant, str) and question_variant.strip():
                with_variants += 1
            if row.get("question_generation_error"):
                with_errors += 1
            if row.get("question_variant_generation_error"):
                with_variant_errors += 1

            tables_used = row.get("tables_used")
            if isinstance(tables_used, list):
                dedup_tables = {str(item) for item in tables_used if item}
                for table_name in dedup_tables:
                    datasource_instance_counts[table_name] = datasource_instance_counts.get(table_name, 0) + 1

            logic_chain = row.get("logic_chain")
            if isinstance(logic_chain, list):
                for step in logic_chain:
                    if not isinstance(step, dict):
                        continue
                    table_name = step.get("table")
                    if not table_name:
                        continue
                    table_key = str(table_name)
                    datasource_step_counts[table_key] = datasource_step_counts.get(table_key, 0) + 1

        sql_tables: list[str] = []
        benchmark_target = target_map.get("benchmark")
        if benchmark_target is not None and (benchmark_target.path is None or benchmark_target.path.exists()):
            try:
                sql_tables = sorted(inspect(get_engine(benchmark_target)).get_table_names())
            except SQLAlchemyError:
                sql_tables = []

        sql_coverage: list[dict[str, Any]] = []
        for table_name in sql_tables:
            sql_coverage.append(
                {
                    "source": table_name,
                    "instance_count": datasource_instance_counts.get(table_name, 0),
                    "step_count": datasource_step_counts.get(table_name, 0),
                }
            )

        all_sources = sorted(set(datasource_instance_counts) | set(datasource_step_counts))
        non_sql_sources = [
            {
                "source": source_name,
                "instance_count": datasource_instance_counts.get(source_name, 0),
                "step_count": datasource_step_counts.get(source_name, 0),
            }
            for source_name in all_sources
            if source_name not in set(sql_tables)
        ]

        unused_sql_sources = [
            row["source"]
            for row in sql_coverage
            if int(row["instance_count"]) == 0 and int(row["step_count"]) == 0
        ]

        return jsonify(
            {
                "source_file": display_rel_path(source_path),
                "total_instances": len(rows),
                "with_questions": with_questions,
                "without_questions": len(rows) - with_questions,
                "with_question_variants": with_variants,
                "without_question_variants": len(rows) - with_variants,
                "with_question_generation_errors": with_errors,
                "with_question_variant_generation_errors": with_variant_errors,
                "group_counts": group_counts,
                "hop_counts": hop_counts,
                "template_counts": dict(sorted(template_counts.items())),
                "datasource_usage": [
                    {
                        "source": source_name,
                        "instance_count": datasource_instance_counts.get(source_name, 0),
                        "step_count": datasource_step_counts.get(source_name, 0),
                    }
                    for source_name in all_sources
                ],
                "sql_source_coverage": sql_coverage,
                "unused_sql_sources": unused_sql_sources,
                "non_sql_sources": non_sql_sources,
            }
        )

    @app.get("/api/tasks/chain/items")
    def chain_items():
        source_raw = request.args.get("source")
        group_filter = (request.args.get("group") or "all").strip()
        template_filter = (request.args.get("template_id") or "all").strip()
        question_filter = (request.args.get("has_question") or "all").strip().lower()
        variant_filter = (request.args.get("has_variant") or "all").strip().lower()

        try:
            limit = _parse_positive_int(request.args.get("limit"), default=20)
            offset = _parse_nonnegative_int(request.args.get("offset"), default=0, maximum=10_000_000)
            source_path = resolve_chain_source_path(source_raw)
        except ValueError as exc:
            return _error(str(exc), 400)

        if not source_path.exists():
            return _error(f"Chain instances file not found: {display_rel_path(source_path)}", 404)

        try:
            rows = _read_jsonl_rows(source_path)
        except (ValueError, json.JSONDecodeError) as exc:
            return _error(str(exc), 400)

        groups = sorted({str(row.get("group") or "unknown") for row in rows})
        templates = sorted({str(row.get("template_id") or "unknown") for row in rows})

        filtered: list[dict[str, Any]] = []
        for row in rows:
            row_group = str(row.get("group") or "unknown")
            row_template = str(row.get("template_id") or "unknown")
            has_question = isinstance(row.get("question"), str) and bool(str(row.get("question")).strip())
            has_variant = isinstance(row.get("question_variant"), str) and bool(str(row.get("question_variant")).strip())

            if group_filter != "all" and row_group != group_filter:
                continue
            if template_filter != "all" and row_template != template_filter:
                continue
            if question_filter == "yes" and not has_question:
                continue
            if question_filter == "no" and has_question:
                continue
            if variant_filter == "yes" and not has_variant:
                continue
            if variant_filter == "no" and has_variant:
                continue
            filtered.append(row)

        total_items = len(filtered)
        items = filtered[offset : offset + limit]

        return jsonify(
            {
                "source_file": display_rel_path(source_path),
                "offset": offset,
                "limit": limit,
                "total_items": total_items,
                "items": items,
                "available_filters": {
                    "groups": groups,
                    "template_ids": templates,
                },
            }
        )

    return app


def main() -> int:
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
