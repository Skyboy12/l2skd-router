"use strict";

(function () {
  const state = {
    tab: "overview",
    status: null,
    metrics: null,
    refreshTimer: null,
    lastSecretKey: "",
  };

  const TAB_TITLES = {
    overview: "Overview",
    routing: "Routing & Load Balancing",
    keys: "Gemini Upstream Keys",
    quotas: "Quota Meters",
    "client-keys": "Client API Keys",
    logs: "Request Logs",
    playground: "Streaming Playground",
    security: "Security & Audit",
  };

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "className") {
          node.className = v;
        } else if (k === "textContent") {
          node.textContent = v;
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function toast(msg, kind) {
    const box = document.getElementById("toasts");
    const t = el("div", { className: "toast " + (kind || ""), textContent: msg });
    box.appendChild(t);
    setTimeout(() => t.remove(), 3800);
  }

  function fmtTime(ts) {
    if (!ts) return "--";
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function fmtDateTime(ts) {
    if (!ts) return "--";
    const d = new Date(ts * 1000);
    return d.toLocaleString([], { hour12: false, month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  }

  function fmtCountdown(targetTs) {
    if (!targetTs) return "--";
    const diff = Math.max(0, Math.floor(targetTs - Date.now() / 1000));
    const h = Math.floor(diff / 3600);
    const m = Math.floor((diff % 3600) / 60);
    return h + "h " + m + "m";
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString();
  }

  async function api(url, opts) {
    const resp = await fetch(url, Object.assign({ credentials: "same-origin" }, opts || {}));
    if (resp.status === 401) {
      window.location.href = "/login";
      throw new Error("Unauthorized");
    }
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_e) {
      data = { raw: text };
    }
    if (!resp.ok) {
      const msg = (data && (data.error || (data.detail && data.detail.error))) || ("HTTP " + resp.status);
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  function switchTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".nav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tab);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("hidden", p.id !== "tab-" + tab);
    });
    document.getElementById("page-title").textContent = TAB_TITLES[tab] || tab;
    refreshCurrentTab();
  }

  function renderHourlyChart(hourly) {
    const box = document.getElementById("hourly-chart");
    clear(box);
    if (!hourly || !hourly.length) {
      box.appendChild(el("div", { className: "empty-state", textContent: "No traffic recorded in the last 24h." }));
      return;
    }
    const maxVal = Math.max(1, ...hourly.map((b) => b.requests));
    const ns = "http://www.w3.org/2000/svg";
    const width = 760;
    const height = 180;
    const padL = 32;
    const padB = 26;
    const plotW = width - padL - 12;
    const plotH = height - padB - 14;
    const barW = Math.max(6, Math.floor(plotW / hourly.length) - 4);

    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("class", "chart-svg");

    // Baseline
    const base = document.createElementNS(ns, "line");
    base.setAttribute("x1", String(padL));
    base.setAttribute("x2", String(width - 8));
    base.setAttribute("y1", String(height - padB));
    base.setAttribute("y2", String(height - padB));
    base.setAttribute("stroke", "#242d3d");
    svg.appendChild(base);

    hourly.forEach((b, idx) => {
      const x = padL + idx * (plotW / hourly.length) + 2;
      const okCount = Math.max(0, b.requests - b.errors);
      const okH = (okCount / maxVal) * plotH;
      const errH = (b.errors / maxVal) * plotH;

      const rectOk = document.createElementNS(ns, "rect");
      rectOk.setAttribute("x", String(x));
      rectOk.setAttribute("y", String(height - padB - okH));
      rectOk.setAttribute("width", String(barW));
      rectOk.setAttribute("height", String(okH));
      rectOk.setAttribute("rx", "2");
      rectOk.setAttribute("fill", "#0ea5e9");
      const title = document.createElementNS(ns, "title");
      const hr = new Date(b.hour_ts * 1000).getHours();
      title.textContent = hr + ":00 — " + b.requests + " req (" + b.errors + " err), " + fmtNum(b.tokens) + " tok";
      rectOk.appendChild(title);
      svg.appendChild(rectOk);

      if (errH > 0) {
        const rectErr = document.createElementNS(ns, "rect");
        rectErr.setAttribute("x", String(x));
        rectErr.setAttribute("y", String(height - padB - okH - errH));
        rectErr.setAttribute("width", String(barW));
        rectErr.setAttribute("height", String(errH));
        rectErr.setAttribute("rx", "2");
        rectErr.setAttribute("fill", "#ef4444");
        svg.appendChild(rectErr);
      }

      if (idx % 4 === 0 || idx === hourly.length - 1) {
        const lbl = document.createElementNS(ns, "text");
        lbl.setAttribute("x", String(x + barW / 2));
        lbl.setAttribute("y", String(height - 8));
        lbl.setAttribute("text-anchor", "middle");
        lbl.setAttribute("fill", "#66758f");
        lbl.setAttribute("font-size", "10");
        lbl.textContent = String(hr).padStart(2, "0") + "h";
        svg.appendChild(lbl);
      }
    });

    const maxLbl = document.createElementNS(ns, "text");
    maxLbl.setAttribute("x", "4");
    maxLbl.setAttribute("y", "16");
    maxLbl.setAttribute("fill", "#66758f");
    maxLbl.setAttribute("font-size", "10");
    maxLbl.textContent = String(maxVal);
    svg.appendChild(maxLbl);

    box.appendChild(svg);
  }

  function renderBars(containerId, obj, fillClass) {
    const box = document.getElementById(containerId);
    clear(box);
    const entries = Object.entries(obj || {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
    if (!entries.length) {
      box.appendChild(el("div", { className: "empty-state", textContent: "No data yet." }));
      return;
    }
    const maxVal = Math.max(1, entries[0][1]);
    entries.forEach(([name, count]) => {
      const pct = Math.max(2, Math.round((count / maxVal) * 100));
      const fill = el("div", { className: "bar-fill " + (fillClass || "") });
      fill.style.width = pct + "%";
      box.appendChild(
        el("div", { className: "bar-item" },
          el("div", { className: "bar-name", textContent: name }),
          el("div", { className: "bar-track" }, fill),
          el("div", { className: "bar-val", textContent: fmtNum(count) })
        )
      );
    });
  }

  function renderOverview() {
    const s = state.status;
    const m = state.metrics;
    if (!s || !m) return;
    document.getElementById("sidebar-version").textContent = "v" + (s.version || "0.3.1");
    document.getElementById("badge-strategy").textContent = (s.config && s.config.lb_strategy) || "round_robin";
    document.getElementById("badge-keys").textContent = s.active_keys + " / " + s.total_keys + " keys";
    document.getElementById("badge-reset").textContent = "PT Reset: " + fmtCountdown(s.next_pacific_reset_ts);

    document.getElementById("kpi-keys").textContent = s.active_keys + " / " + s.total_keys;
    document.getElementById("kpi-cooldowns").textContent = (s.cooldowns || []).length + " active cooldowns";
    document.getElementById("kpi-reqs").textContent = fmtNum(m.total_requests);
    document.getElementById("kpi-err-rate").textContent = m.error_rate + "% error rate (" + m.error_requests + " err)";
    document.getElementById("kpi-latency").textContent = m.latency_p50_ms + " / " + m.latency_p95_ms + " ms";
    document.getElementById("kpi-latency-avg").textContent = "Avg " + m.latency_avg_ms + " ms";
    document.getElementById("kpi-tokens").textContent = fmtNum(m.total_tokens);
    document.getElementById("kpi-tokens-split").textContent =
      "in " + fmtNum(m.prompt_tokens) +
      " / out " + fmtNum(m.completion_tokens) +
      " • cached " + fmtNum(m.cached_tokens) +
      " (" + (m.cache_hit_rate || 0) + "%)";

    const lp = s.live_pool || {};
    const rc = s.response_cache || {};
    document.getElementById("cache-pool-summary").textContent =
      "Live WS pool: " + (lp.warm_ws_sessions || 0) + " warm / " + (lp.resumption_handles || 0) +
      " handles (w:" + (lp.ws_warm_hits || 0) + " r:" + (lp.ws_resumed_hits || 0) + " f:" + (lp.ws_fresh_connects || 0) + ")" +
      " • Response cache: " + (rc.entries || 0) + " entries (" + (rc.hit_rate || 0) + "% hit)";

    renderHourlyChart(m.hourly);
    renderBars("dist-keys", m.by_key, "ok");
    renderBars("dist-models", m.by_model, "");
  }

  function renderRouting() {
    const cfg = state.status && state.status.config;
    if (!cfg) return;
    document.querySelectorAll(".strategy-option").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.strategy === cfg.lb_strategy);
    });
    document.getElementById("toggle-model-rr").checked = Boolean(cfg.enable_model_round_robin);
    document.getElementById("toggle-cache-affinity").checked = Boolean(cfg.enable_cache_affinity);
    document.getElementById("toggle-live-pool").checked = Boolean(cfg.enable_live_session_pool);
    document.getElementById("toggle-resp-cache").checked = Boolean(cfg.enable_response_cache);
    document.getElementById("toggle-chat-cache").checked = Boolean(cfg.enable_chat_response_cache);
    document.getElementById("toggle-fallback-unknown").checked = Boolean(cfg.fallback_unknown_model_to_auto);
    document.getElementById("toggle-prefer-live").checked = Boolean(cfg.prefer_live_for_plain_text);
    document.getElementById("toggle-live-fallback").checked = Boolean(cfg.enable_live_fallback);
    document.getElementById("toggle-decision-cls").checked = Boolean(cfg.enable_decision_classifier);
  }

  function renderKeys() {
    const tbody = document.getElementById("keys-tbody");
    clear(tbody);
    const keys = (state.status && state.status.keys) || [];
    if (!keys.length) {
      tbody.appendChild(el("tr", null, el("td", { colSpan: "9", className: "empty-state", textContent: "No Gemini API keys added yet." })));
      return;
    }
    keys.forEach((k) => {
      const weightInput = el("input", {
        type: "number",
        min: "1",
        max: "100",
        value: String(k.weight || 1),
        className: "weight-input",
        onChange: async (e) => {
          const w = parseInt(e.target.value, 10);
          if (!Number.isFinite(w) || w < 1 || w > 100) return;
          try {
            await api("/admin/api/keys/" + k.id, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ weight: w }),
            });
            toast("Updated weight for " + k.label, "ok");
            refreshCore();
          } catch (err) {
            toast(err.message, "err");
          }
        },
      });

      const statusBadge = k.enabled
        ? (k.consecutive_errors >= 3
            ? el("span", { className: "badge badge-warn", textContent: "Degraded" })
            : el("span", { className: "badge badge-ok", textContent: "Active" }))
        : el("span", { className: "badge badge-muted", textContent: "Disabled" });

      const actions = el("div", { className: "actions-cell" },
        el("button", {
          className: "btn btn-sm",
          textContent: "Test",
          onClick: async () => {
            try {
              const r = await api("/admin/api/keys/" + k.id + "/test", { method: "POST" });
              toast(k.label + ": " + (r.ok ? "OK (" + r.latency_ms + "ms)" : "HTTP " + r.status_code), r.ok ? "ok" : "err");
            } catch (err) {
              toast(err.message, "err");
            }
          },
        }),
        el("button", {
          className: "btn btn-sm",
          textContent: k.enabled ? "Disable" : "Enable",
          onClick: async () => {
            try {
              await api("/admin/api/keys/" + k.id, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ enabled: !k.enabled }),
              });
              toast((k.enabled ? "Disabled " : "Enabled ") + k.label, "ok");
              refreshCore();
            } catch (err) {
              toast(err.message, "err");
            }
          },
        }),
        el("button", {
          className: "btn btn-sm btn-danger",
          textContent: "Delete",
          onClick: async () => {
            if (!window.confirm("Delete Gemini key '" + k.label + "'?")) return;
            try {
              await api("/admin/api/keys/" + k.id, { method: "DELETE" });
              toast("Deleted " + k.label, "ok");
              refreshCore();
            } catch (err) {
              toast(err.message, "err");
            }
          },
        })
      );

      tbody.appendChild(
        el("tr", null,
          el("td", { className: "num", textContent: String(k.id) }),
          el("td", { textContent: k.label }),
          el("td", { className: "mono", textContent: k.masked_key }),
          el("td", null, statusBadge),
          el("td", null, weightInput),
          el("td", { className: "num", textContent: k.total_requests + " / " + k.total_errors }),
          el("td", { className: "num", textContent: k.avg_latency_ms ? Math.round(k.avg_latency_ms) + " ms" : "--" }),
          el("td", { className: "mono", textContent: k.last_error ? k.last_error.slice(0, 48) : "-" }),
          el("td", null, actions)
        )
      );
    });
  }

  function renderQuotas() {
    const s = state.status;
    if (!s) return;
    document.getElementById("quota-subtitle").textContent =
      "Pacific Day: " + (s.pacific_day || "--") + " • Next Reset in " + fmtCountdown(s.next_pacific_reset_ts);
    const grid = document.getElementById("quota-grid");
    clear(grid);
    (s.models || []).forEach((m) => {
      const card = el("div", { className: "quota-card" },
        el("div", { className: "quota-head" },
          el("div", null,
            el("div", { className: "card-title", textContent: m.id }),
            el("div", { className: "card-sub", textContent: m.display_name })
          ),
          el("span", {
            className: "badge " + (m.transport === "live-ws" ? "badge-purple" : "badge-info"),
            textContent: m.tier,
          })
        ),
        el("div", {
          className: "card-sub",
          textContent:
            "Limits: RPM " + (m.rpm_limit === null ? "∞" : m.rpm_limit) +
            " • TPM " + (m.tpm_limit === null ? "∞" : fmtNum(m.tpm_limit)) +
            " • RPD " + (m.rpd_limit === null ? "∞" : fmtNum(m.rpd_limit)),
        })
      );

      (m.slots || []).forEach((slot) => {
        const rpmPct = m.rpm_limit ? Math.min(100, Math.round((slot.rpm_used / m.rpm_limit) * 100)) : 0;
        const fill = el("div", { className: "bar-fill " + (slot.cooldown ? "err" : rpmPct > 80 ? "warn" : "ok") });
        fill.style.width = (slot.cooldown ? 100 : Math.max(0, rpmPct)) + "%";
        card.appendChild(
          el("div", { className: "quota-slot" },
            el("div", { className: "quota-meta" },
              el("span", { textContent: slot.key_label + (slot.enabled ? "" : " (off)") }),
              el("span", {
                textContent: slot.cooldown
                  ? "Cooldown " + slot.cooldown.remaining_seconds + "s"
                  : "RPM " + slot.rpm_used + " | RPD " + slot.rpd_used,
              })
            ),
            el("div", { className: "bar-track" }, fill)
          )
        );
      });
      grid.appendChild(card);
    });
  }

  async function refreshClientKeys() {
    try {
      const data = await api("/admin/api/client-keys");
      const tbody = document.getElementById("client-keys-tbody");
      clear(tbody);
      const list = data.client_keys || [];
      if (!list.length) {
        tbody.appendChild(el("tr", null, el("td", { colSpan: "8", className: "empty-state", textContent: "No DB client keys created yet (.env ROUTER_API_KEYS still work)." })));
        return;
      }
      list.forEach((ck) => {
        tbody.appendChild(
          el("tr", null,
            el("td", { className: "num", textContent: String(ck.id) }),
            el("td", { textContent: ck.name }),
            el("td", { className: "mono", textContent: ck.key_prefix }),
            el("td", null, el("span", { className: "badge " + (ck.enabled ? "badge-ok" : "badge-muted"), textContent: ck.enabled ? "Enabled" : "Disabled" })),
            el("td", { className: "num", textContent: ck.rpm_limit ? String(ck.rpm_limit) : "∞" }),
            el("td", { className: "mono", textContent: (ck.allowed_models && ck.allowed_models.length) ? ck.allowed_models.join(", ") : "*" }),
            el("td", { className: "num", textContent: fmtNum(ck.total_requests) }),
            el("td", null,
              el("div", { className: "actions-cell" },
                el("button", {
                  className: "btn btn-sm",
                  textContent: ck.enabled ? "Disable" : "Enable",
                  onClick: async () => {
                    await api("/admin/api/client-keys/" + ck.id, {
                      method: "PATCH",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ enabled: !ck.enabled }),
                    });
                    refreshClientKeys();
                  },
                }),
                el("button", {
                  className: "btn btn-sm btn-danger",
                  textContent: "Delete",
                  onClick: async () => {
                    if (!window.confirm("Delete client key '" + ck.name + "'?")) return;
                    await api("/admin/api/client-keys/" + ck.id, { method: "DELETE" });
                    refreshClientKeys();
                  },
                })
              )
            )
          )
        );
      });
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function buildLogQuery() {
    const p = new URLSearchParams();
    p.set("limit", "150");
    const search = document.getElementById("log-search").value.trim();
    const tier = document.getElementById("log-tier").value;
    const status = document.getElementById("log-status").value;
    if (search) p.set("search", search);
    if (tier) p.set("tier", tier);
    if (status) p.set("status", status);
    return p.toString();
  }

  async function refreshLogs() {
    try {
      const data = await api("/admin/api/logs?" + buildLogQuery());
      const tbody = document.getElementById("logs-tbody");
      clear(tbody);
      const rows = data.logs || [];
      if (!rows.length) {
        tbody.appendChild(el("tr", null, el("td", { colSpan: "9", className: "empty-state", textContent: "No matching log entries." })));
        return;
      }
      rows.forEach((r) => {
        const ok = r.status_code < 400;
        tbody.appendChild(
          el("tr", null,
            el("td", { className: "mono", textContent: fmtTime(r.ts) }),
            el("td", { textContent: r.client_key_name || "-" }),
            el("td", { className: "mono", textContent: r.requested_model }),
            el("td", { className: "mono", textContent: r.routed_model || "-" }),
            el("td", { textContent: (r.tier || "-") + " / " + (r.transport || "-") }),
            el("td", { textContent: r.key_label || "-" }),
            el("td", null, el("span", { className: "badge " + (ok ? "badge-ok" : "badge-err"), textContent: String(r.status_code) })),
            el("td", { className: "num", textContent: r.latency_ms + " ms" }),
            el("td", {
              className: "num",
              textContent:
                r.prompt_tokens +
                " / " +
                r.completion_tokens +
                (r.cached_tokens > 0 ? " (c:" + r.cached_tokens + ")" : ""),
            })
          )
        );
      });
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function refreshSecurity() {
    try {
      const [sessData, auditData] = await Promise.all([
        api("/admin/api/sessions"),
        api("/admin/api/audit?limit=100"),
      ]);
      const stbody = document.getElementById("sessions-tbody");
      clear(stbody);
      (sessData.sessions || []).forEach((s) => {
        stbody.appendChild(
          el("tr", null,
            el("td", { className: "mono", textContent: s.id }),
            el("td", { textContent: s.username }),
            el("td", { className: "mono", textContent: s.ip || "-" }),
            el("td", { className: "mono", textContent: fmtDateTime(s.last_seen_at) })
          )
        );
      });
      const atbody = document.getElementById("audit-tbody");
      clear(atbody);
      (auditData.audit || []).forEach((a) => {
        atbody.appendChild(
          el("tr", null,
            el("td", { className: "mono", textContent: fmtDateTime(a.ts) }),
            el("td", { textContent: a.actor }),
            el("td", { className: "mono", textContent: a.action }),
            el("td", { textContent: a.target || "-" }),
            el("td", { className: "mono", textContent: a.ip || "-" }),
            el("td", { textContent: a.detail || "-" })
          )
        );
      });
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function refreshCore() {
    try {
      const [status, metrics] = await Promise.all([
        api("/admin/api/status"),
        api("/admin/api/metrics"),
      ]);
      state.status = status;
      state.metrics = metrics;
      renderOverview();
      renderRouting();
      renderKeys();
      renderQuotas();
    } catch (err) {
      if (err.message !== "Unauthorized") toast(err.message, "err");
    }
  }

  function refreshCurrentTab() {
    if (state.tab === "client-keys") return refreshClientKeys();
    if (state.tab === "logs") return refreshLogs();
    if (state.tab === "security") return refreshSecurity();
    return refreshCore();
  }

  async function updateConfig(patch) {
    try {
      await api("/admin/api/config", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      toast("Routing configuration updated", "ok");
      await refreshCore();
    } catch (err) {
      toast(err.message, "err");
    }
  }

  async function init() {
    try {
      const me = await api("/admin/api/auth/me");
      document.getElementById("user-display").textContent = "Signed in: " + me.username;
    } catch (_e) {
      return;
    }

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("refresh-btn").addEventListener("click", () => {
      refreshCore();
      if (state.tab !== "overview" && state.tab !== "routing" && state.tab !== "keys" && state.tab !== "quotas") {
        refreshCurrentTab();
      }
    });

    document.getElementById("logout-btn").addEventListener("click", async () => {
      await fetch("/admin/api/auth/logout", { method: "POST", credentials: "same-origin" });
      window.location.href = "/login";
    });

    document.getElementById("flush-caches-btn").addEventListener("click", async () => {
      try {
        const res = await api("/admin/api/cache/clear", { method: "POST" });
        toast(
          "Flushed cache: resp=" + res.response_cache_entries +
          ", affinity=" + res.affinity_entries +
          ", live_ws=" + res.live_ws_sessions,
          "ok"
        );
        refreshCore();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("clear-cooldowns-btn").addEventListener("click", async () => {
      try {
        await api("/admin/api/cooldowns/clear", { method: "POST" });
        toast("All cooldowns cleared", "ok");
        refreshCore();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.querySelectorAll(".strategy-option").forEach((btn) => {
      btn.addEventListener("click", () => updateConfig({ lb_strategy: btn.dataset.strategy }));
    });
    document.getElementById("toggle-model-rr").addEventListener("change", (e) => {
      updateConfig({ enable_model_round_robin: e.target.checked });
    });
    document.getElementById("toggle-cache-affinity").addEventListener("change", (e) => {
      updateConfig({ enable_cache_affinity: e.target.checked });
    });
    document.getElementById("toggle-live-pool").addEventListener("change", (e) => {
      updateConfig({ enable_live_session_pool: e.target.checked });
    });
    document.getElementById("toggle-resp-cache").addEventListener("change", (e) => {
      updateConfig({ enable_response_cache: e.target.checked });
    });
    document.getElementById("toggle-chat-cache").addEventListener("change", (e) => {
      updateConfig({ enable_chat_response_cache: e.target.checked });
    });
    document.getElementById("toggle-fallback-unknown").addEventListener("change", (e) => {
      updateConfig({ fallback_unknown_model_to_auto: e.target.checked });
    });
    document.getElementById("toggle-prefer-live").addEventListener("change", (e) => {
      updateConfig({ prefer_live_for_plain_text: e.target.checked });
    });
    document.getElementById("toggle-live-fallback").addEventListener("change", (e) => {
      updateConfig({ enable_live_fallback: e.target.checked });
    });
    document.getElementById("toggle-decision-cls").addEventListener("change", (e) => {
      updateConfig({ enable_decision_classifier: e.target.checked });
    });

    document.getElementById("add-key-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const label = document.getElementById("new-key-label").value.trim() || null;
      const weight = parseInt(document.getElementById("new-key-weight").value, 10) || 1;
      const apiKey = document.getElementById("new-key-value").value.trim();
      try {
        await api("/admin/api/keys", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ api_key: apiKey, label, weight }),
        });
        document.getElementById("new-key-value").value = "";
        document.getElementById("new-key-label").value = "";
        toast("Gemini key added", "ok");
        refreshCore();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("bulk-key-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const rawText = document.getElementById("bulk-key-text").value;
      try {
        const res = await api("/admin/api/keys/bulk", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_text: rawText }),
        });
        document.getElementById("bulk-key-text").value = "";
        toast("Added " + res.added.length + ", skipped " + res.skipped.length, "ok");
        refreshCore();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("test-all-keys-btn").addEventListener("click", async () => {
      toast("Testing all Gemini keys...", "");
      try {
        const res = await api("/admin/api/keys/test-all", { method: "POST" });
        const okCount = (res.results || []).filter((r) => r.ok).length;
        toast("Key probe: " + okCount + " / " + (res.results || []).length + " OK", okCount === res.results.length ? "ok" : "err");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("create-client-key-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = document.getElementById("ck-name").value.trim();
      const rpm = parseInt(document.getElementById("ck-rpm").value, 10) || 0;
      const modelsRaw = document.getElementById("ck-models").value.trim();
      const allowedModels = modelsRaw ? modelsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
      try {
        const res = await api("/admin/api/client-keys", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, rpm_limit: rpm, allowed_models: allowedModels }),
        });
        state.lastSecretKey = res.api_key || "";
        document.getElementById("new-client-secret-val").textContent = state.lastSecretKey;
        document.getElementById("new-client-secret").classList.remove("hidden");
        document.getElementById("ck-name").value = "";
        toast("Client key minted", "ok");
        refreshClientKeys();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("copy-secret-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(state.lastSecretKey);
        toast("Copied to clipboard", "ok");
      } catch (_e) {
        toast("Select and copy manually", "err");
      }
    });

    document.getElementById("log-filter-btn").addEventListener("click", refreshLogs);
    document.getElementById("export-csv-btn").addEventListener("click", () => {
      window.location.href = "/admin/api/logs/export?" + buildLogQuery();
    });

    document.getElementById("playground-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const out = document.getElementById("pg-output");
      const hdrBox = document.getElementById("pg-headers");
      const sendBtn = document.getElementById("pg-send-btn");
      clear(hdrBox);
      out.textContent = "Sending...";
      sendBtn.disabled = true;

      const apiKey = document.getElementById("pg-api-key").value.trim();
      const model = document.getElementById("pg-model").value;
      const stream = document.getElementById("pg-stream").checked;
      const prompt = document.getElementById("pg-prompt").value;

      try {
        const resp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + apiKey,
          },
          body: JSON.stringify({
            model,
            stream,
            messages: [{ role: "user", content: prompt }],
          }),
        });
        [
          "X-Router-Selected-Model",
          "X-Router-Tier",
          "X-Router-Transport",
          "X-Router-Strategy",
          "X-Router-Key",
          "X-Router-Cache-Affinity",
          "X-Router-Live-Session",
          "X-Router-Response-Cache",
          "X-Router-Attempts",
        ].forEach((h) => {
          const val = resp.headers.get(h);
          if (val) hdrBox.appendChild(el("span", { className: "badge badge-info", textContent: h.replace("X-Router-", "") + ": " + val }));
        });

        if (!resp.ok) {
          out.textContent = "HTTP " + resp.status + "\n" + (await resp.text());
          return;
        }
        if (!stream) {
          const json = await resp.json();
          const msg = json.choices && json.choices[0] && json.choices[0].message && json.choices[0].message.content;
          out.textContent = msg || JSON.stringify(json, null, 2);
          return;
        }
        out.textContent = "";
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (payload === "[DONE]") continue;
            try {
              const chunk = JSON.parse(payload);
              const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta && chunk.choices[0].delta.content;
              if (delta) out.textContent += delta;
            } catch (_err) {
              // ignore partial line
            }
          }
        }
      } catch (err) {
        out.textContent = "Error: " + err.message;
      } finally {
        sendBtn.disabled = false;
      }
    });

    document.getElementById("change-pw-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const currentPassword = document.getElementById("pw-current").value;
      const newPassword = document.getElementById("pw-new").value;
      try {
        await api("/admin/api/auth/password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
        });
        document.getElementById("pw-current").value = "";
        document.getElementById("pw-new").value = "";
        toast("Admin password updated (all other sessions revoked)", "ok");
        refreshSecurity();
      } catch (err) {
        toast(err.message, "err");
      }
    });

    document.getElementById("revoke-sessions-btn").addEventListener("click", async () => {
      if (!window.confirm("Revoke ALL active admin sessions (including yours)?")) return;
      try {
        await api("/admin/api/sessions", { method: "DELETE" });
        window.location.href = "/login";
      } catch (err) {
        toast(err.message, "err");
      }
    });

    await refreshCore();
    state.refreshTimer = setInterval(() => {
      if (document.getElementById("auto-refresh").checked) {
        refreshCore();
        if (state.tab === "logs") refreshLogs();
      }
    }, 10000);
  }

  init();
})();
