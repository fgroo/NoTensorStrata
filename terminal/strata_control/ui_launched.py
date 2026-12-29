"""Live `/metrics` telemetry + Requests tab for the NoTensorStrata local web UI.

Parses the real `serve/server.py` `/metrics` contract (`engine`, `live`,
`requests[]`, `totals`, `hardware`, `history`, `conversation_cache`) matching
the Windows WinForms launcher (`NoTensorStrataLauncher.cs` / `LaunchedScreen.cs`).
"""

from __future__ import annotations

import json as _json
import time as _time
import urllib.request as _urlreq


def run_quick_bench(serve_port: int, max_tokens: int = 64, prompt: str = "") -> dict:
    """Run a quick loopback SSE chat completion benchmark against the live server."""
    text_prompt = prompt.strip() or (
        "Write a concise 4-line summary explaining how mixture-of-experts models "
        "route tokens to hot VRAM experts and fall back to host RAM."
    )
    n_tok = max(8, min(256, int(max_tokens or 64)))
    body = _json.dumps({
        "messages": [{"role": "user", "content": text_prompt}],
        "max_tokens": n_tok,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = _urlreq.Request(
        f"http://127.0.0.1:{int(serve_port)}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = _time.monotonic()
    ttft: float | None = None
    chunks = 0
    out_parts: list[str] = []
    usage: dict = {}
    try:
        with _urlreq.urlopen(req, timeout=90.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = _json.loads(payload)
                except ValueError:
                    continue
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = _time.monotonic() - t0
                        chunks += 1
                        out_parts.append(str(delta))
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    total_s = max(1e-6, _time.monotonic() - t0)
    comp_tok = int(usage.get("completion_tokens") or chunks)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    dec_s = max(1e-6, total_s - (ttft or 0.0))
    res: dict = {
        "ok": True,
        "ttft_s": round(ttft or total_s, 3),
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "decode_tps": round(comp_tok / dec_s, 1) if comp_tok > 0 else 0.0,
        "prefill_tps": round(prompt_tok / (ttft or total_s), 1) if prompt_tok > 0 else 0.0,
        "sample": "".join(out_parts)[:180],
    }
    try:
        with _urlreq.urlopen(f"http://127.0.0.1:{int(serve_port)}/metrics", timeout=2.0) as mr:
            met = _json.loads(mr.read().decode("utf-8", errors="replace"))
        r0 = (met.get("requests") or [None])[0]
        if isinstance(r0, dict):
            res["engine"] = {
                "decode_tok_s": r0.get("decode_tok_s"),
                "prompt_ms": r0.get("prompt_ms"),
                "prompt_read": r0.get("prompt_read"),
                "output_tokens": r0.get("output_tokens"),
                "hit_rate": r0.get("hit_rate"),
                "drafts_accepted": r0.get("drafts_accepted"),
                "drafts_offered": r0.get("drafts_offered"),
            }
    except Exception:
        pass
    return res

LAUNCHED_CSS = """
.req-tbl{width:100%;border-collapse:collapse;font:11.5px/1.45 "JetBrains Mono",ui-monospace,monospace;}
.req-tbl th,.req-tbl td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line-soft);white-space:nowrap;}
.req-tbl th{color:var(--muted);font-weight:600;text-transform:uppercase;font-size:10px;letter-spacing:.7px;}
.req-wrap{overflow:auto;max-height:360px;}
.req-sum{font:11.5px/1.4 "JetBrains Mono",ui-monospace,monospace;color:var(--muted);margin-bottom:8px;display:flex;gap:14px;flex-wrap:wrap;}
.bench-bar{display:none;margin-bottom:10px;padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:var(--surface2);font:11.5px/1.4 "JetBrains Mono",ui-monospace,monospace;color:var(--text);}
"""

REQUESTS_TAB_BTN = '          <button class="subtab active" data-sub="reqs" onclick="showSub(\'reqs\')">Requests</button>\n'
REQUESTS_SUBVIEW = (
    '      <div id="sub-reqs" class="subview active">'
    '<div id="reqSummary" class="req-sum">Waiting for requests from /metrics…</div>'
    '<div class="req-wrap"><table class="req-tbl">'
    '<thead><tr><th>ID</th><th>Finish</th><th>Prompt (new/reused)</th><th>Out</th>'
    '<th>Prefill</th><th>Decode</th><th>Hit %</th><th>Draft Acc</th><th>Time</th></tr></thead>'
    '<tbody id="reqRows"><tr><td colspan="9" style="color:var(--faint);">No completed requests yet.</td></tr></tbody>'
    '</table></div></div>\n'
)

LAUNCHED_JS = """
let ehManualShare = false;
function _setHtml(id, html) {
  const el = document.getElementById(id);
  if (el && el.innerHTML !== html) el.innerHTML = html;
}
function _setText(id, txt) {
  const el = document.getElementById(id);
  if (el && el.textContent !== txt) el.textContent = txt;
}
function _fmtGib(bytes) {
  return (bytes !== null && bytes !== undefined) ? (Number(bytes) / 1073741824).toFixed(2) + " GiB" : "—";
}
function applyLiveMetrics(met) {
  const pill = document.getElementById("statusPill");
  const eng = met.engine || {};
  const live = met.live || {};
  const hw = met.hardware || {};
  const tot = met.totals || {};
  const reqs = Array.isArray(met.requests) ? met.requests : [];
  const hist = met.history || {};
  const cc = met.conversation_cache || {};

  if (!met.online) {
    return;
  }
  if (pill && lastStatus && !lastStatus.process.running && eng.model) {
    _setText("statusPill", "Online · " + eng.model);
    if (pill.className !== "pill ok") pill.className = "pill ok";
  }
  if (eng.model && (!lastStatus || !lastStatus.process.running)) {
    const ml = String(eng.model).toLowerCase();
    if (ml.includes("qwen4")) activeModel = "q40";
    else if (ml.includes("qwen3.8") || ml.includes("qwen38")) activeModel = "q38";
    else if (ml.includes("glimmer")) activeModel = "glimmer15";
    else if (ml.includes("nemochonk")) activeModel = "nemochonk";
    else if (ml.includes("inkling")) activeModel = "inkling2mini";
  }

  // Decode hero card: live tok_s -> latest request decode_tok_s -> history.tok_s
  const histDec = Array.isArray(hist.tok_s) ? hist.tok_s.filter(v => v !== null && Number(v) > 0).map(Number) : [];
  const reqDec = reqs.slice().reverse().map(r => Number(r.decode_tok_s || 0)).filter(v => v > 0);
  const decSeries = histDec.length >= 2 ? histDec : reqDec;
  const r0 = reqs[0] || null;
  const liveDec = (live.tok_s !== null && live.tok_s !== undefined && Number(live.tok_s) > 0) ? Number(live.tok_s) : null;
  const curDec = liveDec ?? (r0 && Number(r0.decode_tok_s) > 0 ? Number(r0.decode_tok_s) : null);
  const peakDec = Math.max(0, ...decSeries, ...(liveDec ? [liveDec] : []), ...reqDec);
  if (curDec !== null) {
    document.getElementById("decVal").textContent = curDec.toFixed(1);
    document.getElementById("decPeak").textContent = "peak " + peakDec.toFixed(1);
    bestDec = peakDec.toFixed(1);
    const accPct = (r0 && r0.drafts_offered > 0) ? ` · ${((r0.drafts_accepted / r0.drafts_offered) * 100).toFixed(0)}% draft` : "";
    const hitPct = (r0 && r0.hit_rate !== undefined && r0.hit_rate !== null) ? ` · ${(Number(r0.hit_rate) * 100).toFixed(1)}% hit` : "";
    document.getElementById("decSub").textContent = liveDec !== null
      ? `live ${live.state || "generating"} · ${live.generated || 0} tok`
      : `last req (${r0.output_tokens || 0} tok${hitPct}${accPct})`;
    if (decSeries.length) drawSpark("decSpark", decSeries.length === 1 ? [decSeries[0], decSeries[0]] : decSeries, "#35d494");
  } else {
    document.getElementById("decSub").textContent = `${live.state || "idle"} · waiting for request`;
  }

  // Prefill hero card: live.prefill_tok_s_mean -> request prompt_read / (prompt_ms / 1000)
  const reqPre = reqs.slice().reverse().map(r => {
    const rd = Number(r.prompt_read != null ? r.prompt_read : ((r.prompt_tokens || 0) - (r.reused || 0)));
    const ms = Number(r.prompt_ms || 0);
    return (rd > 0 && ms > 0) ? { rd, ms, tps: rd / (ms / 1000) } : null;
  }).filter(Boolean);
  const prefReal = reqPre.filter(x => x.rd >= 64).map(x => x.tps);
  const preSeries = prefReal.length ? prefReal : reqPre.map(x => x.tps);
  const livePre = (live.prefill_tok_s_mean !== null && live.prefill_tok_s_mean !== undefined && Number(live.prefill_tok_s_mean) > 0) ? Number(live.prefill_tok_s_mean) : null;
  const rPref = reqs.find(r => Number(r.prompt_read || 0) >= 64 && Number(r.prompt_ms || 0) > 0) || r0;
  const rPrefTps = (rPref && Number(rPref.prompt_ms) > 0 && Number(rPref.prompt_read || rPref.prompt_tokens) > 0)
    ? (Number(rPref.prompt_read || rPref.prompt_tokens) / (Number(rPref.prompt_ms) / 1000)) : null;
  const curPre = livePre ?? rPrefTps;
  const peakPre = Math.max(0, ...preSeries, ...(livePre ? [livePre] : []));
  if (curPre !== null) {
    _setText("preVal", Math.round(curPre).toLocaleString());
    _setText("prePeak", "peak " + Math.round(peakPre).toLocaleString());
    bestPre = String(Math.round(peakPre));
    const showLivePre = livePre !== null && Number(live.prompt_total || 0) > 0;
    _setText("preSub", showLivePre
      ? `live ${live.prompt_read || 0}/${live.prompt_total || 0} tok`
      : `last ${(rPref.prompt_read || 0).toLocaleString()} new / ${(rPref.reused || 0).toLocaleString()} reused · ${(Number(rPref.prompt_ms) / 1000).toFixed(2)}s`);
    if (preSeries.length) drawSpark("preSpark", preSeries.length === 1 ? [preSeries[0], preSeries[0]] : preSeries, "#eb6b34");
  } else {
    document.getElementById("preSub").textContent = `${live.state || "idle"} · waiting for prompt`;
  }

  // GPU bar + live server summary on the TheRock & GPU card
  if (hw.gpu_util !== undefined && hw.gpu_util !== null) {
    const _gw = Math.max(0, Math.min(100, Number(hw.gpu_util))) + "%"; const _gb = document.getElementById("gpuBar"); if (_gb && _gb.style.width !== _gw) _gb.style.width = _gw;
  }
  const slotStr = (eng.expert_slots && eng.experts) ? `${eng.expert_slots.toLocaleString()}/${eng.experts.toLocaleString()} exp` : "";
  const pwrStr = (hw.gpu_power !== undefined && hw.gpu_power !== null) ? ` · ${Math.round(hw.gpu_power)}/${Math.round(hw.gpu_power_limit || 0)} W` : "";
  const tempStr = (hw.gpu_temp !== undefined && hw.gpu_temp !== null) ? `${Math.round(hw.gpu_temp)} °C` : "";
  const pcieStr = (hw.gpu_pcie_gen && hw.gpu_pcie_width) ? ` · PCIe Gen${hw.gpu_pcie_gen} x${hw.gpu_pcie_width}` : "";
  if (tempStr || pwrStr || slotStr) {
    _setText("gpuMeta", `${tempStr}${pwrStr}${pcieStr}${slotStr ? " · " + slotStr : ""}`);
  }
  if (eng.model) {
    _setText("trSub", `${eng.model}${eng.drafting ? " · " + eng.drafting : ""}${eng.kv ? " · " + eng.kv : ""}`);
  }

  // Sync real VRAM residency bar directly from /metrics (StrataExperts handles exact ranks via serve/web/experts.js)
  if (typeof ehState !== "undefined") {
    ehState.liveOnline = true;
    ehState.liveGen = (live.state === "generating" || live.state === "prefill" || (liveDec !== null && liveDec > 0));
    ehState.liveTps = liveDec || curDec || 0;
    ehState.liveSlots = Number(eng.expert_slots || 0);
    ehState.liveExperts = Number(eng.experts || 0);
    ehState.liveHit = (r0 && r0.hit_rate !== undefined && r0.hit_rate !== null) ? Number(r0.hit_rate) : null;
    if (r0 && r0.id) ehState.lastReqId = r0.id;
    if (typeof _ehUpdateBar === "function") _ehUpdateBar(ehState.liveSlots, ehState.liveExperts, ehState.liveHit);
  }

  // Requests tab (Kickskii LaunchedScreen.cs parity)
  const reqSum = document.getElementById("reqSummary");
  if (reqSum) {
    const off = Number(tot.drafts_offered || 0), acc = Number(tot.drafts_accepted || 0);
    const accStr = off > 0 ? `${((acc / off) * 100).toFixed(1)}% (${acc}/${off})` : "—";
    const _rsHtml =
      `<span><strong>${Number(tot.requests || reqs.length).toLocaleString()}</strong> requests</span>` +
      `<span><strong>${Number(tot.prompt_tokens || 0).toLocaleString()}</strong> prompt (${Number(tot.reused || 0).toLocaleString()} reused)</span>` +
      `<span><strong>${Number(tot.output_tokens || 0).toLocaleString()}</strong> output</span>` +
      `<span>draft acc: <strong>${accStr}</strong></span>`;
    if (reqSum.innerHTML !== _rsHtml) reqSum.innerHTML = _rsHtml;
  }
  const reqBody = document.getElementById("reqRows");
  if (reqBody) {
    const _rbHtml = reqs.length ? reqs.map(r => {
      const rd = Number(r.prompt_read || 0), ru = Number(r.reused || 0), ms = Number(r.prompt_ms || 0);
      const pTps = (rd > 0 && ms > 0) ? Math.round(rd / (ms / 1000)).toLocaleString() + " t/s" : "—";
      const dTps = Number(r.decode_tok_s || 0) > 0 ? Number(r.decode_tok_s).toFixed(1) + " t/s" : "—";
      const hit = (r.hit_rate !== undefined && r.hit_rate !== null) ? (Number(r.hit_rate) * 100).toFixed(1) + "%" : "—";
      const acc = Number(r.drafts_offered || 0) > 0 ? `${Math.round(Number(r.drafts_accepted || 0) / Number(r.drafts_offered) * 100)}% (${r.drafts_accepted}/${r.drafts_offered})` : "—";
      return `<tr><td>${escHtml(r.id || "—")}</td><td>${escHtml(r.finish || "—")}</td><td>${rd.toLocaleString()} / ${ru.toLocaleString()}</td><td>${Number(r.output_tokens || 0).toLocaleString()}</td><td style="color:var(--ember);">${pTps}</td><td style="color:var(--mint);">${dTps}</td><td>${hit}</td><td>${acc}</td><td>${Number(r.duration_s || 0).toFixed(2)}s</td></tr>`;
    }).join("") : `<tr><td colspan="9" style="color:var(--faint);">No completed requests yet.</td></tr>`;
    if (reqBody.innerHTML !== _rbHtml) reqBody.innerHTML = _rbHtml;
  }

  // Enrich Hardware tab with live server telemetry
  const chatBtn = document.getElementById("openChatBtn");
  if (chatBtn && lastStatus) {
    const am = lastStatus.models.find(x => x.id === activeModel) || lastStatus.models[0];
    if (am) { const _p = am.saved_port || 23420; chatBtn.href = `http://127.0.0.1:${_p}/`; const _mb = document.getElementById("openMonitorBtn"); if (_mb) _mb.href = `http://127.0.0.1:${_p}/#monitor`; }
  }
  const hwEl = document.getElementById("hwCards");
  if (hwEl && (hw.gpu_mem_total || eng.expert_slots)) {
    const vramUsed = _fmtGib(hw.gpu_mem_used), vramTot = _fmtGib(hw.gpu_mem_total);
    const ramUsed = _fmtGib(hw.ram_used), ramTot = _fmtGib(hw.ram_total);
    const _hwHtml =
      `<div class="card" style="background:var(--surface2);"><div class="label">Live GPU (/metrics)</div>` +
      `<div class="kv-row"><span>VRAM Used / Total</span><span>${vramUsed} / ${vramTot}</span></div>` +
      `<div class="kv-row"><span>Free (engine)</span><span>${eng.vram_free_mib ?? "—"} MiB</span></div>` +
      `<div class="kv-row"><span>Temp / Power / Util</span><span>${tempStr || "—"}${pwrStr} · ${hw.gpu_util ?? 0}%</span></div>` +
      `<div class="kv-row"><span>PCIe Link</span><span>${hw.gpu_pcie_gen ? `Gen${hw.gpu_pcie_gen}/${hw.gpu_pcie_own_gen || hw.gpu_pcie_gen} x${hw.gpu_pcie_width}` : "—"}</span></div>` +
      `<div class="kv-row"><span>Disk R/W</span><span>${Number(hw.disk_read_mb || 0).toFixed(1)} / ${Number(hw.disk_write_mb || 0).toFixed(1)} MB/s</span></div></div>` +
      `<div class="card" style="background:var(--surface2);"><div class="label">Live Engine State</div>` +
      `<div class="kv-row"><span>Model / Drafter</span><span>${escHtml(eng.model || "—")} · ${escHtml(eng.drafting || "off")}</span></div>` +
      `<div class="kv-row"><span>Expert Cache</span><span>${slotStr || "—"} (${eng.expert_cache_mib ?? "—"} MiB)</span></div>` +
      `<div class="kv-row"><span>RAM / Arena</span><span>${ramUsed} / ${ramTot} (${eng.arena_mib ?? "—"} MiB)</span></div>` +
      `<div class="kv-row"><span>KV / Context</span><span>${escHtml(eng.kv || "—")} (res ${eng.kv_resident ?? "—"}) / ${Number(eng.context || 0).toLocaleString()}</span></div>` +
      `<div class="kv-row"><span>Conv Cache</span><span>${cc.enabled ? `${cc.parked || 0} parked · ${Number(cc.reused_tokens || 0).toLocaleString()} reused` : "off"}</span></div></div>`;
  }
}
async function runHeal(fromLaunched) {
  const am = lastStatus ? (lastStatus.models.find(x => x.id === activeModel) || lastStatus.models[0]) : null;
  const port = am ? (am.saved_port || 23420) : 23420;
  if (!confirm(`Run notstrata heal on port ${port}? Stops running engines, sweeps orphans, and frees the port (never restarts anything).`)) return;
  const btn = document.getElementById(fromLaunched ? "healBtn" : "healToolBtn");
  const bar = document.getElementById("benchResult");
  const out = document.getElementById("toolOut");
  if (btn) { btn.disabled = true; btn.textContent = "Healing…"; }
  if (fromLaunched && typeof triggerEhSweep === "function") triggerEhSweep("stop");
  if (bar && fromLaunched) { bar.style.display = "block"; bar.textContent = `Running notstrata heal -p ${port} (waiting for port + VRAM/RAM drain)…`; }
  if (out) out.textContent = `Running notstrata heal -p ${port}…`;
  try {
    const res = await postJson("/api/heal", { port });
    const txt = (res.stdout || "") + (res.stderr ? String.fromCharCode(10) + res.stderr : "");
    if (out) out.textContent = txt.trim() || JSON.stringify(res, null, 2);
    if (bar && fromLaunched) bar.textContent = res.ok ? `Heal OK (port ${port} cleared — check Tools output for full log)` : `Heal failed (rc=${res.returncode}): check Tools output`;
    await refresh();
  } catch (err) {
    if (bar && fromLaunched) bar.textContent = "Heal error: " + err;
    if (out) out.textContent = "Heal error: " + err;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = fromLaunched ? "Heal" : "Heal (stop/free port)"; }
  }
}
async function runQuickBench() {
  const btn = document.getElementById("benchBtn");
  const bar = document.getElementById("benchResult");
  if (btn) { btn.disabled = true; btn.textContent = "Benching…"; }
  if (bar) { bar.style.display = "block"; bar.textContent = "Running quick 64-token streaming bench against live server…"; }
  try {
    const res = await postJson("/api/bench", { max_tokens: 64 });
    if (!res.ok) {
      if (bar) bar.textContent = "Bench failed: " + (res.error || "server offline");
      return;
    }
    const e = res.engine || {};
    const dec = e.decode_tok_s ?? res.decode_tps;
    const pre = (e.prompt_read && e.prompt_ms) ? Math.round(e.prompt_read / (e.prompt_ms / 1000)) : Math.round(res.prefill_tps || 0);
    const hit = (e.hit_rate !== undefined && e.hit_rate !== null) ? ` · hit ${(e.hit_rate * 100).toFixed(1)}%` : "";
    const acc = (e.drafts_offered > 0) ? ` · draft ${e.drafts_accepted}/${e.drafts_offered}` : "";
    if (bar) bar.textContent = `Bench OK · ${dec} dec tok/s · ${pre} prefill tok/s · TTFT ${res.ttft_s}s · ${res.completion_tokens} tok${hit}${acc}`;
    showSub("reqs");
    await refresh();
  } catch (err) {
    if (bar) bar.textContent = "Bench error: " + err;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Bench"; }
  }
}
"""


def inject_launched(html_doc: str) -> str:
    """Inject live `/metrics` telemetry parsing and the Requests tab into the shell."""
    html_doc = html_doc.replace("</style>", LAUNCHED_CSS.strip() + "\n</style>", 1)
    # Add Requests subtab before Logs
    old_tab = '          <button class="subtab active" data-sub="logs" onclick="showSub(\'logs\')">Logs</button>'
    if old_tab in html_doc:
        html_doc = html_doc.replace(old_tab, REQUESTS_TAB_BTN + old_tab.replace("subtab active", "subtab", 1), 1)
    old_stop = '          <button id="stopBtn" onclick="stopServer()">Stop</button>'
    if old_stop in html_doc:
        act = (
            '          <button id="benchBtn" onclick="runQuickBench()">Bench</button>\n'
            '          <a id="openChatBtn" class="btn" href="http://127.0.0.1:23420/" target="_blank" rel="noopener" style="border-color:var(--ember);color:var(--ember);">↗ Open Chat</a>\n'
            '          <a id="openMonitorBtn" class="btn" href="http://127.0.0.1:23420/#monitor" target="_blank" rel="noopener">↗ Monitor</a>\n'
            '          <button id="healBtn" onclick="runHeal(true)" style="border-color:var(--amber);color:var(--amber);">Heal</button>\n'
        )
        html_doc = html_doc.replace(old_stop, act + old_stop, 1)
    old_sub_bar = '      <div id="sub-logs" class="subview active"><pre id="logs"></pre></div>'
    if old_sub_bar in html_doc:
        html_doc = html_doc.replace(old_sub_bar, '      <div id="benchResult" class="bench-bar"></div>\n' + old_sub_bar, 1)
    old_stop_fn = 'async function stopServer() {\n  await postJson("/api/stop", {});\n  await refresh();\n}'
    new_stop_fn = (
        'async function stopServer() {\n'
        '  if (typeof triggerEhSweep === "function") triggerEhSweep("stop");\n'
        '  await postJson("/api/stop", {});\n'
        '  await new Promise(r => setTimeout(r, 950));\n'
        '  await refresh();\n'
        '}'
    )
    if old_stop_fn in html_doc:
        html_doc = html_doc.replace(old_stop_fn, new_stop_fn, 1)
    old_start_fn = '  showView("launched");\n  await refresh();'
    if old_start_fn in html_doc:
        html_doc = html_doc.replace(old_start_fn, '  showView("launched");\n  if (typeof triggerEhSweep === "function") triggerEhSweep("launch");\n  await refresh();', 1)
    old_sub = '      <div id="sub-logs" class="subview active"><pre id="logs"></pre></div>'
    if old_sub in html_doc:
        html_doc = html_doc.replace(old_sub, REQUESTS_SUBVIEW + old_sub.replace("subview active", "subview", 1), 1)
    # Replace stale flat met.decode_tps / met.prefill_tps block with applyLiveMetrics(met)
    old_met = (
        "    if (met.online) {\n"
        "      const d = met.decode_tps ?? met.tok_s ?? null;\n"
        "      const p = met.prefill_tps ?? null;\n"
        '      if (d !== null) { const dv = Number(d); decHist.push(dv); if (decHist.length > 60) decHist.shift(); document.getElementById("decVal").textContent = dv.toFixed(1); document.getElementById("decPeak").textContent = "peak " + Math.max(...decHist).toFixed(1); bestDec = dv.toFixed(1); document.getElementById("decSub").textContent = "live /metrics"; drawSpark("decSpark", decHist, "#35d494"); }\n'
        '      if (p !== null) { const pv = Number(p); preHist.push(pv); if (preHist.length > 60) preHist.shift(); document.getElementById("preVal").textContent = Math.round(pv).toLocaleString(); document.getElementById("prePeak").textContent = "peak " + Math.round(Math.max(...preHist)).toLocaleString(); bestPre = String(Math.round(pv)); document.getElementById("preSub").textContent = "live /metrics"; drawSpark("preSpark", preHist, "#eb6b34"); }\n'
        "    }"
    )
    assert old_met in html_doc, "metrics block anchor missing"
    html_doc = html_doc.replace(old_met, "    applyLiveMetrics(met);", 1)
    # Wire applyLiveMetrics right before refresh()
    html_doc = html_doc.replace(
        "refresh();\nsetInterval(refresh, 2500);",
        "const _initHash = (location.hash || \"\").replace(/^#/, \"\");\n"
        "if ([\"start\",\"presets\",\"setup\",\"tools\",\"launched\"].includes(_initHash)) showView(_initHash);\n"
        "refresh();\nsetInterval(refresh, 2500);",
        1,
    )
    old_ref = "async function refresh() {"
    assert old_ref in html_doc
    html_doc = html_doc.replace(old_ref, LAUNCHED_JS.strip() + "\n" + old_ref, 1)
    # Keep user-dragged VRAM slider sticky
    html_doc = html_doc.replace(
        "function onEhShare() {",
        "function onEhShare() {\n  ehManualShare = true;",
        1,
    )
    # Fix hostInfo missing _setHtml + replace refresh() with single-phase Promise.all() (zero 2-phase flash!)
    html_doc = html_doc.replace(
        "  grid.innerHTML = lastStatus.models.map(m => {",
        "  const _libHtml = lastStatus.models.map(m => {",
        1,
    )
    html_doc = html_doc.replace(
        "    </article>`;\n  }).join(\"\");",
        "    </article>`;\n  }).join(\"\");\n  if (grid.innerHTML !== _libHtml) grid.innerHTML = _libHtml;",
        1,
    )
    atomic_refresh = """async function refresh() {
  try {
    const [st, met, lg] = await Promise.all([
      fetch("/api/status").then(r => r.json()),
      fetch("/api/metrics").then(r => r.json()),
      fetch("/api/logs").then(r => r.json()),
    ]);
    lastStatus = st;
    const g = (st.gpus && st.gpus[0]) || null;
    const g0 = g || { name: "AMD GPU", vram_total_gib: null, vram_used_gib: null, temp_c: null, util_pct: null };
    const readyCount = st.models.filter(m => m.engine_present).length;

    // Single authoritative write for top status pill (no Idle -> Online flash!)
    const pill = document.getElementById("statusPill");
    if (pill) {
      let pt = "Idle", pc = "pill";
      if (st.process.running) {
        pt = "Running · " + st.process.model + (st.process.preset ? " (" + st.process.preset + ")" : "");
        pc = "pill ok";
        activeModel = st.process.model || activeModel;
      } else if (met.online && met.engine && met.engine.model) {
        pt = "Online · " + met.engine.model;
        pc = "pill ok";
      }
      if (pill.textContent !== pt) pill.textContent = pt;
      if (pill.className !== pc) pill.className = pc;
    }

    const tw = document.getElementById("tuneWarn");
    if (tw) {
      const disp = st.therock.warning ? "block" : "none";
      if (tw.style.display !== disp) tw.style.display = disp;
      if (st.therock.warning && tw.textContent !== st.therock.warning) tw.textContent = st.therock.warning;
    }

    _setText("trVal", st.therock.current || "Missing");
    if (!met.online || !(met.engine && met.engine.model)) {
      _setText("trSub", st.therock.tables && st.therock.tables.length ? "tables: " + st.therock.tables.join(", ") : "no sha16 table dir");
    }

    const pillHw = document.getElementById("hwPill");
    if (pillHw) _setText("hwPill", `${g ? g.name : "AMD GPU"}${g && g.vram_total_gib ? " · " + g.vram_total_gib + " GiB" : ""} · ${st.host.ram_total_gib} GiB RAM`);
    gpuLabel = g ? `${g.name}${g.vram_total_gib ? " (" + g.vram_total_gib + " GiB)" : ""}` : "AMD GPU";
    cpuLabel = `${st.host.cpu} · ${st.host.ram_total_gib} GiB RAM`;

    _setHtml("hostInfo",
      `<div><strong>GPU:</strong> ${escHtml(gpuLabel)}</div>` +
      (g && g.temp_c !== null ? `<div><strong>Temp:</strong> ${escHtml(g.temp_c)} °C · Util: ${escHtml(g.util_pct ?? "—")}%</div>` : "") +
      `<div><strong>CPU:</strong> ${escHtml(st.host.cpu)} (${escHtml(st.host.cores)} threads)</div>` +
      `<div><strong>RAM:</strong> ${escHtml(st.host.ram_avail_gib)} / ${escHtml(st.host.ram_total_gib)} GiB free</div>` +
      `<div><strong>State Dir:</strong> ${escHtml(st.state_dir)}</div>` +
      `<div><strong>Profiles:</strong> ${escHtml(st.state_dir)}${st.state_dir.includes(String.fromCharCode(92)) ? String.fromCharCode(92) + "profiles" + String.fromCharCode(92) : "/profiles/"}</div>` +
      `<div><strong>Repo:</strong> fgroo/NoTensorStrata</div>`
    );

    _setHtml("stepStrip", [
      ["01", "Engines", readyCount > 0 ? "READY" : "NEEDED", `${readyCount} / ${st.models.length} built`, readyCount > 0],
      ["02", "TheRock", st.therock.found ? "READY" : "NEEDED", st.therock.current || "Missing runtime", st.therock.found],
      ["03", "Tuning", st.therock.tuning_active ? "ACTIVE" : "OPTIONAL", st.therock.tables_current || (st.therock.tables.join(", ") || "No table found"), st.therock.tuning_active],
      ["04", "State Dir", "READY", st.state_dir.split(/[\\/]/).pop() + " · v2 schema", true],
    ].map(([n, t, b, d, ok]) => `<div class="step-card ${ok ? "ok" : "warn"}"><div class="actions" style="justify-content:space-between;"><span class="mono">${n}</span><span class="chip ${ok ? "ok" : "warn"}">${b}</span></div><div style="font-weight:700;">${escHtml(t)}</div><div class="mono">${escHtml(d)}</div></div>`).join(""));

    const fmtCat = document.getElementById("formatCatalog");
    if (fmtCat && !fmtCat._built) {
      fmtCat._built = true;
      fmtCat.innerHTML = st.models.map(m => {
        const engChip = m.uses_engram ? `<span class="chip warn">ENGRAM/PLE</span>` : `<span class="chip ok">NO ENGRAM</span>`;
        return `<div class="check-row" style="border-left:2px solid ${escHtml(m.accent)};padding-left:10px;display:flex;justify-content:space-between;align-items:center;gap:12px;">` +
          `<div><strong>${escHtml(m.name)}</strong> <span class="mono" style="color:var(--muted);">· ${escHtml(m.layout_format || m.notes)}</span>` +
          `<div class="mono" style="color:var(--faint);">Examples: ${escHtml(m.example_files || "—")} · Tool: ${escHtml(m.relayout_tool || "—")}</div></div>` +
          `${engChip}</div>`;
      }).join("");
    }

    // Only write offline gpuBar / gpuMeta / hwCards when live /metrics is NOT authoritative
    if (!met.online || !met.hardware) {
      const bw = (g0.util_pct ?? 0) + "%";
      const gb = document.getElementById("gpuBar");
      if (gb && gb.style.width !== bw) gb.style.width = bw;
      _setText("gpuMeta", `${g0.name}${g0.temp_c !== null && g0.temp_c !== undefined ? " · " + g0.temp_c + " °C" : ""}${g0.util_pct !== null && g0.util_pct !== undefined ? " · " + g0.util_pct + "% util" : ""}`);
      _setHtml("hwCards",
        `<div class="card" style="background:var(--surface2);"><div class="label">GPU</div><div style="font-weight:700;font-size:15px;">${escHtml(g0.name)}</div><div class="kv-row"><span>VRAM Total</span><span>${g0.vram_total_gib ?? "—"} GiB</span></div><div class="kv-row"><span>VRAM Used</span><span>${g0.vram_used_gib ?? "—"} GiB</span></div><div class="kv-row"><span>Temp / Util</span><span>${g0.temp_c ?? "—"} °C / ${g0.util_pct ?? "—"}%</span></div></div>` +
        `<div class="card" style="background:var(--surface2);"><div class="label">Host &amp; Runtime</div><div style="font-weight:700;font-size:15px;">${escHtml(st.host.cpu)}</div><div class="kv-row"><span>Threads</span><span>${st.host.cores}</span></div><div class="kv-row"><span>RAM Free / Total</span><span>${st.host.ram_avail_gib} / ${st.host.ram_total_gib} GiB</span></div><div class="kv-row"><span>Tables</span><span>${escHtml(st.therock.tables_current || st.therock.tables.join(", ") || "none")}</span></div></div>`
      );
    }

    const am = st.models.find(x => x.id === activeModel) || st.models[0];
    _setHtml("paramsList", am ? [
      ["Model", `${am.name} (${am.id})`],
      ["Engine", am.engine_path || "missing"],
      ["Endpoint", `http://127.0.0.1:${am.saved_port || 23420}/v1`],
      ["Context / KV", `${am.saved_ctx} · ${am.saved_kv}`],
      ["VRAM Reserve / KV Resident", `${am.saved_reserve_mib} MiB · ${am.saved_kv_resident}`],
      ["Drafter / Preset", `${am.saved_drafter} · ${am.saved_preset}`],
    ].map(([k, v]) => `<div class="kv-row"><span style="color:var(--muted);">${escHtml(k)}</span><span>${escHtml(String(v))}</span></div>`).join("") : "");

    _setHtml("checklist", [
      ["Hermetic TheRock Runtime", st.therock.found, st.therock.current || st.therock.warning || "Missing"],
      ["rocBLAS Tuning Table", st.therock.tuning_active, st.therock.tuning_active ? "Active (" + st.therock.tables.join(", ") + ")" : "UNTUNED"],
      ["Canonical Engines Built", readyCount === st.models.length, `${readyCount} / ${st.models.length} engines found`],
      ["Host State & Profiles Dir", true, `${st.state_dir} (schema v2)`],
    ].map(([t, ok, d]) => `<div class="chk"><div><strong>${escHtml(t)}</strong><div class="mono">${escHtml(d)}</div></div><span class="chip ${ok ? "ok" : "warn"}">${ok ? "OK" : "CHECK"}</span></div>`).join(""));

    const mSel = document.getElementById("cfgModel");
    if (!setupLoaded) {
      mSel.innerHTML = st.models.map(m => `<option value="${escHtml(m.id)}">${escHtml(m.name)} (${escHtml(m.id)})</option>`).join("");
      loadSetupForm(st.models[0].id);
      setupLoaded = true;
    }
    if (document.getElementById("view-presets")?.classList.contains("active")) renderLibrary();
    applyLiveMetrics(met);
    const qs = new URLSearchParams({ model: activeModel, decode: bestDec || "—", prefill: bestPre || "—", gpu: gpuLabel, cpu: cpuLabel });
    const sHref = "/api/share-card.svg?" + qs.toString();
    const sBtn = document.getElementById("shareBtn");
    if (sBtn && sBtn.getAttribute("href") !== sHref) sBtn.href = sHref;
    if (document.getElementById("view-launched")?.classList.contains("active") && (typeof ehState === "undefined" || ehState.source === "none" || Date.now() - (ehState._lastFetch || 0) > 10000)) {
      if (typeof ehState !== "undefined") ehState._lastFetch = Date.now();
      refreshExpertMap(false);
    }
    _setText("logs", stripAnsi((lg.lines || []).join(String.fromCharCode(10))));
  } catch (e) { console.error(e); }
}"""
    import re as _re
    m_ref = _re.search(r"async function refresh\(\) \{[\s\S]*?\n\}(?=\nconst _initHash)", html_doc)
    assert m_ref, "refresh() block not found"
    html_doc = html_doc[:m_ref.start()] + atomic_refresh + html_doc[m_ref.end():]
    old_doc_btn = """        <button class="primary" onclick="runTool('/api/doctor', {model: document.getElementById('cfgModel').value || 'q40'})">Run Doctor</button>"""
    if old_doc_btn in html_doc:
        html_doc = html_doc.replace(
            old_doc_btn,
            old_doc_btn + '\n        <button id="healToolBtn" onclick="runHeal(false)" style="border-color:var(--amber);color:var(--amber);">Heal (stop/free port)</button>',
            1,
        )
    return html_doc
