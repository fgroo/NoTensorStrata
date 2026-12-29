"""Expert Cache residency bar + Strata `serve/web/experts.js` host for `notstrata-ui`.

Reuses Strata's own `terminal/serve/web/experts.js` (`window.StrataExperts`)
and `serve/expert_heat.py` rank format directly (single-source-of-truth rule — zero
duplicate canvas or fabricated VRAM tile positions). When `expert_profile_save`
is not enabled, shows a plain VRAM/RAM residency bar and keeps `#experts-grid`
hidden with an honest one-line note.
"""

from __future__ import annotations

EXPERT_MAP_CSS = """
.eh-card{margin-top:14px;display:grid;gap:10px;}
.eh-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;}
.eh-meta{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
.eh-bar-wrap{height:14px;border-radius:7px;background:#181d1c;border:1px solid var(--line-soft);overflow:hidden;position:relative;}
.eh-bar-fill{height:100%;width:0%;background:linear-gradient(90deg,#267e5c,#35d494);transition:width .35s ease;}
.eh-bar-fill.sweep-launch{background-image:linear-gradient(120deg,rgba(255,255,255,.28) 25%,transparent 25%,transparent 50%,rgba(255,255,255,.28) 50%,rgba(255,255,255,.28) 75%,transparent 75%,transparent);background-size:28px 28px;animation:tv2Shift .75s linear infinite;}
.eh-bar-fill.sweep-stop{background:linear-gradient(90deg,#ba441c,#eb6b34);width:0%!important;transition:width .8s ease;}
.eh-bar-stats{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font:11.5px/1.3 "JetBrains Mono",ui-monospace,monospace;color:var(--muted);}
.eh-grid-wrap{width:100%;overflow:hidden;border-radius:6px;}
.eh-grid-wrap canvas{display:block;width:100%;cursor:crosshair;}
.eh-tip{min-height:16px;font:11px/1.3 "JetBrains Mono",ui-monospace,monospace;color:var(--mint);}
.eh-note{font:11px/1.35 "JetBrains Mono",ui-monospace,monospace;color:var(--faint);margin:0;}
"""

EXPERT_MAP_HTML = """    <section id="expertMapCard" class="card eh-card">
      <div class="eh-head">
        <div class="eh-meta">
          <div class="label" style="margin:0;">Expert Cache &amp; Strata Rank Matrix</div>
          <span id="ehSourcePill" class="pill">Checking…</span>
          <span id="ehStats" class="mono" style="color:var(--muted);">—</span>
        </div>
        <div class="actions">
          <button onclick="refreshExpertMap(true)">Refresh</button>
        </div>
      </div>
      <div class="eh-bar-wrap"><div id="ehBarFill" class="eh-bar-fill"></div></div>
      <div class="eh-bar-stats">
        <span id="ehBarLeft">Waiting for /metrics expert_slots…</span>
        <span id="ehBarRight"></span>
      </div>
      <div id="strataExpertsHost" hidden>
        <p id="experts-saved" class="eh-note"></p>
        <p id="experts-error" class="eh-note" style="color:var(--err);"></p>
        <div class="eh-grid-wrap"><canvas id="experts-grid" hidden></canvas></div>
        <div class="eh-bar-stats">
          <span>Rows: layers (top = L0) · Columns: experts · Brighter = used more often</span>
          <span id="experts-tip" class="eh-tip" aria-live="polite"></span>
        </div>
      </div>
      <p id="ehSaved" class="eh-note">Uses Strata's own <code>serve/web/experts.js</code> — shows per-expert ranks only when <code>expert_profile_save</code> or a saved <code>.learned.bin</code> exists.</p>
    </section>
"""

EXPERT_MAP_JS = """
let ehState = { source: "none", liveSlots: 0, liveExperts: 0, liveHit: null, liveOnline: false, liveGen: false, liveTps: 0, lastReqId: "", _started: false, _lastFetch: 0 };

function _ehUpdateBar(slots, experts, hitRate) {
  const fill = document.getElementById("ehBarFill");
  const left = document.getElementById("ehBarLeft");
  const right = document.getElementById("ehBarRight");
  const pill = document.getElementById("ehSourcePill");
  const st = document.getElementById("ehStats");
  if (experts > 0) {
    const pct = Math.max(0, Math.min(100, (slots / experts) * 100));
    const w = pct.toFixed(1) + "%";
    if (fill && fill.style.width !== w) fill.style.width = w;
    const ram = Math.max(0, experts - slots);
    const ltxt = `${slots.toLocaleString()} VRAM (${Math.round(pct)}%) · ${ram.toLocaleString()} RAM fallback`;
    if (left && left.textContent !== ltxt) left.textContent = ltxt;
    const stxt = `${slots.toLocaleString()}/${experts.toLocaleString()} experts`;
    if (st && st.textContent !== stxt) st.textContent = stxt;
  } else if (hitRate !== null && hitRate !== undefined) {
    const pct = Math.max(0, Math.min(100, Number(hitRate) * 100));
    const w = pct.toFixed(1) + "%";
    if (fill && fill.style.width !== w) fill.style.width = w;
    if (left) left.textContent = `VRAM hit rate ${pct.toFixed(1)}% (expert_slots unavailable)`;
  }
  const rtxt = (hitRate !== null && hitRate !== undefined) ? `last hit ${(Number(hitRate) * 100).toFixed(1)}%` : "";
  if (right && right.textContent !== rtxt) right.textContent = rtxt;
  if (pill && ehState.source !== "profile" && ehState.source !== "live") {
    const pt = ehState.liveGen ? `LIVE · ${Math.round(ehState.liveTps)} t/s` : (ehState.liveOnline ? "LIVE RESIDENCY" : "OFFLINE");
    const pc = ehState.liveOnline ? "pill ok" : "pill";
    if (pill.textContent !== pt) pill.textContent = pt;
    if (pill.className !== pc) pill.className = pc;
  }
}
function triggerEhSweep(mode) {
  const fill = document.getElementById("ehBarFill");
  if (!fill) return;
  fill.classList.remove("sweep-launch", "sweep-stop");
  void fill.offsetWidth;
  fill.classList.add(mode === "launch" ? "sweep-launch" : "sweep-stop");
  setTimeout(() => fill.classList.remove("sweep-launch", "sweep-stop"), 900);
}
async function refreshExpertMap(force) {
  const host = document.getElementById("strataExpertsHost");
  const pill = document.getElementById("ehSourcePill");
  const note = document.getElementById("ehSaved");
  if (!host || !window.StrataExperts) return;
  if (!ehState._wired) {
    ehState._wired = true;
    window.StrataExperts.init({
      headers: () => ({ "X-Strata-Expert-Format": "raw" }),
      timeStr: (t) => new Date(t).toLocaleTimeString(),
    });
  }
  try {
    const on = await window.StrataExperts.probe();
    host.hidden = !on;
    if (on) {
      ehState.source = "live";
      if (!ehState._started || force) {
        ehState._started = true;
        window.StrataExperts.start(host);
      }
      if (pill) { pill.textContent = "STRATA EXPERTS"; pill.className = "pill ok"; }
      if (note) note.textContent = "Rendered by Strata's serve/web/experts.js (exact learned ranks; darker/brighter = used more).";
    } else {
      ehState.source = "none";
      if (ehState._started) { window.StrataExperts.stop(); ehState._started = false; }
      _ehUpdateBar(ehState.liveSlots, ehState.liveExperts, ehState.liveHit);
      if (note) note.textContent = ehState.liveOnline
        ? "Per-expert rank matrix hidden: enable expert_profile_save in this model's config to show Strata's Experts matrix."
        : "Per-expert rank matrix hidden: no active expert_profile_save or saved ~/.notensor/profiles/*.learned.bin yet.";
    }
  } catch (e) { console.error(e); }
}
async function loadExpertHeat() {
  showView("launched");
  await refreshExpertMap(true);
  const el = document.getElementById("expertMapCard");
  if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
}
"""


def inject_experts(html_doc: str) -> str:
    """Inject the residency bar and Strata's own `serve/web/experts.js` into the shell."""
    html_doc = html_doc.replace(
        "</head>",
        '<script defer src="/serve-web/experts.js"></script>\n</head>',
        1,
    )
    html_doc = html_doc.replace(
        ":root {",
        ":root { --st-accent: #35d494; ",
        1,
    )
    old_fn = (
        'async function loadExpertHeat() {\n'
        '  const res = await (await fetch("/api/expert-heat")).json();\n'
        '  showView("tools");\n'
        '  document.getElementById("toolOut").textContent = JSON.stringify(res, null, 2);\n'
        '}'
    )
    if old_fn in html_doc:
        html_doc = html_doc.replace(old_fn, EXPERT_MAP_JS.strip(), 1)
    html_doc = html_doc.replace("</style>", EXPERT_MAP_CSS.strip() + "\n</style>", 1)
    anchor = '    <section class="card">\n      <div class="actions" style="justify-content:space-between;margin-bottom:8px;">'
    if anchor in html_doc:
        html_doc = html_doc.replace(anchor, EXPERT_MAP_HTML + anchor, 1)
    show_anchor = (
        'function showView(name) {\n'
        '  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));\n'
        '  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === name));\n'
        '}'
    )
    if show_anchor in html_doc:
        hook = '  try { if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name); } catch (e) {} if (name === "launched") { setTimeout(() => refreshExpertMap(false), 40); }\n}'
        html_doc = html_doc.replace(show_anchor, show_anchor[:-1] + hook, 1)
    return html_doc
