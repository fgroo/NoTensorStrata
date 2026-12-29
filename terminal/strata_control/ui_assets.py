"""HTML/CSS/JS shell and SVG card renderers for the NoTensorStrata local web UI."""

from __future__ import annotations

import html
import os
import time

from strata_control.ui_actions import MODEL_META
from strata_control.ui_experts import inject_experts
from strata_control.ui_launched import inject_launched


def render_mascot_fallback_svg(model_id: str) -> str:
    meta = MODEL_META[model_id]
    accent = meta["accent"]
    short = html.escape(meta["short"])
    cap = html.escape(meta["mascot_caption"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="220" viewBox="0 0 320 220">'
        f'<rect width="320" height="220" rx="14" fill="#111313" stroke="#343939"/>'
        f'<circle cx="160" cy="100" r="56" fill="{accent}" fill-opacity="0.18" stroke="{accent}"/>'
        f'<text x="160" y="106" text-anchor="middle" font-family="monospace" font-size="18" font-weight="700" fill="#f0f1ed">{short}</text>'
        f'<text x="160" y="192" text-anchor="middle" font-family="monospace" font-size="11" fill="#8a8d91">{cap}</text>'
        f"</svg>"
    )


def render_share_card_svg(
    model: str,
    decode_tps: str,
    prefill_tps: str,
    gpu_name: str,
    cpu_name: str = "",
) -> str:
    esc = html.escape
    m = esc((model or "Qwen4-35B-A3B")[:48])
    dec = esc((decode_tps or "—")[:16])
    pre = esc((prefill_tps or "—")[:16])
    gpu = esc((gpu_name or "AMD RDNA2 GPU")[:56])
    plat = "Windows" if os.name == "nt" else "Linux"
    cpu = esc((cpu_name or f"{plat} · Hermetic TheRock")[:64])
    date_txt = time.strftime("%d %b %Y")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="NoTensorStrata Benchmark Card">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a0b0b"/>
      <stop offset="55%" stop-color="#111313"/>
      <stop offset="100%" stop-color="#0d1110"/>
    </linearGradient>
    <linearGradient id="top" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#eb6b34"/>
      <stop offset="50%" stop-color="#35d494"/>
      <stop offset="100%" stop-color="#c0c2c4"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect width="1200" height="4" fill="url(#top)"/>
  <g opacity="0.14" stroke="#343939" stroke-width="1">
    <path d="M0 120 Q420 90 780 140 T1200 110" fill="none"/>
    <path d="M0 240 Q420 210 780 265 T1200 220" fill="none" stroke="#35d494"/>
    <path d="M0 370 Q420 330 780 400 T1200 355" fill="none" stroke="#35d494"/>
    <path d="M0 490 Q420 465 780 510 T1200 480" fill="none" stroke="#eb6b34"/>
  </g>
  <rect x="72" y="56" width="54" height="54" rx="10" fill="#171919" stroke="#343939" stroke-width="1.8"/>
  <rect x="89" y="66" width="27" height="5.8" rx="2" fill="#eb6b34"/>
  <rect x="82" y="75.5" width="30.4" height="5.8" rx="2" fill="#35d494"/>
  <rect x="86" y="85" width="30.4" height="5.8" rx="2" fill="#eef1f3"/>
  <rect x="82" y="94.5" width="22.8" height="5.8" rx="2" fill="#6e7373"/>
  <text x="144" y="92" font-family="Onest, Inter, 'Segoe UI', sans-serif" font-size="42" font-weight="700" letter-spacing="-0.8" fill="#c0c2c4">NoTensorStrata</text>
  <text x="145" y="112" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="13" fill="#8a8d91">consumer AMD RDNA1/2 · hermetic TheRock</text>
  <rect x="492" y="66" width="136" height="30" rx="15" fill="#0e241c" stroke="#35d494" stroke-opacity="0.5"/>
  <text x="560" y="86" text-anchor="middle" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="13" font-weight="600" fill="#35d494">SESSION PEAK</text>
  <text x="72" y="198" font-family="Onest, Inter, 'Segoe UI', sans-serif" font-size="40" font-weight="600" fill="#f0f1ed">{m}</text>
  <circle cx="77" cy="276" r="5" fill="#35d494"/>
  <text x="92" y="281" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="14" letter-spacing="1.4" fill="#9da3a0">BEST DECODE</text>
  <text x="72" y="366" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="78" font-weight="700" fill="#f0f1ed">{dec}</text>
  <text x="72" y="396" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="18" fill="#676e6b">tok/s</text>
  <circle cx="485" cy="276" r="5" fill="#eb6b34"/>
  <text x="500" y="281" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="14" letter-spacing="1.4" fill="#9da3a0">BEST PREFILL</text>
  <text x="480" y="366" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="78" font-weight="700" fill="#f0f1ed">{pre}</text>
  <text x="480" y="396" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="18" fill="#676e6b">tok/s</text>
  <text x="72" y="468" font-family="Onest, Inter, 'Segoe UI', sans-serif" font-size="22" fill="#9da3a0">{gpu}</text>
  <text x="72" y="500" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="15" fill="#676e6b">{cpu}</text>
  <line x1="72" y1="554" x2="1128" y2="554" stroke="#262a2a" stroke-width="1"/>
  <text x="72" y="586" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="14" fill="#676e6b">{esc(date_txt)} · {plat} · hermetic TheRock</text>
  <text x="1128" y="586" text-anchor="end" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="14" fill="#8a8d91">NOTENSORSTRATA · LOCAL MOE</text>
  <text x="1128" y="608" text-anchor="end" font-family="'JetBrains Mono', ui-monospace, monospace" font-size="12" fill="#676e6b">fgroo/NoTensorStrata</text>
</svg>
"""


_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NoTensorStrata — Local Launcher</title>
<style>
  @font-face { font-family: "Onest"; src: url("/fonts/Onest-Regular.ttf") format("truetype"); font-weight: 400; font-display: swap; }
  @font-face { font-family: "Onest"; src: url("/fonts/Onest-SemiBold.ttf") format("truetype"); font-weight: 600; font-display: swap; }
  @font-face { font-family: "Onest"; src: url("/fonts/Onest-Bold.ttf") format("truetype"); font-weight: 700; font-display: swap; }
  @font-face { font-family: "Manjari"; src: url("/fonts/Manjari-Regular.ttf") format("truetype"); font-weight: 400; font-display: swap; }
  @font-face { font-family: "Manjari"; src: url("/fonts/Manjari-Bold.ttf") format("truetype"); font-weight: 700; font-display: swap; }
  @font-face { font-family: "JetBrains Mono"; src: url("/fonts/JetBrainsMono-Regular.ttf") format("truetype"); font-weight: 400; font-display: swap; }
  :root {
    --bg: #0a0b0b; --surface: #111313; --surface2: #181b1b;
    --line: #343939; --line-soft: #262a2a;
    --text: #f0f1ed; --ps1: #c0c2c4; --muted: #9da3a0; --faint: #676e6b;
    --ember: #eb6b34; --mint: #35d494; --amber: #e6b34b; --err: #f17873;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.45 __UI_FONT_STACK__; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; padding: 12px 24px; border-bottom: 1px solid var(--line-soft); background: var(--bg); }
  .brand { display: flex; align-items: center; gap: 12px; }
  .wordmark { font-size: 22px; font-weight: 700; letter-spacing: -0.4px; color: var(--ps1); }
  .sub { font: 11px/1.2 "JetBrains Mono", ui-monospace, monospace; color: var(--muted); }
  nav { display: flex; gap: 6px; align-items: center; }
  .tab { background: transparent; border: none; border-bottom: 2.5px solid transparent; border-radius: 0; padding: 10px 14px; color: var(--muted); font: 600 13px/1 inherit; cursor: pointer; }
  .tab:hover { color: var(--text); }
  .tab.active { color: var(--text); border-bottom-color: var(--ember); }
  .pill { padding: 4px 10px; border-radius: 999px; font: 12px/1.2 "JetBrains Mono", ui-monospace, monospace; border: 1px solid var(--line); color: var(--muted); }
  .pill.ok { color: var(--mint); border-color: rgba(53,212,148,.45); background: #0e241c; }
  .pill.warn { color: var(--amber); border-color: rgba(230,179,75,.45); background: #292010; }
  main { max-width: 1320px; margin: 0 auto; padding: 20px 24px 42px; display: grid; gap: 16px; }
  .view { display: none; gap: 16px; }
  .view.active { display: grid; }
  .banner { border: 1px solid rgba(230,179,75,.5); background: #292010; color: var(--amber); border-radius: 8px; padding: 10px 14px; font-size: 13px; display: none; }
  .library-grid { display: flex; flex-wrap: wrap; justify-content: center; gap: 18px; }
  .poster { width: 340px; max-width: 100%; background: var(--surface); border: 1px solid var(--line-soft); border-radius: 14px; overflow: hidden; display: flex; flex-direction: column; transition: transform .16s ease, border-color .16s ease; }
  .poster:hover { transform: translateY(-3px); border-color: var(--line); }
  .poster-art { width: 100%; aspect-ratio: 320 / 220; background: #0d0f0f; display: block; object-fit: contain; border-bottom: 1px solid var(--line-soft); }
  .poster-body { padding: 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
  .poster-title { font-size: 16px; font-weight: 700; color: var(--text); }
  .poster-sub { font: 11px/1.3 "JetBrains Mono", ui-monospace, monospace; color: var(--muted); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { font: 10.5px/1.2 "JetBrains Mono", ui-monospace, monospace; padding: 3px 7px; border-radius: 5px; background: var(--surface2); border: 1px solid var(--line-soft); color: var(--muted); }
  .chip.ok { color: var(--mint); border-color: rgba(53,212,148,.4); background: #0e241c; }
  .chip.warn { color: var(--amber); border-color: rgba(230,179,75,.4); background: #292010; }
  .poster-foot { display: flex; gap: 8px; margin-top: auto; padding-top: 6px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; align-items: stretch; }
  .card { background: var(--surface); border: 1px solid var(--line-soft); border-radius: 10px; padding: 16px; }
  .label { font: 11px/1.2 "JetBrains Mono", ui-monospace, monospace; letter-spacing: 0.9px; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
  .hero { font: 700 32px/1.1 "JetBrains Mono", ui-monospace, monospace; color: var(--text); }
  .unit { font: 13px/1 "JetBrains Mono", ui-monospace, monospace; color: var(--faint); margin-left: 6px; }
  .mono { font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 12px; color: var(--muted); }
  .checklist { display: grid; gap: 10px; }
  .chk { display: flex; align-items: center; justify-content: space-between; padding: 12px 14px; border-radius: 8px; border: 1px solid var(--line-soft); background: var(--surface2); }
  .form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  label.fld { display: grid; gap: 5px; font-size: 12px; color: var(--muted); }
  select, input[type=number], input[type=text] { background: var(--surface2); color: var(--text); border: 1px solid var(--line); border-radius: 7px; padding: 8px 10px; font: 13px/1.2 "JetBrains Mono", ui-monospace, monospace; }
  button, a.btn { cursor: pointer; background: var(--surface2); color: var(--text); border: 1px solid var(--line); border-radius: 7px; padding: 8px 14px; min-height: 36px; font: 600 12px/1.2 inherit; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; gap: 6px; }
  button.primary { background: var(--ember); color: #0a0b0b; border-color: var(--ember); }
  button.mint { background: #0e241c; color: var(--mint); border-color: rgba(53,212,148,.5); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  pre { margin: 0; background: #070808; color: #d7e0ea; border: 1px solid var(--line-soft); border-radius: 8px; padding: 12px 14px; height: 260px; overflow: auto; font: 12px/1.5 "JetBrains Mono", ui-monospace, monospace; white-space: pre-wrap; word-break: break-word; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .grid4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  .step-card { background: var(--surface); border: 1px solid var(--line-soft); border-radius: 10px; padding: 12px 14px; display: grid; gap: 4px; }
  .step-card.ok { border-top: 2px solid var(--mint); }
  .step-card.warn { border-top: 2px solid var(--amber); }
  .subtabs { display: flex; gap: 4px; border-bottom: 1px solid var(--line-soft); margin-bottom: 12px; }
  .subtab { background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0; padding: 8px 12px; min-height: 32px; color: var(--muted); font: 600 12px/1 inherit; }
  .subtab.active { color: var(--text); border-bottom-color: var(--ember); }
  .subview { display: none; }
  .subview.active { display: block; }
  .spark { width: 100%; height: 54px; display: block; margin-top: 8px; }
  .meter { height: 6px; border-radius: 4px; background: var(--surface2); overflow: hidden; margin-top: 6px; }
  .meter > i { display: block; height: 100%; background: var(--mint); }
  .kv-row { display: flex; justify-content: space-between; gap: 10px; padding: 6px 0; border-bottom: 1px solid var(--line-soft); font: 12px/1.3 "JetBrains Mono", ui-monospace, monospace; }
  @media (max-width: 900px) { .grid4, .grid3, .grid2, .form-grid { grid-template-columns: 1fr; } }
.tv2-tbl th,.tv2-tbl td{text-align:left;padding:5px 8px;white-space:nowrap;}
@keyframes tv2Shift{0%{background-position:0 0;}100%{background-position:28px 0;}}
@keyframes tv2Pulse{0%,100%{opacity:1;transform:scale(1);}50%{opacity:.45;transform:scale(.82);}}
@keyframes tv2RowIn{0%{background:rgba(53,212,148,.22);}100%{background:transparent;}}
.meter i.running{background-image:linear-gradient(120deg,rgba(255,255,255,.18) 25%,transparent 25%,transparent 50%,rgba(255,255,255,.18) 50%,rgba(255,255,255,.18) 75%,transparent 75%,transparent);background-size:28px 28px;animation:tv2Shift .85s linear infinite;}
.tv2-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--mint);margin-right:6px;vertical-align:middle;animation:tv2Pulse 1.1s ease-in-out infinite;}
.tv2-row-new{animation:tv2RowIn 1.4s ease-out;}
</style>
</head>
<body>
<header>
  <div class="brand">
    <svg width="38" height="38" viewBox="0 0 32 32" aria-hidden="true">
      <rect x="1.5" y="1.5" width="29" height="29" rx="6" fill="#171919" stroke="#343939" stroke-width="1.2"/>
      <rect x="10.6" y="6.8" width="14.5" height="3.2" rx="1.1" fill="#eb6b34"/>
      <rect x="6.5" y="11.9" width="16.4" height="3.2" rx="1.1" fill="#35d494"/>
      <rect x="8.8" y="17.0" width="16.4" height="3.2" rx="1.1" fill="#eef1f3"/>
      <rect x="6.5" y="22.1" width="12.3" height="3.2" rx="1.1" fill="#6e7373"/>
    </svg>
    <div>
      <div class="wordmark">NoTensorStrata</div>
      <div class="sub">consumer AMD RDNA1/2 · hermetic TheRock · Local Launcher</div>
    </div>
  </div>
  <nav>
    <button class="tab" data-view="start" onclick="showView('start')">Getting Started</button>
    <button class="tab active" data-view="presets" onclick="showView('presets')">Presets</button>
    <button class="tab" data-view="setup" onclick="showView('setup')">Setup</button>
    <button class="tab" data-view="tools" onclick="showView('tools')">Tools</button>
    <button class="tab" data-view="launched" onclick="showView('launched')">Launched</button>
  </nav>
  <div id="statusPill" class="pill">Idle</div>
</header>
<main>
  <div id="tuneWarn" class="banner"></div>

  <!-- VIEW: PRESETS (Games-Launcher Library) -->
  <section id="view-presets" class="view active">
    <div class="actions" style="justify-content:space-between;">
      <div>
        <div class="label" style="margin:0;">Model Library · Presets</div>
        <div class="mono">Pick a mascot card, choose a preset posture, and launch straight onto RDNA1/2.</div>
      </div>
      <div class="actions">
        <span class="mono">Global preset:</span>
        <select id="globalPreset" onchange="renderLibrary()">
          <option value="balanced">Balanced</option>
          <option value="fast_prefill">Fast Prefill</option>
          <option value="long_context">Long Context</option>
          <option value="strict_parity">Strict Parity (FP16 ref)</option>
        </select>
      </div>
    </div>
    <div id="libraryGrid" class="library-grid"></div>
  </section>

  <!-- VIEW: GETTING STARTED -->
  <section id="view-start" class="view">
    <div class="actions" style="justify-content:space-between;">
      <div>
        <div class="label" style="margin:0;">First-Run Pre-Flight</div>
        <div style="font-size:20px;font-weight:700;">Ready to run locally.</div>
      </div>
      <div id="hwPill" class="pill ok">Detecting GPU…</div>
    </div>
    <div id="stepStrip" class="grid4"></div>
    <div class="card">
      <div class="label">Checklist Details</div>
      <div id="checklist" class="checklist"></div>
    </div>
    <div class="card">
      <div class="label">Supported Model Formats &amp; Relayout Paths</div>
      <div id="formatCatalog" class="checklist"></div>
    </div>
  </section>

  <!-- VIEW: SETUP -->
  <section id="view-setup" class="view">
    <div class="grid2">
      <div class="card" style="display:flex;flex-direction:column;">
        <div class="label">Model Folder Auto-Detect</div>
        <div style="display:flex;gap:8px;margin-bottom:8px;">
          <input id="inspectPath" type="text" placeholder="Paste model folder (pack / .fq4.json / .strata / GGUF)" style="flex:1;"/>
          <button onclick="inspectModelFolder()">Inspect Folder</button>
        </div>
        <div id="inspectResult" class="mono" style="margin-bottom:14px;color:var(--faint);min-height:18px;">Auto-detects model family, drafter (DFlash2 / MTP / DSpark / FQ4 / DMTP5), and engram/PLE.</div>
        <div class="label">Model Setup (schema v2)</div>
        <div class="form-grid">
          <label class="fld">Model Family
            <select id="cfgModel" onchange="loadSetupForm(this.value)"></select>
          </label>
          <label class="fld" id="cfgQuantWrap" style="display:none;">Quantization
            <select id="cfgQuant" onchange="onSetupQuantChange(this.value)"></select>
          </label>
          <label class="fld">Preset Mode
            <select id="cfgPreset">
              <option value="balanced">Balanced</option>
              <option value="fast_prefill">Fast Prefill</option>
              <option value="long_context">Long Context</option>
              <option value="strict_parity">Strict Parity</option>
            </select>
          </label>
          <label class="fld">KV Cache Format
            <select id="cfgKv"></select>
          </label>
          <label class="fld">Max Context
            <input id="cfgCtx" type="number" min="1024" max="1048576" step="1024" value="262144"/>
          </label>
          <label class="fld">VRAM Reserve (MiB)
            <input id="cfgReserve" type="number" min="256" max="16384" step="128" value="2048"/>
          </label>
          <label class="fld">KV Resident Tokens
            <input id="cfgKvRes" type="number" min="0" max="1048576" step="4096" value="32768"/>
          </label>
          <label class="fld">Drafter Mode
            <select id="cfgDrafter">
              <option value="auto">auto</option>
              <option value="dflash2">dflash2</option>
              <option value="mtp">mtp</option>
              <option value="dspark">dspark</option>
              <option value="none">none</option>
              <option value="on">on</option>
              <option value="off">off</option>
            </select>
          </label>
          <label class="fld">Server Port
            <input id="cfgPort" type="number" min="1024" max="65535" value="23420"/>
          </label>
          <label class="fld" style="grid-column:span 2;">Drafter Path (pack / mtp-rt / .gguf / .fq4.json / .strata)
            <div style="display:flex;gap:8px;align-items:center;">
              <input id="cfgDraftPath" type="text" placeholder="auto-detect (dflash2 / mtp-rt / dspark / .fq4.json / .strata)" style="flex:1;"/>
              <label class="mono" style="white-space:nowrap;font-size:11px;display:inline-flex;align-items:center;gap:5px;"><input id="cfgDraftBuiltin" type="checkbox" checked onchange="toggleDraftPath()"/> built-in / auto</label>
            </div>
          </label>
          <label class="fld" style="grid-column:1 / -1;">Runtime &amp; Engram / PLE
            <div class="actions" style="padding-top:6px;gap:18px;">
              <label class="mono"><input id="cfgStrict" type="checkbox" checked/> Hermetic strict</label>
              <label id="cfgEngramWrap" class="mono" style="display:inline-flex;align-items:center;gap:6px;"><input id="cfgEngram" type="checkbox" checked/> Use Engram / PLE shard <span id="cfgEngramHint" style="color:var(--faint);"></span></label>
            </div>
          </label>
        </div>
        <div class="actions" style="margin-top:16px;">
          <button class="mint" onclick="saveSetup()">Save Setup JSON</button>
          <button class="primary" onclick="launchFromSetup()">Save &amp; Launch</button>
          <button onclick="previewProfile()">Preview Profile Env</button>
          <span id="saveMsg" class="mono"></span>
        </div>
      </div>
      <div class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div>
          <div class="label">Host &amp; State</div>
          <div id="hostInfo" class="mono" style="display:grid;gap:6px;"></div>
        </div>
        <div id="modelFormatBox" style="background:var(--surface2);border:1px solid var(--line-soft);border-radius:8px;padding:10px 12px;display:grid;gap:4px;"></div>
        <div style="display:flex;flex-direction:column;flex:1;">
          <div class="label">Resolved model_profiles Env</div>
          <pre id="profilePreview" style="height:290px;max-height:290px;overflow:auto;">Click "Preview Profile Env" to inspect exact env vars and pcie_frac.</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- VIEW: TOOLS -->
  <section id="view-tools" class="view">
    <div class="card" style="display:grid;gap:12px;margin-bottom:14px;">
      <div class="actions" style="justify-content:space-between;">
        <div>
          <div class="label" style="margin:0;">rocBLAS Tuner</div>
          <div class="mono" style="color:var(--faint);">FP32 ref · outlier check · L2 flush · paired bootstrap CI · STRATA_ROCBLAS_TUNING_V2</div>
        </div>
        <span id="tuneV2Badge" class="pill">checking…</span>
      </div>
      <div class="form-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));">
        <label class="fld">Geometry
          <select id="tv2Geom">
            <option value="q4_lite">q4_lite (Qwen4)</option>
            <option value="flash_next">flash_next (Qwen3.8 FN)</option>
            <option value="custom">custom (--case only)</option>
          </select>
        </label>
        <label class="fld">Min Gain
          <input id="tv2MinGain" type="number" min="1.0" max="10.0" step="0.01" value="1.05"/>
        </label>
        <label class="fld">CI Level
          <input id="tv2Ci" type="number" min="0.5" max="0.999" step="0.01" value="0.95"/>
        </label>
        <label class="fld">Paired Rounds
          <input id="tv2Rounds" type="number" min="3" max="64" step="1" value="8"/>
        </label>
        <label class="fld">L2 Flush (MiB)
          <input id="tv2L2" type="number" min="0" max="1024" step="32" value="128"/>
        </label>
        <label class="fld">Note
          <input id="tv2Note" type="text" placeholder="e.g. shell5-v3 rx6800"/>
        </label>
      </div>
      <label class="fld">Custom --case rows (one T,N,K,ldy per line — for Glimmer / NemoChonk / Inkling or extra buckets)
        <textarea id="tv2Cases" rows="2" placeholder="512,6656,19968,6656" style="background:var(--surface2);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px 10px;font:12px/1.4 'JetBrains Mono',ui-monospace,monospace;"></textarea>
      </label>
      <div class="actions" style="justify-content:space-between;flex-wrap:wrap;">
        <div class="actions" style="gap:16px;">
          <label class="mono"><input id="tv2Refine" type="checkbox"/> --refine-midpoints</label>
          <label class="mono"><input id="tv2NoOutliers" type="checkbox"/> --no-outliers</label>
        </div>
        <div class="actions">
          <button class="primary" id="tv2StartBtn" onclick="startTuneV2()">Start Sweep</button>
          <button id="tv2StopBtn" onclick="stopTuneV2()">Stop</button>
          <button onclick="refreshTuneV2()">Refresh Status</button>
        </div>
      </div>
      <div style="display:grid;gap:6px;">
        <div class="actions" style="justify-content:space-between;"><span id="tv2Meta" class="mono" style="color:var(--muted);">Idle</span><span id="tv2Pct" class="mono">0%</span></div>
        <div class="meter"><i id="tv2Bar" style="width:0%"></i></div>
      </div>
      <div style="max-height:170px;overflow:auto;border:1px solid var(--line-soft);border-radius:7px;background:var(--surface2);">
        <table class="tv2-tbl" style="width:100%;border-collapse:collapse;font:11.5px/1.5 'JetBrains Mono',ui-monospace,monospace;">
          <thead><tr style="color:var(--faint);text-align:left;border-bottom:1px solid var(--line-soft);"><th style="padding:5px 8px;">Shape (T,N,K)</th><th>Sol</th><th>Def ms</th><th>Win ms</th><th>Gain</th><th>95% CI</th><th>RF%</th><th>Flags</th></tr></thead>
          <tbody id="tv2Rows"><tr><td colspan="8" style="padding:8px;color:var(--faint);">No sweep rows yet.</td></tr></tbody>
        </table>
      </div>
      <pre id="tv2Log" style="height:120px;">Ready — edit parameters above and click Start Sweep.</pre>
    </div>
    <div class="card" style="display:grid;gap:12px;">
      <div class="label">Health, Migration &amp; Adaptive Tuning Tools</div>
      <div class="actions">
        <button class="primary" onclick="runTool('/api/doctor', {model: document.getElementById('cfgModel').value || 'q40'})">Run Doctor</button>
        <button onclick="runTool('/api/migrate', null)">Check Config Migration</button>
        <button onclick="applyMigrate()">Apply Migration (backup)</button>
        <button onclick="runTool('/api/tune/plan?model=' + encodeURIComponent(document.getElementById('cfgModel').value || 'q40'), null)">Tune Plan</button>
        <button class="mint" onclick="runTool('/api/diagnostics', {model: document.getElementById('cfgModel').value || 'q40'})">Export Diagnostics Bundle</button>
      </div>
      <pre id="toolOut" style="height:390px;">Choose a diagnostic or migration action above.</pre>
    </div>
  </section>

  <!-- VIEW: LAUNCHED -->
  <section id="view-launched" class="view">
    <section class="grid3">
      <div class="card">
        <div class="actions" style="justify-content:space-between;"><div class="label" style="margin:0;">Decode</div><span id="decPeak" class="mono">peak —</span></div>
        <div><span id="decVal" class="hero">—</span><span class="unit">tok/s</span></div>
        <div id="decSub" class="mono">waiting for server</div>
        <svg id="decSpark" class="spark" viewBox="0 0 240 54" preserveAspectRatio="none"></svg>
      </div>
      <div class="card">
        <div class="actions" style="justify-content:space-between;"><div class="label" style="margin:0;">Prefill</div><span id="prePeak" class="mono">peak —</span></div>
        <div><span id="preVal" class="hero">—</span><span class="unit">tok/s</span></div>
        <div id="preSub" class="mono">waiting for server</div>
        <svg id="preSpark" class="spark" viewBox="0 0 240 54" preserveAspectRatio="none"></svg>
      </div>
      <div class="card">
        <div class="label">TheRock &amp; GPU</div>
        <div id="trVal" class="hero" style="font-size:18px;word-break:break-word;">—</div>
        <div id="trSub" class="mono"></div>
        <div class="meter"><i id="gpuBar" style="width:0%"></i></div>
        <div id="gpuMeta" class="mono" style="margin-top:6px;">Idle</div>
      </div>
    </section>
    <section class="card">
      <div class="actions" style="justify-content:space-between;margin-bottom:8px;">
        <div class="subtabs" style="margin:0;border:none;">
          <button class="subtab active" data-sub="logs" onclick="showSub('logs')">Logs</button>
          <button class="subtab" data-sub="hw" onclick="showSub('hw')">Hardware</button>
          <button class="subtab" data-sub="params" onclick="showSub('params')">Params</button>
        </div>
        <div class="actions">
          <button id="stopBtn" onclick="stopServer()">Stop</button>
          <button onclick="copyCurl()">Copy cURL</button>
          <a class="btn" href="/api/logs/download" download="notensorstrata-ui.log">Download Log</a>
          <button onclick="loadExpertHeat()">Expert Heat</button>
          <a id="shareBtn" class="btn" href="/api/share-card.svg" download="notensorstrata-card.svg">Share SVG</a>
        </div>
      </div>
      <div id="sub-logs" class="subview active"><pre id="logs"></pre></div>
      <div id="sub-hw" class="subview"><div id="hwCards" class="grid2"></div></div>
      <div id="sub-params" class="subview"><div id="paramsList"></div></div>
    </section>
  </section>
</main>
<script>
let lastStatus = null, bestDec = "", bestPre = "", gpuLabel = "", cpuLabel = "", activeModel = "q40", setupLoaded = false, decHist = [], preHist = [], selectedQuants = {};
function onSetupQuantChange(val) {
  const mid = document.getElementById("cfgModel").value;
  if (mid && val) selectedQuants[mid] = val;
}
function onCardQuantChange(mid, val) {
  if (mid && val) selectedQuants[mid] = val;
  const mSel = document.getElementById("cfgModel");
  const qSel = document.getElementById("cfgQuant");
  if (mSel && qSel && mSel.value === mid && [...qSel.options].some(o => o.value === val)) qSel.value = val;
}
function showSub(n) { document.querySelectorAll(".subview").forEach(v => v.classList.toggle("active", v.id === "sub-" + n)); document.querySelectorAll(".subtab").forEach(t => t.classList.toggle("active", t.dataset.sub === n)); }
function drawSpark(id, vals, col) { const el = document.getElementById(id); if (!el) return; if (!vals.length) { el.innerHTML = `<line x1="0" y1="50" x2="240" y2="50" stroke="#262a2a" stroke-width="1"/>`; return; } const mx = Math.max(...vals, 1); const pts = vals.map((v, i) => `${vals.length===1?240:(i/(vals.length-1))*240},${50-(v/mx)*44}`).join(" "); el.innerHTML = `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>`; }
function stripAnsi(s) {
  return String(s ?? "").replace(/\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))/g, "").replace(/\r\n/g, "\n").replace(/\r/g, "");
}
function escHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}
function showView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === name));
}
async function postJson(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}
async function startModel(id, preset, port, quantTag) {
  activeModel = id;
  const body = { model: id, preset: preset || document.getElementById("globalPreset").value, port: port || 23420 };
  const q = quantTag || selectedQuants[id] || "";
  if (q) body.quant_tag = q;
  await postJson("/api/start", body);
  showView("launched");
  await refresh();
}
async function stopServer() {
  await postJson("/api/stop", {});
  await refresh();
}
function openConfigure(id) {
  loadSetupForm(id);
  showView("setup");
}
function loadSetupForm(id) {
  if (!lastStatus) return;
  const m = lastStatus.models.find(x => x.id === id) || lastStatus.models[0];
  if (!m) return;
  document.getElementById("cfgModel").value = m.id;
  const qWrap = document.getElementById("cfgQuantWrap");
  const qSel = document.getElementById("cfgQuant");
  if (qWrap && qSel) {
    const qChoices = Array.isArray(m.quant_choices) ? m.quant_choices : [];
    if (qChoices.length) {
      qWrap.style.display = "";
      qSel.innerHTML = qChoices.map(q => `<option value="${escHtml(q.tag)}">${escHtml(q.label)} (${escHtml(q.tag)})${q.installed ? " [ready]" : " [not packed]"}</option>`).join("");
      const wantQ = selectedQuants[m.id] || m.saved_quant || m.default_quant || qChoices[0].tag;
      qSel.value = [...qSel.options].some(o => o.value === wantQ) ? wantQ : qChoices[0].tag;
      selectedQuants[m.id] = qSel.value;
    } else {
      qWrap.style.display = "none";
      qSel.innerHTML = "";
    }
  }
  document.getElementById("cfgPreset").value = m.saved_preset || "balanced";
  const kvSel = document.getElementById("cfgKv");
  kvSel.innerHTML = m.kv_choices.map(k => `<option value="${escHtml(k)}">${escHtml(k)}</option>`).join("");
  kvSel.value = m.saved_kv || m.default_kv;
  document.getElementById("cfgCtx").value = m.saved_ctx || m.default_ctx;
  document.getElementById("cfgReserve").value = m.saved_reserve_mib || 2048;
  document.getElementById("cfgKvRes").value = (m.saved_kv_resident !== undefined ? m.saved_kv_resident : ((m.id === "q40" || m.id === "q38") ? 32768 : 0));
  const dSel = document.getElementById("cfgDrafter");
  if (m.id === "q40" || m.id === "q38") {
    dSel.innerHTML = `<option value="auto">auto</option><option value="dflash2">dflash2</option><option value="mtp">mtp</option><option value="dspark">dspark</option><option value="none">none</option>`;
    dSel.value = ["auto", "dflash2", "mtp", "dspark", "none"].includes(m.saved_drafter) ? m.saved_drafter : "auto";
  } else if (m.id === "inkling2mini") {
    dSel.innerHTML = `<option value="auto">auto</option><option value="dflash2">dflash2</option><option value="dspark">dspark</option><option value="none">none</option>`;
    dSel.value = ["auto", "dflash2", "dspark", "none"].includes(m.saved_drafter) ? m.saved_drafter : "auto";
  } else {
    dSel.innerHTML = `<option value="on">on</option><option value="off">off</option>`;
    dSel.value = m.saved_draft !== false ? "on" : "off";
  }
  document.getElementById("cfgPort").value = m.saved_port || 23420;
  const dpEl = document.getElementById("cfgDraftPath");
  const dbEl = document.getElementById("cfgDraftBuiltin");
  if (dpEl && dbEl) {
    dpEl.value = m.saved_drafter_path || "";
    dbEl.checked = m.saved_drafter_builtin !== false;
    toggleDraftPath();
  }
  document.getElementById("cfgStrict").checked = true;
  const eng = document.getElementById("cfgEngram");
  const engWrap = document.getElementById("cfgEngramWrap");
  const engHint = document.getElementById("cfgEngramHint");
  const usesEng = !!m.uses_engram;
  eng.disabled = !usesEng;
  eng.checked = usesEng ? (m.saved_engram_enabled !== false) : false;
  engWrap.style.opacity = usesEng ? "1" : "0.45";
  engWrap.style.cursor = usesEng ? "pointer" : "not-allowed";
  engHint.textContent = m.engram_label ? `(${m.engram_label})` : "";
  const fmtBox = document.getElementById("modelFormatBox");
  if (fmtBox) {
    fmtBox.innerHTML =
      `<div class="label" style="margin:0;">${escHtml(m.name)} · Format &amp; Relayout</div>` +
      `<div class="mono"><strong>Layout:</strong> ${escHtml(m.layout_format || "—")}</div>` +
      `<div class="mono"><strong>Examples:</strong> ${escHtml(m.example_files || "—")}</div>` +
      `<div class="mono"><strong>Relayout:</strong> ${escHtml(m.relayout_tool || "—")}</div>`;
  }
}
async function inspectModelFolder() {
  const p = (document.getElementById("inspectPath").value || "").trim();
  const out = document.getElementById("inspectResult");
  if (!p) { out.textContent = "Enter a model folder path first."; out.style.color = "var(--amber)"; return; }
  out.textContent = "Scanning folder headers…"; out.style.color = "var(--muted)";
  const res = await fetch("/api/inspect?path=" + encodeURIComponent(p)).then(r => r.json()).catch(e => ({ok: false, error: String(e)}));
  if (!res.ok) { out.textContent = res.verdict_title || res.error || "Inspect failed"; out.style.color = "var(--err)"; return; }
  if (res.family) {
    const sel = document.getElementById("cfgModel");
    if ([...sel.options].some(o => o.value === res.family)) { sel.value = res.family; loadSetupForm(res.family); }
  }
  const dSel = document.getElementById("cfgDrafter");
  if (res.drafter_kind && [...dSel.options].some(o => o.value === res.drafter_kind)) dSel.value = res.drafter_kind;
  const dp = document.getElementById("cfgDraftPath");
  const db = document.getElementById("cfgDraftBuiltin");
  if (dp && db && res.drafter_path) {
    dp.value = res.drafter_path;
    db.checked = !!res.has_builtin_mtp && res.drafter_kind === "mtp";
    toggleDraftPath();
  }
  const dTag = res.drafter_kind && res.drafter_kind !== "none" ? ` · drafter=${res.drafter_kind}` : "";
  const mTag = res.missing && res.missing.length ? ` · missing: ${res.missing.join(", ")}` : "";
  out.textContent = `${res.verdict_title || res.format}${dTag}${mTag}`;
  out.style.color = res.ready ? "var(--mint)" : "var(--amber)";
}
function toggleDraftPath() {
  const dp = document.getElementById("cfgDraftPath");
  const db = document.getElementById("cfgDraftBuiltin");
  if (!dp || !db) return;
  dp.disabled = db.checked && !dp.value;
  dp.style.opacity = db.checked ? "0.65" : "1";
}
async function saveSetup() {
  const dv = document.getElementById("cfgDrafter").value;
  const payload = {
    model: document.getElementById("cfgModel").value,
    preset: document.getElementById("cfgPreset").value,
    kv: document.getElementById("cfgKv").value,
    max_context: Number(document.getElementById("cfgCtx").value),
    reserve_mib: Number(document.getElementById("cfgReserve").value),
    kv_resident: Number(document.getElementById("cfgKvRes").value),
    drafter: dv,
    draft_on: dv !== "none" && dv !== "off",
    drafter_path: (document.getElementById("cfgDraftPath") ? document.getElementById("cfgDraftPath").value.trim() : ""),
    drafter_builtin: (document.getElementById("cfgDraftBuiltin") ? document.getElementById("cfgDraftBuiltin").checked : true),
    engram_enabled: !document.getElementById("cfgEngram").disabled && document.getElementById("cfgEngram").checked,
    port: Number(document.getElementById("cfgPort").value),
    hermetic_strict: document.getElementById("cfgStrict").checked,
  };
  const qWrap = document.getElementById("cfgQuantWrap");
  const qSel = document.getElementById("cfgQuant");
  if (qWrap && qSel && qWrap.style.display !== "none" && qSel.value) payload.quant_tag = qSel.value;
  const res = await postJson("/api/preset/save", payload);
  document.getElementById("saveMsg").textContent = res.message || res.error || "";
  await refresh();
  return !!res.ok;
}
async function previewProfile() {
  const m = document.getElementById("cfgModel").value || "q40";
  const kv = document.getElementById("cfgKv").value || "";
  const p = document.getElementById("cfgPreset").value || "balanced";
  const res = await (await fetch(`/api/profile?model=${encodeURIComponent(m)}&kv=${encodeURIComponent(kv)}&preset=${encodeURIComponent(p)}`)).json();
  document.getElementById("profilePreview").textContent = JSON.stringify(res, null, 2);
}
async function runTool(url, body) {
  const out = document.getElementById("toolOut");
  out.textContent = "Running " + url + " ...";
  const res = body === null ? await (await fetch(url)).json() : await postJson(url, body);
  out.textContent = (res.cmd ? "$ " + res.cmd + "\n\n" : "") + (res.output || JSON.stringify(res, null, 2));
}
let _tv2Timer = null;
let _tv2SeenIdx = 0;
function _fmtDur(s){if(s===null||s===undefined||!isFinite(s))return "";const t=Math.max(0,Math.round(s));const m=Math.floor(t/60),r=t%60;return m>0?`${m}m ${r}s`:`${r}s`;}
async function refreshTuneV2() {
  const geom = document.getElementById("tv2Geom") ? document.getElementById("tv2Geom").value : "q4_lite";
  const fam = geom === "q4_lite" ? "q40" : (geom === "flash_next" ? "q38" : "");
  const res = await fetch("/api/tune/status?family=" + encodeURIComponent(fam)).then(r => r.json()).catch(() => null);
  if (!res || !res.ok) return;
  const ins = res.inspect || {}; const sw = res.sweep || {};
  const badge = document.getElementById("tuneV2Badge");
  if (badge) { badge.textContent = (ins.status || "unknown").toUpperCase() + (ins.lib_sha16 ? " · " + ins.lib_sha16 : ""); badge.className = "pill " + (ins.status === "active" ? "ok" : (ins.status === "mismatch" || ins.status === "missing" ? "warn" : "")); }
  const pct = sw.pct || 0;
  const barEl = document.getElementById("tv2Bar");
  barEl.style.width = pct + "%";
  barEl.classList.toggle("running", !!sw.running);
  const etaTxt = (sw.running && sw.eta_s !== null && sw.eta_s !== undefined) ? ` · ETA ${_fmtDur(sw.eta_s)}` : "";
  const tunedTxt = sw.done ? ` · ${sw.tuned_count || 0} tuned` : "";
  document.getElementById("tv2Pct").textContent = `${sw.done || 0}/${sw.total || 0} (${pct}%)${tunedTxt}${etaTxt}`;
  const metaEl = document.getElementById("tv2Meta");
  if (sw.running) {
    metaEl.innerHTML = `<span class="tv2-dot"></span>Tuning ${escHtml(sw.last_shape || "rocBLAS shapes")} · elapsed ${_fmtDur(sw.elapsed_s || 0)}`;
  } else {
    metaEl.textContent = sw.summary || sw.error || ins.summary || "Idle";
  }
  document.getElementById("tv2StartBtn").disabled = !!sw.running;
  document.getElementById("tv2StopBtn").disabled = !sw.running;
  const tb = document.getElementById("tv2Rows");
  if (sw.rows && sw.rows.length) {
    const prevIdx = _tv2SeenIdx;
    _tv2SeenIdx = Math.max(prevIdx, sw.rows[sw.rows.length - 1].idx || 0);
    tb.innerHTML = sw.rows.slice().reverse().map(r => `<tr data-idx="${r.idx}" class="${r.idx > prevIdx ? "tv2-row-new" : ""}" style="border-bottom:1px solid var(--line-soft);"><td>${r.T},${r.N},${r.K}</td><td>${r.sol}</td><td>${r.def_ms ? r.def_ms.toFixed(3) : "—"}</td><td>${r.win_ms ? r.win_ms.toFixed(3) : "—"}</td><td style="color:${r.gain >= 1.05 ? "var(--mint)" : "var(--text)"};">${r.gain.toFixed(3)}x</td><td>[${r.ci_lo.toFixed(2)},${r.ci_hi.toFixed(2)}]</td><td>${r.rf_pct ? r.rf_pct.toFixed(1) : "—"}</td><td style="color:var(--amber);">${escHtml(r.flags || "")}</td></tr>`).join("");
  } else if (!sw.running) { _tv2SeenIdx = 0; }
  if (sw.lines && sw.lines.length) { const lg = document.getElementById("tv2Log"); lg.textContent = stripAnsi(sw.lines.join("\n")); lg.scrollTop = lg.scrollHeight; }
  if (sw.running && !_tv2Timer) _tv2Timer = setInterval(refreshTuneV2, 1200);
  if (!sw.running && _tv2Timer) { clearInterval(_tv2Timer); _tv2Timer = null; }
}
async function startTuneV2() {
  const res = await postJson("/api/tune/start", { geometry: document.getElementById("tv2Geom").value, min_gain: Number(document.getElementById("tv2MinGain").value), ci: Number(document.getElementById("tv2Ci").value), paired_rounds: Number(document.getElementById("tv2Rounds").value), l2_flush_mib: Number(document.getElementById("tv2L2").value), note: document.getElementById("tv2Note").value, cases: document.getElementById("tv2Cases").value, refine_midpoints: document.getElementById("tv2Refine").checked, no_outliers: document.getElementById("tv2NoOutliers").checked });
  document.getElementById("tv2Log").textContent = res.message || res.error || "";
  await refreshTuneV2();
}
async function stopTuneV2() {
  const res = await postJson("/api/tune/stop", {});
  document.getElementById("tv2Meta").textContent = res.message || res.error || "";
  await refreshTuneV2();
}
async function applyMigrate() {
  if (!confirm("Apply schema migrations with timestamped .bak backups in NOTENSOR_STATE_DIR?")) return;
  await runTool("/api/migrate/apply", {});
}
async function copyCurl() {
  const port = (document.getElementById("cfgPort") && document.getElementById("cfgPort").value) || "23420";
  const sn = `curl http://127.0.0.1:${port}/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"${activeModel}","messages":[{"role":"user","content":"hi"}]}'`;
  try { await navigator.clipboard.writeText(sn); document.getElementById("saveMsg").textContent = "Copied cURL"; }
  catch (e) { document.getElementById("logs").textContent = sn; }
}
async function loadExpertHeat() {
  const res = await (await fetch("/api/expert-heat")).json();
  showView("tools");
  document.getElementById("toolOut").textContent = JSON.stringify(res, null, 2);
}
async function launchFromSetup() {
  if (!(await saveSetup())) return;
  const qWrap = document.getElementById("cfgQuantWrap");
  const qSel = document.getElementById("cfgQuant");
  const qTag = (qWrap && qSel && qWrap.style.display !== "none") ? qSel.value : "";
  await startModel(
    document.getElementById("cfgModel").value,
    document.getElementById("cfgPreset").value,
    Number(document.getElementById("cfgPort").value),
    qTag
  );
}
function renderLibrary() {
  if (!lastStatus) return;
  const gp = document.getElementById("globalPreset").value;
  const grid = document.getElementById("libraryGrid");
  grid.innerHTML = lastStatus.models.map(m => {
    const readyChip = m.engine_present ? `<span class="chip ok">READY</span>` : `<span class="chip warn">ENGINE MISSING</span>`;
    const profChip = m.learned_profile ? `<span class="chip ok">LEARNED HEAT</span>` : `<span class="chip">AUTO SEED</span>`;
    const mid = escHtml(m.id);
    const active = lastStatus.process.model === m.id && lastStatus.process.running;
    return `<article class="poster" style="border-top:2px solid ${escHtml(m.accent)};">
      <img class="poster-art" src="${escHtml(m.mascot_url)}" alt="${escHtml(m.name)} mascot"/>
      <div class="poster-body">
        <div>
          <div class="poster-title">${escHtml(m.name)}</div>
          <div class="poster-sub">${escHtml(m.vendor)}</div>
        </div>
        <div class="chips">${readyChip}<span class="chip">${escHtml(m.vram)}</span>${profChip}</div>
        <div class="mono">${escHtml(m.notes)}</div>
        <div class="mono" style="color:var(--text);">${escHtml(m.speed_hint)}</div>
        ${Array.isArray(m.quant_choices) && m.quant_choices.length ? (() => {
          const curQ = selectedQuants[m.id] || m.saved_quant || m.default_quant || m.quant_choices[0].tag;
          selectedQuants[m.id] = curQ;
          const opts = m.quant_choices.map(q => `<option value="${escHtml(q.tag)}"${q.tag === curQ ? " selected" : ""}>${escHtml(q.tag)}${q.installed ? " · ready" : " · unpacked"}</option>`).join("");
          return `<select aria-label="Quantization" style="width:100%;font-size:11.5px;padding:5px 8px;" onchange="onCardQuantChange('${mid}', this.value)">${opts}</select>`;
        })() : ""}
        <div class="poster-foot">
          <button class="${active ? "mint" : "primary"}" ${m.engine_present ? "" : "disabled"} onclick="startModel('${mid}','${escHtml(gp)}',${Number(m.saved_port || 23420)},selectedQuants['${mid}']||'')">${active ? "Running" : "PLAY"}</button>
          <button onclick="openConfigure('${mid}')">Configure</button>
        </div>
      </div>
    </article>`;
  }).join("");
}
async function refresh() {
  try {
    const st = await (await fetch("/api/status")).json();
    lastStatus = st;
    const pill = document.getElementById("statusPill");
    if (st.process.running) {
      pill.textContent = "Running · " + st.process.model + (st.process.preset ? " (" + st.process.preset + ")" : "");
      pill.className = "pill ok";
      activeModel = st.process.model || activeModel;
    } else { pill.textContent = "Idle"; pill.className = "pill"; }
    const tw = document.getElementById("tuneWarn");
    if (st.therock.warning) { tw.style.display = "block"; tw.textContent = st.therock.warning; }
    else { tw.style.display = "none"; }
    document.getElementById("trVal").textContent = st.therock.current || "Missing";
    document.getElementById("trSub").textContent = st.therock.tables && st.therock.tables.length ? "tables: " + st.therock.tables.join(", ") : "no sha16 table dir";
    const g = (st.gpus && st.gpus[0]) || null;
    const pillHw = document.getElementById("hwPill");
    if (pillHw) pillHw.textContent = `${g ? g.name : "AMD GPU"}${g && g.vram_total_gib ? " · " + g.vram_total_gib + " GiB" : ""} · ${st.host.ram_total_gib} GiB RAM`;
    gpuLabel = g ? `${g.name}${g.vram_total_gib ? " (" + g.vram_total_gib + " GiB)" : ""}` : "AMD GPU";
    cpuLabel = `${st.host.cpu} · ${st.host.ram_total_gib} GiB RAM`;
    document.getElementById("hostInfo").innerHTML =
      `<div><strong>GPU:</strong> ${escHtml(gpuLabel)}</div>` +
      (g && g.temp_c !== null ? `<div><strong>Temp:</strong> ${escHtml(g.temp_c)} °C · Util: ${escHtml(g.util_pct ?? "—")}%</div>` : "") +
      `<div><strong>CPU:</strong> ${escHtml(st.host.cpu)} (${escHtml(st.host.cores)} threads)</div>` +
      `<div><strong>RAM:</strong> ${escHtml(st.host.ram_avail_gib)} / ${escHtml(st.host.ram_total_gib)} GiB free</div>` +
      `<div><strong>State Dir:</strong> ${escHtml(st.state_dir)}</div>` +
      `<div><strong>Profiles:</strong> ${escHtml(st.state_dir)}${st.state_dir.includes("\\") ? "\\profiles\\" : "/profiles/"}</div>` +
      `<div><strong>Repo:</strong> fgroo/NoTensorStrata</div>`;
    const readyCount = st.models.filter(m => m.engine_present).length;
    const g0 = g || { name: "AMD GPU", vram_total_gib: null, vram_used_gib: null, temp_c: null, util_pct: null };
    document.getElementById("stepStrip").innerHTML = [
      ["01", "Engines", readyCount > 0 ? "READY" : "NEEDED", `${readyCount} / ${st.models.length} built`, readyCount > 0],
      ["02", "TheRock", st.therock.found ? "READY" : "NEEDED", st.therock.current || "Missing runtime", st.therock.found],
      ["03", "Tuning", st.therock.tuning_active ? "ACTIVE" : "OPTIONAL", st.therock.tables_current || (st.therock.tables.join(", ") || "No table found"), st.therock.tuning_active],
      ["04", "State Dir", "READY", st.state_dir.split(/[\\/]/).pop() + " · v2 schema", true],
    ].map(([n, t, b, d, ok]) => `<div class="step-card ${ok ? "ok" : "warn"}"><div class="actions" style="justify-content:space-between;"><span class="mono">${n}</span><span class="chip ${ok ? "ok" : "warn"}">${b}</span></div><div style="font-weight:700;">${escHtml(t)}</div><div class="mono">${escHtml(d)}</div></div>`).join("");
    const fmtCat = document.getElementById("formatCatalog");
    if (fmtCat) {
      fmtCat.innerHTML = st.models.map(m => {
        const engChip = m.uses_engram ? `<span class="chip warn">ENGRAM/PLE</span>` : `<span class="chip ok">NO ENGRAM</span>`;
        return `<div class="check-row" style="border-left:2px solid ${escHtml(m.accent)};padding-left:10px;display:flex;justify-content:space-between;align-items:center;gap:12px;">` +
          `<div><strong>${escHtml(m.name)}</strong> <span class="mono" style="color:var(--muted);">· ${escHtml(m.layout_format || m.notes)}</span>` +
          `<div class="mono" style="color:var(--faint);">Examples: ${escHtml(m.example_files || "—")} · Tool: ${escHtml(m.relayout_tool || "—")}</div></div>` +
          `${engChip}</div>`;
      }).join("");
    }
    document.getElementById("gpuBar").style.width = (g0.util_pct ?? 0) + "%";
    document.getElementById("gpuMeta").textContent = `${g0.name}${g0.temp_c !== null && g0.temp_c !== undefined ? " · " + g0.temp_c + " °C" : ""}${g0.util_pct !== null && g0.util_pct !== undefined ? " · " + g0.util_pct + "% util" : ""}`;
    document.getElementById("hwCards").innerHTML =
      `<div class="card" style="background:var(--surface2);"><div class="label">GPU</div><div style="font-weight:700;font-size:15px;">${escHtml(g0.name)}</div><div class="kv-row"><span>VRAM Total</span><span>${g0.vram_total_gib ?? "—"} GiB</span></div><div class="kv-row"><span>VRAM Used</span><span>${g0.vram_used_gib ?? "—"} GiB</span></div><div class="kv-row"><span>Temp / Util</span><span>${g0.temp_c ?? "—"} °C / ${g0.util_pct ?? "—"}%</span></div></div>` +
      `<div class="card" style="background:var(--surface2);"><div class="label">Host &amp; Runtime</div><div style="font-weight:700;font-size:15px;">${escHtml(st.host.cpu)}</div><div class="kv-row"><span>Threads</span><span>${st.host.cores}</span></div><div class="kv-row"><span>RAM Free / Total</span><span>${st.host.ram_avail_gib} / ${st.host.ram_total_gib} GiB</span></div><div class="kv-row"><span>Tables</span><span>${escHtml(st.therock.tables_current || st.therock.tables.join(", ") || "none")}</span></div></div>`;
    const am = st.models.find(x => x.id === activeModel) || st.models[0];
    document.getElementById("paramsList").innerHTML = am ? [
      ["Model", `${am.name} (${am.id})`],
      ["Engine", am.engine_path || "missing"],
      ["Endpoint", `http://127.0.0.1:${am.saved_port || 23420}/v1`],
      ...(am.saved_quant || am.default_quant ? [["Quant", am.saved_quant || am.default_quant]] : []),
      ["Context / KV", `${am.saved_ctx} · ${am.saved_kv}`],
      ["VRAM Reserve / KV Resident", `${am.saved_reserve_mib} MiB · ${am.saved_kv_resident}`],
      ["Drafter / Preset", `${am.saved_drafter} · ${am.saved_preset}`],
    ].map(([k, v]) => `<div class="kv-row"><span style="color:var(--muted);">${escHtml(k)}</span><span>${escHtml(String(v))}</span></div>`).join("") : "";
    document.getElementById("checklist").innerHTML = [
      ["Hermetic TheRock Runtime", st.therock.found, st.therock.current || st.therock.warning || "Missing"],
      ["rocBLAS Tuning Table", st.therock.tuning_active, st.therock.tuning_active ? "Active (" + st.therock.tables.join(", ") + ")" : "UNTUNED"],
      ["Canonical Engines Built", readyCount === st.models.length, `${readyCount} / ${st.models.length} engines found`],
      ["Host State & Profiles Dir", true, `${st.state_dir} (schema v2)`],
    ].map(([t, ok, d]) => `<div class="chk"><div><strong>${escHtml(t)}</strong><div class="mono">${escHtml(d)}</div></div><span class="chip ${ok ? "ok" : "warn"}">${ok ? "OK" : "CHECK"}</span></div>`).join("");
    const mSel = document.getElementById("cfgModel");
    if (!setupLoaded) {
      mSel.innerHTML = st.models.map(m => `<option value="${escHtml(m.id)}">${escHtml(m.name)} (${escHtml(m.id)})</option>`).join("");
      loadSetupForm(st.models[0].id);
      setupLoaded = true;
    }
    renderLibrary();
    const met = await (await fetch("/api/metrics")).json();
    if (met.online) {
      const d = met.decode_tps ?? met.tok_s ?? null;
      const p = met.prefill_tps ?? null;
      if (d !== null) { const dv = Number(d); decHist.push(dv); if (decHist.length > 60) decHist.shift(); document.getElementById("decVal").textContent = dv.toFixed(1); document.getElementById("decPeak").textContent = "peak " + Math.max(...decHist).toFixed(1); bestDec = dv.toFixed(1); document.getElementById("decSub").textContent = "live /metrics"; drawSpark("decSpark", decHist, "#35d494"); }
      if (p !== null) { const pv = Number(p); preHist.push(pv); if (preHist.length > 60) preHist.shift(); document.getElementById("preVal").textContent = Math.round(pv).toLocaleString(); document.getElementById("prePeak").textContent = "peak " + Math.round(Math.max(...preHist)).toLocaleString(); bestPre = String(Math.round(pv)); document.getElementById("preSub").textContent = "live /metrics"; drawSpark("preSpark", preHist, "#eb6b34"); }
    }
    const qs = new URLSearchParams({ model: activeModel, decode: bestDec || "—", prefill: bestPre || "—", gpu: gpuLabel, cpu: cpuLabel });
    document.getElementById("shareBtn").href = "/api/share-card.svg?" + qs.toString();
    const lg = await (await fetch("/api/logs")).json();
    document.getElementById("logs").textContent = stripAnsi((lg.lines || []).join("\n"));
  } catch (e) { console.error(e); }
}
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""






def render_index_html(font_pref: str | None = None) -> str:
    choice = (font_pref or os.environ.get("NOTENSOR_UI_FONT") or "onest").strip().lower()
    if choice == "manjari":
        stack = '"Manjari", "Onest", Inter, "Segoe UI", system-ui, sans-serif'
    else:
        stack = '"Onest", Inter, "Segoe UI", system-ui, sans-serif'
    return inject_launched(inject_experts(_INDEX_HTML.replace("__UI_FONT_STACK__", stack)))
