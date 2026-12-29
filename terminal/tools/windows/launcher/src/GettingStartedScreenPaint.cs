using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    internal sealed partial class GettingStartedScreen
    {
        private static readonly string[] StepTitles = { "Model", "Python runtime", "rocBLAS tuning", "Large Pages" };
        private static readonly string[] StepHeadings =
        {
            "01 · Select or Prepare a Model",
            "02 · Python Runtime",
            "03 · rocBLAS Prefill Tuning",
            "04 · Windows 2 MiB Large Pages"
        };
        private static readonly string[] StepDescs =
        {
            "Load a pack, .fq4.json, .strata, or direct GGUF — or review relayout formats for all 5 models.",
            "Isolated .venv for pack preparation, tokenizer helpers, and server orchestration.",
            "Calibrate hermetic TheRock rocBLAS kernels for your GPU, or use the active tables/current set.",
            "Reduces TLB misses across the pinned host-RAM MoE expert arena during hybrid decode."
        };

        private void GetStepState(int i, out string word, out Color hue, out bool done, out bool busy)
        {
            WizardModelInfo m = _state.Model;
            switch (i)
            {
                case 0:
                    done = m.PackOk && m.TrunkOk && (!m.UsesEngram || m.PleOk);
                    busy = m.Busy;
                    if (busy) { word = "PREPARING"; hue = Theme.Mint; }
                    else if (done) { word = "READY"; hue = Theme.Mint; }
                    else if (m.TrunkOk || m.PackOk || (m.UsesEngram && m.PleOk)) { word = "INCOMPLETE"; hue = Theme.Warn; }
                    else { word = "NEEDED"; hue = Theme.Warn; }
                    break;
                case 1:
                    done = _state.PythonOk;
                    busy = _state.PythonBusy;
                    if (busy) { word = "SETTING UP"; hue = Theme.Mint; }
                    else if (done) { word = "READY"; hue = Theme.Mint; }
                    else { word = "NEEDED"; hue = Theme.Warn; }
                    break;
                case 2:
                    done = _state.TuneStatus == "active";
                    busy = _state.TuneBusy;
                    if (busy) { word = "TUNING"; hue = Theme.Mint; }
                    else if (done) { word = "TUNED"; hue = Theme.Mint; }
                    else if (_state.TuneStatus == "mismatch") { word = "MISMATCH"; hue = Theme.Warn; }
                    else if (_state.TuneStatus == "bundled") { word = "BUNDLED"; hue = Theme.Memory; }
                    else if (_state.TuneStatus == "error") { word = "UNAVAILABLE"; hue = Theme.Err; }
                    else { word = "OPTIONAL"; hue = Theme.Muted; }
                    break;
                default:
                    done = _state.LpActive;
                    busy = _state.LpBusy;
                    if (busy) { word = "APPLYING"; hue = Theme.Mint; }
                    else if (done) { word = "ACTIVE"; hue = Theme.Mint; }
                    else if (_state.LpGrantedPending) { word = "SIGN OUT"; hue = Theme.Warn; }
                    else if (_state.LpDetail.Length == 0) { word = "CHECKING"; hue = Theme.Muted; }
                    else { word = "OPTIONAL"; hue = Theme.Warn; }
                    break;
            }
        }

        private string GetStepSubtitle(int i)
        {
            switch (i)
            {
                case 0:
                    return (_state.Model.PackOk && _state.Model.TrunkOk) ? SafeName(_state.Model.PackFolder.Length > 0 ? _state.Model.PackFolder : _state.Model.TrunkPath) : "Pack, .fq4, .strata, or GGUF";
                case 1:
                    if (_state.PythonOk)
                    {
                        string v = !string.IsNullOrEmpty(_state.PythonVersion) ? _state.PythonVersion : "Python 3.x";
                        return v + (_state.PythonVenv ? " · .venv" : " · system");
                    }
                    return "Interpreter & .venv";
                case 2:
                    return _state.TuneStatus == "active" ? "V2 active (lib=" + _state.TuneLibSha16 + ")" : (_state.TuneStatus == "bundled" ? "V2 shipped · needs TheRock" : (_state.TuneStatus == "mismatch" ? "lib sha16 mismatch" : "No table — run V2 tune"));
                default:
                    return _state.LpActive ? "2 MiB expert arena" : "4 KB standard pages";
            }
        }

        private static Color HueForKind(int kind)
        {
            if (kind == 1) return Theme.Mint;
            if (kind == 2) return Theme.Warn;
            if (kind == 3) return Theme.Err;
            if (kind == 4) return Theme.Warn;
            return Theme.Muted;
        }

        private static void DrawCard(Graphics g, Rectangle r, Color fill, Color border, float radius)
        {
            RectangleF rf = new RectangleF(r.X + 0.5f, r.Y + 0.5f, r.Width - 1f, r.Height - 1f);
            using (GraphicsPath gp = Ink.RoundRect(rf, radius))
            {
                using (var br = new SolidBrush(fill)) g.FillPath(br, gp);
                using (var pen = new Pen(border, 1f)) g.DrawPath(pen, gp);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Theme.Bg);
            int phase = (_animTick * 3) % 100;
            PaintDeckHeader(g);
            PaintStepHeader(g);
            switch (_step)
            {
                case 0: PaintStep0(g, phase); break;
                case 1: PaintStep1(g, phase); break;
                case 2: PaintStep2(g, phase); break;
                default: PaintStep3(g, phase); break;
            }
            PaintFooter(g);
        }

        // ── Banner + Hardware Pill + 4 Horizontal Pre-Flight Step Cards ────────────────────
        private void PaintDeckHeader(Graphics g)
        {
            int doneCount = 0;
            for (int i = 0; i < 4; i++)
            {
                string w0; Color h0; bool d0, b0;
                GetStepState(i, out w0, out h0, out d0, out b0);
                if (d0) doneCount++;
            }

            WizardPaint.Caps(g, string.Format("FIRST-RUN PRE-FLIGHT  ·  {0} OF 4 READY", doneCount), DeckPadX, DeckTop + 2f, Theme.Faint);
            TextRenderer.DrawText(g, "Ready to run locally.", Fonts.UIBold(24f),
                new Rectangle(DeckPadX, DeckTop + 18, 360, 34), Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);

            // Right-aligned Hardware Summary Pill
            string gpuPart = !string.IsNullOrEmpty(_state.GpuSummary) ? _state.GpuSummary : "Detecting GPU…";
            string cpuPart = !string.IsNullOrEmpty(_state.CpuSummary) ? _state.CpuSummary : "Detecting CPU & RAM…";
            string pillText = gpuPart + "  |  " + cpuPart;
            Font pf = Fonts.MonoFont(10.5f);
            Size psz = TextRenderer.MeasureText(pillText, pf, new Size(680, 32), TextFormatFlags.NoPadding);
            int pw = Math.Min(DeckW - 320, psz.Width + 38);
            if (pw > 160)
            {
                Rectangle pr = new Rectangle(DeckPadX + DeckW - pw, DeckTop + 18, pw, 32);
                DrawCard(g, pr, Theme.Surface, Theme.LineSoft, 6f);
                using (var db = new SolidBrush(Theme.Mint)) g.FillEllipse(db, pr.X + 12f, pr.Y + 13f, 6f, 6f);
                TextRenderer.DrawText(g, pillText, pf,
                    new Rectangle(pr.X + 26, pr.Y, pr.Width - 36, pr.Height), Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            }

            // 4 Step Cards
            for (int i = 0; i < 4; i++)
            {
                Rectangle r = GetStepCardRect(i);
                string word; Color hue; bool done, busy;
                GetStepState(i, out word, out hue, out done, out busy);
                bool active = i == _step;
                bool hover = i == _hoverStep && !active;

                Color bg = active ? Color.FromArgb(0x16, 0x17, 0x17) : (hover ? Color.FromArgb(0x14, 0x16, 0x16) : Theme.Surface);
                Color border = active ? (done ? Theme.Line : Color.FromArgb(0x4a, 0x2a, 0x1c)) : Theme.LineSoft;
                DrawCard(g, r, bg, border, 7f);

                // 2px top status bar: Ember for selected step, Mint for completed step
                Color topBar = active ? Theme.Ember : (done ? Theme.Mint : (busy ? Theme.Mint : Theme.LineSoft));
                using (var tb = new SolidBrush(topBar))
                    g.FillRectangle(tb, r.X + 7, r.Y + 1, r.Width - 14, 2);

                string num = "0" + (i + 1);
                TextRenderer.DrawText(g, num, Fonts.MonoFont(10.5f),
                    new Rectangle(r.X + 14, r.Y + 10, 28, 16), active ? Theme.EmberBright : (done ? Theme.Mint : Theme.Faint),
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

                string badge = done ? "✓ " + word : word;
                TextRenderer.DrawText(g, badge, Fonts.MonoFont(9.5f),
                    new Rectangle(r.X + 44, r.Y + 10, r.Width - 58, 16), done ? Theme.Mint : hue,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

                TextRenderer.DrawText(g, StepTitles[i], Fonts.UISemi(13.5f),
                    new Rectangle(r.X + 14, r.Y + 30, r.Width - 28, 22), active || done ? Theme.Text : Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

                TextRenderer.DrawText(g, GetStepSubtitle(i), Fonts.MonoFont(10f),
                    new Rectangle(r.X + 14, r.Y + 52, r.Width - 28, 16), Theme.Faint,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }

            using (var hline = new Pen(Theme.LineSoft, 1f))
                g.DrawLine(hline, DeckPadX, StepCardsY + StepCardH + 14, DeckPadX + DeckW, StepCardsY + StepCardH + 14);
        }

        private void PaintStepHeader(Graphics g)
        {
            string word; Color hue; bool done, busy;
            GetStepState(_step, out word, out hue, out done, out busy);
            string pillWord = _step == 0 && !done && !busy ? "MODEL NEEDED" : (_step == 3 && done ? "2 MiB ACTIVE" : word);
            WizardPaint.Pill(g, pillWord, hue, DeckPadX + DeckW, CardY + 8f);

            TextRenderer.DrawText(g, StepHeadings[_step], Fonts.UIBold(18.5f),
                new Rectangle(DeckPadX, CardY + 2, Math.Max(180, DeckW - 190), 28), Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, StepDescs[_step], Fonts.UI(12.5f, FontStyle.Regular),
                new Rectangle(DeckPadX, CardY + 30, Math.Max(180, DeckW - 190), 22), Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
        }

        private void PaintFooter(Graphics g)
        {
            using (var pen = new Pen(Theme.LineSoft, 1f))
                g.DrawLine(pen, DeckPadX, FooterY - 14, DeckPadX + DeckW, FooterY - 14);

            bool pleOkEff = !_state.Model.UsesEngram || _state.Model.PleOk;
            bool modelReady = _state.Model.PackOk && _state.Model.TrunkOk && pleOkEff;
            string hint;
            Color hc;
            if (_step == 0 && !modelReady)
            {
                if (_state.Model.PackOk && _state.Model.TrunkOk && !pleOkEff)
                    hint = "Pick " + _state.Model.EngramLabel + " or toggle “Run without n-gram”.";
                else if (_state.Model.PackOk && !_state.Model.TrunkOk)
                    hint = "Pack folder loaded — pick the matching model file to continue.";
                else if (!_state.Model.PackOk && _state.Model.TrunkOk)
                    hint = "Model file loaded — add a pack folder (Qwen) or verify direct layout.";
                else
                    hint = "Pick a pack, .fq4.json, .strata, or direct GGUF to continue.";
                hc = Theme.Warn;
            }
            else if (_step == 1 && _state.PythonOk) { hint = "Python runtime is ready."; hc = Theme.Mint; }
            else if (_step == 2 && _state.TuneStatus != "active") { hint = "Optional — run tune_rocblas_v2 if V2 table is missing or mismatched."; hc = Theme.Warn; }
            else if (_step == 3) { hint = "Pre-flight complete — head to Setup to launch."; hc = Theme.Mint; }
            else { hint = "Step " + (_step + 1) + " of 4  ·  auto-saved to NOTENSOR_STATE_DIR"; hc = Theme.Faint; }

            int hx = DeckPadX + (_step > 0 ? 204 : 118);
            int hw = _btnNext.Left - 14 - hx;
            if (hw > 40)
            {
                TextRenderer.DrawText(g, hint, Fonts.UI(11.5f, FontStyle.Regular),
                    new Rectangle(hx, FooterY, hw, 36), hc,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            }
        }

        private static void DrawStatusPillBox(Graphics g, Rectangle r, string label, bool ok, bool mutedWhenOff)
        {
            Color border = ok ? Color.FromArgb(0x1f, 0x5c, 0x43) : Theme.LineSoft;
            Color fill = ok ? Color.FromArgb(0x0d, 0x19, 0x15) : Color.FromArgb(0x0d, 0x0e, 0x0e);
            DrawCard(g, r, fill, border, 5f);
            Color tc = ok ? Theme.Text : (mutedWhenOff ? Theme.Faint : Theme.Muted);
            TextRenderer.DrawText(g, label, Fonts.MonoFont(11f),
                new Rectangle(r.X + 12, r.Y, r.Width - 34, r.Height), tc,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            if (ok) WizardPaint.Check(g, r.Right - 16f, r.Y + r.Height / 2f, Theme.Mint, 9f);
            else WizardPaint.Ring(g, r.Right - 16f, r.Y + r.Height / 2f, Theme.Faint, 3.2f);
        }

        private static int DrawKvRow(Graphics g, int x, int y, int w, string key, string val, Color vc)
        {
            TextRenderer.DrawText(g, key, Fonts.UI(12f, FontStyle.Regular),
                new Rectangle(x, y, w / 2, 22), Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, val, Fonts.MonoFont(11.5f),
                new Rectangle(x + w / 2 - 20, y, w / 2 + 20, 22), vc,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            return y + 26;
        }

        // ── Step 0: Model (Path A Pack Folder | Path B Stock GGUF Splitter) ────────────────
        private void PaintStep0(Graphics g, int phase)
        {
            WizardModelInfo m = _state.Model;
            bool busy = m.Busy;
            Rectangle left, right;
            GetStepPanels(_manualExpanded ? 368 : 322, out left, out right, 0.52f);
            const int pad = 22;

            // Left Card: Path A
            DrawCard(g, left, Theme.Surface, Theme.LineSoft, 8f);
            TextRenderer.DrawText(g, "PATH A  ·  MODEL FOLDER OR FILE", Fonts.MonoFont(9.5f), new Rectangle(left.X + pad, left.Y + 16, Math.Max(80, left.Width - pad * 2 - 110), 16), Theme.Faint, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            bool hasModelFam = !string.IsNullOrEmpty(m.ActiveFamily);
            TextRenderer.DrawText(g, hasModelFam ? m.FamilyShort : "AUTO-DETECT", Fonts.MonoFont(10f),
                new Rectangle(left.Right - pad - 150, left.Y + 16, 150, 16), hasModelFam ? Theme.Mint : Theme.Faint,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // 2x2 Model Layout Pills driven by runtime/ui_catalog.json
            bool p0, p1, p2, p3, r0 = true, r1 = true, r2 = true, r3 = m.UsesEngram;
            if (_hasPreview && _pvStates != null && _pvReq != null)
            {
                p0 = _pvStates[0]; p1 = _pvStates[1]; p2 = _pvStates[2]; p3 = _pvStates[3];
                r0 = _pvReq[0]; r1 = _pvReq[1]; r2 = _pvReq[2]; r3 = _pvReq[3];
            }
            else
            {
                p0 = m.UsesEngram ? (_hasPreview ? _pvDense : m.PackDenseOk) : (_hasPreview ? (_pvTrunk || _pvDense) : m.TrunkOk);
                p1 = m.UsesEngram ? (_hasPreview ? _pvTrunk : m.TrunkOk) : (_hasPreview ? _pvDense : m.PackOk);
                p2 = _hasPreview ? _pvMtp : m.MtpOk;
                p3 = m.UsesEngram ? (_hasPreview ? _pvPle : m.PleOk) : false;
            }
            string[] pills = (m.Pills != null && m.Pills.Length >= 4)
                ? m.Pills
                : new string[] { "pack\\dense.bin", "trunk40-*.gguf", "dflash2 / mtp-rt\\", "PLE shard 2" };
            int pillGap = 10;
            int pillW = (left.Width - pad * 2 - pillGap) / 2;
            int py = left.Y + 90;
            DrawStatusPillBox(g, new Rectangle(left.X + pad, py, pillW, 32), pills[0], p0, r0);
            DrawStatusPillBox(g, new Rectangle(left.X + pad + pillW + pillGap, py, pillW, 32), pills[1], p1, r1);
            DrawStatusPillBox(g, new Rectangle(left.X + pad, py + 40, pillW, 32), pills[2], p2, r2);
            DrawStatusPillBox(g, new Rectangle(left.X + pad + pillW + pillGap, py + 40, pillW, 32), pills[3], p3, r3);

            // Dedicated verdict row (clear of divider & EXPAND toggle)
            if (!busy && _verdictKind != 0)
            {
                Color vh = HueForKind(_verdictKind);
                using (var db = new SolidBrush(vh)) g.FillEllipse(db, left.X + pad + 2, left.Y + 177, 6, 6);
                int vw = left.Width - pad * 2 - (_verdictAction.Length > 0 ? 156 : 16);
                TextRenderer.DrawText(g, _verdictTitle, Fonts.UISemi(11.5f),
                    new Rectangle(left.X + pad + 14, left.Y + 170, Math.Max(40, vw), 18), vh,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                if (_verdictDetail.Length > 0)
                {
                    TextRenderer.DrawText(g, _verdictDetail, Fonts.UI(10.2f, FontStyle.Regular),
                        new Rectangle(left.X + pad + 14, left.Y + 188, Math.Max(40, vw), 16), Theme.Faint,
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                }
            }

            // Hairline divider above always-visible N-gram / PLE choice
            using (var dl = new Pen(Theme.LineSoft, 1f))
                g.DrawLine(dl, left.X + pad, left.Y + 210, left.Right - pad, left.Y + 210);

            Color pleCapCol = (string.IsNullOrEmpty(m.ActiveFamily) || !m.UsesEngram) ? Theme.Faint : (m.PleOk ? Theme.Faint : Theme.Warn);
            TextRenderer.DrawText(g, "N-GRAM / ENGRAM / PLE", Fonts.MonoFont(9.5f), new Rectangle(left.X + pad, left.Y + 217, 200, 16), pleCapCol, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            string pleStatus = string.IsNullOrEmpty(m.ActiveFamily) ? "AUTO · AFTER DETECT"
                : (!m.UsesEngram ? "NOT USED BY MODEL"
                : (m.NoPle ? "✓ NO N-GRAM"
                : (m.PleOk ? "✓ LOADED"
                : ((_hasPreview && _pvPle) ? "FOUND — CLICK USE" : "REQUIRED · PICK OR SKIP"))));
            Color pleCol = (string.IsNullOrEmpty(m.ActiveFamily) || !m.UsesEngram) ? Theme.Faint : (m.PleOk ? Theme.Mint : Theme.Warn);
            TextRenderer.DrawText(g, pleStatus, Fonts.MonoFont(9.5f),
                new Rectangle(left.Right - pad - 190, left.Y + 217, 190, 16), pleCol,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // Hairline divider above manual trunk40 override toggle
            using (var dl2 = new Pen(Theme.LineSoft, 1f))
                g.DrawLine(dl2, left.X + pad, left.Y + 280, left.Right - pad, left.Y + 280);

            string togLabel = _manualExpanded ? "COLLAPSE ▾" : "EXPAND ▸";
            Color togC = _hoverManual ? Theme.Text : Theme.Muted;
            TextRenderer.DrawText(g, "Or pick model GGUF manually", Fonts.UI(11.5f, FontStyle.Regular),
                new Rectangle(left.X + pad, left.Y + 287, left.Width - pad * 2 - 96, 22), _hoverManual ? Theme.Text : Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            TextRenderer.DrawText(g, togLabel, Fonts.MonoFont(9.5f),
                new Rectangle(left.Right - pad - 92, left.Y + 288, 92, 20), togC,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // Right Card: Path B (Ember accented border)
            Color rbBorder = busy ? Theme.Mint : Color.FromArgb(0x5a, 0x2c, 0x19);
            DrawCard(g, right, Color.FromArgb(0x13, 0x12, 0x11), rbBorder, 8f);
            TextRenderer.DrawText(g, "PATH B  ·  RELAYOUT & FORMATS", Fonts.MonoFont(9.5f), new Rectangle(right.X + pad, right.Y + 16, Math.Max(80, right.Width - pad * 2 - 120), 16), Theme.EmberBright, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            TextRenderer.DrawText(g, "5 models · Python", Fonts.MonoFont(10f),
                new Rectangle(right.Right - pad - 120, right.Y + 16, 120, 16), Theme.Faint,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            if (busy)
            {
                TextRenderer.DrawText(g, "Preparing pack from GGUF…", Fonts.UISemi(15f),
                    new Rectangle(right.X + pad, right.Y + 46, right.Width - pad * 2, 26), Theme.Text,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
                string[] prepLabels = { "Split merged tensors", "Build runtime pack", "Extract MTP block", "Expert profile" };
                bool[] pd = m.PrepDone ?? new bool[4];
                int cur = m.PrepCurrent;
                int doneCount = 0;
                for (int i = 0; i < 4; i++)
                {
                    bool isDone = i < pd.Length && pd[i];
                    if (isDone) doneCount++;
                    int iy = right.Y + 86 + i * 26;
                    if (isDone) WizardPaint.Check(g, right.X + pad + 8f, iy + 9f, Theme.Mint, 8f);
                    else if (i == cur) WizardPaint.Dot(g, right.X + pad + 8f, iy + 9f, Theme.Warn, 3.2f);
                    else WizardPaint.Ring(g, right.X + pad + 8f, iy + 9f, Theme.Faint, 3.2f);
                    TextRenderer.DrawText(g, (i + 1) + "/4  " + prepLabels[i], Fonts.UI(12f, FontStyle.Regular),
                        new Rectangle(right.X + pad + 24, iy, right.Width - pad * 2 - 24, 20), isDone ? Theme.Muted : (i == cur ? Theme.Text : Theme.Faint),
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
                }
                WizardPaint.Progress(g, new RectangleF(right.X + pad, right.Bottom - 28, right.Width - pad * 2, 5),
                    (doneCount + 0.35f) / 4f, Theme.Mint, false, phase);
            }
            else
            {
                TextRenderer.DrawText(g, "Available relayout formats", Fonts.UIBold(15f),
                    new Rectangle(right.X + pad, right.Y + 42, right.Width - pad * 2, 24), Theme.Text,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
                TextRenderer.DrawText(g, "Built-in splitter runs Qwen4 split+pack only (external drafter); other models use the tools listed below.",
                    Fonts.UI(11.2f, FontStyle.Regular),
                    new Rectangle(right.X + pad, right.Y + 67, right.Width - pad * 2, 34), Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.Top | TextFormatFlags.WordBreak | TextFormatFlags.NoPadding);

                string[] fmtRows =
                {
                    "Qwen4 / Q3.8:  pack + trunk40 + PLE / Q8_0 engram",
                    "Glimmer 1.5:  FQ4_256 / FQ4-hybrid (glimmer_lean_quant.py)",
                    "NemoChonk:  MXFP4 (repack_nemochonk_trunk.py)",
                    "Inkling-2-Mini:  direct GGUF (no split/repack needed)"
                };
                for (int i = 0; i < fmtRows.Length; i++)
                {
                    int sy = right.Y + 114 + i * 32;
                    Rectangle badge = new Rectangle(right.X + pad, sy, 20, 20);
                    DrawCard(g, badge, Theme.EmberTint, Color.FromArgb(145, Theme.Ember), 4f);
                    TextRenderer.DrawText(g, (i + 1).ToString(), Fonts.MonoFont(10f), badge, Theme.EmberBright,
                        TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
                    TextRenderer.DrawText(g, fmtRows[i], Fonts.UI(11f, FontStyle.Regular),
                        new Rectangle(right.X + pad + 28, sy, right.Width - pad * 2 - 28, 20), Theme.Muted,
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                }
            }
        }

        // ── Step 1: Python Runtime (2-column) ──────────────────────────────────────────────
        private void PaintStep1(Graphics g, int phase)
        {
            bool py = _state.PythonOk, venv = _state.PythonVenv, busy = _state.PythonBusy;
            Rectangle left, right;
            GetStepPanels(216, out left, out right, 0.56f);
            const int pad = 22;

            DrawCard(g, left, Theme.Surface, Theme.LineSoft, 8f);
            WizardPaint.Caps(g, "ACTIVE INTERPRETER", left.X + pad, left.Y + 18f, Theme.Faint);

            int pillGap = 10;
            int pillW = (left.Width - pad * 2 - pillGap) / 2;
            int ppy = left.Y + 94;
            string pyVer = !string.IsNullOrEmpty(_state.PythonVersion) ? _state.PythonVersion : (py ? "Python 3.x" : "Python missing");
            DrawStatusPillBox(g, new Rectangle(left.X + pad, ppy, pillW, 34), pyVer, py, false);
            DrawStatusPillBox(g, new Rectangle(left.X + pad + pillW + pillGap, ppy, pillW, 34), ".venv isolated", venv, false);
            DrawStatusPillBox(g, new Rectangle(left.X + pad, ppy + 42, pillW, 34), "numpy", _state.PythonNumpyOk || (py && venv), true);
            DrawStatusPillBox(g, new Rectangle(left.X + pad + pillW + pillGap, ppy + 42, pillW, 34), "gguf tools", _state.PythonGgufOk || (py && venv), true);

            TextRenderer.DrawText(g, "Dependencies stay isolated inside terminal\\.venv.", Fonts.UI(11f, FontStyle.Regular),
                new Rectangle(left.X + pad, left.Bottom - 34, left.Width - pad * 2 - 252, 22), Theme.Faint,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

            DrawCard(g, right, Theme.Surface, Theme.LineSoft, 8f);
            WizardPaint.Caps(g, "RUNTIME CHECKS", right.X + pad, right.Y + 18f, Theme.Faint);
            int ry = right.Y + 46;
            int rw = right.Width - pad * 2;
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Environment", venv ? ".venv (isolated)" : (py ? "System Python" : "Not set"), Theme.Text);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "GGUF splitter", py ? "Available" : "Waiting", py ? Theme.Mint : Theme.Warn);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Tokenizer bridge", py ? "Available" : "Waiting", py ? Theme.Mint : Theme.Warn);
            DrawKvRow(g, right.X + pad, ry, rw, "VRAM usage", "0 MiB (CPU only)", Theme.Muted);

            if (busy)
                WizardPaint.Progress(g, new RectangleF(right.X + pad, right.Bottom - 12, rw, 3), 0f, Theme.Mint, true, phase);
        }

        // ── Step 2: rocBLAS Tuning (2-column) ──────────────────────────────────────────────
        private void PaintStep2(Graphics g, int phase)
        {
            string st = _state.TuneStatus ?? "";
            bool busy = _state.TuneBusy;
            bool active = st == "active";
            Rectangle left, right;
            GetStepPanels(186, out left, out right, 0.52f);
            const int pad = 22;

            DrawCard(g, left, Color.FromArgb(0x13, 0x12, 0x11), active ? Theme.LineSoft : Color.FromArgb(0x5a, 0x2c, 0x19), 8f);
            WizardPaint.Caps(g, "KERNEL CALIBRATION", left.X + pad, left.Y + 18f, active ? Theme.Mint : Theme.EmberBright);
            TextRenderer.DrawText(g, active ? "V2 tuning table active" : (st == "bundled" ? "V2 tables bundled (awaiting TheRock)" : "Run tune_rocblas_v2 calibration"),
                Fonts.UIBold(15f), new Rectangle(left.X + pad, left.Y + 44, left.Width - pad * 2, 26), Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            string desc = busy
                ? "Running tune_rocblas_v2 (FP32 ref, L2 flush, paired bootstrap CI) — logs stream to Setup Console."
                : (active
                    ? "Matched STRATA_ROCBLAS_TUNING_V2 table verified against loaded rocblas.dll sha16."
                    : "Windows requires STRATA_ROCBLAS_TUNING_V2 matching rocblas.dll sha16 via tune_rocblas_v2 (v1 flags removed).");
            TextRenderer.DrawText(g, desc, Fonts.UI(12f, FontStyle.Regular),
                new Rectangle(left.X + pad, left.Y + 74, left.Width - pad * 2, 42), Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.Top | TextFormatFlags.WordBreak | TextFormatFlags.NoPadding);
            if (busy)
                WizardPaint.Progress(g, new RectangleF(left.X + pad, left.Bottom - 14, left.Width - pad * 2, 4), 0f, Theme.Mint, true, phase);

            DrawCard(g, right, Theme.Surface, Theme.LineSoft, 8f);
            WizardPaint.Caps(g, "TARGET HARDWARE & BASELINE", right.X + pad, right.Y + 18f, Theme.Faint);
            int ry = right.Y + 46;
            int rw = right.Width - pad * 2;
            string archTxt = !string.IsNullOrEmpty(_state.GpuArch) ? _state.GpuArch + " (RDNA1/2)" : "auto (RDNA1/2)";
            ry = DrawKvRow(g, right.X + pad, ry, rw, "ISA Target", archTxt, Theme.Text);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Schema", "STRATA_ROCBLAS_TUNING_V2", Theme.Text);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Method", "FP32 ref · L2 flush · CI", Theme.Mint);
            DrawKvRow(g, right.X + pad, ry, rw, "Tuner binary", _state.TuneTunerVer == "v2" ? "tune_rocblas_v2 (ready)" : "tune_rocblas_v2 (build)", Theme.Text);
            TextRenderer.DrawText(g, "Hermetic TheRock tables apply automatically per GPU sha16 when present.",
                Fonts.UI(11f, FontStyle.Regular), new Rectangle(right.X + pad, right.Bottom - 28, rw, 18), Theme.Faint,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
        }

        // ── Step 3: Large Pages (2-column) ─────────────────────────────────────────────────
        private void PaintStep3(Graphics g, int phase)
        {
            bool active = _state.LpActive, busy = _state.LpBusy, pending = _state.LpGrantedPending;
            Rectangle left, right;
            GetStepPanels(190, out left, out right, 0.52f);
            const int pad = 22;

            DrawCard(g, left, Theme.Surface, active ? Theme.LineSoft : Color.FromArgb(0x4f, 0x3a, 0x16), 8f);
            WizardPaint.Caps(g, "PRIVILEGE STATUS", left.X + pad, left.Y + 18f, Theme.Faint);

            string pTitle = active ? "SeLockMemoryPrivilege granted"
                : (busy ? "Applying SeLockMemoryPrivilege…"
                : (pending ? "Granted — sign out to activate" : "SeLockMemoryPrivilege required"));
            Color pHue = active ? Theme.Mint : Theme.Warn;
            TextRenderer.DrawText(g, pTitle, Fonts.UIBold(15.5f),
                new Rectangle(left.X + pad, left.Y + 46, left.Width - pad * 2, 26), pHue,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            string pDesc = active
                ? string.Format("NoTensorStrata can allocate the {0} GiB host expert arena using 2 MiB large pages automatically on launch.", _state.ArenaPinGib)
                : (pending
                    ? "Sign out of Windows (or reboot), sign back in, and click Verify to confirm 2 MiB pages."
                    : "Grant SeLockMemoryPrivilege once via UAC to back the RAM expert arena with 2 MiB pages.");
            TextRenderer.DrawText(g, pDesc, Fonts.UI(12f, FontStyle.Regular),
                new Rectangle(left.X + pad, left.Y + 76, left.Width - pad * 2, 42), Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.Top | TextFormatFlags.WordBreak | TextFormatFlags.NoPadding);
            if (busy)
                WizardPaint.Progress(g, new RectangleF(left.X + pad, left.Bottom - 14, left.Width - pad * 2, 4), 0f, Theme.Warn, true, phase);

            DrawCard(g, right, Theme.Surface, Theme.LineSoft, 8f);
            WizardPaint.Caps(g, "ARENA CONFIGURATION", right.X + pad, right.Y + 18f, Theme.Faint);
            int ry = right.Y + 46;
            int rw = right.Width - pad * 2;
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Page size", active ? "2 MiB" : "4 KiB", active ? Theme.Mint : Theme.Warn);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "Pinned arena", _state.ArenaPinGib + " GiB", Theme.Text);
            ry = DrawKvRow(g, right.X + pad, ry, rw, "OS reserve", _state.RamKeepGib + " GiB (RAM keep)", Theme.Text);
            DrawKvRow(g, right.X + pad, ry, rw, "Fallback", "4 KiB virtual alloc", Theme.Text);
            TextRenderer.DrawText(g, "Everything here can be adjusted later in Setup → Advanced.",
                Fonts.UI(11f, FontStyle.Regular), new Rectangle(right.X + pad, right.Bottom - 28, rw, 18), Theme.Faint,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
        }
    }
}
