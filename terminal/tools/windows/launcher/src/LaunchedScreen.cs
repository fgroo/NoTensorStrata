using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Globalization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // ═══════════════════════════════════════════════════════════════════════════════════════
    // LaunchedScreen (Basalt / Caldera inspired)
    // Open dark #0C0C0C canvas, DECODE / PREFILL hero charts, 576-cell ExpertHexMap,
    // bottom tabbed pane (Requests | Hardware | Logs | Params), thin ticker footer bar.
    // ═══════════════════════════════════════════════════════════════════════════════════════
    internal sealed class ConsoleRequestsPane : Panel
    {
        private readonly ConsoleBarChart _barChart;
        private ConsoleTelemetrySnapshot _snap = new ConsoleTelemetrySnapshot();
        private string _model = "";

        public ConsoleRequestsPane()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
            _barChart = new ConsoleBarChart();
            Controls.Add(_barChart);
        }

        public void SetData(ConsoleTelemetrySnapshot snap, string model)
        {
            _snap = snap ?? new ConsoleTelemetrySnapshot();
            _model = model ?? "";
            _barChart.SetRequests(_snap.Recent);
            Invalidate();
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            if (_barChart == null) return;
            int w = ClientSize.Width, h = ClientSize.Height;
            if (w < 400 || h < 120) return;
            int colTable = Math.Max(340, (int)(w * 0.39f));
            int colBar = Math.Max(150, (int)(w * 0.175f));
            int gap = 22;
            _barChart.SetBounds(colTable + gap, 2, colBar, Math.Max(100, h - 10));
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);

            int w = ClientSize.Width, h = ClientSize.Height;
            if (w < 400 || h < 100) return;

            int gap = 22;
            int colTable = Math.Max(340, (int)(w * 0.39f));
            int colBar = Math.Max(150, (int)(w * 0.175f));
            int rem = w - colTable - colBar - gap * 3;
            int colMid = Math.Max(160, (int)(rem * 0.49f));
            int colRight = Math.Max(160, rem - colMid);

            int midX = colTable + gap + colBar + gap;
            int rightX = midX + colMid + gap;

            using (var vdiv = new Pen(Basalt.LineSoft, 1f))
            {
                g.DrawLine(vdiv, colTable + gap / 2, 2, colTable + gap / 2, h - 4);
                g.DrawLine(vdiv, midX - gap / 2, 2, midX - gap / 2, h - 4);
                g.DrawLine(vdiv, rightX - gap / 2, 2, rightX - gap / 2, h - 4);
            }

            // Column 1: QUEUE + RECENT REQUESTS table
            DrawQueueAndTable(g, 0, colTable, h);

            // Column 3: LAST REQUEST + BEST SINCE START
            DrawLastAndBest(g, midX, colMid, h);

            // Column 4: TOTALS
            DrawTotals(g, rightX, colRight - 4, h);
        }

        private void DrawQueueAndTable(Graphics g, int x, int w, int h)
        {
            Ink.DrawTracked(g, "QUEUE", Fonts.MonoFont(10.5f), Basalt.Fg2, x, 1f, 1.1f);
            string qMsg = _snap.Queued > 0
                ? string.Format("{0} request{1} waiting", _snap.Queued, _snap.Queued == 1 ? "" : "s")
                : "Queue empty · no request is waiting";
            TextRenderer.DrawText(g, qMsg, Fonts.UI(11.5f, FontStyle.Regular),
                new Rectangle(x, 18, w, 18), _snap.Queued > 0 ? Basalt.Warn : Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            int ty = 48;
            Ink.DrawTracked(g, "RECENT REQUESTS", Fonts.MonoFont(10.5f), Basalt.Fg2, x, ty, 1.1f);
            ty += 20;

            // Proportional columns: Time | ID | Slot | Endpoint | Output | Rate | Duration
            int[] cw = new int[7];
            cw[0] = (int)(w * 0.14f); // Time
            cw[1] = (int)(w * 0.26f); // ID
            cw[2] = (int)(w * 0.08f); // Slot
            cw[3] = (int)(w * 0.11f); // Endpoint
            cw[4] = (int)(w * 0.13f); // Output
            cw[5] = (int)(w * 0.14f); // Rate
            cw[6] = w - cw[0] - cw[1] - cw[2] - cw[3] - cw[4] - cw[5]; // Duration

            string[] heads = { "Time", "ID", "Slot", "Endpoint", "Output", "Rate", "Duration" };
            int cx = x;
            for (int c = 0; c < 7; c++)
            {
                TextFormatFlags fl = (c >= 4 ? TextFormatFlags.Right : TextFormatFlags.Left) | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding;
                TextRenderer.DrawText(g, heads[c], Fonts.UI(11f, FontStyle.Regular),
                    new Rectangle(cx, ty, cw[c] - 4, 18), Basalt.Fg3, fl);
                cx += cw[c];
            }
            ty += 22;

            List<ConsoleRequestRow> rows = _snap.Recent;
            if (rows == null || rows.Count == 0)
            {
                using (var pen = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(pen, x, ty, x + w, ty);
                string empty = string.IsNullOrEmpty(_model)
                    ? "Waiting for first request."
                    : "Server ready — send a chat or API request to see live timings.";
                TextRenderer.DrawText(g, empty, Fonts.UI(11.5f, FontStyle.Regular),
                    new Rectangle(x, ty + 14, w, 24), Basalt.Fg3,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
                return;
            }

            int rowH = 29;
            int maxRows = Math.Max(1, (h - ty) / rowH);
            int drawCount = Math.Min(rows.Count, maxRows);
            for (int i = 0; i < drawCount; i++)
            {
                ConsoleRequestRow r = rows[i];
                using (var pen = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(pen, x, ty, x + w, ty);

                string outText = r.OutputTokens > 0 ? r.OutputTokens.ToString("N0", CultureInfo.InvariantCulture) : "—";
                string rateText = r.DecodeTokS > 0 ? r.DecodeTokS.ToString("0.0", CultureInfo.InvariantCulture) : "—";
                string durText = r.DurationS > 0 ? r.DurationS.ToString("0.0", CultureInfo.InvariantCulture) + " s" : "—";
                string[] vals = { r.Time, r.Id, r.Slot, r.Endpoint, outText, rateText, durText };

                cx = x;
                for (int c = 0; c < 7; c++)
                {
                    Color col = Basalt.Fg;
                    if (c == 0 || c == 2 || c == 3) col = Basalt.Fg3;
                    if (c == 1) col = r.IsLive ? Basalt.Mint : Basalt.Fg;
                    if (r.IsLive && c >= 4) col = Basalt.AccentBright;
                    if (c == 1 && !string.IsNullOrEmpty(r.Note))
                    {
                        Font mf = Fonts.MonoFont(11f);
                        Size idSz = TextRenderer.MeasureText(r.Id, mf, new Size(120, rowH), TextFormatFlags.NoPadding);
                        TextRenderer.DrawText(g, r.Id, mf,
                            new Rectangle(cx, ty + 1, idSz.Width + 2, rowH - 2), col,
                            TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

                        Font pf = Fonts.MonoFont(9f);
                        Size noteSz = TextRenderer.MeasureText(r.Note, pf, new Size(80, 18), TextFormatFlags.NoPadding);
                        int px = cx + idSz.Width + 6;
                        int pw = noteSz.Width + 10;
                        if (px + pw <= cx + cw[c] - 2)
                        {
                            RectangleF pr = new RectangleF(px, ty + (rowH - 16) / 2f, pw, 16f);
                            Color pFill = r.IsLive ? Theme.MintTint : Theme.Surface2;
                            Color pBorder = r.IsLive ? Color.FromArgb(145, Theme.Mint) : Theme.LineSoft;
                            Color pFg = r.IsLive ? Theme.Mint : Basalt.Fg2;
                            using (GraphicsPath pp = Ink.RoundRect(pr, 3f))
                            {
                                using (var pb = new SolidBrush(pFill)) g.FillPath(pb, pp);
                                using (var ppen = new Pen(pBorder, 1f)) g.DrawPath(ppen, pp);
                            }
                            TextRenderer.DrawText(g, r.Note, pf,
                                new Rectangle(px, ty + (rowH - 16) / 2, pw, 16), pFg,
                                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
                        }
                    }
                    else
                    {
                        TextFormatFlags fl = (c >= 4 ? TextFormatFlags.Right : TextFormatFlags.Left) |
                                             TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding;
                        TextRenderer.DrawText(g, vals[c], Fonts.MonoFont(11f),
                            new Rectangle(cx, ty + 1, cw[c] - 4, rowH - 2), col, fl);
                    }
                    cx += cw[c];
                }
                ty += rowH;
            }
        }

        private void DrawLastAndBest(Graphics g, int x, int w, int h)
        {
            int y = 1;
            Ink.DrawTracked(g, "LAST REQUEST", Fonts.MonoFont(10.5f), Basalt.Fg2, x, y, 1.1f);
            y += 22;

            ConsoleRequestRow lr = _snap.LastRequest;
            string promptVal = "—";
            string hitVal = "—";
            string decVal = "—";
            if (lr != null)
            {
                if (lr.PromptTokens > 0)
                    promptVal = lr.PromptMs > 0
                        ? string.Format(CultureInfo.InvariantCulture, "{0:N0} tok in {1:0.00} s", lr.PromptTokens, lr.PromptMs / 1000.0)
                        : string.Format(CultureInfo.InvariantCulture, "{0:N0} tok", lr.PromptTokens);
                if (lr.PromptTokens > 0)
                    hitVal = string.Format("{0}%", Math.Round(100.0 * lr.ReusedTokens / lr.PromptTokens));
                if (lr.DecodeTokS > 0)
                    decVal = lr.DecodeTokS.ToString("0.0", CultureInfo.InvariantCulture) + " tok/s";
            }

            y = DrawKv(g, x, y, w, "Prompt", promptVal, false);
            y = DrawKv(g, x, y, w, "Prefix cache", hitVal, false);
            y = DrawKv(g, x, y, w, "Decode", decVal, true);

            y += 18;
            Ink.DrawTracked(g, "BEST SINCE START", Fonts.MonoFont(10.5f), Basalt.Fg2, x, y, 1.1f);
            y += 22;
            string bestDec = _snap.BestDecodeTokS > 0 ? _snap.BestDecodeTokS.ToString("0.0", CultureInfo.InvariantCulture) + " tok/s" : "—";
            string bestPre = _snap.BestPrefillTokS > 0 ? Math.Round(_snap.BestPrefillTokS).ToString("N0", CultureInfo.InvariantCulture) + " tok/s" : "—";
            y = DrawKv(g, x, y, w, "Decode", bestDec, false);
            DrawKv(g, x, y, w, "Prefill", bestPre, false);
        }

        private void DrawTotals(Graphics g, int x, int w, int h)
        {
            int y = 1;
            Ink.DrawTracked(g, "SESSION TOTALS", Fonts.MonoFont(10.5f), Basalt.Fg2, x, y, 1.1f);
            y += 22;

            string reqs = _snap.RequestsServed > 0 ? _snap.RequestsServed.ToString("N0", CultureInfo.InvariantCulture) : "0";
            string written = _snap.TokensWritten > 0 ? _snap.TokensWritten.ToString("N0", CultureInfo.InvariantCulture) : "0";
            string prompt = _snap.PromptTokens > 0 ? _snap.PromptTokens.ToString("N0", CultureInfo.InvariantCulture) : "0";
            string reused = _snap.ReusedTokens > 0 ? _snap.ReusedTokens.ToString("N0", CultureInfo.InvariantCulture) : "0";
            string tRead = FormatDur(_snap.TotalPromptMs);
            string tGen = FormatDur(_snap.TotalDecodeMs);
            string avgDec = _snap.AvgDecodeTokS > 0 ? _snap.AvgDecodeTokS.ToString("0.0", CultureInfo.InvariantCulture) + " tok/s" : "—";
            string avgPre = _snap.AvgPrefillTokS > 0 ? Math.Round(_snap.AvgPrefillTokS).ToString("N0", CultureInfo.InvariantCulture) + " tok/s" : "—";
            string up = FormatDur(_snap.UptimeS * 1000.0);

            y = DrawKv(g, x, y, w, "Requests served", reqs, false);
            y = DrawKv(g, x, y, w, "Tokens written", written, false);
            y = DrawKv(g, x, y, w, "Prompt tokens", prompt, false);
            y = DrawKv(g, x, y, w, "Reused cache", reused, false);
            y = DrawKv(g, x, y, w, "Time reading", tRead, false);
            y = DrawKv(g, x, y, w, "Time generating", tGen, false);
            y = DrawKv(g, x, y, w, "Average decode", avgDec, false);
            y = DrawKv(g, x, y, w, "Average read", avgPre, false);
            DrawKv(g, x, y, w, "Uptime", up, false);
        }

        private static int DrawKv(Graphics g, int x, int y, int w, string key, string val, bool mint)
        {
            Font vf = Fonts.MonoFont(11.5f);
            Font kf = Fonts.UI(11.5f, FontStyle.Regular);
            int measuredValW = TextRenderer.MeasureText(val, vf, new Size(w, 20), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding).Width + 8;
            int valDrawW = Math.Max(36, Math.Min(w - 56, measuredValW));
            int keyW = Math.Max(40, w - valDrawW - 8);
            TextRenderer.DrawText(g, key, kf,
                new Rectangle(x, y, keyW, 18), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, val, vf,
                new Rectangle(x + w - 4 - valDrawW, y, valDrawW, 18), mint ? Basalt.Mint : Basalt.Fg,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoClipping);
            return y + 21;
        }

        private static string FormatDur(double ms)
        {
            if (ms <= 0) return "—";
            if (ms < 60000) return Math.Round(ms / 1000.0).ToString(CultureInfo.InvariantCulture) + " s";
            if (ms < 3600000) return (ms / 60000.0).ToString("0.#", CultureInfo.InvariantCulture) + " min";
            return (ms / 3600000.0).ToString("0.#", CultureInfo.InvariantCulture) + " h";
        }
    }

    // Read-only Launch Params pane for the Console theme's Params tab.
    internal sealed class ConsoleParamsPane : Panel
    {
        private List<string[]> _rows = new List<string[]>();

        public ConsoleParamsPane()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
        }

        public void SetRows(List<string[]> rows) { _rows = rows ?? new List<string[]>(); Invalidate(); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);
            int w = ClientSize.Width;
            int colW = Math.Max(220, (w - 48) / 2);
            int perCol = Math.Max(1, (_rows.Count + 1) / 2);

            for (int i = 0; i < _rows.Count; i++)
            {
                string[] row = _rows[i];
                if (row == null || row.Length < 2) continue;
                int col = i / perCol;
                int idx = i % perCol;
                int x = col * (colW + 48);
                int y = 4 + idx * 42;
                Ink.DrawTracked(g, row[0] ?? "", Fonts.MonoFont(10f), Basalt.Fg3, x, y, 1.1f);
                string val = row[1] ?? "";
                bool warn = row.Length > 2 && row[2] == "warn";
                bool ok = !warn && (val.IndexOf("active", StringComparison.OrdinalIgnoreCase) >= 0 || val.IndexOf("Tuned", StringComparison.OrdinalIgnoreCase) >= 0);
                int tx = x;
                if (ok)
                {
                    using (var db = new SolidBrush(Basalt.Ok)) g.FillEllipse(db, x, y + 21f, 6f, 6f);
                    tx += 12;
                }
                TextRenderer.DrawText(g, val, Fonts.MonoFont(12.5f),
                    new Rectangle(tx, y + 15, Math.Max(40, colW - (tx - x)), 20), warn ? Basalt.Warn : Basalt.Fg,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
                using (var pen = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(pen, x, y + 38, x + colW, y + 38);
            }
        }
    }

    // Thin Basalt-style bottom footer bar: newest engine log line (clickable -> Logs) | session totals.
    internal sealed class ConsoleTickerBar : Control
    {
        public event Action TickerClicked;

        private string _line = "Ready";
        private Color _lineColor = Basalt.Fg3;
        private string _totals = "";
        private bool _hover;

        public ConsoleTickerBar()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
            Cursor = Cursors.Hand;
        }

        public void SetTicker(string line, Color color)
        {
            _line = string.IsNullOrEmpty(line) ? "Ready" : line.Trim();
            _lineColor = color;
            Invalidate();
        }

        public void SetTotals(string text)
        {
            if (_totals == text) return;
            _totals = text ?? "";
            Invalidate();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);
            using (var pen = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(pen, 0, 0, Width, 0);

            int totW = 0;
            if (!string.IsNullOrEmpty(_totals))
            {
                totW = TextRenderer.MeasureText(_totals, Fonts.MonoFont(11f), new Size(600, 30), TextFormatFlags.NoPadding).Width + 18;
                TextRenderer.DrawText(g, _totals, Fonts.MonoFont(11f),
                    new Rectangle(Width - totW - 14, 1, totW, Height - 2), Basalt.Fg2,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }
            int avail = Math.Max(80, Width - totW - 44);
            Color lc = _hover ? Basalt.Fg : (_lineColor == Theme.LogLevelInfo ? Basalt.Fg3 : _lineColor);
            TextRenderer.DrawText(g, _line, Fonts.MonoFont(11f),
                new Rectangle(18, 1, avail, Height - 2), lc,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
        }

        protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; Invalidate(); }
        protected override void OnMouseDown(MouseEventArgs e) { base.OnMouseDown(e); if (TickerClicked != null) TickerClicked(); }
    }

    // ═══════════════════════════════════════════════════════════════════════════════════════
    // LaunchedScreen (Basalt / Caldera inspired with ExpertHexMap)
    // ═══════════════════════════════════════════════════════════════════════════════════════
    internal sealed class LaunchedScreen : Panel
    {
        public event Action OpenChatRequested;
        public event Action StopServerRequested;
        public event Action CopyLogRequested;
        public event Action ClearLogRequested;
        public event Action SetupRequested;
        public event Action BenchRequested;
        public event Action ShareRequested;

        // Shared controls
        private readonly ConsoleLogBox _consoleLog;

        // ── Console layout controls ──
        private readonly Panel _consoleRoot;
        private readonly Panel _heroBand;
        private readonly ConsoleAreaChart _decChart;
        private readonly ConsoleAreaChart _preChart;
        private readonly ExpertHexMap _hexMap;
        private readonly ConsoleBtn _btnMapLayer;
        private readonly ConsoleBtn _btnMapTier;
        private readonly ConsoleBtn _btnMapShift;
        private readonly Panel _tabStrip;
        private readonly ConsoleTabBar _tabs;
        private readonly ConsoleBtn _btnCBench, _btnCShare, _btnCSetup, _btnCStop, _btnCChat;
        private readonly Panel _paneHost;
        private readonly ConsoleRequestsPane _paneReq;
        private readonly ConsoleHardwarePane _paneHw;
        private readonly Panel _paneLogs;
        private readonly ConsoleParamsPane _paneParams;
        private readonly ConsoleTickerBar _ticker;

        // State
        private string _model = "No model selected";
        private string _endpoint = "";
        private int _stage;
        private bool _running;
        private int _logCount;
        private double _decTokS;
        private bool _hasDec;
        private double _preTokS;
        private bool _hasPre;
        private readonly List<double> _decHist = new List<double>();
        private readonly List<double> _preHist = new List<double>();
        private ConsoleTelemetrySnapshot _snap = new ConsoleTelemetrySnapshot();
        private List<string[]> _paramRows = new List<string[]>();

        public int ActiveConsoleTab { get { return _tabs.SelectedIndex; } }

        public LaunchedScreen()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;

            _consoleLog = new ConsoleLogBox("CONSOLE", Basalt.Bg, Basalt.LineSoft, false, 0, 0) { Dock = DockStyle.Fill };
            _consoleLog.CopyRequested += delegate { if (CopyLogRequested != null) CopyLogRequested(); else _consoleLog.Log.CopyAll(); };
            _consoleLog.ClearRequested += delegate { if (ClearLogRequested != null) ClearLogRequested(); else ClearLog(); };

            // ── Build Launched console layout ──
            _consoleRoot = new Panel { Dock = DockStyle.Fill, BackColor = Basalt.Bg };

            _heroBand = new Panel { BackColor = Basalt.Bg };
            SetDoubleBuffered(_heroBand);
            _heroBand.Paint += PaintConsoleHero;
            _decChart = new ConsoleAreaChart();
            _preChart = new ConsoleAreaChart();
            _hexMap = new ExpertHexMap();
            _btnMapLayer = new ConsoleBtn { Text = "By Layer", Font = Fonts.MonoFont(9.5f), AccentOutline = true };
            _btnMapTier = new ConsoleBtn { Text = "By Tier", Font = Fonts.MonoFont(9.5f) };
            _btnMapShift = new ConsoleBtn { Text = "Shift ⇄", Font = Fonts.MonoFont(9.5f) };
            _btnMapLayer.Click += delegate
            {
                _hexMap.GroupByTier = false;
                _btnMapLayer.AccentOutline = true; _btnMapTier.AccentOutline = false;
                _btnMapLayer.Invalidate(); _btnMapTier.Invalidate();
            };
            _btnMapTier.Click += delegate
            {
                _hexMap.GroupByTier = true;
                _btnMapLayer.AccentOutline = false; _btnMapTier.AccentOutline = true;
                _btnMapLayer.Invalidate(); _btnMapTier.Invalidate();
            };
            _btnMapShift.Click += delegate { _hexMap.TriggerShiftPulse(); };
            _heroBand.Controls.AddRange(new Control[] { _decChart, _preChart, _hexMap, _btnMapLayer, _btnMapTier, _btnMapShift });

            _tabStrip = new Panel { BackColor = Basalt.Bg };
            _tabStrip.Paint += delegate(object s, PaintEventArgs pe) { using (var p = new Pen(Basalt.LineSoft, 1f)) pe.Graphics.DrawLine(p, 20, _tabStrip.Height - 1, _tabStrip.Width - 20, _tabStrip.Height - 1); };
            SetDoubleBuffered(_tabStrip);
            _tabStrip.Paint += PaintTabStrip;
            _tabs = new ConsoleTabBar("Requests", "Hardware", "Logs", "Params");
            _tabs.TabChanged += delegate(int idx) { ApplyConsoleTab(idx); };
            _btnCBench = new ConsoleBtn { Text = "Bench" };
            _btnCShare = new ConsoleBtn { Text = "Share", MintAccent = true, ShareIcon = true };
            _btnCSetup = new ConsoleBtn { Text = "Setup" };
            _btnCStop = new ConsoleBtn { Text = "Stop", Danger = true };
            _btnCChat = new ConsoleBtn { Text = "↗ Open Chat", AccentOutline = true };
            _btnCBench.Click += delegate { if (BenchRequested != null) BenchRequested(); };
            _btnCShare.Click += delegate { if (ShareRequested != null) ShareRequested(); };
            _btnCSetup.Click += delegate { if (SetupRequested != null) SetupRequested(); };
            _btnCStop.Click += delegate { if (StopServerRequested != null) StopServerRequested(); };
            _btnCChat.Click += delegate { if (OpenChatRequested != null) OpenChatRequested(); };
            _tabStrip.Controls.AddRange(new Control[] { _tabs, _btnCBench, _btnCShare, _btnCSetup, _btnCStop, _btnCChat });

            _paneHost = new Panel { BackColor = Basalt.Bg };
            _paneReq = new ConsoleRequestsPane { Dock = DockStyle.Fill };
            _paneHw = new ConsoleHardwarePane { Dock = DockStyle.Fill, Visible = false };
            _paneLogs = new Panel { Dock = DockStyle.Fill, BackColor = Basalt.Bg, Visible = false };
            _paneLogs.Controls.Add(_consoleLog);
            _paneParams = new ConsoleParamsPane { Dock = DockStyle.Fill, Visible = false };
            _paneHost.Controls.AddRange(new Control[] { _paneReq, _paneHw, _paneLogs, _paneParams });

            _ticker = new ConsoleTickerBar();
            _ticker.TickerClicked += delegate { SelectConsoleTab(2); };

            _consoleRoot.Controls.AddRange(new Control[] { _heroBand, _tabStrip, _paneHost, _ticker });
            Controls.Add(_consoleRoot);
            ApplyConsoleTab(0);
        }

        private static void SetDoubleBuffered(Control c)
        {
            typeof(Control).InvokeMember("DoubleBuffered",
                System.Reflection.BindingFlags.SetProperty | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic,
                null, c, new object[] { true });
        }

        public void SelectConsoleTab(int index)
        {
            _tabs.SelectedIndex = index;
            ApplyConsoleTab(index);
        }

        public void SeedActiveHexPreview(float phase01 = 0.42f)
        {
            _hexMap.SeedActiveGlow(phase01);
        }

        public void SetHardwareSnapshot(ConsoleHardwareSnapshot hw)
        {
            _paneHw.SetHardware(hw);
        }

        public void SetExpertRanks(int[] ranks, int rankedCount)
        {
            _hexMap.SetExpertRanks(ranks, rankedCount);
        }

        private void ApplyConsoleTab(int idx)
        {
            _paneReq.Visible = idx == 0;
            _paneHw.Visible = idx == 1;
            _paneLogs.Visible = idx == 2;
            _paneParams.Visible = idx == 3;
            _paneHost.PerformLayout();
        }

        // ── Public Data API (compatible with existing NoTensorStrataLauncher.cs + live /metrics) ──
        public void AppendLog(string line, Color color)
        {
            string clean = LogPanel.SanitizeLine(line);
            if (_consoleLog != null)
            {
                _consoleLog.Log.Append(clean, color);
                _consoleLog.SetCount(_consoleLog.Log.LineCount);
            }
            _logCount++;
            _tabs.SetCount(2, _logCount.ToString(CultureInfo.InvariantCulture));
            _ticker.SetTicker(clean, color);
        }

        public void ClearLog()
        {
            if (_consoleLog != null)
            {
                _consoleLog.Log.Clear();
                _consoleLog.SetCount(0);
            }
            _logCount = 0;
            _tabs.SetCount(2, "");
            _ticker.SetTicker("Log cleared", Basalt.Fg3);
        }

        public void SetSession(string model, string endpoint, string pid)
        {
            _model = string.IsNullOrEmpty(model) ? "No model selected" : model;
            _endpoint = endpoint ?? "";
            _paneReq.SetData(_snap, _model);
            _heroBand.Invalidate();
        }

        public void SetState(string word, Color hue)
        {
            _heroBand.Invalidate();
        }

        public void SetStage(int stage)
        {
            _stage = stage;
            _heroBand.Invalidate();
        }

        public void SetLiveTelemetry(int stage, float ramFrac, string ramText, float vramFrac, string vramText)
        {
            _stage = stage;
            _heroBand.Invalidate();
        }

        public void SetElapsed(int seconds)
        {
            if (_snap != null && seconds >= 0) _snap.UptimeS = seconds;
        }

        public void SetReadout(double tokS, bool has)
        {
            _hasDec = has && tokS >= 0;
            _decTokS = _hasDec ? tokS : 0;
            if (_hasDec)
            {
                _decHist.Add(tokS);
                if (_decHist.Count > 60) _decHist.RemoveAt(0);
            }
            SyncChartsAndHex();
            _heroBand.Invalidate();
        }

        public void SeedPreviewHistory(double peak)
        {
            _decHist.Clear();
            double[] shape = { 0.46, 0.58, 0.63, 0.75, 0.70, 0.82, 0.87, 0.84, 0.92, 0.95, 0.91, 0.98, 0.96, 1.00, 0.97, 0.99 };
            for (int i = 0; i < 40; i++) _decHist.Add(double.NaN);
            for (int i = 0; i < shape.Length; i++) _decHist.Add(peak * shape[i]);
            _decTokS = peak;
            _hasDec = true;
            _preTokS = 1277.6;
            _hasPre = true;
            _preHist.Clear();
            for (int i = 0; i < 52; i++) _preHist.Add(double.NaN);
            double[] pshape = { 0.82, 0.91, 0.96, 0.94, 0.99, 1.00, 0.97, 0.95 };
            for (int i = 0; i < pshape.Length; i++) _preHist.Add(_preTokS * pshape[i]);
            SyncChartsAndHex();
            _heroBand.Invalidate();
        }

        public void SetConsoleSnapshot(ConsoleTelemetrySnapshot snap)
        {
            _snap = snap ?? new ConsoleTelemetrySnapshot();
            if (_snap.HasDecode) { _decTokS = _snap.DecodeTokS; _hasDec = true; }
            if (_snap.HasPrefill) { _preTokS = _snap.PrefillTokS; _hasPre = true; }
            _paneReq.SetData(_snap, _model);
            _tabs.SetCount(0, _snap.RequestsServed > 0 ? _snap.RequestsServed.ToString(CultureInfo.InvariantCulture) : "");
            if (_snap.RequestsServed > 0 || _snap.TokensWritten > 0)
            {
                _ticker.SetTotals(string.Format(CultureInfo.InvariantCulture,
                    "{0:N0} requests · {1} prompt · {2} output",
                    _snap.RequestsServed, ShortCount(_snap.PromptTokens), ShortCount(_snap.TokensWritten)));
            }
            else
            {
                _ticker.SetTotals(_endpoint);
            }
            SyncChartsAndHex();
            _heroBand.Invalidate();
        }

        private void SyncChartsAndHex()
        {
            bool generating = string.Equals(_snap.State, "generating", StringComparison.OrdinalIgnoreCase);
            bool reading = string.Equals(_snap.State, "reading", StringComparison.OrdinalIgnoreCase);

            double[] dh = (_snap.DecodeHistory != null && _snap.DecodeHistory.Length > 0) ? _snap.DecodeHistory : _decHist.ToArray();
            double[] ph = (_snap.PrefillHistory != null && _snap.PrefillHistory.Length > 0) ? _snap.PrefillHistory : _preHist.ToArray();
            _decChart.SetSeries(dh, _hasDec ? _decTokS : 0, generating);
            _preChart.SetSeries(ph, _hasPre ? _preTokS : 0, reading);

            if (_snap.HasExpertSplit)
                _hexMap.SetTierSplit(_snap.VramShare, _snap.SsdShare, _snap.ExpertSlots, _snap.ExpertTotal);
            else
                _hexMap.SetTierSplit(0.35f, 0f, 5269, 14400);

            if (generating) _hexMap.SetSweep(ExpertHexMap.SweepKind.Decode, _decTokS > 0 ? _decTokS : 93.0);
            else if (reading) _hexMap.SetSweep(ExpertHexMap.SweepKind.Prefill, _preTokS > 0 ? _preTokS : 1200.0);
            else _hexMap.SetSweep(ExpertHexMap.SweepKind.None, 0);
        }

        public void SetParams(List<string[]> rows)
        {
            _paramRows = rows ?? new List<string[]>();
            _paneParams.SetRows(_paramRows);
        }

        public bool IsStopSweepActive { get { return _hexMap != null && _hexMap.IsStopSweepActive; } }

        public void TriggerStopSweep()
        {
            if (_hexMap != null) _hexMap.TriggerTransitionSweep(false);
        }

        public void SetRunning(bool running)
        {
            bool changed = (_running != running);
            _running = running;
            _btnCStop.Enabled = running;
            if (changed && _hexMap != null)
                _hexMap.TriggerTransitionSweep(running);
            _heroBand.Invalidate();
        }

        // ── Console Hero Painting (3 cohesive Strata surface cards on #0C0C0C) ──
        private static void DrawHeroCard(Graphics g, RectangleF r)
        {
            using (GraphicsPath p = Ink.RoundRect(r, 8f))
            {
                using (var bg = new SolidBrush(Basalt.Surface)) g.FillPath(bg, p);
                using (var hi = new Pen(Color.FromArgb(12, 0xff, 0xff, 0xff), 1f))
                    g.DrawLine(hi, r.X + 8f, r.Y + 1f, r.Right - 8f, r.Y + 1f);
                using (var border = new Pen(Basalt.Line, 1f)) g.DrawPath(border, p);
            }
        }

        private void GetHeroCardRects(int w, int h, out Rectangle r1, out Rectangle r2, out Rectangle r3)
        {
            const int padX = 20, padTop = 12, padBot = 10, gap = 14;
            int innerW = Math.Max(300, w - padX * 2);
            int cardH = Math.Max(160, h - padTop - padBot);
            int c3W = Math.Max(330, Math.Min(430, (int)(innerW * 0.35f)));
            int remW = innerW - c3W - gap * 2;
            int c1W = (int)(remW * 0.53f);
            int c2W = remW - c1W;
            r1 = new Rectangle(padX, padTop, c1W, cardH);
            r2 = new Rectangle(padX + c1W + gap, padTop, c2W, cardH);
            r3 = new Rectangle(padX + c1W + gap + c2W + gap, padTop, c3W, cardH);
        }

        private void PaintConsoleHero(object sender, PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);

            int w = _heroBand.Width, h = _heroBand.Height;
            if (w < 600 || h < 200) return;

            Rectangle r1, r2, r3;
            GetHeroCardRects(w, h, out r1, out r2, out r3);
            DrawHeroCard(g, new RectangleF(r1.X + 0.5f, r1.Y + 0.5f, r1.Width - 1f, r1.Height - 1f));
            DrawHeroCard(g, new RectangleF(r2.X + 0.5f, r2.Y + 0.5f, r2.Width - 1f, r2.Height - 1f));
            DrawHeroCard(g, new RectangleF(r3.X + 0.5f, r3.Y + 0.5f, r3.Width - 1f, r3.Height - 1f));

            const int ip = 18;
            int x1 = r1.X + ip, col1W = r1.Width - ip * 2;
            int x2 = r2.X + ip, col2W = r2.Width - ip * 2;
            int x3 = r3.X + ip, col3W = r3.Width - ip * 2;
            int ty = r1.Y + 14;

            bool generating = string.Equals(_snap.State, "generating", StringComparison.OrdinalIgnoreCase);
            bool reading = string.Equals(_snap.State, "reading", StringComparison.OrdinalIgnoreCase);

            // Card 1: DECODE (Strata Mint live readout + tight tok/s baseline)
            Ink.DrawTracked(g, "DECODE", Fonts.MonoFont(10f), Basalt.Fg2, x1, ty, 1.2f);
            string decTag = generating ? "● LIVE" : (_hasDec ? "last request" : "standby");
            TextRenderer.DrawText(g, decTag, Fonts.MonoFont(10f),
                new Rectangle(x1 + 64, ty - 1, 120, 16), generating ? Basalt.Mint : Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            if (_snap.BestDecodeTokS > 0)
            {
                TextRenderer.DrawText(g, string.Format(CultureInfo.InvariantCulture, "peak {0:0.0} · 60s", _snap.BestDecodeTokS),
                    Fonts.MonoFont(10f), new Rectangle(x1 + col1W - 130, ty - 1, 130, 16), Basalt.Fg3,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }

            string decStr = _hasDec ? _decTokS.ToString("0.0", CultureInfo.InvariantCulture) : "—";
            Color decCol = generating ? Basalt.Mint : Basalt.Fg;
            Font decFont = Fonts.MonoFont(48f);
            int decMeasureW;
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            {
                sf.FormatFlags |= StringFormatFlags.NoWrap;
                decMeasureW = (int)Math.Ceiling(g.MeasureString(decStr, decFont, 500, sf).Width);
            }
            int decDrawW = Math.Min(col1W - 56, decMeasureW + 4);
            TextRenderer.DrawText(g, decStr, decFont, new Rectangle(x1 - 2, ty + 20, decDrawW + 8, 60), decCol,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, "tok/s", Fonts.MonoFont(12f),
                new Rectangle(x1 + decDrawW + 6, ty + 52, 52, 20), Basalt.Fg2,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);

            int totalSlots = Math.Max(1, _snap.SlotsTotal);
            string slotWord = totalSlots == 1 ? "slot" : "slots";
            string sub1 = _stage >= 1 && _stage <= 3
                ? (_stage == 1 ? "reading weights…" : (_stage == 2 ? "loading RAM arena…" : "filling VRAM cache…"))
                : (generating ? string.Format("{0} {1} · {2} active", totalSlots, slotWord, Math.Max(1, _snap.SlotsActive))
                              : string.Format("{0} {1} · {2}", totalSlots, slotWord, _running ? "idle" : "stopped"));
            TextRenderer.DrawText(g, sub1, Fonts.MonoFont(11f), new Rectangle(x1, ty + 88, col1W, 18), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

            // Card 2: PREFILL
            Ink.DrawTracked(g, "PREFILL", Fonts.MonoFont(10f), Basalt.Fg2, x2, ty, 1.2f);
            string preTag = reading ? "● READING" : (_hasPre ? "LAST READ" : "STANDBY");
            TextRenderer.DrawText(g, preTag, Fonts.MonoFont(10f),
                new Rectangle(x2 + 70, ty - 1, 100, 16), reading ? Basalt.Accent : Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            if (_snap.BestPrefillTokS > 0)
            {
                TextRenderer.DrawText(g, string.Format(CultureInfo.InvariantCulture, "peak {0:N0} · 60s", Math.Round(_snap.BestPrefillTokS)),
                    Fonts.MonoFont(10f), new Rectangle(x2 + col2W - 130, ty - 1, 130, 16), Basalt.Fg3,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }

            string preStr = _hasPre ? Math.Round(_preTokS).ToString("N0", CultureInfo.InvariantCulture) : "—";
            Color preCol = reading
                ? Basalt.HeatAt(Math.Max(0.62f, Math.Min(1f, (float)(_preTokS / Basalt.HeatTop(_snap.BestPrefillTokS, _preTokS)))))
                : Basalt.Fg;
            Font preFont = Fonts.MonoFont(38f);
            int preMeasureW;
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            {
                sf.FormatFlags |= StringFormatFlags.NoWrap;
                preMeasureW = (int)Math.Ceiling(g.MeasureString(preStr, preFont, 500, sf).Width);
            }
            int preDrawW = Math.Min(col2W - 56, preMeasureW + 4);
            TextRenderer.DrawText(g, preStr, preFont, new Rectangle(x2 - 2, ty + 30, preDrawW + 8, 48), preCol,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, "tok/s", Fonts.MonoFont(12f),
                new Rectangle(x2 + preDrawW + 6, ty + 52, 52, 20), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);

            string preSub = !string.IsNullOrEmpty(_snap.PrefillSub)
                ? _snap.PrefillSub
                : (_hasPre ? "bare uncached prompt throughput" : "no prompt read yet");
            TextRenderer.DrawText(g, preSub, Fonts.MonoFont(10.5f), new Rectangle(x2, ty + 88, col2W, 18), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

            // Card 3: EXPERTS · STRATA DIE-MAP legend + 3px tier split bar + caption
            Ink.DrawTracked(g, "EXPERT HEAT", Fonts.MonoFont(10f), Basalt.Fg2, x3, ty, 1.15f);

            float vramPct = _snap.HasExpertSplit ? _snap.VramShare * 100f : 36.6f;
            float ramPct = Math.Max(0f, 100f - vramPct - (_snap.HasExpertSplit ? _snap.SsdShare * 100f : 0f));

            Basalt.DrawHexSwatch(g, x3, ty + 27f, 10f, 9f, false, Basalt.Mint);
            TextRenderer.DrawText(g, "VRAM · hit", Fonts.MonoFont(10f),
                new Rectangle(x3 + 15, ty + 24, 112, 16), Basalt.Fg2,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, vramPct.ToString("0.0", CultureInfo.InvariantCulture) + "%", Fonts.MonoFont(19f),
                new Rectangle(x3 - 1, ty + 40, 120, 24), Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            int rx = x3 + 124;
            Basalt.DrawHexSwatch(g, rx, ty + 27f, 10f, 9f, true, Basalt.TierCpu);
            TextRenderer.DrawText(g, "CPU·RAM · fetch", Fonts.MonoFont(10f),
                new Rectangle(rx + 15, ty + 24, 128, 16), Basalt.Fg2,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, ramPct.ToString("0.0", CultureInfo.InvariantCulture) + "%", Fonts.MonoFont(19f),
                new Rectangle(rx - 1, ty + 40, 120, 24), Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // 3px proportional VRAM / CPU·RAM split bar
            int barY = ty + 68;
            using (var trk = new SolidBrush(Basalt.Raised)) g.FillRectangle(trk, x3, barY, col3W, 3);
            int vw = (int)Math.Round(col3W * Math.Max(0f, Math.Min(1f, vramPct / 100f)));
            if (vw > 0) using (var vb = new SolidBrush(Basalt.Mint)) g.FillRectangle(vb, x3, barY, vw, 3);

            TextRenderer.DrawText(g, "16×36 live residency", Fonts.MonoFont(10f),
                new Rectangle(x3, r3.Bottom - 26, col3W - 140, 18), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, "Hover tile to inspect", Fonts.MonoFont(10f),
                new Rectangle(x3 + col3W - 142, r3.Bottom - 26, 142, 18), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }

        private void PaintTabStrip(object sender, PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.Clear(Basalt.Bg);
            using (var pen = new Pen(Basalt.Line, 1f))
                g.DrawLine(pen, 20, _tabStrip.Height - 1, _tabStrip.Width - 20, _tabStrip.Height - 1);
        }

        private static string ShortCount(long n)
        {
            if (n >= 1000000) return (n / 1000000.0).ToString("0.#", CultureInfo.InvariantCulture) + "M";
            if (n >= 1000) return (n / 1000.0).ToString("0.#", CultureInfo.InvariantCulture) + "k";
            return n.ToString(CultureInfo.InvariantCulture);
        }

        // ── Layout ──
        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            if (_consoleRoot == null) return;
            int cw = ClientSize.Width, ch = ClientSize.Height;
            if (cw < 400 || ch < 320) return;

            // Console layout (3 rounded Strata cards, tab strip, bottom panel, footer ticker)
            const int padX = 20, tabH = 42, footH = 30;
            int heroH2 = Math.Max(285, Math.Min(375, (int)(ch * 0.45f)));
            _heroBand.SetBounds(0, 0, cw, heroH2);

            Rectangle r1, r2, r3;
            GetHeroCardRects(cw, heroH2, out r1, out r2, out r3);
            const int ip = 18;
            int chartTop = r1.Y + 126;
            int chartH = Math.Max(92, r1.Bottom - chartTop - 16);
            _decChart.SetBounds(r1.X + ip, chartTop, Math.Max(80, r1.Width - ip * 2), chartH);
            _preChart.SetBounds(r2.X + ip, chartTop, Math.Max(80, r2.Width - ip * 2), chartH);
            int sbRight = r3.Right - ip;
            _btnMapShift.SetBounds(sbRight - 60, r3.Y + 10, 60, 22);
            _btnMapTier.SetBounds(sbRight - 122, r3.Y + 10, 58, 22);
            _btnMapLayer.SetBounds(sbRight - 190, r3.Y + 10, 64, 22);
            int hexTop = r3.Y + 92;
            _hexMap.SetBounds(r3.X + ip, hexTop, Math.Max(120, r3.Width - ip * 2), Math.Max(116, r3.Bottom - hexTop - 30));

            _tabStrip.SetBounds(0, heroH2, cw, tabH);
            _tabs.SetBounds(padX, 0, 390, tabH - 1);

            int bx = cw - padX;
            bx -= 104; _btnCChat.SetBounds(bx, 6, 104, 28);
            bx -= 70; _btnCStop.SetBounds(bx, 6, 62, 28);
            bx -= 70; _btnCSetup.SetBounds(bx, 6, 62, 28);
            bx -= 92; _btnCShare.SetBounds(bx, 6, 84, 28);
            bx -= 70; _btnCBench.SetBounds(bx, 6, 62, 28);

            int innerW = cw - padX * 2;
            int paneTop = heroH2 + tabH + 12;
            int paneH = Math.Max(160, ch - paneTop - footH - 8);
            _paneHost.SetBounds(padX, paneTop, innerW, paneH);

            _ticker.SetBounds(0, ch - footH, cw, footH);
        }

        protected override void OnResize(EventArgs eventargs) { base.OnResize(eventargs); PerformLayout(); }
    }
}
