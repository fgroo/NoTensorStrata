using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Globalization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Data records shared between NoTensorStrataLauncher's /metrics poller and the Console LaunchedScreen.
    internal sealed class ConsoleRequestRow
    {
        public string Time = "";
        public string Id = "";
        public string Note = "";       // e.g. "length", "stop", "live"
        public string Slot = "s0";
        public string Endpoint = "chat";
        public int PromptTokens;
        public int ReusedTokens;
        public int OutputTokens;
        public double DecodeTokS;
        public double PrefillTokS;
        public double PromptMs;
        public double DurationS;
        public bool IsLive;
    }

    internal sealed class ConsoleTelemetrySnapshot
    {
        public bool HasData;
        public string State = "idle";  // idle, reading, generating, unloaded
        public int SlotsTotal = 1;
        public int SlotsActive;
        public int Queued;

        public double DecodeTokS;
        public bool HasDecode;
        public double PrefillTokS;
        public bool HasPrefill;
        public string PrefillSub = "";

        public double[] DecodeHistory = new double[0];
        public double[] PrefillHistory = new double[0];

        public bool HasExpertSplit;
        public float VramShare;        // 0..1
        public float SsdShare { get; set; } // 0..1
        public int ExpertSlots;
        public int ExpertTotal;

        public int RequestsServed;
        public long TokensWritten;
        public long PromptTokens;
        public long ReusedTokens;
        public double TotalPromptMs;
        public double TotalDecodeMs;
        public double AvgDecodeTokS;
        public double AvgPrefillTokS;
        public double BestDecodeTokS;
        public double BestPrefillTokS;
        public double UptimeS;

        public ConsoleRequestRow LastRequest;
        public List<ConsoleRequestRow> Recent = new List<ConsoleRequestRow>();
    }

    // Minimalist Basalt hero area chart: thin baseline, crisp line, soft vertical gradient fill,
    // single right-aligned max tick (e.g. "1.5k", "50k", "120"), and interactive hover crosshair.
    internal sealed class ConsoleAreaChart : Control
    {
        private double[] _samples = new double[0];
        private double _shownHeadline;
        private bool _active;
        private int _hoverIdx = -1;

        private static readonly double[] Steps = {
            10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000,
            1200, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 16000, 20000, 32000, 50000, 100000
        };

        public ConsoleAreaChart()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Surface;
        }

        public void SetSeries(double[] samples, double headline, bool active)
        {
            _samples = samples ?? new double[0];
            _shownHeadline = headline;
            _active = active;
            Invalidate();
        }

        private static double NiceMax(double v)
        {
            double target = v * 1.15;
            for (int i = 0; i < Steps.Length; i++)
                if (Steps[i] >= target) return Steps[i];
            return Math.Ceiling(target / 10000.0) * 10000.0;
        }

        private static string FormatTick(double n)
        {
            if (n >= 1e6) return (n / 1e6).ToString("0.#", CultureInfo.InvariantCulture) + "M";
            if (n >= 1000) return (n / 1000).ToString("0.#", CultureInfo.InvariantCulture) + "k";
            return Math.Round(n).ToString(CultureInfo.InvariantCulture);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(BackColor);
            int w = Width, h = Height;
            if (w < 60 || h < 40) return;

            const int tickW = 38;
            int plotW = w - tickW;
            int topY = 18;
            int botY = h - 6;
            int plotH = Math.Max(16, botY - topY);

            double mx = Math.Max(40.0, _shownHeadline);
            for (int i = 0; i < _samples.Length; i++)
                if (_samples[i] > mx) mx = _samples[i];
            double maxVal = NiceMax(mx);

            // Hairline baseline + faint dashed reference lines
            using (var gl = new Pen(Basalt.LineSoft, 1f) { DashStyle = DashStyle.Dot })
            {
                g.DrawLine(gl, 0, topY, plotW, topY);
                g.DrawLine(gl, 0, topY + plotH / 2f, plotW, topY + plotH / 2f);
            }
            using (var bl = new Pen(Basalt.Line, 1f))
                g.DrawLine(bl, 0, botY, plotW, botY);

            // Top and midline y-axis tick labels
            TextRenderer.DrawText(g, FormatTick(maxVal), Fonts.MonoFont(10.5f),
                new Rectangle(plotW + 4, topY - 7, tickW - 4, 16), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, FormatTick(maxVal * 0.5), Fonts.MonoFont(10.5f),
                new Rectangle(plotW + 4, topY + plotH / 2 - 7, tickW - 4, 16), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // Draw polyline segments (NaN or <0 breaks line, 0 stays flat on baseline)
            Color stroke = _active ? Basalt.Mint : Basalt.Fg2;
            Color fillTop = _active ? Color.FromArgb(46, Basalt.Mint) : Color.FromArgb(22, Basalt.Fg2);
            int n = Math.Max(2, _samples.Length);
            double[] padded = _samples;
            if (padded.Length < 60)
            {
                padded = new double[60];
                int off = 60 - _samples.Length;
                for (int i = 0; i < off; i++) padded[i] = double.NaN;
                for (int i = 0; i < _samples.Length; i++) padded[off + i] = _samples[i];
                n = 60;
            }

            List<PointF> seg = new List<PointF>();
            for (int i = 0; i < n; i++)
            {
                double v = padded[i];
                if (double.IsNaN(v) || double.IsInfinity(v) || v < 0)
                {
                    DrawSegment(g, seg, botY, topY, stroke, fillTop);
                    seg.Clear();
                    continue;
                }
                float px = (float)i / (n - 1) * plotW;
                float py = botY - 1f - (float)(Math.Min(v, maxVal) / maxVal) * (plotH - 2f);
                seg.Add(new PointF(px, py));
            }
            DrawSegment(g, seg, botY, topY, stroke, fillTop);

            // Interactive hover crosshair
            if (_hoverIdx >= 0 && _hoverIdx < n)
            {
                float hx = (float)_hoverIdx / (n - 1) * plotW;
                using (var hp = new Pen(Basalt.Fg3, 1f))
                    g.DrawLine(hp, hx, topY, hx, botY);
                double hv = padded[_hoverIdx];
                int ago = n - 1 - _hoverIdx;
                string label;
                if (!double.IsNaN(hv) && hv >= 0)
                {
                    float hy = botY - 1f - (float)(Math.Min(hv, maxVal) / maxVal) * (plotH - 2f);
                    using (var dot = new SolidBrush(_active ? Basalt.Mint : Basalt.Accent))
                        g.FillEllipse(dot, hx - 3.5f, hy - 3.5f, 7f, 7f);
                    label = ago == 0
                        ? string.Format(CultureInfo.InvariantCulture, "{0:0.#} tok/s · now", hv)
                        : string.Format(CultureInfo.InvariantCulture, "{0:0.#} tok/s · {1}s ago", hv, ago);
                }
                else
                {
                    label = string.Format("idle · {0}s ago", ago);
                }
                Size sz = TextRenderer.MeasureText(label, Fonts.MonoFont(10.5f), new Size(200, 20), TextFormatFlags.NoPadding);
                int lx = hx > plotW * 0.6f ? (int)(hx - sz.Width - 8) : (int)(hx + 8);
                TextRenderer.DrawText(g, label, Fonts.MonoFont(10.5f),
                    new Rectangle(Math.Max(0, lx), 2, sz.Width + 4, 15), Basalt.Fg,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }
        }

        private static void DrawSegment(Graphics g, List<PointF> seg, int botY, int topY, Color stroke, Color fillTop)
        {
            if (seg.Count == 0) return;
            if (seg.Count == 1)
            {
                PointF p = seg[0];
                using (var pen = new Pen(stroke, 1.6f))
                    g.DrawLine(pen, p.X, p.Y, p.X + 1.5f, p.Y);
                return;
            }
            PointF[] pts = seg.ToArray();
            using (var fp = new GraphicsPath())
            {
                fp.AddLines(pts);
                fp.AddLine(pts[pts.Length - 1].X, botY, pts[0].X, botY);
                fp.CloseFigure();
                using (var fb = new LinearGradientBrush(new Rectangle(0, topY, 1, Math.Max(1, botY - topY)),
                    fillTop, Color.FromArgb(4, fillTop), LinearGradientMode.Vertical))
                {
                    g.FillPath(fb, fp);
                }
            }
            using (var pen = new Pen(stroke, 1.6f) { LineJoin = LineJoin.Round })
                g.DrawLines(pen, pts);
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int plotW = Math.Max(1, Width - 38);
            int idx = (int)Math.Round(Math.Max(0f, Math.Min(1f, (float)e.X / plotW)) * 59f);
            if (idx != _hoverIdx) { _hoverIdx = idx; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            base.OnMouseLeave(e);
            if (_hoverIdx != -1) { _hoverIdx = -1; Invalidate(); }
        }
    }

    // Basalt "TOKENS PER REQUEST" paired bar chart: muted grey prompt read + ember generated.
    internal sealed class ConsoleBarChart : Control
    {
        private List<ConsoleRequestRow> _rows = new List<ConsoleRequestRow>();

        public ConsoleBarChart()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
        }

        public void SetRequests(List<ConsoleRequestRow> recentNewestFirst)
        {
            _rows = recentNewestFirst ?? new List<ConsoleRequestRow>();
            Invalidate();
        }

        private static string ShortK(double n)
        {
            if (n >= 1000) return (n / 1000.0).ToString("0.0", CultureInfo.InvariantCulture) + "K";
            return Math.Round(n).ToString(CultureInfo.InvariantCulture);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(BackColor);
            int w = Width, h = Height;
            if (w < 80 || h < 70) return;

            // Header + legend
            Ink.DrawTracked(g, "TOKENS PER REQUEST", Fonts.MonoFont(10.5f), Basalt.Fg2, 0f, 1f, 1.1f);
            int cnt = Math.Min(12, _rows.Count);
            if (cnt > 0)
            {
                TextRenderer.DrawText(g, "Last " + cnt, Fonts.UI(11f, FontStyle.Regular),
                    new Rectangle(w - 70, 0, 70, 16), Basalt.Fg3,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }
            // Legend swatches
            using (var b1 = new SolidBrush(Basalt.RamStroke)) g.FillRectangle(b1, 0, 22, 8, 8);
            TextRenderer.DrawText(g, "Prompt read", Fonts.UI(11f, FontStyle.Regular),
                new Rectangle(13, 18, 82, 16), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            using (var b2 = new SolidBrush(Basalt.Accent)) g.FillRectangle(b2, 98, 22, 8, 8);
            TextRenderer.DrawText(g, "Generated", Fonts.UI(11f, FontStyle.Regular),
                new Rectangle(111, 18, 72, 16), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            const int tickW = 40;
            int plotW = Math.Max(40, w - tickW);
            int topY = 44;
            int botY = h - 22;
            int plotH = Math.Max(30, botY - topY);

            double maxTok = 1000;
            for (int i = 0; i < cnt; i++)
            {
                int unread = Math.Max(0, _rows[i].PromptTokens - _rows[i].ReusedTokens);
                if (unread > maxTok) maxTok = unread;
                if (_rows[i].PromptTokens > maxTok && unread == 0) maxTok = _rows[i].PromptTokens;
                if (_rows[i].OutputTokens > maxTok) maxTok = _rows[i].OutputTokens;
            }
            double axisMax = Math.Ceiling(maxTok / 1000.0) * 1000.0;
            if (axisMax < 1000) axisMax = 1000;

            // Grid lines + ticks
            using (var gl = new Pen(Basalt.LineSoft, 1f))
            using (var bl = new Pen(Basalt.Line, 1f))
            {
                g.DrawLine(gl, 0, topY, plotW, topY);
                g.DrawLine(gl, 0, topY + plotH / 2f, plotW, topY + plotH / 2f);
                g.DrawLine(bl, 0, botY, plotW, botY);
            }
            TextRenderer.DrawText(g, ShortK(axisMax), Fonts.MonoFont(10.5f),
                new Rectangle(plotW + 4, topY - 7, tickW - 4, 14), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, ShortK(axisMax * 0.5), Fonts.MonoFont(10.5f),
                new Rectangle(plotW + 4, topY + plotH / 2 - 7, tickW - 4, 14), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, "0", Fonts.MonoFont(10.5f),
                new Rectangle(plotW + 4, botY - 7, tickW - 4, 14), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // Bars (oldest left, latest right)
            if (cnt > 0)
            {
                float slotW = (float)plotW / Math.Max(6, cnt);
                float barW = Math.Max(3f, Math.Min(11f, slotW * 0.34f));
                float startX = plotW - cnt * slotW;
                using (var promptBr = new SolidBrush(Basalt.RamStroke))
                using (var outBr = new SolidBrush(Basalt.Accent))
                {
                    for (int i = 0; i < cnt; i++)
                    {
                        ConsoleRequestRow row = _rows[cnt - 1 - i]; // oldest -> latest
                        float gx = startX + i * slotW + (slotW - barW * 2 - 2f) * 0.5f;
                        int unread = row.PromptTokens > row.ReusedTokens ? (row.PromptTokens - row.ReusedTokens) : row.PromptTokens;
                        float ph = unread > 0 ? Math.Max(2f, (float)(unread / axisMax) * plotH) : 0f;
                        float oh = row.OutputTokens > 0 ? Math.Max(2f, (float)(row.OutputTokens / axisMax) * plotH) : 0f;
                        if (ph > 0f) g.FillRectangle(promptBr, gx, botY - ph, barW, ph);
                        if (oh > 0f) g.FillRectangle(outBr, gx + barW + 2f, botY - oh, barW, oh);
                    }
                }
            }
            else
            {
                TextRenderer.DrawText(g, "No requests yet", Fonts.UI(11.5f, FontStyle.Regular),
                    new Rectangle(0, topY, plotW, plotH), Basalt.Fg3,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }

            // Oldest / Latest labels
            TextRenderer.DrawText(g, "Oldest", Fonts.UI(10.5f, FontStyle.Regular),
                new Rectangle(0, botY + 5, 60, 15), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, "Latest", Fonts.UI(10.5f, FontStyle.Regular),
                new Rectangle(plotW - 60, botY + 5, 60, 15), Basalt.Fg3,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }
    }

    // Minimalist Basalt-style horizontal tab strip with ember underline and optional count suffixes.
    internal sealed class ConsoleTabBar : Control
    {
        public event Action<int> TabChanged;

        private readonly string[] _labels;
        private readonly string[] _counts;
        private readonly Rectangle[] _rects;
        private int _selected;
        private int _hover = -1;

        public int SelectedIndex
        {
            get { return _selected; }
            set
            {
                if (value < 0 || value >= _labels.Length || value == _selected) return;
                _selected = value;
                Invalidate();
                if (TabChanged != null) TabChanged(_selected);
            }
        }

        public ConsoleTabBar(params string[] labels)
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            _labels = labels ?? new string[0];
            _counts = new string[_labels.Length];
            _rects = new Rectangle[_labels.Length];
            BackColor = Basalt.Bg;
            Cursor = Cursors.Hand;
        }

        public void SetCount(int index, string count)
        {
            if (index < 0 || index >= _counts.Length) return;
            if (_counts[index] == count) return;
            _counts[index] = count;
            Invalidate();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);
            using (var bp = new Pen(Basalt.LineSoft, 1f))
                g.DrawLine(bp, 0, Height - 1, Width, Height - 1);

            int x = 0;
            Font lf = Fonts.UISemi(13f);
            Font cf = Fonts.MonoFont(11f);
            for (int i = 0; i < _labels.Length; i++)
            {
                Size ls = TextRenderer.MeasureText(g, _labels[i], lf, new Size(300, 40), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                int cw = 0;
                if (!string.IsNullOrEmpty(_counts[i]))
                    cw = TextRenderer.MeasureText(g, _counts[i], cf, new Size(120, 40), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width + 7;
                int tw = ls.Width + cw + 4;
                _rects[i] = new Rectangle(x, 0, tw, Height);

                bool sel = i == _selected;
                bool hov = i == _hover;
                Color tc = sel ? Basalt.Fg : (hov ? Basalt.Fg2 : Basalt.Fg3);
                TextRenderer.DrawText(g, _labels[i], lf, new Rectangle(x, 0, ls.Width + 2, Height - 2), tc,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                if (cw > 0)
                {
                    TextRenderer.DrawText(g, _counts[i], cf, new Rectangle(x + ls.Width + 7, 0, cw, Height - 2),
                        sel ? Basalt.Fg2 : Basalt.Fg3,
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                }
                if (sel)
                {
                    using (var ab = new SolidBrush(Basalt.Accent))
                        g.FillRectangle(ab, x, Height - 2, tw - 4, 2);
                }
                x += tw + 24;
            }
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int hit = -1;
            for (int i = 0; i < _rects.Length; i++)
                if (_rects[i].Contains(e.Location)) { hit = i; break; }
            if (hit != _hover) { _hover = hit; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            base.OnMouseLeave(e);
            if (_hover != -1) { _hover = -1; Invalidate(); }
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            for (int i = 0; i < _rects.Length; i++)
            {
                if (_rects[i].Contains(e.Location))
                {
                    SelectedIndex = i;
                    break;
                }
            }
        }
    }

    // Subtle flat action button styled for the Basalt Console tab bar.
    internal sealed class ConsoleBtn : Control
    {
        public bool AccentOutline;
        public bool MintAccent;
        public bool ShareIcon;
        public bool Danger;
        private bool _hover;
        private bool _down;

        public ConsoleBtn()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
            Cursor = Cursors.Hand;
            Font = Fonts.UISemi(12f);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);

            Color border = !Enabled ? Basalt.LineSoft
                : AccentOutline ? Basalt.AccentLine
                : MintAccent ? Color.FromArgb(_hover ? 215 : 145, Theme.Mint)
                : Danger ? Color.FromArgb(145, Basalt.Err)
                : (_hover ? Basalt.RamStroke : Basalt.Line);
            Color fill = _down ? Basalt.Raised
                : (AccentOutline && Enabled ? (_hover ? Color.FromArgb(0x28, 0x17, 0x10) : Theme.EmberTint)
                : (MintAccent && Enabled ? (_hover ? Color.FromArgb(0x13, 0x33, 0x27) : Theme.MintTint)
                : (_hover && Enabled ? Basalt.Surface : Basalt.Bg)));
            Color fg = !Enabled ? Basalt.RamStroke
                : AccentOutline ? Basalt.AccentBright
                : MintAccent ? Color.FromArgb(0x6F, 0xF2, 0xBC)
                : Danger ? Color.FromArgb(0xEC, 0x6A, 0x82)
                : (_hover ? Basalt.Fg : Basalt.Fg2);

            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, 6f))
            {
                using (var br = new SolidBrush(fill)) g.FillPath(br, p);
                using (var pen = new Pen(border, MintAccent && Enabled ? 1.2f : 1f)) g.DrawPath(pen, p);
            }
            if (ShareIcon)
            {
                int textW;
                using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
                {
                    sf.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces | StringFormatFlags.NoWrap;
                    textW = (int)Math.Ceiling(g.MeasureString(Text ?? "", Font, 200, sf).Width);
                }
                int iconW = 12, gap = 6;
                int startX = Math.Max(8, (Width - (iconW + gap + textW)) / 2);
                float cy = Height * 0.5f;
                using (var sp = new Pen(fg, 1.35f) { StartCap = LineCap.Round, EndCap = LineCap.Round })
                {
                    g.DrawLine(sp, startX + 2.5f, cy, startX + 10f, cy - 4f);
                    g.DrawLine(sp, startX + 2.5f, cy, startX + 10f, cy + 4f);
                }
                using (var sb = new SolidBrush(fg))
                {
                    g.FillEllipse(sb, startX + 0.2f, cy - 2f, 4f, 4f);
                    g.FillEllipse(sb, startX + 8f, cy - 6f, 4f, 4f);
                    g.FillEllipse(sb, startX + 8f, cy + 2f, 4f, 4f);
                }
                TextRenderer.DrawText(g, Text ?? "", Font, new Rectangle(startX + iconW + gap, 0, Math.Max(1, Width - (startX + iconW + gap)), Height), fg,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
            else
            {
                TextRenderer.DrawText(g, Text ?? "", Font, new Rectangle(0, 0, Width, Height), fg,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
        }

        protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; _down = false; Invalidate(); }
        protected override void OnMouseDown(MouseEventArgs e) { base.OnMouseDown(e); _down = true; Invalidate(); }
        protected override void OnMouseUp(MouseEventArgs e) { base.OnMouseUp(e); _down = false; Invalidate(); }
        protected override void OnEnabledChanged(EventArgs e) { base.OnEnabledChanged(e); Invalidate(); }
    }
}
