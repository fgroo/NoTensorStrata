using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Globalization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    internal sealed class ConsoleGpuSample
    {
        public int Index;
        public string Name = "";
        public double Util = -1;
        public double MemUsedBytes = -1;
        public double MemTotalBytes = -1;
        public double TempC = -1;
        public double PowerW = -1;
        public double PowerLimitW = -1;
        public int PcieGen;
        public int PcieWidth;
        public double SmClockMhz = -1;
        public double MemClockMhz = -1;
        public int ExpertSlots;
        public double[] UtilHist = new double[0];
        public double[] PowerHist = new double[0];
        public double[] TempHist = new double[0];
    }

    internal sealed class ConsoleHardwareSnapshot
    {
        public bool HasData;
        public List<ConsoleGpuSample> Gpus = new List<ConsoleGpuSample>();
        public string FallbackGpuName = "";
        public string CpuName = "";
        public double CpuPct = -1;
        public double RamUsedBytes = -1;
        public double RamTotalBytes = -1;
        public double RamExpertsBytes = -1;
        public double RamOtherBytes = -1;
        public double VramExpertsBytes = -1;
        public double VramKvBytes = -1;
        public double VramOtherBytes = -1;
        public double DiskReadMbS = -1;
        public double[] DiskHist = new double[0];
        public int ExpertSlots;
        public int ExpertTotal;
        public double UptimeS;
        public string Driver = "";
        public string EngineVersion = "NoTensorStrata";
        public string DeviceClass = "";
        public string ArenaInfo = "";
        public string LargePages = "";
    }

    // Original Strata Console Hardware view:
    // Two cohesive dark surface cards on #0C0C0C matching Getting Started & Setup:
    //   Left card:  GPU telemetry (Load / Power / Temp sparkline tiles, labelled VRAM bar, clock/link strip)
    //               Gracefully degrades to detected GPU + live VRAM/expert allocation if ADL2 sensors are absent.
    //   Right card: Host CPU, labelled RAM bar, Disk Read sparkline, and 2-column runtime matrix.
    internal sealed class ConsoleHardwarePane : Panel
    {
        private ConsoleHardwareSnapshot _hw = new ConsoleHardwareSnapshot();

        public ConsoleHardwarePane()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Bg;
        }

        public void SetHardware(ConsoleHardwareSnapshot hw)
        {
            _hw = hw ?? new ConsoleHardwareSnapshot();
            Invalidate();
        }

        private static string Gib(double bytes)
        {
            if (bytes < 0) return "—";
            return (bytes / (1024.0 * 1024.0 * 1024.0)).ToString("0.0", CultureInfo.InvariantCulture);
        }

        private static string FormatDur(double s)
        {
            if (s <= 0) return "—";
            if (s < 60) return Math.Round(s).ToString(CultureInfo.InvariantCulture) + " s";
            if (s < 3600) return Math.Round(s / 60.0).ToString(CultureInfo.InvariantCulture) + " min";
            return (s / 3600.0).ToString("0.#", CultureInfo.InvariantCulture) + " h";
        }

        private static void DrawCard(Graphics g, RectangleF r)
        {
            using (GraphicsPath p = Ink.RoundRect(r, 8f))
            {
                using (var bg = new SolidBrush(Basalt.Surface)) g.FillPath(bg, p);
                using (var hi = new Pen(Color.FromArgb(12, 0xff, 0xff, 0xff), 1f))
                    g.DrawLine(hi, r.X + 8f, r.Y + 1f, r.Right - 8f, r.Y + 1f);
                using (var border = new Pen(Basalt.Line, 1f)) g.DrawPath(border, p);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Basalt.Bg);

            int w = ClientSize.Width, h = ClientSize.Height;
            if (w < 460 || h < 160) return;

            const int gap = 16;
            int rightW = Math.Max(300, Math.Min(375, (int)(w * 0.33f)));
            int leftW = Math.Max(320, w - rightW - gap);

            RectangleF leftCard = new RectangleF(0.5f, 0.5f, leftW - 1f, h - 1f);
            RectangleF rightCard = new RectangleF(leftW + gap + 0.5f, 0.5f, rightW - 1f, h - 1f);
            DrawCard(g, leftCard);
            DrawCard(g, rightCard);

            const int pad = 20;
            DrawGpuCard(g, pad, pad, leftW - pad * 2, h - pad * 2);
            DrawSystemCard(g, leftW + gap + pad, pad, rightW - pad * 2, h - pad * 2);
        }

        private void DrawGpuCard(Graphics g, int x, int y, int w, int h)
        {
            bool hasLiveGpus = _hw.Gpus != null && _hw.Gpus.Count > 0;
            if (!hasLiveGpus)
            {
                DrawGpuFallback(g, x, y, w, h);
                return;
            }

            if (_hw.Gpus.Count == 1)
            {
                DrawSingleGpu(g, _hw.Gpus[0], x, y, w, h, true);
            }
            else
            {
                int colGap = 28;
                int cw = (w - colGap) / 2;
                DrawSingleGpu(g, _hw.Gpus[0], x, y, cw, h, false);
                DrawSingleGpu(g, _hw.Gpus[1], x + cw + colGap, y, cw, h, false);
            }
        }

        private void DrawGpuFallback(Graphics g, int x, int y, int w, int h)
        {
            string gpuName = !string.IsNullOrEmpty(_hw.FallbackGpuName) ? _hw.FallbackGpuName : "AMD Radeon GPU";
            Ink.DrawTracked(g, "GPU & VRAM", Fonts.MonoFont(9.5f), Basalt.Fg3, x, y, 1.2f);
            TextRenderer.DrawText(g, gpuName, Fonts.UISemi(15f),
                new Rectangle(x, y + 18, Math.Max(120, w - 120), 24), Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

            DrawPill(g, x + w - 102, y + 18, 102, 22, "gfx1031 · HIP", Basalt.Fg2);

            // Subtle placeholder sensor notice
            int noticeY = y + 58;
            RectangleF nr = new RectangleF(x, noticeY, w, 46);
            using (GraphicsPath np = Ink.RoundRect(nr, 6f))
            {
                using (var nb = new SolidBrush(Basalt.CellRamFill)) g.FillPath(nb, np);
                using (var pen = new Pen(Basalt.LineSoft, 1f)) g.DrawPath(pen, np);
            }
            TextRenderer.DrawText(g, "Driver sensor counters (temp / power / clocks) were not reported by /metrics for this adapter.",
                Fonts.UI(11.5f, FontStyle.Regular), new Rectangle(x + 14, noticeY, w - 28, 46), Basalt.Fg2,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak | TextFormatFlags.NoPadding);

            // Still show live expert / VRAM breakdown when known
            int vy = noticeY + 66;
            double total = 12.0 * 1024 * 1024 * 1024;
            Ink.DrawTracked(g, "ESTIMATED VRAM ALLOCATION", Fonts.MonoFont(9.5f), Basalt.Fg3, x, vy, 1.15f);
            vy += 20;
            var segs = new List<BarSeg>();
            if (_hw.VramExpertsBytes > 0 || _hw.VramKvBytes > 0 || _hw.VramOtherBytes > 0)
            {
                double free = Math.Max(0, total - (_hw.VramExpertsBytes + _hw.VramKvBytes + _hw.VramOtherBytes));
                if (_hw.VramExpertsBytes > 0) segs.Add(new BarSeg("Experts", Basalt.Mint, _hw.VramExpertsBytes));
                if (_hw.VramKvBytes > 0) segs.Add(new BarSeg("KV Cache", Theme.Memory, _hw.VramKvBytes));
                if (_hw.VramOtherBytes > 0) segs.Add(new BarSeg("Other", Basalt.Fg2, _hw.VramOtherBytes));
                segs.Add(new BarSeg("Free", Basalt.CellRamFill, free));
            }
            else
            {
                segs.Add(new BarSeg("Dedicated", Basalt.CellRamFill, total));
            }
            DrawLabelledBar(g, x, vy, w, segs, total);

            int cy = vy + 64;
            using (var div = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(div, x, cy - 12, x + w, cy - 12);
            var cells = new List<string[]>();
            if (_hw.ExpertSlots > 0) cells.Add(new[] { "Experts in VRAM", _hw.ExpertSlots.ToString("N0", CultureInfo.InvariantCulture) });
            if (!string.IsNullOrEmpty(_hw.ArenaInfo)) cells.Add(new[] { "RAM Arena", _hw.ArenaInfo });
            if (!string.IsNullOrEmpty(_hw.LargePages)) cells.Add(new[] { "Large Pages", _hw.LargePages });
            if (!string.IsNullOrEmpty(_hw.Driver)) cells.Add(new[] { "Telemetry", _hw.Driver });
            DrawCells(g, x, cy, w, 4, cells);
        }

        private void DrawSingleGpu(Graphics g, ConsoleGpuSample gpu, int x, int y, int w, int h, bool fullWidth)
        {
            Ink.DrawTracked(g, "GPU " + gpu.Index + " · COMPUTE", Fonts.MonoFont(9.5f), Basalt.Fg3, x, y, 1.2f);
            string gpuTitle = string.IsNullOrEmpty(gpu.Name) ? "AMD Radeon GPU" : gpu.Name;
            TextRenderer.DrawText(g, gpuTitle, Fonts.UISemi(14.5f),
                new Rectangle(x, y + 17, Math.Max(120, w - 180), 24), Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);

            if (gpu.PcieGen > 0 && gpu.PcieWidth > 0)
                DrawPill(g, x + w - 112, y + 16, 112, 22, string.Format("PCIe Gen{0} ×{1}", gpu.PcieGen, gpu.PcieWidth), Basalt.Fg2);

            // 3 compact metric tiles with sparklines
            int chTop = y + 52;
            int chGap = fullWidth ? 14 : 10;
            int cw = (w - chGap * 2) / 3;
            int tileH = Math.Min(88, Math.Max(66, h - 198));

            using (var hline = new Pen(Basalt.LineSoft, 1f))
            {
                g.DrawLine(hline, x, chTop, x + w, chTop);
                g.DrawLine(hline, x, chTop + tileH, x + w, chTop + tileH);
                g.DrawLine(hline, x + cw + chGap / 2, chTop + 6, x + cw + chGap / 2, chTop + tileH - 6);
                g.DrawLine(hline, x + cw * 2 + chGap + chGap / 2, chTop + 6, x + cw * 2 + chGap + chGap / 2, chTop + tileH - 6);
            }
            string loadStr = gpu.Util >= 0 ? Math.Round(gpu.Util).ToString(CultureInfo.InvariantCulture) + "%" : "—";
            DrawMetricTile(g, x, chTop, cw, tileH, "UTILIZATION", loadStr, gpu.UtilHist, 0, 100, gpu.Util >= 5, false, Basalt.Mint);

            string pwrStr = gpu.PowerW >= 0
                ? (gpu.PowerLimitW > 0
                    ? string.Format(CultureInfo.InvariantCulture, "{0:0} / {1:0} W", gpu.PowerW, gpu.PowerLimitW)
                    : string.Format(CultureInfo.InvariantCulture, "{0:0} W", gpu.PowerW))
                : "—";
            double pwrHi = gpu.PowerLimitW > 0 ? gpu.PowerLimitW : 200;
            DrawMetricTile(g, x + cw + chGap, chTop, cw, tileH, "POWER DRAW", pwrStr, gpu.PowerHist, 0, pwrHi, false, gpu.PowerLimitW > 0, Basalt.Fg2);

            string tempStr = gpu.TempC >= 0 ? Math.Round(gpu.TempC).ToString(CultureInfo.InvariantCulture) + " °C" : "—";
            DrawMetricTile(g, x + (cw + chGap) * 2, chTop, cw, tileH, "TEMPERATURE", tempStr, gpu.TempHist, 25, 105, gpu.TempC >= 45, false, Basalt.Thermal);

            // VRAM stacked bar
            int vy = chTop + tileH + 14;
            Ink.DrawTracked(g, "DEDICATED VRAM", Fonts.MonoFont(9.5f), Basalt.Fg3, x, vy, 1.15f);
            if (gpu.MemUsedBytes >= 0 && gpu.MemTotalBytes > 0)
            {
                TextRenderer.DrawText(g, Gib(gpu.MemUsedBytes) + " / " + Gib(gpu.MemTotalBytes) + " GiB", Fonts.MonoFont(11f),
                    new Rectangle(x + w - 160, vy - 2, 160, 16), Basalt.Fg2,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }
            vy += 20;

            double total = gpu.MemTotalBytes > 0 ? gpu.MemTotalBytes : 12.0 * 1024 * 1024 * 1024;
            var vSegs = new List<BarSeg>();
            if (_hw.VramExpertsBytes > 0 || _hw.VramKvBytes > 0 || _hw.VramOtherBytes > 0)
            {
                double free = Math.Max(0, total - (_hw.VramExpertsBytes + _hw.VramKvBytes + _hw.VramOtherBytes));
                if (_hw.VramExpertsBytes > 0) vSegs.Add(new BarSeg("Experts", Basalt.Mint, _hw.VramExpertsBytes));
                if (_hw.VramKvBytes > 0) vSegs.Add(new BarSeg("KV Cache", Theme.Memory, _hw.VramKvBytes));
                if (_hw.VramOtherBytes > 0) vSegs.Add(new BarSeg("Other", Basalt.Fg2, _hw.VramOtherBytes));
                vSegs.Add(new BarSeg("Free", Basalt.CellRamFill, free));
            }
            else if (gpu.MemUsedBytes >= 0)
            {
                double free = Math.Max(0, total - gpu.MemUsedBytes);
                vSegs.Add(new BarSeg("Used", Basalt.Mint, gpu.MemUsedBytes));
                vSegs.Add(new BarSeg("Free", Basalt.CellRamFill, free));
            }
            else
            {
                vSegs.Add(new BarSeg("Free", Basalt.CellRamFill, total));
            }
            DrawLabelledBar(g, x, vy, w, vSegs, total);

            // Clean bottom stat strip (max 4 balanced cells in full-width mode; PCIe link is already in top-right pill)
            int cy = vy + 52;
            using (var div = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(div, x, cy - 11, x + w, cy - 11);
            var cells = new List<string[]>();
            if (gpu.SmClockMhz > 0) cells.Add(new[] { "GPU clock", Math.Round(gpu.SmClockMhz) + " MHz" });
            if (gpu.MemClockMhz > 0) cells.Add(new[] { "Memory clock", Math.Round(gpu.MemClockMhz) + " MHz" });
            if (_hw.ExpertSlots > 0) cells.Add(new[] { "Experts held", _hw.ExpertSlots.ToString("N0", CultureInfo.InvariantCulture) });
            if (gpu.MemTotalBytes > 0 && gpu.MemUsedBytes >= 0)
                cells.Add(new[] { "VRAM free", Gib(Math.Max(0, gpu.MemTotalBytes - gpu.MemUsedBytes)) + " GiB" });
            if (!fullWidth || cells.Count < 4)
            {
                if (gpu.PcieGen > 0 && gpu.PcieWidth > 0 && cells.Count < 4)
                    cells.Add(new[] { "PCIe link", "Gen" + gpu.PcieGen + " ×" + gpu.PcieWidth });
                if (!string.IsNullOrEmpty(_hw.Driver) && cells.Count < 4)
                    cells.Add(new[] { "Telemetry", _hw.Driver });
            }

            DrawCells(g, x, cy, w, fullWidth ? 4 : 2, cells);
        }

        private void DrawSystemCard(Graphics g, int x, int y, int w, int h)
        {
            Ink.DrawTracked(g, "HOST SYSTEM", Fonts.MonoFont(9.5f), Basalt.Fg3, x, y, 1.2f);

            // CPU
            int cy0 = y + 18;
            string cpuTitle = string.IsNullOrEmpty(_hw.CpuName) ? "CPU" : _hw.CpuName;
            TextRenderer.DrawText(g, cpuTitle, Fonts.UISemi(12f),
                new Rectangle(x, cy0, Math.Max(80, w - 52), 18), Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            string cpuPctStr = _hw.CpuPct >= 0 ? Math.Round(_hw.CpuPct).ToString(CultureInfo.InvariantCulture) + "%" : "—";
            TextRenderer.DrawText(g, cpuPctStr, Fonts.MonoFont(11.5f),
                new Rectangle(x + w - 52, cy0, 52, 18), Basalt.Mint,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            DrawSimpleBar(g, x, cy0 + 22, w, 6, _hw.CpuPct >= 0 ? (float)(_hw.CpuPct / 100.0) : 0f, Basalt.Mint);

            // RAM
            int ry = cy0 + 34;
            Ink.DrawTracked(g, "SYSTEM RAM", Fonts.MonoFont(9.5f), Basalt.Fg3, x, ry, 1.15f);
            if (_hw.RamUsedBytes >= 0 && _hw.RamTotalBytes > 0)
            {
                TextRenderer.DrawText(g, Gib(_hw.RamUsedBytes) + " / " + Gib(_hw.RamTotalBytes) + " GiB", Fonts.MonoFont(11f),
                    new Rectangle(x + w - 150, ry - 2, 150, 16), Basalt.Fg2,
                    TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            }
            ry += 18;

            double rTotal = _hw.RamTotalBytes > 0 ? _hw.RamTotalBytes : 32.0 * 1024 * 1024 * 1024;
            var rSegs = new List<BarSeg>();
            if (_hw.RamExpertsBytes > 0 || _hw.RamOtherBytes > 0)
            {
                double avail = Math.Max(0, rTotal - (_hw.RamExpertsBytes + _hw.RamOtherBytes));
                if (_hw.RamExpertsBytes > 0) rSegs.Add(new BarSeg("Experts", Basalt.Mint, _hw.RamExpertsBytes));
                if (_hw.RamOtherBytes > 0) rSegs.Add(new BarSeg("Other", Basalt.Raised, _hw.RamOtherBytes));
                rSegs.Add(new BarSeg("Available", Basalt.CellRamFill, avail));
            }
            else if (_hw.RamUsedBytes >= 0)
            {
                double avail = Math.Max(0, rTotal - _hw.RamUsedBytes);
                rSegs.Add(new BarSeg("Used", Basalt.TierCpu, _hw.RamUsedBytes));
                rSegs.Add(new BarSeg("Available", Basalt.CellRamFill, avail));
            }
            else
            {
                rSegs.Add(new BarSeg("Available", Basalt.CellRamFill, rTotal));
            }
            DrawLabelledBar(g, x, ry, w, rSegs, rTotal);

            // Disk read sparkline
            int dy = ry + 42;
            TextRenderer.DrawText(g, "DISK READ", Fonts.MonoFont(9.5f), new Rectangle(x, dy, 74, 22), Basalt.Fg3,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            string diskVal = _hw.DiskReadMbS >= 0 ? _hw.DiskReadMbS.ToString("0.0", CultureInfo.InvariantCulture) + " MB/s" : "—";
            TextRenderer.DrawText(g, diskVal, Fonts.MonoFont(11f), new Rectangle(x + w - 82, dy, 82, 22), Basalt.Fg,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            DrawMiniSpark(g, x + 76, dy + 2, Math.Max(40, w - 166), 18, _hw.DiskHist);

            // Runtime matrix
            int sy = dy + 26;
            using (var div = new Pen(Basalt.LineSoft, 1f)) g.DrawLine(div, x, sy - 9, x + w, sy - 9);
            var scells = new List<string[]>();
            if (_hw.ExpertSlots > 0 && _hw.ExpertTotal > 0)
                scells.Add(new[] { "Experts in VRAM", string.Format(CultureInfo.InvariantCulture, "{0:N0} / {1:N0}", _hw.ExpertSlots, _hw.ExpertTotal) });
            else if (_hw.ExpertSlots > 0)
                scells.Add(new[] { "Experts in VRAM", _hw.ExpertSlots.ToString("N0", CultureInfo.InvariantCulture) });
            scells.Add(new[] { "Uptime", FormatDur(_hw.UptimeS) });
            if (!string.IsNullOrEmpty(_hw.ArenaInfo)) scells.Add(new[] { "RAM arena", _hw.ArenaInfo });
            if (!string.IsNullOrEmpty(_hw.LargePages)) scells.Add(new[] { "Large pages", _hw.LargePages });
            if (!string.IsNullOrEmpty(_hw.DeviceClass)) scells.Add(new[] { "Form factor", _hw.DeviceClass });
            if (!string.IsNullOrEmpty(_hw.EngineVersion)) scells.Add(new[] { "Engine", _hw.EngineVersion });

            DrawCells(g, x, sy, w, 2, scells);
        }

        private static void DrawPill(Graphics g, int x, int y, int w, int h, string text, Color fg)
        {
            RectangleF r = new RectangleF(x, y, w, h);
            using (GraphicsPath p = Ink.RoundRect(r, 11f))
            {
                using (var br = new SolidBrush(Basalt.CellRamFill)) g.FillPath(br, p);
                using (var pen = new Pen(Basalt.Line, 1f)) g.DrawPath(pen, p);
            }
            TextRenderer.DrawText(g, text, Fonts.MonoFont(10f), new Rectangle(x, y, w, h), fg,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }

        private static void DrawMetricTile(Graphics g, int x, int y, int w, int h, string label, string valText,
                                           double[] samples, double lo, double hi, bool hot, bool limitLine, Color seriesAccent)
        {
            Ink.DrawTracked(g, label, Fonts.MonoFont(9f), Basalt.Fg3, x + 4, y + 10, 1.1f);
            TextRenderer.DrawText(g, valText, Fonts.MonoFont(15.5f),
                new Rectangle(x + 4, y + 24, w - 8, 22), hot ? seriesAccent : Basalt.Fg,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            int sx = x + 4;
            int sw = Math.Max(20, w - 8);
            int topY = y + 52;
            int botY = y + h - 10;
            int ch = Math.Max(18, botY - topY);

            using (var bl = new Pen(Basalt.Line, 1f))
                g.DrawLine(bl, sx, botY, sx + sw, botY);
            if (limitLine)
            {
                using (var lp = new Pen(Basalt.RamStroke, 1f) { DashStyle = DashStyle.Dot })
                    g.DrawLine(lp, sx, topY + 1, sx + sw, topY + 1);
            }

            if (samples == null || samples.Length < 2 || hi <= lo) return;
            Color stroke = hot ? seriesAccent : Basalt.Fg2;
            Color fillTop = hot ? Color.FromArgb(44, seriesAccent) : Color.FromArgb(22, Basalt.Fg2);

            List<PointF> seg = new List<PointF>();
            for (int i = 0; i < samples.Length; i++)
            {
                double v = samples[i];
                if (double.IsNaN(v) || double.IsInfinity(v) || v < 0)
                {
                    DrawSeg(g, seg, botY, topY, stroke, fillTop);
                    seg.Clear();
                    continue;
                }
                double t = Math.Max(0.0, Math.Min(1.0, (v - lo) / (hi - lo)));
                float px = sx + (float)i / (samples.Length - 1) * sw;
                float py = botY - 1f - (float)t * (ch - 3f);
                seg.Add(new PointF(px, py));
            }
            DrawSeg(g, seg, botY, topY, stroke, fillTop);
        }

        private static void DrawMiniSpark(Graphics g, int x, int y, int w, int h, double[] samples)
        {
            int botY = y + h;
            using (var bl = new Pen(Basalt.Line, 1f))
                g.DrawLine(bl, x, botY, x + w, botY);
            if (samples == null || samples.Length < 2) return;
            double max = 10.0;
            for (int i = 0; i < samples.Length; i++)
                if (!double.IsNaN(samples[i]) && samples[i] > max) max = samples[i];
            max *= 1.15;
            var seg = new List<PointF>();
            for (int i = 0; i < samples.Length; i++)
            {
                double v = samples[i];
                if (double.IsNaN(v) || v < 0)
                {
                    DrawSeg(g, seg, botY, y, Basalt.Fg2, Color.FromArgb(20, Basalt.Fg2));
                    seg.Clear();
                    continue;
                }
                float px = x + (float)i / (samples.Length - 1) * w;
                float py = botY - 1f - (float)(Math.Min(v, max) / max) * (h - 2f);
                seg.Add(new PointF(px, py));
            }
            DrawSeg(g, seg, botY, y, Basalt.Fg2, Color.FromArgb(20, Basalt.Fg2));
        }

        private static void DrawSeg(Graphics g, List<PointF> seg, int botY, int topY, Color stroke, Color fillTop)
        {
            if (seg.Count < 2) return;
            PointF[] pts = seg.ToArray();
            using (var fp = new GraphicsPath())
            {
                fp.AddLines(pts);
                fp.AddLine(pts[pts.Length - 1].X, botY, pts[0].X, botY);
                fp.CloseFigure();
                using (var fb = new LinearGradientBrush(new Rectangle(0, topY, 1, Math.Max(1, botY - topY)),
                    fillTop, Color.FromArgb(3, fillTop), LinearGradientMode.Vertical))
                    g.FillPath(fb, fp);
            }
            using (var pen = new Pen(stroke, 1.5f) { LineJoin = LineJoin.Round })
                g.DrawLines(pen, pts);
        }

        private static void DrawSimpleBar(Graphics g, int x, int y, int w, int h, float frac, Color fill)
        {
            frac = Math.Max(0f, Math.Min(1f, frac));
            using (var track = new SolidBrush(Basalt.CellRamFill))
            using (GraphicsPath tp = Ink.RoundRect(new RectangleF(x, y, w, h), 3f))
                g.FillPath(track, tp);
            if (frac > 0.01f)
            {
                float fw = Math.Max(5f, w * frac);
                using (var br = new SolidBrush(fill))
                using (GraphicsPath fp = Ink.RoundRect(new RectangleF(x, y, fw, h), 3f))
                    g.FillPath(br, fp);
            }
        }

        private struct BarSeg
        {
            public string Name;
            public Color Color;
            public double Bytes;
            public BarSeg(string n, Color c, double b) { Name = n; Color = c; Bytes = b; }
        }

        private static void DrawLabelledBar(Graphics g, int x, int y, int w, List<BarSeg> segs, double total)
        {
            if (total <= 0) total = 1;
            const int barH = 8;
            using (var track = new SolidBrush(Basalt.CellRamFill))
            using (GraphicsPath tp = Ink.RoundRect(new RectangleF(x, y, w, barH), 3f))
                g.FillPath(track, tp);

            float cx = x;
            float endLabelX = x - 1;
            for (int i = 0; i < segs.Count; i++)
            {
                BarSeg s = segs[i];
                float sw = (float)(s.Bytes / total * w);
                if (sw <= 0.5f) continue;
                using (var br = new SolidBrush(s.Color))
                    g.FillRectangle(br, cx, y, Math.Max(1f, sw - (i < segs.Count - 1 ? 1.5f : 0f)), barH);

                string valTxt = Gib(s.Bytes) + " GiB";
                bool isLast = i == segs.Count - 1;
                if (cx >= endLabelX && cx + 56f <= x + w + 2)
                {
                    using (var swb = new SolidBrush(s.Color == Basalt.CellRamFill ? Basalt.RamStroke : s.Color))
                        g.FillEllipse(swb, cx, y + barH + 9, 6, 6);
                    TextRenderer.DrawText(g, s.Name, Fonts.UI(10.5f, FontStyle.Regular),
                        new Rectangle((int)cx + 10, y + barH + 4, 72, 14), Basalt.Fg2,
                        TextFormatFlags.Left | TextFormatFlags.NoPadding);
                    TextRenderer.DrawText(g, valTxt, Fonts.MonoFont(10.5f),
                        new Rectangle((int)cx + 10, y + barH + 19, 72, 14), Basalt.Fg,
                        TextFormatFlags.Left | TextFormatFlags.NoPadding);
                    endLabelX = cx + 76f;
                }
                else if (isLast && x + w - 70f >= endLabelX)
                {
                    TextRenderer.DrawText(g, s.Name, Fonts.UI(10.5f, FontStyle.Regular),
                        new Rectangle(x + w - 74, y + barH + 4, 72, 14), Basalt.Fg2,
                        TextFormatFlags.Right | TextFormatFlags.NoPadding);
                    TextRenderer.DrawText(g, valTxt, Fonts.MonoFont(10.5f),
                        new Rectangle(x + w - 74, y + barH + 19, 72, 14), Basalt.Fg,
                        TextFormatFlags.Right | TextFormatFlags.NoPadding);
                }
                cx += sw;
            }
        }

        private static void DrawCells(Graphics g, int x, int y, int w, int cols, List<string[]> cells)
        {
            if (cells == null || cells.Count == 0 || cols <= 0) return;
            const int gapX = 16;
            int cw = (w - gapX * (cols - 1)) / cols;
            for (int i = 0; i < cells.Count; i++)
            {
                int r = i / cols;
                int c = i % cols;
                int cx = x + c * (cw + gapX);
                int cy = y + r * 38;
                TextRenderer.DrawText(g, cells[i][0], Fonts.UI(10.5f, FontStyle.Regular),
                    new Rectangle(cx, cy, cw, 16), Basalt.Fg3,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
                TextRenderer.DrawText(g, cells[i][1], Fonts.MonoFont(11.5f),
                    new Rectangle(cx, cy + 17, cw, 18), Basalt.Fg,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding);
            }
        }
    }
}
