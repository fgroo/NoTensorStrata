using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Clean, balanced 3-column hardware architecture map with real Strata MoE data flow:
    //   [NVMe SSD] ──▸ [RAM Arena] ──┬──▸ [CPU (part name)]
    //                                │          ▲ PCIe ▼
    //                                └──▸ [GPU (part name)]
    // Distinct hardware silhouettes with zero fans/heatpipes on laptop, compact balanced GPU on desktop,
    // real hardware names right on the modules, and flat sliding dash pulses (no circles on data lines).
    internal sealed class MachineGraph : Panel
    {
        public enum DeviceClass { Auto, Desktop, Laptop }

        public string StorageTitle = "NVMe";
        public string StorageSub = "PLE · GGUF";
        public string MemoryTitle = "Memory";
        public string MemoryFigure = "";
        public string MemorySub = "11 GiB pinned";
        public string ComputeTitle = "GPU";
        public string ComputeSub = "EXPDEC · MMQ";
        public bool Active;
        public string ReadoutValue = "";
        public string ReadoutUnit = "tok/s";
        public DeviceClass Class = DeviceClass.Auto;
        public string DetectedClass = "";
        public string CpuLabel = "CPU";
        public string GpuLabel = "GPU";

        public int LoadStage;
        public float RamLoadFrac;
        public string RamLiveText = "";
        public float VramCacheFrac;
        public string VramLiveText = "";

        private readonly Timer _anim;
        private float _phase;
        private float _pulse;
        private float _fanAngle;

        public MachineGraph()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Bg;
            _anim = new Timer { Interval = 33 };
            _anim.Tick += delegate
            {
                if (!Visible) return;
                if (Active || LoadStage == 1 || LoadStage == 2 || LoadStage == 3)
                {
                    float speed = Active ? 0.018f : 0.013f;
                    _phase = (_phase + speed) % 1f;
                    _pulse = (_pulse + 0.012f) % 1f;
                    _fanAngle = (_fanAngle + (Active ? 6.5f : 2.6f)) % 360f;
                    Invalidate();
                }
                else
                {
                    _anim.Stop();
                }
            };
        }

        public void SetData(string sTitle, string sSub, string mTitle, string mFig, string mSub,
                            string cTitle, string cSub, bool active, string readout, string readoutUnit)
        {
            StorageTitle = sTitle ?? ""; StorageSub = sSub ?? "";
            MemoryTitle = mTitle ?? ""; MemoryFigure = mFig ?? ""; MemorySub = mSub ?? "";
            ComputeTitle = cTitle ?? ""; ComputeSub = cSub ?? "";
            Active = active; ReadoutValue = readout ?? ""; ReadoutUnit = readoutUnit ?? "";
            SyncAnimTimer();
            Invalidate();
        }

        public void SetLiveTelemetry(int stage, float ramFrac, string ramText, float vramFrac, string vramText)
        {
            LoadStage = stage;
            RamLoadFrac = ramFrac;
            RamLiveText = ramText ?? "";
            VramCacheFrac = vramFrac;
            VramLiveText = vramText ?? "";
            SyncAnimTimer();
            Invalidate();
        }

        public void SyncAnimTimer()
        {
            bool run = Visible && (Active || LoadStage == 1 || LoadStage == 2 || LoadStage == 3);
            if (run && !_anim.Enabled) _anim.Start();
            else if (!run && _anim.Enabled) _anim.Stop();
        }

        protected override void OnVisibleChanged(EventArgs e)
        {
            base.OnVisibleChanged(e);
            SyncAnimTimer();
        }

        private bool IsLaptop()
        {
            if (Class == DeviceClass.Laptop) return true;
            if (Class == DeviceClass.Desktop) return false;
            return DetectedClass == "Laptop";
        }

        private static string ShortPart(string full, string fallback)
        {
            if (string.IsNullOrEmpty(full) || full == fallback) return fallback;
            string s = full.Replace("AMD Radeon ", "").Replace("NVIDIA GeForce ", "").Replace("AMD ", "").Trim();
            return s.Length > 0 ? s : full;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Ink.ParentBg(this));
            if (Width < 260 || Height < 140) return;

            bool laptop = IsLaptop();
            bool live = Active || LoadStage >= 1;
            RectangleF stage = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            HardwareArt.DrawBlueprintStage(g, stage, laptop, live, _pulse);

            float topPad = 42f;
            float botPad = 30f;
            RectangleF boardArea = new RectangleF(16f, topPad, Width - 32f, Height - topPad - botPad);

            if (laptop)
                DrawLaptopTopology(g, boardArea, live);
            else
                DrawDesktopTopology(g, boardArea, live);

            DrawStageHeaderChip(g, 16f, 11f, laptop, live);
            DrawFootnote(g, laptop, Width, Height);
        }

        // ── DESKTOP ATX (compact, balanced 3-column rhythm) ──────────────────────────────────
        private void DrawDesktopTopology(Graphics g, RectangleF area, bool live)
        {
            bool tall = area.Height >= 210f;
            HardwareArt.DrawDesktopBoardOutline(g, area, live);

            float padX = tall ? 34f : 22f;
            float gap = tall ? 44f : 26f;
            float usableW = area.Width - padX * 2f - gap * 2f;

            float col1W = Math.Max(82f, Math.Min(150f, usableW * 0.25f)); // NVMe
            float col2W = Math.Max(52f, Math.Min(74f, usableW * 0.14f));  // Vertical DIMMs
            float col3W = Math.Max(156f, Math.Min(232f, usableW * 0.44f)); // CPU + Compact PCIe GPU

            float totalW = col1W + gap + col2W + gap + col3W;
            float startX = area.X + (area.Width - totalW) * 0.5f;

            // Vertical center alignment for tight visual balance
            float midY = area.Y + area.Height * 0.46f;
            float nvmeH = tall ? 46f : 32f;
            RectangleF nvme = new RectangleF(startX, midY - nvmeH * 0.5f, col1W, nvmeH);

            float dimmH = tall ? 126f : 86f;
            RectangleF dimm = new RectangleF(nvme.Right + gap, midY - dimmH * 0.5f, col2W, dimmH);

            float col3X = dimm.Right + gap;
            float vGap = tall ? 34f : 22f;
            float cpuW = Math.Min(col3W, tall ? 184f : 148f);
            float cpuH = tall ? 66f : 44f;
            float gpuW = col3W;
            float gpuH = tall ? 76f : 50f;
            float stackH = cpuH + vGap + gpuH;
            float stackTop = area.Y + Math.Max(12f, (area.Height - stackH - (tall ? 26f : 16f)) * 0.46f);

            RectangleF cpu = new RectangleF(col3X, stackTop, cpuW, cpuH);
            RectangleF gpu = new RectangleF(col3X, cpu.Bottom + vGap, gpuW, gpuH);

            // Clean orthogonal signal buses with flat dash pulses (zero circles!)
            float nvmeCy = nvme.Y + nvme.Height * 0.5f;
            float cpuCy = cpu.Y + cpu.Height * 0.5f;
            float gpuCy = gpu.Y + gpu.Height * 0.5f;
            float splitX = dimm.Right + gap * 0.46f;

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(nvme.Right + 2f, nvmeCy), new PointF(dimm.Left - 3f, nvmeCy) },
                HardwareArt.TraceBlue, live, _phase, false);

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(dimm.Right + 3f, midY - 14f), new PointF(splitX, midY - 14f), new PointF(splitX, cpuCy), new PointF(cpu.Left - 5f, cpuCy) },
                HardwareArt.TraceSteel, live, (_phase + 0.22f) % 1f, false);

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(dimm.Right + 3f, midY + 14f), new PointF(splitX, midY + 14f), new PointF(splitX, gpuCy), new PointF(gpu.Left - 5f, gpuCy) },
                HardwareArt.TraceCyan, live, (_phase + 0.36f) % 1f, false);

            float pcieX = cpu.X + cpu.Width * 0.45f;
            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(pcieX, cpu.Bottom + 5f), new PointF(pcieX, gpu.Top - 5f) },
                HardwareArt.TraceCopper, live, (_phase + 0.50f) % 1f, true);

            string cpuName = ShortPart(CpuLabel, "CPU");
            string gpuName = ShortPart(GpuLabel, "GPU");
            string memText = !string.IsNullOrEmpty(RamLiveText) ? RamLiveText : (MemoryFigure + " " + MemorySub).Trim();
            string gpuText = !string.IsNullOrEmpty(VramLiveText) ? VramLiveText : ComputeSub;

            HardwareArt.DrawNvmeBlade(g, nvme, live, _pulse);
            HardwareArt.DrawDesktopDimms(g, dimm, live, _pulse);
            HardwareArt.DrawDesktopCpu(g, cpu, cpuName, live, _pulse);
            HardwareArt.DrawDesktopGpuCard(g, gpu, gpuName, live, _fanAngle, _pulse);

            DrawInlineTag(g, pcieX + 9f, (cpu.Bottom + gpu.Top) * 0.5f - 7f, "PCIe", HardwareArt.TraceCopper, live);

            // Clean aligned captions underneath Storage, RAM, and GPU
            DrawCaption(g, nvme.Left, nvme.Width + 24f, nvme.Bottom + 9f, HardwareArt.TraceBlue, "NVMe Storage", StorageSub, tall);
            DrawCaption(g, dimm.Left - 24f, Math.Max(140f, dimm.Width + 48f), dimm.Bottom + 10f, HardwareArt.TraceCyan, "DDR RAM Arena", memText, tall);
            if (tall && (RamLoadFrac > 0f || LoadStage >= 2))
                HardwareArt.DrawMiniGauge(g, new RectangleF(dimm.Left - 24f, dimm.Bottom + 44f, 130f, 4f), LoadStage >= 4 ? 1f : RamLoadFrac, HardwareArt.TraceCyan);

            DrawCaption(g, gpu.Left, gpu.Width, gpu.Bottom + 10f, HardwareArt.TraceAmber, gpuName, gpuText, tall);
            if (tall && (VramCacheFrac > 0f || LoadStage >= 3))
                HardwareArt.DrawMiniGauge(g, new RectangleF(gpu.Left, gpu.Bottom + 44f, Math.Min(gpu.Width, 200f), 4f), LoadStage >= 4 ? 1f : VramCacheFrac, HardwareArt.TraceAmber);
        }

        // ── LAPTOP BOARD (clean compact 3-column layout, zero fans, zero long heatpipes) ─────
        private void DrawLaptopTopology(Graphics g, RectangleF area, bool live)
        {
            bool tall = area.Height >= 210f;
            HardwareArt.DrawLaptopBoardOutline(g, area, live);

            float padX = tall ? 34f : 22f;
            float gap = tall ? 44f : 26f;
            float usableW = area.Width - padX * 2f - gap * 2f;

            float col1W = Math.Max(84f, Math.Min(152f, usableW * 0.25f)); // NVMe
            float col2W = Math.Max(110f, Math.Min(178f, usableW * 0.30f)); // Horizontal SO-DIMMs
            float col3W = Math.Max(146f, Math.Min(218f, usableW * 0.40f)); // Soldered CPU & dGPU

            float totalW = col1W + gap + col2W + gap + col3W;
            float startX = area.X + (area.Width - totalW) * 0.5f;

            float midY = area.Y + area.Height * 0.46f;
            float nvmeH = tall ? 46f : 32f;
            RectangleF nvme = new RectangleF(startX, midY - nvmeH * 0.5f, col1W, nvmeH);

            float ramH = tall ? 66f : 44f;
            RectangleF ram = new RectangleF(nvme.Right + gap, midY - ramH * 0.5f, col2W, ramH);

            float col3X = ram.Right + gap;
            float vGap = tall ? 34f : 22f;
            float cpuH = tall ? 64f : 42f;
            float gpuH = tall ? 78f : 50f;
            float stackH = cpuH + vGap + gpuH;
            float stackTop = area.Y + Math.Max(12f, (area.Height - stackH - (tall ? 26f : 16f)) * 0.46f);

            RectangleF cpu = new RectangleF(col3X, stackTop, col3W, cpuH);
            RectangleF gpu = new RectangleF(col3X, cpu.Bottom + vGap, col3W, gpuH);

            float nvmeCy = nvme.Y + nvme.Height * 0.5f;
            float cpuCy = cpu.Y + cpu.Height * 0.5f;
            float gpuCy = gpu.Y + gpu.Height * 0.5f;
            float splitX = ram.Right + gap * 0.46f;

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(nvme.Right + 2f, nvmeCy), new PointF(ram.Left - 4f, nvmeCy) },
                HardwareArt.TraceBlue, live, _phase, false);

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(ram.Right + 4f, midY - 11f), new PointF(splitX, midY - 11f), new PointF(splitX, cpuCy), new PointF(cpu.Left - 3f, cpuCy) },
                HardwareArt.TraceSteel, live, (_phase + 0.22f) % 1f, false);

            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(ram.Right + 4f, midY + 11f), new PointF(splitX, midY + 11f), new PointF(splitX, gpuCy), new PointF(gpu.Left - 3f, gpuCy) },
                HardwareArt.TraceCyan, live, (_phase + 0.36f) % 1f, false);

            float pcieX = cpu.X + cpu.Width * 0.5f;
            HardwareArt.DrawSignalBus(g,
                new[] { new PointF(pcieX, cpu.Bottom + 2f), new PointF(pcieX, gpu.Top - 2f) },
                HardwareArt.TraceCopper, live, (_phase + 0.50f) % 1f, true);

            string cpuName = ShortPart(CpuLabel, "CPU");
            string gpuName = ShortPart(GpuLabel, "GPU");
            string memText = !string.IsNullOrEmpty(RamLiveText) ? RamLiveText : (MemoryFigure + " " + MemorySub).Trim();
            string gpuText = !string.IsNullOrEmpty(VramLiveText) ? VramLiveText : ComputeSub;

            HardwareArt.DrawNvmeBlade(g, nvme, live, _pulse);
            HardwareArt.DrawLaptopSodimms(g, ram, live, _pulse);
            HardwareArt.DrawLaptopBgaChip(g, cpu, "APU · CPU", cpuName, false, live, _pulse);
            HardwareArt.DrawLaptopBgaChip(g, gpu, "dGPU · GDDR6", gpuName, true, live, _pulse);

            DrawInlineTag(g, pcieX + 9f, (cpu.Bottom + gpu.Top) * 0.5f - 7f, "PCIe", HardwareArt.TraceCopper, live);

            DrawCaption(g, nvme.Left, nvme.Width + 24f, nvme.Bottom + 9f, HardwareArt.TraceBlue, "NVMe Storage", StorageSub, tall);
            DrawCaption(g, ram.Left, ram.Width + 16f, ram.Bottom + 10f, HardwareArt.TraceCyan, "SO-DIMM RAM", memText, tall);
            if (tall && (RamLoadFrac > 0f || LoadStage >= 2))
                HardwareArt.DrawMiniGauge(g, new RectangleF(ram.Left, ram.Bottom + 44f, Math.Min(160f, ram.Width), 4f), LoadStage >= 4 ? 1f : RamLoadFrac, HardwareArt.TraceCyan);

            DrawCaption(g, gpu.Left, gpu.Width + 12f, gpu.Bottom + 10f, HardwareArt.TraceAmber, gpuName, gpuText, tall);
            if (tall && (VramCacheFrac > 0f || LoadStage >= 3))
                HardwareArt.DrawMiniGauge(g, new RectangleF(gpu.Left, gpu.Bottom + 44f, Math.Min(gpu.Width, 190f), 4f), LoadStage >= 4 ? 1f : VramCacheFrac, HardwareArt.TraceAmber);
        }

        private static void DrawInlineTag(Graphics g, float x, float y, string text, Color role, bool active)
        {
            TextRenderer.DrawText(g, text, Fonts.UISemi(8.5f),
                new Rectangle((int)x, (int)y, 44, 14), Ink.Alpha(active ? role : Theme.Muted, 225),
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }

        private static void DrawCaption(Graphics g, float x, float w, float y, Color role, string title, string sub, bool large)
        {
            float tSize = large ? 10.5f : 9.0f;
            float sSize = large ? 9.5f : 8.2f;
            // Small flat square indicator instead of circles
            using (var b = new SolidBrush(role))
                g.FillRectangle(b, x, y + (large ? 4.5f : 3.5f), 4.5f, 4.5f);
            TextRenderer.DrawText(g, title, Fonts.UISemi(tSize),
                new Rectangle((int)(x + 9f), (int)(y - 1f), (int)Math.Max(40f, w - 9f), large ? 17 : 15), Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            if (!string.IsNullOrEmpty(sub))
            {
                TextRenderer.DrawText(g, sub, Fonts.UI(sSize, FontStyle.Regular),
                    new Rectangle((int)x, (int)(y + (large ? 15f : 13f)), (int)Math.Max(40f, w), large ? 16 : 14), Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
        }

        private void DrawStageHeaderChip(Graphics g, float x, float y, bool laptop, bool live)
        {
            string tag = laptop ? "HARDWARE MAP · LAPTOP" : "HARDWARE MAP · DESKTOP ATX";
            Color dot = live ? (Active ? HardwareArt.TraceGreen : HardwareArt.TraceAmber) : Theme.Faint;
            using (var b = new SolidBrush(dot))
                g.FillRectangle(b, x, y + 3.5f, 5f, 5f);
            Ink.DrawTracked(g, tag, Fonts.UISemi(8.5f), Theme.Faint, x + 11f, y, 1.15f);
        }

        private void DrawFootnote(Graphics g, bool laptop, int w, int h)
        {
            float fy = h - 22f;
            using (var sep = new Pen(Color.FromArgb(14, 0xff, 0xff, 0xff), 1f))
                g.DrawLine(sep, 16f, fy - 4f, w - 16f, fy - 4f);

            string hw = "";
            bool realGpu = !string.IsNullOrEmpty(GpuLabel) && GpuLabel != "GPU";
            bool realCpu = !string.IsNullOrEmpty(CpuLabel) && CpuLabel != "CPU";
            if (realGpu) hw = GpuLabel;
            if (realCpu) hw = hw.Length > 0 ? hw + "  ·  " + CpuLabel : CpuLabel;
            if (hw.Length > 0)
            {
                TextRenderer.DrawText(g, hw, Fonts.MonoFont(9.5f),
                    new Rectangle(16, (int)fy, w - 176, 16), Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
            string rightTag = Active ? "LIVE · STREAMING" : (LoadStage > 0 ? "BOOTING…" : "STANDBY · GFX1031");
            Color rc = Active ? HardwareArt.TraceGreen : (LoadStage > 0 ? HardwareArt.TraceAmber : Theme.Faint);
            TextRenderer.DrawText(g, rightTag, Fonts.UISemi(8.5f),
                new Rectangle(w - 156, (int)fy, 140, 16), rc,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _anim != null) { _anim.Stop(); _anim.Dispose(); }
            base.Dispose(disposing);
        }
    }
}
