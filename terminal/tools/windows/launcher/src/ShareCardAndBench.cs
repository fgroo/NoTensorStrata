using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.Globalization;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    internal sealed class BenchRowResult
    {
        public string Id;
        public string Label;
        public double Tps;
        public int Tokens;
        public double AcceptPct = -1;
        public double AcceptLen = -1;
    }

    internal sealed class BenchCardResult
    {
        public readonly List<BenchRowResult> Rows = new List<BenchRowResult>();
    }

    internal sealed class ShareCardData
    {
        public string Model = "Qwen4-35B-A3B";
        public string Gpu = "";
        public string Cpu = "";
        public string Build = "TheRock · RDNA1/2";
        public string DateText = "";
        public string Site = "NOTENSORSTRATA · LOCAL MOE";
        public string Pose = null;
        public double? BestDecode;
        public double? BestPrefill;
        public BenchCardResult Bench;
    }

    // 1200x630 procedural Strata Share Card ported from share (1).js:
    //   - Stratified silicon fault-horizon background (Mint VRAM ridge + Ember thermal crest + fault planes + micro-grid + grain)
    //   - Best This Session ("SESSION PEAK")
    //   - Bench · Editorial ("BENCHMARK")
    //   - Bench · Collector Strata Silicon Die Spec Card (6 editions, 240-cell 4-stratum die core)
    internal static class ShareCardRenderer
    {
        // Unified Strata x Basalt palette matching share (1).js PAL and Theme.cs
        private static readonly Color PalBg = Color.FromArgb(0x0A, 0x0B, 0x0B);
        private static readonly Color PalSurface = Color.FromArgb(0x11, 0x13, 0x13);
        private static readonly Color PalSurface2 = Color.FromArgb(0x18, 0x1B, 0x1B);
        private static readonly Color PalSurface3 = Color.FromArgb(0x22, 0x26, 0x26);
        private static readonly Color PalLineSoft = Color.FromArgb(0x26, 0x2A, 0x2A);
        private static readonly Color PalLine = Color.FromArgb(0x34, 0x39, 0x39);
        private static readonly Color PalText = Color.FromArgb(0xF0, 0xF1, 0xED);
        private static readonly Color PalPs1Gray = Color.FromArgb(0xC0, 0xC2, 0xC4);
        private static readonly Color PalMuted = Color.FromArgb(0x9D, 0xA3, 0xA0);
        private static readonly Color PalFaint = Color.FromArgb(0x67, 0x6E, 0x6B);
        private static readonly Color PalEmber = Color.FromArgb(0xEB, 0x6B, 0x34);
        private static readonly Color PalEmberBright = Color.FromArgb(0xFF, 0x86, 0x52);
        private static readonly Color PalEmberTint = Color.FromArgb(0x24, 0x15, 0x0F);
        private static readonly Color PalMint = Color.FromArgb(0x35, 0xD4, 0x94);
        private static readonly Color PalMintBright = Color.FromArgb(0x6F, 0xF2, 0xBC);
        private static readonly Color PalMintTint = Color.FromArgb(0x0E, 0x24, 0x1C);
        private static readonly Color PalAmber = Color.FromArgb(0xE6, 0xB3, 0x4B);

        internal sealed class DiePose
        {
            public string Key;
            public string Name;
            public string Tag;
            public Color Accent;
            public double VramRatio;
            public double EmberBias;
            public string Flavor;
        }

        public static readonly DiePose[] Poses =
        {
            new DiePose { Key = "die_lock",      Name = "Die Resident", Tag = "0x4A9F", Accent = PalMint,        VramRatio = 0.84, EmberBias = 0.14, Flavor = "Hot experts pinned directly in silicon. Zero bus stalls." },
            new DiePose { Key = "fault_crest",   Name = "Fault Crest",  Tag = "0xE82C", Accent = PalEmberBright, VramRatio = 0.64, EmberBias = 0.36, Flavor = "Pushing every active stratum right up to the thermal crest." },
            new DiePose { Key = "zero_spill",    Name = "Zero Spill",   Tag = "0x35D4", Accent = PalMint,        VramRatio = 0.92, EmberBias = 0.08, Flavor = "Fits the active slice cleanly inside VRAM with headroom to spare." },
            new DiePose { Key = "bus_surge",     Name = "PCIe Surge",   Tag = "0xEB6B", Accent = PalAmber,       VramRatio = 0.56, EmberBias = 0.42, Flavor = "Streaming cold experts across the bus without dropping cadence." },
            new DiePose { Key = "prefill_burst", Name = "Prompt Burst", Tag = "0xFF86", Accent = PalEmber,       VramRatio = 0.72, EmberBias = 0.32, Flavor = "Chews through 16K context before the fan curve even wakes up." },
            new DiePose { Key = "strata_sync",   Name = "Strata Sync",  Tag = "0x1031", Accent = PalMintBright,  VramRatio = 0.78, EmberBias = 0.22, Flavor = "Four silicon strata locked in step, token after token." }
        };

        private static DiePose FindPose(string key)
        {
            if (!string.IsNullOrEmpty(key))
            {
                foreach (var p in Poses)
                    if (p.Key == key) return p;
            }
            return Poses[0];
        }

        private sealed class Mulberry
        {
            private uint _a;
            public Mulberry(uint seed) { _a = seed; }
            public double Next()
            {
                unchecked
                {
                    _a += 0x6D2B79F5u;
                    uint t = (_a ^ (_a >> 15)) * (1u | _a);
                    t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
                    return (t ^ (t >> 14)) / 4294967296.0;
                }
            }
        }

        private static double Smooth(double a, double b, double t)
        {
            t = Math.Min(1.0, Math.Max(0.0, (t - a) / (b - a)));
            return t * t * (3.0 - 2.0 * t);
        }

        private static int ClampByte(double v)
        {
            int n = (int)Math.Round(v);
            return n < 0 ? 0 : (n > 255 ? 255 : n);
        }

        private static Color LerpRamp(double t, double[] stops, int[][] cols)
        {
            for (int i = 1; i < stops.Length; i++)
            {
                if (t <= stops[i])
                {
                    double u = (t - stops[i - 1]) / (stops[i] - stops[i - 1]);
                    return Color.FromArgb(
                        ClampByte(cols[i - 1][0] + (cols[i][0] - cols[i - 1][0]) * u),
                        ClampByte(cols[i - 1][1] + (cols[i][1] - cols[i - 1][1]) * u),
                        ClampByte(cols[i - 1][2] + (cols[i][2] - cols[i - 1][2]) * u));
                }
            }
            int last = cols.Length - 1;
            return Color.FromArgb(cols[last][0], cols[last][1], cols[last][2]);
        }

        private static Color EmberRamp(double t)
        {
            return LerpRamp(t,
                new[] { 0.0, 0.55, 1.0 },
                new[] { new[] { 168, 56, 22 }, new[] { 235, 107, 52 }, new[] { 255, 168, 86 } });
        }

        private static Color MintRamp(double t)
        {
            return LerpRamp(t,
                new[] { 0.0, 0.6, 1.0 },
                new[] { new[] { 20, 96, 68 }, new[] { 53, 212, 148 }, new[] { 120, 244, 194 } });
        }

        private static Func<double, double, double> MakeNoise(uint seed)
        {
            var r = new Mulberry(seed);
            var p = new double[256 * 256];
            for (int i = 0; i < p.Length; i++) p[i] = r.Next();

            Func<int, int, double> gr = (gx, gy) => p[((gy & 255) << 8) | (gx & 255)];
            Func<double, double> sm = t => t * t * (3.0 - 2.0 * t);
            Func<double, double, double> v = (vx, vy) =>
            {
                int xi = (int)Math.Floor(vx);
                int yi = (int)Math.Floor(vy);
                double fx = sm(vx - xi);
                double fy = sm(vy - yi);
                return (gr(xi, yi) * (1.0 - fx) + gr(xi + 1, yi) * fx) * (1.0 - fy)
                     + (gr(xi, yi + 1) * (1.0 - fx) + gr(xi + 1, yi + 1) * fx) * fy;
            };
            return (nx, ny) =>
            {
                double a = 0.0, amp = 0.5, f = 1.0;
                for (int o = 0; o < 5; o++)
                {
                    a += amp * v(nx * f, ny * f);
                    f *= 2.0;
                    amp *= 0.5;
                }
                return a / 0.97;
            };
        }

        private static GraphicsPath RoundRectPath(float x, float y, float w, float h, float r)
        {
            var path = new GraphicsPath();
            float d = Math.Min(Math.Min(w, h), r * 2f);
            if (d <= 0.1f) { path.AddRectangle(new RectangleF(x, y, w, h)); return path; }
            path.AddArc(x, y, d, d, 180f, 90f);
            path.AddArc(x + w - d, y, d, d, 270f, 90f);
            path.AddArc(x + w - d, y + h - d, d, d, 0f, 90f);
            path.AddArc(x, y + h - d, d, d, 90f, 90f);
            path.CloseFigure();
            return path;
        }

        private static void FillRoundRect(Graphics g, Brush b, float x, float y, float w, float h, float r)
        {
            using (var p = RoundRectPath(x, y, w, h, r)) g.FillPath(b, p);
        }

        private static void DrawRoundRect(Graphics g, Pen pen, float x, float y, float w, float h, float r)
        {
            using (var p = RoundRectPath(x, y, w, h, r)) g.DrawPath(pen, p);
        }

        private static void DrawTerrain(Graphics g, Bitmap target, int W, int H, uint seed,
            double r0, double rs, double y0, double ys, Func<double, double, bool, double> fadeFn)
        {
            g.Clear(PalBg);
            var rr = new Mulberry(seed ^ 0x9E3779B9u);
            var nz = MakeNoise(seed);
            double cx = (r0 + rs * rr.Next()) * W;
            double cy = (y0 + ys * rr.Next()) * H;

            // Soft ambient dual-tone glow anchored to the active strata ridge
            double rad = Math.Max(W, H) * 0.46;
            using (var gp = new GraphicsPath())
            {
                gp.AddEllipse((float)(cx - rad), (float)(cy - rad), (float)(rad * 2.0), (float)(rad * 2.0));
                using (var pgb = new PathGradientBrush(gp))
                {
                    pgb.CenterPoint = new PointF((float)cx, (float)cy);
                    pgb.CenterColor = Color.FromArgb(31, 53, 212, 148);
                    pgb.SurroundColors = new[] { Color.FromArgb(0, 10, 11, 11) };
                    pgb.InterpolationColors = new ColorBlend
                    {
                        Colors = new[]
                        {
                            Color.FromArgb(0, 10, 11, 11),
                            Color.FromArgb(16, 235, 107, 52),
                            Color.FromArgb(31, 53, 212, 148)
                        },
                        Positions = new[] { 0f, 0.55f, 1f }
                    };
                    g.FillPath(pgb, gp);
                }
            }

            // Subtle architectural coordinate micro-grid (faded clear of left text)
            const int step = 48;
            for (int gx = step; gx < W; gx += step)
            {
                double f = fadeFn(gx, H * 0.5, false) * 0.24;
                if (f < 0.02) continue;
                using (var pen = new Pen(Color.FromArgb(ClampByte(f * 255.0), 38, 42, 42), 1f))
                    g.DrawLine(pen, gx + 0.5f, 0f, gx + 0.5f, H);
            }
            for (int gy = step; gy < H; gy += step)
            {
                double f = fadeFn(W * 0.85, gy, false) * 0.20;
                if (f < 0.02) continue;
                using (var pen = new Pen(Color.FromArgb(ClampByte(f * 255.0), 38, 42, 42), 1f))
                    g.DrawLine(pen, 0f, gy + 0.5f, W, gy + 0.5f);
            }

            // Two clean diagonal fault planes that step-shift the horizontal strata
            double[] fx0 = { W * (0.64 + rr.Next() * 0.08), W * (0.83 + rr.Next() * 0.08) };
            double[] fSlope = { -0.22 + (rr.Next() - 0.5) * 0.14, 0.18 + (rr.Next() - 0.5) * 0.12 };
            double[] fShift =
            {
                (14.0 + rr.Next() * 14.0) * (rr.Next() < 0.5 ? 1.0 : -1.0),
                (11.0 + rr.Next() * 12.0) * (rr.Next() < 0.5 ? 1.0 : -1.0)
            };

            const int layers = 30;
            int cols = (int)Math.Ceiling(W / 10.0) + 1;
            var pts = new PointF[cols + 1];

            for (int L = 0; L < layers; L++)
            {
                double u = L / (double)(layers - 1);
                double baseY = H * (0.07 + 0.88 * u);
                bool isEmber = L >= 21 && L <= 25;
                bool isMint = L >= 11 && L <= 19;
                bool hot = isEmber || isMint;

                for (int i = 0; i <= cols; i++)
                {
                    double px = (i / (double)cols) * W;
                    double nx = px / W;
                    double wave = (nz(nx * 2.5 + L * 0.10, u * 1.9 + 3.1) - 0.5) * 56.0;
                    double micro = (nz(nx * 7.0 + 11.4, u * 4.5 + 7.2) - 0.5) * 12.0;
                    double dx = (px - cx) / (W * 0.26);
                    double dy = (baseY - cy) / (H * 0.36);
                    double ridgeLift = -54.0 * Math.Exp(-(dx * dx * 0.85 + dy * dy * 1.05));
                    double faultOff = 0.0;
                    for (int fi = 0; fi < 2; fi++)
                    {
                        double fx = fx0[fi] + (baseY - H * 0.5) * fSlope[fi];
                        faultOff += fShift[fi] * Smooth(fx - 9.0, fx + 9.0, px);
                    }
                    pts[i] = new PointF((float)px, (float)(baseY + wave + micro + ridgeLift + faultOff));
                }

                Color baseCol;
                double baseAlpha;
                float lw;
                if (isEmber)
                {
                    double eu = (L - 21) / 4.0;
                    baseCol = EmberRamp(eu);
                    baseAlpha = 0.42 + 0.48 * eu;
                    lw = (float)(1.5 + eu * 0.45);
                }
                else if (isMint)
                {
                    double mu = (L - 11) / 8.0;
                    baseCol = MintRamp(mu);
                    baseAlpha = 0.24 + 0.48 * mu;
                    lw = (float)(1.2 + mu * 0.35);
                }
                else
                {
                    int lum = (int)Math.Round(62.0 + 48.0 * u);
                    baseCol = Color.FromArgb(ClampByte(lum), ClampByte(lum + 6), ClampByte(lum + 4));
                    baseAlpha = 0.18 + 0.24 * u;
                    lw = 1.0f;
                }

                using (var pen = new Pen(baseCol, lw) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
                {
                    for (int i = 0; i < cols; i++)
                    {
                        double mx = (pts[i].X + pts[i + 1].X) * 0.5;
                        double my = (pts[i].Y + pts[i + 1].Y) * 0.5;
                        double fade = fadeFn(mx, my, hot);
                        if (fade < 0.015) continue;
                        pen.Color = Color.FromArgb(ClampByte(baseAlpha * fade * 255.0), baseCol.R, baseCol.G, baseCol.B);
                        g.DrawLine(pen, pts[i], pts[i + 1]);
                    }
                }
            }

            // Subtle dashed fault-plane hairlines
            for (int fi = 0; fi < 2; fi++)
            {
                double f = fadeFn(fx0[fi], H * 0.5, false) * 0.34;
                if (f < 0.02) continue;
                using (var pen = new Pen(Color.FromArgb(ClampByte(f * 255.0), 157, 163, 160), 1f))
                {
                    pen.DashPattern = new[] { 3f, 6f };
                    g.DrawLine(pen,
                        (float)(fx0[fi] - H * 0.5 * fSlope[fi]), 0f,
                        (float)(fx0[fi] + H * 0.5 * fSlope[fi]), H);
                }
            }

            // Fine balanced film grain (equal black/white probability, alpha = 8/255)
            g.Flush();
            ApplyFilmGrain(target, 7u, 8);
        }

        private static void ApplyFilmGrain(Bitmap bmp, uint seed, int alpha)
        {
            int W = bmp.Width, H = bmp.Height;
            var rect = new Rectangle(0, 0, W, H);
            var bd = bmp.LockBits(rect, ImageLockMode.ReadWrite, PixelFormat.Format32bppArgb);
            try
            {
                int bytes = Math.Abs(bd.Stride) * H;
                var buf = new byte[bytes];
                Marshal.Copy(bd.Scan0, buf, 0, bytes);
                var gr = new Mulberry(seed);
                double a = alpha / 255.0;
                double inv = 1.0 - a;
                for (int y = 0; y < H; y++)
                {
                    int row = y * bd.Stride;
                    for (int x = 0; x < W; x++)
                    {
                        int idx = row + x * 4;
                        double v = gr.Next() < 0.5 ? 0.0 : 255.0;
                        buf[idx] = (byte)ClampByte(buf[idx] * inv + v * a);
                        buf[idx + 1] = (byte)ClampByte(buf[idx + 1] * inv + v * a);
                        buf[idx + 2] = (byte)ClampByte(buf[idx + 2] * inv + v * a);
                    }
                }
                Marshal.Copy(buf, 0, bd.Scan0, bytes);
            }
            finally
            {
                bmp.UnlockBits(bd);
            }
        }

        private static void CardTerrain(Graphics g, Bitmap target, uint seed)
        {
            DrawTerrain(g, target, 1200, 630, seed, 0.78, 0.09, 0.36, 0.22,
                (px, py, hot) => hot ? 0.16 + 0.84 * Smooth(420.0, 780.0, px) : 0.10 + 0.90 * Smooth(340.0, 820.0, px));
        }

        // Programmatic NoTensorStrata 4-band silicon mark (delegated to shared Ink.DrawLogoMark)
        private static void DrawStrataMark(Graphics g, float ox, float oy, float size)
        {
            Ink.DrawLogoMark(g, ox, oy, size);
        }

        private static void DrawTopAccentBar(Graphics g, int W)
        {
            int split = (int)Math.Round(W * 0.68);
            using (var bm = new SolidBrush(PalMint)) g.FillRectangle(bm, 0, 0, split, 3);
            using (var be = new SolidBrush(PalEmber)) g.FillRectangle(be, split, 0, W - split, 3);
        }

        private static string Spaced(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            var u = s.ToUpperInvariant();
            var sb = new StringBuilder(u.Length * 2);
            for (int i = 0; i < u.Length; i++)
            {
                if (i > 0) sb.Append('\u200A');
                sb.Append(u[i]);
            }
            return sb.ToString();
        }

        private static SizeF MeasureExact(Graphics g, string text, Font font)
        {
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            {
                sf.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces;
                return g.MeasureString(text, font, int.MaxValue, sf);
            }
        }

        private static void DrawTextExact(Graphics g, string text, Font font, Color color, float x, float baselineY, StringAlignment align = StringAlignment.Near)
        {
            float ascentPx = font.Size * font.FontFamily.GetCellAscent(font.Style) / font.FontFamily.GetEmHeight(font.Style);
            float topY = baselineY - ascentPx;
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            using (var b = new SolidBrush(color))
            {
                sf.FormatFlags |= StringFormatFlags.NoWrap;
                sf.Alignment = align;
                g.DrawString(text, font, b, new PointF(x, topY), sf);
            }
        }

        private static Font FitFont(Graphics g, string text, Func<float, Font> factory, float startPx, float maxW)
        {
            float px = startPx;
            Font f = factory(px);
            while (px > 12f && MeasureExact(g, text, f).Width > maxW)
            {
                px -= 1f;
                f = factory(px);
            }
            return f;
        }

        private static void DrawPill(Graphics g, float ox, float oy, string text, Color fg, Color bg, Color border)
        {
            Font f = Fonts.MonoFont(12f);
            string label = Spaced(text);
            float tw = MeasureExact(g, label, f).Width;
            float pw = tw + 24f, ph = 26f;
            using (var bb = new SolidBrush(bg)) FillRoundRect(g, bb, ox, oy, pw, ph, 5f);
            using (var bp = new Pen(border, 1f)) DrawRoundRect(g, bp, ox, oy, pw, ph, 5f);
            DrawTextExact(g, label, f, fg, ox + 12f, oy + 17f);
        }

        private static string FindCustomBgPath()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string[] candidates =
            {
                Path.Combine(baseDir, "assets", "share-bg.png"),
                Path.Combine(baseDir, "assets", "share-bg.jpg"),
                Path.Combine(baseDir, "share-bg.png"),
                Path.Combine(baseDir, "share-bg.jpg")
            };
            foreach (string c in candidates)
                if (File.Exists(c)) return c;
            return null;
        }

        private static void DrawCardBackground(Graphics g, Bitmap bmp, uint seed, bool dieCard)
        {
            const int W = 1200, H = 630;
            string bgPath = !dieCard ? FindCustomBgPath() : null;
            if (bgPath != null)
            {
                g.Clear(PalBg);
                using (var bgImg = Image.FromFile(bgPath))
                {
                    float scale = Math.Max(W / (float)bgImg.Width, H / (float)bgImg.Height);
                    float dw = bgImg.Width * scale, dh = bgImg.Height * scale;
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.DrawImage(bgImg, (W - dw) * 0.5f, (H - dh) * 0.5f, dw, dh);
                }
                using (var scrim = new LinearGradientBrush(
                    new Point(0, 0), new Point(W, 0),
                    Color.FromArgb(205, PalBg.R, PalBg.G, PalBg.B),
                    Color.FromArgb(40, PalBg.R, PalBg.G, PalBg.B)))
                    g.FillRectangle(scrim, 0, 0, W, H);
            }
            else if (dieCard)
            {
                DrawTerrain(g, bmp, W, H, seed, 0.80, 0.04, 0.48, 0.08,
                    (px, py, hot) => (hot ? 0.22 : 0.14) * Smooth(500.0, 920.0, px));
            }
            else
            {
                CardTerrain(g, bmp, seed);
            }
        }

        public static Bitmap Render(ShareCardData d, uint seed)
        {
            const int W = 1200, H = 630;
            Fonts.EnsureLoaded();
            var bmp = new Bitmap(W, H, PixelFormat.Format32bppArgb);
            using (var g = Graphics.FromImage(bmp))
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
                g.PixelOffsetMode = PixelOffsetMode.Half;

                if (!string.IsNullOrEmpty(d.Pose))
                    DrawDieCard(g, bmp, d, seed);
                else if (d.Bench != null && d.Bench.Rows.Count > 0)
                    DrawBench(g, bmp, d, seed);
                else
                    DrawBest(g, bmp, d, seed);
            }
            return bmp;
        }

        private static void DrawBest(Graphics g, Bitmap bmp, ShareCardData d, uint seed)
        {
            const int W = 1200, L = 72;
            DrawCardBackground(g, bmp, seed, false);
            DrawTopAccentBar(g, W);
            DrawStrataMark(g, L, 56, 54);

            Font brandFont = Fonts.UIBold(44f);
            DrawTextExact(g, "NoTensorStrata", brandFont, PalPs1Gray, L + 72, 92);
            DrawTextExact(g, "RDNA1/2 · hermetic TheRock", Fonts.MonoFont(12f), PalFaint, L + 74, 111);
            float bw = MeasureExact(g, "NoTensorStrata", brandFont).Width;
            DrawPill(g, L + 72 + bw + 20, 62, "Session Peak", PalMint, PalMintTint, Color.FromArgb(115, 53, 212, 148));

            string modelName = string.IsNullOrWhiteSpace(d.Model) ? "Local Model" : d.Model;
            Font mf = FitFont(g, modelName, sz => Fonts.UISemi(sz), 38f, 700f);
            DrawTextExact(g, modelName, mf, PalText, L, 188);

            string decStr = d.BestDecode.HasValue ? d.BestDecode.Value.ToString("0.0", CultureInfo.InvariantCulture) : "-";
            string preStr = d.BestPrefill.HasValue ? Math.Round(d.BestPrefill.Value).ToString("N0", CultureInfo.InvariantCulture) : "-";
            DrawBestStat(g, L, "Best decode", decStr, PalMint, 330f);
            DrawBestStat(g, L + 368, "Best prefill", preStr, PalEmber, 340f);

            if (!string.IsNullOrEmpty(d.Gpu))
            {
                Font gf = FitFont(g, d.Gpu, sz => Fonts.UI(sz, FontStyle.Regular), 22f, 700f);
                DrawTextExact(g, d.Gpu, gf, PalMuted, L, 456);
            }
            if (!string.IsNullOrEmpty(d.Cpu))
            {
                Font cf = FitFont(g, d.Cpu, sz => Fonts.MonoFont(sz), 16f, 700f);
                DrawTextExact(g, d.Cpu, cf, PalFaint, L, 488);
            }

            DrawEditorialFooter(g, W, L, d);
        }

        private static void DrawBestStat(Graphics g, float sx, string label, string val, Color accent, float maxW)
        {
            using (var ab = new SolidBrush(accent)) g.FillEllipse(ab, sx, 270f, 8f, 8f);
            DrawTextExact(g, Spaced(label), Fonts.MonoFont(13f), PalMuted, sx + 18f, 279f);

            Font vf = FitFont(g, val, sz => Fonts.MonoFont(sz), 78f, maxW - 66f);
            DrawTextExact(g, val, vf, PalText, sx, 360f);
            float w = MeasureExact(g, val, vf).Width;
            DrawTextExact(g, "tok/s", Fonts.MonoFont(18f), PalFaint, sx + w + 10f, 360f);
        }

        private static void DrawBench(Graphics g, Bitmap bmp, ShareCardData d, uint seed)
        {
            const int W = 1200, L = 72;
            DrawCardBackground(g, bmp, seed, false);
            DrawTopAccentBar(g, W);
            DrawStrataMark(g, L, 56, 54);

            Font brandFont = Fonts.UIBold(44f);
            DrawTextExact(g, "NoTensorStrata", brandFont, PalPs1Gray, L + 72, 92);
            DrawTextExact(g, "RDNA1/2 · hermetic TheRock", Fonts.MonoFont(12f), PalFaint, L + 74, 111);
            float bw = MeasureExact(g, "NoTensorStrata", brandFont).Width;
            DrawPill(g, L + 72 + bw + 20, 62, "Benchmark", PalEmberBright, PalEmberTint, Color.FromArgb(115, 235, 107, 52));

            string modelName = string.IsNullOrWhiteSpace(d.Model) ? "Local Model" : d.Model;
            Font mf = FitFont(g, modelName, sz => Fonts.UISemi(sz), 36f, 700f);
            DrawTextExact(g, modelName, mf, PalText, L, 184);

            if (!string.IsNullOrEmpty(d.Gpu))
            {
                Font gf = FitFont(g, d.Gpu, sz => Fonts.UI(sz, FontStyle.Regular), 20f, 700f);
                DrawTextExact(g, d.Gpu, gf, PalMuted, L, 220);
            }

            string[] ids = { "conv", "struct", "prose", "prefill" };
            string[] labels = { "Conversation", "Structured JSON", "Prose", "Prefill (16K)" };
            Color[] accents = { PalMint, PalMint, PalMint, PalEmber };

            for (int i = 0; i < 4; i++)
            {
                BenchRowResult r = FindRow(d.Bench, ids[i]);
                if (r == null) continue;
                float y = 298f + i * 58f;
                using (var ab = new SolidBrush(accents[i])) g.FillRectangle(ab, L, y - 18f, 3f, 21f);
                DrawTextExact(g, labels[i], Fonts.UI(23f, FontStyle.Regular), PalMuted, L + 18f, y);
                string num = ids[i] == "prefill"
                    ? Math.Round(r.Tps).ToString("N0", CultureInfo.InvariantCulture)
                    : r.Tps.ToString("0.0", CultureInfo.InvariantCulture);
                DrawTextExact(g, num, Fonts.MonoFont(25f), PalText, L + 448f, y, StringAlignment.Far);
                DrawTextExact(g, "tok/s", Fonts.MonoFont(20f), PalFaint, L + 462f, y);

                if (i < 3)
                {
                    using (var div = new SolidBrush(Color.FromArgb(217, 38, 42, 42)))
                        g.FillRectangle(div, L, y + 20f, 540f, 1f);
                }
            }

            DrawEditorialFooter(g, W, L, d);
        }

        private static void DrawEditorialFooter(Graphics g, int W, int L, ShareCardData d)
        {
            using (var lb = new SolidBrush(PalLineSoft)) g.FillRectangle(lb, L, 554, W - 2 * L, 1);
            Font ff = Fonts.MonoFont(15f);
            string left = string.IsNullOrEmpty(d.Build) ? d.DateText : (d.DateText + "  ·  " + d.Build);
            DrawTextExact(g, left, ff, PalFaint, L, 586);
            DrawTextExact(g, string.IsNullOrEmpty(d.Site) ? "NOTENSORSTRATA · LOCAL MOE" : d.Site, ff, PalFaint, W - L, 586, StringAlignment.Far);
            DrawTextExact(g, "fgroo/NoTensorStrata", Fonts.MonoFont(10.5f), Color.FromArgb(140, PalFaint.R, PalFaint.G, PalFaint.B), W - L, 608, StringAlignment.Far);
        }

        private static BenchRowResult FindRow(BenchCardResult bench, string id)
        {
            if (bench == null) return null;
            foreach (var r in bench.Rows)
                if (r.Id == id) return r;
            return null;
        }

        // Alternate Bench card ("Switch Style"): Collector Strata Silicon Die Spec Card.
        private static void DrawDieCard(Graphics g, Bitmap bmp, ShareCardData d, uint seed)
        {
            const int W = 1200, H = 630;
            DiePose p = FindPose(d.Pose);
            uint dieSeed = 0x57A7Au ^ (uint)(p.Key.Length * 4099) ^ (seed & 0xFFFFu);
            DrawCardBackground(g, bmp, dieSeed, true);

            // Dual-tone ambient silicon glow behind the die package
            const float cx = 934f, cy = 318f, gr = 460f;
            using (var gp = new GraphicsPath())
            {
                gp.AddEllipse(cx - gr, cy - gr, gr * 2f, gr * 2f);
                using (var pgb = new PathGradientBrush(gp))
                {
                    pgb.CenterPoint = new PointF(cx, cy - 20f);
                    pgb.CenterColor = Color.FromArgb(46, 53, 212, 148);
                    pgb.SurroundColors = new[] { Color.FromArgb(0, 10, 11, 11) };
                    pgb.InterpolationColors = new ColorBlend
                    {
                        Colors = new[]
                        {
                            Color.FromArgb(0, 10, 11, 11),
                            Color.FromArgb(26, 235, 107, 52),
                            Color.FromArgb(46, 53, 212, 148)
                        },
                        Positions = new[] { 0f, 0.58f, 1f }
                    };
                    g.FillPath(pgb, gp);
                }
            }

            // Outer architectural frame + corner registration brackets
            using (var fp = new Pen(PalLineSoft, 1f))
                DrawRoundRect(g, fp, 16.5f, 16.5f, W - 33f, H - 33f, 12f);
            DrawBracket(g, 16.5f, 16.5f, 1, 1, PalMint);
            DrawBracket(g, W - 16.5f, 16.5f, -1, 1, PalEmber);
            DrawBracket(g, 16.5f, H - 16.5f, 1, -1, PalEmber);
            DrawBracket(g, W - 16.5f, H - 16.5f, -1, -1, PalMint);

            // Top-right edition badge aligned to die package right edge (1144)
            Font bf = Fonts.MonoFont(12f);
            string nm = Spaced(p.Name);
            float nw = MeasureExact(g, nm, bf).Width;
            float badgeW = nw + 34f, badgeX = 1144f - badgeW;
            using (var bb = new SolidBrush(Color.FromArgb(235, 17, 19, 19))) FillRoundRect(g, bb, badgeX, 36f, badgeW, 28f, 6f);
            using (var bp = new Pen(PalLine, 1f)) DrawRoundRect(g, bp, badgeX, 36f, badgeW, 28f, 6f);
            using (var db = new SolidBrush(p.Accent)) g.FillEllipse(db, badgeX + 9.5f, 46.5f, 7f, 7f);
            DrawTextExact(g, nm, bf, PalText, badgeX + 24f, 54f);

            // Right-side Hero: Multi-Layer Silicon Interposer & Die Core
            const float dx = 720f, dy = 86f, dw = 424f, dh = 468f;
            for (int i = 0; i < 22; i++)
            {
                float px = dx + 26f + i * 17.7f;
                Color tc = (i % 5 == 0) ? Color.FromArgb(115, 53, 212, 148)
                         : (i % 7 == 0) ? Color.FromArgb(107, 235, 107, 52)
                         : Color.FromArgb(191, 52, 57, 57);
                DrawTrace(g, px, dy, px, dy - 16f, tc);
                DrawTrace(g, px, dy + dh, px, dy + dh + 16f, tc);
            }
            for (int i = 0; i < 24; i++)
            {
                float py = dy + 26f + i * 18.1f;
                Color tc = (i % 6 == 0) ? Color.FromArgb(102, 53, 212, 148)
                         : (i % 9 == 0) ? Color.FromArgb(102, 235, 107, 52)
                         : Color.FromArgb(166, 52, 57, 57);
                DrawTrace(g, dx, py, dx - 16f, py, tc);
                DrawTrace(g, dx + dw, py, dx + dw + 16f, py, tc);
            }

            // Interposer substrate with metallic bevel
            using (var subGrad = new LinearGradientBrush(
                new PointF(dx, dy), new PointF(dx + dw, dy + dh),
                Color.FromArgb(0x15, 0x18, 0x18), Color.FromArgb(0x0D, 0x0F, 0x0F)))
                FillRoundRect(g, subGrad, dx, dy, dw, dh, 10f);
            using (var sp = new Pen(PalLine, 1.25f)) DrawRoundRect(g, sp, dx, dy, dw, dh, 10f);
            using (var cp = new Pen(Color.FromArgb(15, 240, 241, 237), 1f)) DrawRoundRect(g, cp, dx + 6.5f, dy + 6.5f, dw - 13f, dh - 13f, 7f);

            // Pin-1 orientation triangle notch
            using (var pb = new SolidBrush(p.Accent))
                g.FillPolygon(pb, new[] { new PointF(dx + 12f, dy + 12f), new PointF(dx + 22f, dy + 12f), new PointF(dx + 12f, dy + 22f) });

            // 20 cols x 3 rows per stratum (240 silicon cells total)
            const int cols = 20, rowsPerBand = 3;
            const float gx = 4f, gy = 4f, cw = 15f, ch = 12f;
            float gridW = cols * cw + (cols - 1) * gx; // 376
            float gridOx = dx + (float)Math.Round((dw - gridW) / 2f);
            float gridRight = gridOx + gridW;

            DrawTextExact(g, "STRATA DIE · 240 BLOCKS", Fonts.MonoFont(11f), PalMuted, gridOx + 10f, dy + 31f);
            DrawTextExact(g, "DIE " + p.Tag, Fonts.MonoFont(11f), p.Accent, gridRight, dy + 31f, StringAlignment.Far);

            // Recessed wafer cavity + diagonal sheen
            float cavityY = dy + 44f, cavityH = 348f;
            using (var cb = new SolidBrush(Color.FromArgb(0x09, 0x0B, 0x0B))) FillRoundRect(g, cb, gridOx - 6f, cavityY, gridW + 12f, cavityH, 6f);
            using (var cp = new Pen(PalLineSoft, 1f)) DrawRoundRect(g, cp, gridOx - 6f, cavityY, gridW + 12f, cavityH, 6f);

            var state = g.Save();
            using (var clip = RoundRectPath(gridOx - 6f, cavityY, gridW + 12f, cavityH, 6f))
            {
                g.SetClip(clip);
                using (var sheen = new LinearGradientBrush(
                    new PointF(gridOx - 20f, cavityY), new PointF(gridRight + 40f, cavityY + cavityH),
                    Color.FromArgb(9, 255, 255, 255), Color.FromArgb(9, 235, 107, 52)))
                {
                    sheen.InterpolationColors = new ColorBlend
                    {
                        Colors = new[]
                        {
                            Color.FromArgb(9, 255, 255, 255),
                            Color.FromArgb(0, 255, 255, 255),
                            Color.FromArgb(8, 53, 212, 148),
                            Color.FromArgb(9, 235, 107, 52)
                        },
                        Positions = new[] { 0f, 0.35f, 0.68f, 1f }
                    };
                    g.FillRectangle(sheen, gridOx - 6f, cavityY, gridW + 12f, cavityH);
                }
            }
            g.Restore(state);

            // 4 Silicon Strata Bands
            var rnd = new Mulberry(0x57A7Au + (uint)(p.Key.Length * 1337) + (uint)Math.Round(p.VramRatio * 1000.0));
            float bandH = rowsPerBand * ch + (rowsPerBand - 1) * gy;
            const float bandGap = 34f;
            float gridOy = cavityY + 26f;

            for (int b = 0; b < 4; b++)
            {
                float by = gridOy + b * (bandH + bandGap);
                if (b > 0)
                {
                    using (var div = new SolidBrush(Color.FromArgb(217, 38, 42, 42)))
                        g.FillRectangle(div, gridOx, by - 22f, gridW, 1f);
                }
                DrawTextExact(g, "STRATUM 0" + b, Fonts.MonoFont(9.5f), PalFaint, gridOx, by - 7f);
                bool bandIsHost = b == 3 && p.VramRatio < 0.85;
                DrawTextExact(g, bandIsHost ? "CPU·RAM SPILL" : "VRAM RESIDENT", Fonts.MonoFont(9.5f),
                    bandIsHost ? PalEmberBright : PalMint, gridRight, by - 7f, StringAlignment.Far);

                for (int r = 0; r < rowsPerBand; r++)
                {
                    for (int col = 0; col < cols; col++)
                    {
                        float bx = gridOx + col * (cw + gx);
                        float cellY = by + r * (ch + gy);
                        double idx = (b * rowsPerBand * cols + r * cols + col) / (double)(4 * rowsPerBand * cols);
                        bool inVram = idx < p.VramRatio;
                        double roll = rnd.Next();

                        Color fill = inVram ? Color.FromArgb(0x16, 0x1B, 0x1A) : Color.FromArgb(0x14, 0x15, 0x15);
                        Color? topHi = null;
                        Color? ring = null;

                        if (inVram)
                        {
                            if (roll > 0.80) { fill = PalMint; topHi = Color.FromArgb(140, 210, 255, 235); }
                            else if (roll > 0.56) { fill = Color.FromArgb(97, 53, 212, 148); topHi = Color.FromArgb(71, 111, 242, 188); }
                            else if (roll > 0.46 && rnd.Next() < p.EmberBias) { fill = PalEmber; topHi = Color.FromArgb(115, 255, 200, 150); }
                            if (roll > 0.968) ring = PalMintBright;
                        }
                        else
                        {
                            if (roll > 0.70) { fill = PalEmber; topHi = Color.FromArgb(122, 255, 210, 160); }
                            else if (roll > 0.44) { fill = Color.FromArgb(97, 235, 107, 52); topHi = Color.FromArgb(66, 255, 134, 82); }
                            if (roll > 0.955) ring = PalAmber;
                        }

                        using (var fb = new SolidBrush(fill)) FillRoundRect(g, fb, bx, cellY, cw, ch, 1.5f);
                        if (topHi.HasValue)
                        {
                            using (var hb = new SolidBrush(topHi.Value)) g.FillRectangle(hb, bx + 1f, cellY, cw - 2f, 1f);
                        }
                        if (ring.HasValue)
                        {
                            using (var rp = new Pen(ring.Value, 1.15f)) DrawRoundRect(g, rp, bx - 1.5f, cellY - 1.5f, cw + 3f, ch + 3f, 2.5f);
                        }
                    }
                }
            }

            // Die footer split bar
            float footY = dy + dh - 44f;
            int vramPct = (int)Math.Round(p.VramRatio * 100.0);
            DrawTextExact(g, "VRAM " + vramPct + "%", Fonts.MonoFont(11f), PalMint, gridOx, footY);
            DrawTextExact(g, "4-STRATA DIE-MAP", Fonts.MonoFont(11f), PalFaint, gridOx + gridW * 0.5f, footY, StringAlignment.Center);
            DrawTextExact(g, "HOST " + (100 - vramPct) + "%", Fonts.MonoFont(11f), PalEmberBright, gridRight, footY, StringAlignment.Far);

            float splitW = (float)Math.Round(gridW * p.VramRatio);
            using (var bg3 = new SolidBrush(PalSurface3)) FillRoundRect(g, bg3, gridOx, footY + 10f, gridW, 6f, 3f);
            using (var bm = new SolidBrush(PalMint)) FillRoundRect(g, bm, gridOx, footY + 10f, splitW, 6f, 3f);
            if (gridW - splitW > 4f)
            {
                using (var be = new SolidBrush(PalEmber)) FillRoundRect(g, be, gridOx + splitW + 2f, footY + 10f, gridW - splitW - 2f, 6f, 3f);
            }

            // Left-side telemetry column
            const float L = 64f, R = 668f;
            string ver = "", commit = "";
            if (!string.IsNullOrEmpty(d.Build))
            {
                var parts = d.Build.Split(new[] { " · " }, StringSplitOptions.None);
                ver = parts[0];
                if (parts.Length > 1) commit = parts[1];
            }
            float vw = 0f;
            if (ver.Length > 0)
            {
                Font vf = Fonts.MonoFont(20f);
                DrawTextExact(g, ver, vf, PalAmber, R, 102f, StringAlignment.Far);
                vw = MeasureExact(g, ver, vf).Width + 20f;
            }

            string modelName = string.IsNullOrWhiteSpace(d.Model) ? "Local Model" : d.Model;
            Font mf = FitFont(g, modelName, sz => Fonts.UIBold(sz), 40f, R - L - vw);
            DrawTextExact(g, modelName, mf, PalText, L, 102f);

            if (!string.IsNullOrEmpty(d.Gpu))
            {
                Font gf = FitFont(g, d.Gpu, sz => Fonts.UI(sz, FontStyle.Regular), 18f, R - L);
                DrawTextExact(g, d.Gpu, gf, PalMuted, L, 136f);
            }

            // Signature Strata Mint -> Basalt Ember gradient divider with precision node ticks
            using (var lg = new LinearGradientBrush(new PointF(L, 0f), new PointF(R, 0f), PalMint, Color.FromArgb(0, 235, 107, 52)))
            {
                lg.InterpolationColors = new ColorBlend
                {
                    Colors = new[] { PalMint, PalEmber, Color.FromArgb(0, 235, 107, 52) },
                    Positions = new[] { 0f, 0.55f, 1f }
                };
                g.FillRectangle(lg, L, 162f, R - L, 2.5f);
            }
            foreach (float tx in new[] { L, L + 160f, L + 340f })
            {
                using (var tb = new SolidBrush(tx == L ? PalMintBright : PalEmberBright))
                    g.FillRectangle(tb, tx, 159f, 2f, 8f);
            }

            string[] ids = { "conv", "struct", "prose", "prefill" };
            string[] labels = { "Conversation", "Structured JSON", "Prose", "Prefill (16K)" };
            Color[] iconCols = { PalMint, PalMint, PalMint, PalEmberBright };

            for (int i = 0; i < 4; i++)
            {
                float cyRow = 222f + i * 70f;
                BenchRowResult r = FindRow(d.Bench, ids[i]);

                using (var bgb = new SolidBrush(Color.FromArgb(0x15, 0x18, 0x18))) FillRoundRect(g, bgb, L, cyRow - 22f, 44f, 44f, 10f);
                using (var bgp = new Pen(PalLineSoft, 1f)) DrawRoundRect(g, bgp, L, cyRow - 22f, 44f, 44f, 10f);
                DrawFixtureIcon(g, ids[i], L + 10f, cyRow - 12f, iconCols[i]);

                DrawTextExact(g, labels[i], Fonts.UISemi(20f), PalText, L + 60f, cyRow + 7f);

                Font unitFont = Fonts.MonoFont(15f);
                DrawTextExact(g, "tok/s", unitFont, PalFaint, R, cyRow + 9f, StringAlignment.Far);
                float uw = MeasureExact(g, "tok/s", unitFont).Width;

                string num = r == null ? "-" : (ids[i] == "prefill"
                    ? Math.Round(r.Tps).ToString("N0", CultureInfo.InvariantCulture)
                    : r.Tps.ToString("0.0", CultureInfo.InvariantCulture));
                DrawTextExact(g, num, Fonts.MonoFont(30f), ids[i] == "prefill" ? PalEmberBright : PalText, R - uw - 8f, cyRow + 9f, StringAlignment.Far);

                using (var dp = new Pen(PalLineSoft, 1f) { DashPattern = new[] { 4f, 4f } })
                    g.DrawLine(dp, L, cyRow + 35.5f, R, cyRow + 35.5f);
            }

            // Flavor line
            using (var flavFont = new Font(Fonts.UiRegular, 15f, FontStyle.Italic, GraphicsUnit.Pixel))
                DrawTextExact(g, "\u201C" + p.Flavor + "\u201D", flavFont, PalMuted, L, 514f);

            // Footer
            DrawStrataMark(g, L, 558f, 22f);
            DrawTextExact(g, "NoTensorStrata", Fonts.UIBold(15f), PalPs1Gray, L + 30f, 570f);
            DrawTextExact(g, "RDNA1/2 · hermetic TheRock", Fonts.MonoFont(10f), PalFaint, L + 30f, 583f);
            string rightFoot = string.Join("  ·  ", new[] { d.DateText, commit, string.IsNullOrEmpty(d.Site) ? "NOTENSORSTRATA · LOCAL MOE" : d.Site });
            if (string.IsNullOrEmpty(commit))
                rightFoot = d.DateText + "  ·  " + (string.IsNullOrEmpty(d.Site) ? "NOTENSORSTRATA · LOCAL MOE" : d.Site);
            DrawTextExact(g, rightFoot, Fonts.MonoFont(13f), PalFaint, R, 574f, StringAlignment.Far);
            DrawTextExact(g, "fgroo/NoTensorStrata", Fonts.MonoFont(9.5f), Color.FromArgb(140, PalFaint.R, PalFaint.G, PalFaint.B), R, 594f, StringAlignment.Far);
        }

        private static void DrawBracket(Graphics g, float bx, float by, float dx, float dy, Color col)
        {
            using (var pen = new Pen(col, 2f))
                g.DrawLines(pen, new[] { new PointF(bx + dx * 18f, by), new PointF(bx, by), new PointF(bx, by + dy * 18f) });
        }

        private static void DrawTrace(Graphics g, float x1, float y1, float x2, float y2, Color col)
        {
            using (var lg = new LinearGradientBrush(new PointF(x1, y1), new PointF(x2, y2), col, Color.FromArgb(0, 10, 11, 11)))
            using (var pen = new Pen(lg, 1f))
                g.DrawLine(pen, x1, y1, x2, y2);
        }

        private static void DrawFixtureIcon(Graphics g, string id, float ox, float oy, Color col)
        {
            var state = g.Save();
            g.TranslateTransform(ox, oy);
            using (var pen = new Pen(col, 2f) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
            {
                if (id == "conv")
                {
                    g.DrawPolygon(pen, new[]
                    {
                        new PointF(4f, 5f), new PointF(20f, 5f), new PointF(20f, 16f),
                        new PointF(9f, 16f), new PointF(4f, 20f)
                    });
                }
                else if (id == "struct")
                {
                    using (var p = new GraphicsPath())
                    {
                        p.AddBezier(9f, 4f, 6f, 4f, 6f, 6f, 6f, 8f);
                        p.AddBezier(6f, 8f, 6f, 10f, 4f, 12f, 4f, 12f);
                        p.AddBezier(4f, 12f, 6f, 14f, 6f, 14f, 6f, 16f);
                        p.AddBezier(6f, 16f, 6f, 18f, 6f, 20f, 9f, 20f);
                        g.DrawPath(pen, p);
                    }
                    using (var p = new GraphicsPath())
                    {
                        p.AddBezier(15f, 4f, 18f, 4f, 18f, 6f, 18f, 8f);
                        p.AddBezier(18f, 8f, 18f, 10f, 20f, 12f, 20f, 12f);
                        p.AddBezier(20f, 12f, 18f, 14f, 18f, 14f, 18f, 16f);
                        p.AddBezier(18f, 16f, 18f, 18f, 18f, 20f, 15f, 20f);
                        g.DrawPath(pen, p);
                    }
                }
                else if (id == "prose")
                {
                    using (var p = new GraphicsPath())
                    {
                        p.AddBezier(20f, 4f, 10f, 4f, 6f, 10f, 5f, 19f);
                        g.DrawPath(pen, p);
                    }
                    using (var p = new GraphicsPath())
                    {
                        p.AddBezier(20f, 4f, 20f, 10f, 16f, 14f, 10f, 15f);
                        g.DrawPath(pen, p);
                    }
                    g.DrawLine(pen, 5f, 19f, 8f, 16f);
                }
                else
                {
                    g.DrawPolygon(pen, new[]
                    {
                        new PointF(13f, 2f), new PointF(4f, 14f), new PointF(11f, 14f),
                        new PointF(10f, 22f), new PointF(19f, 10f), new PointF(12f, 10f)
                    });
                }
            }
            g.Restore(state);
        }
    }

    internal sealed class ShareCardDialog : Form
    {
        private readonly ShareCardData _data;
        private Bitmap _card;
        private readonly PictureBox _pic;
        private uint _seed;
        private int _poseIdx = -1; // -1 = editorial/best, 0..5 = Die Spec edition
        private readonly Label _lblNote;
        private readonly ConsoleBtn _btnStyle;
        public bool RunBenchRequested { get; private set; }

        public ShareCardDialog(ShareCardData data)
        {
            _data = data;
            _seed = unchecked((uint)Environment.TickCount ^ 0xA3C59AC3u);
            if (!string.IsNullOrEmpty(data.Pose))
            {
                for (int i = 0; i < ShareCardRenderer.Poses.Length; i++)
                    if (ShareCardRenderer.Poses[i].Key == data.Pose) { _poseIdx = i; break; }
            }

            bool hasBench = data.Bench != null && data.Bench.Rows.Count > 0;
            Text = hasBench ? "NoTensorStrata Benchmark Card" : "NoTensorStrata Share Card";
            ClientSize = new Size(720, 442);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Color.FromArgb(0x0A, 0x0B, 0x0B);
            ForeColor = Color.FromArgb(0xF0, 0xF1, 0xED);

            _card = ShareCardRenderer.Render(_data, _seed);
            _pic = new PictureBox
            {
                Image = _card,
                SizeMode = PictureBoxSizeMode.Zoom,
                Location = new Point(20, 16),
                Size = new Size(680, 357),
                BackColor = BackColor
            };
            Controls.Add(_pic);

            _lblNote = new Label
            {
                Location = new Point(20, 390),
                Size = new Size(216, 32),
                ForeColor = Color.FromArgb(0x67, 0x6E, 0x6B),
                Font = Fonts.MonoFont(10f),
                TextAlign = ContentAlignment.MiddleLeft,
                Text = "1200×630 PNG · ready to share"
            };
            Controls.Add(_lblNote);

            int bx = 700;
            var btnClose = MakeBtn("Close", ref bx, 64, false, delegate { Close(); });
            var btnSave = MakeBtn("Save PNG…", ref bx, 90, false, delegate { SavePng(); });
            var btnCopy = MakeBtn("Copy Image", ref bx, 96, true, delegate { CopyPng(); });
            if (hasBench)
            {
                _btnStyle = MakeBtn("Switch Style", ref bx, 96, false, delegate { CycleStyle(); });
                Controls.Add(_btnStyle);
            }
            else
            {
                _btnStyle = MakeBtn("New Seed", ref bx, 82, false, delegate { Reseed(); });
                Controls.Add(_btnStyle);
            }
            var btnBench = MakeBtn(hasBench ? "Run Again" : "Run Bench", ref bx, 88, false, delegate
            {
                RunBenchRequested = true;
                Close();
            });
            Controls.AddRange(new Control[] { btnClose, btnSave, btnCopy, btnBench });
        }

        private ConsoleBtn MakeBtn(string text, ref int rightX, int w, bool accent, EventHandler onClick)
        {
            rightX -= w;
            var b = new ConsoleBtn { Text = text, AccentOutline = accent, Bounds = new Rectangle(rightX, 390, w, 32) };
            rightX -= 8;
            b.Click += onClick;
            return b;
        }

        private void RedrawCard(string noteText)
        {
            var old = _card;
            _card = ShareCardRenderer.Render(_data, _seed);
            _pic.Image = _card;
            if (old != null) old.Dispose();
            if (noteText != null)
            {
                _lblNote.Text = noteText;
                _lblNote.ForeColor = Color.FromArgb(0x9D, 0xA3, 0xA0);
            }
        }

        private void Reseed()
        {
            _seed = unchecked(_seed * 1664525u + 1013904223u);
            RedrawCard("New fault-horizon seed");
        }

        private void CycleStyle()
        {
            if (_poseIdx >= 0)
            {
                _poseIdx = -1;
                _data.Pose = null;
                RedrawCard("Editorial Benchmark Card");
            }
            else
            {
                _poseIdx = (int)(unchecked(_seed) % (uint)ShareCardRenderer.Poses.Length);
                _seed = unchecked(_seed * 1664525u + 1013904223u);
                var p = ShareCardRenderer.Poses[_poseIdx];
                _data.Pose = p.Key;
                RedrawCard("Die Spec · " + p.Name);
            }
        }

        private void CopyPng()
        {
            try
            {
                Clipboard.SetImage(_card);
                _lblNote.Text = "Copied PNG to clipboard.";
                _lblNote.ForeColor = Basalt.Mint;
            }
            catch (Exception ex)
            {
                _lblNote.Text = "Clipboard error: " + ex.Message;
            }
        }

        private void SavePng()
        {
            string baseName = "notensorstrata-" + SanitizeFileName(_data.Model);
            if (!string.IsNullOrEmpty(_data.Pose))
                baseName += "-" + _data.Pose.Replace('_', '-');
            using (var sfd = new SaveFileDialog { Filter = "PNG Image (*.png)|*.png", FileName = baseName + ".png" })
            {
                if (sfd.ShowDialog(this) != DialogResult.OK) return;
                _card.Save(sfd.FileName, ImageFormat.Png);
                _lblNote.Text = "Saved " + Path.GetFileName(sfd.FileName);
                _lblNote.ForeColor = Basalt.Mint;
            }
        }

        private static string SanitizeFileName(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return "card";
            var sb = new StringBuilder();
            bool lastDash = false;
            foreach (char ch in raw.ToLowerInvariant())
            {
                if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'))
                {
                    sb.Append(ch);
                    lastDash = false;
                }
                else if (!lastDash && sb.Length > 0)
                {
                    sb.Append('-');
                    lastDash = true;
                }
            }
            string s = sb.ToString().Trim('-');
            return s.Length > 0 ? s : "card";
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _card != null) { _card.Dispose(); _card = null; }
            base.Dispose(disposing);
        }
    }

    // Fixed-order 4-fixture built-in benchmark modeled on Caldera/Basalt serve/web/bench.js.
    internal sealed class BenchDialog : Form
    {
        private readonly string _host, _model, _gpu;
        private readonly int _port;
        private readonly Label[] _vals = new Label[4];
        private readonly Label _lblStatus;
        private readonly ConsoleBtn _btnRun, _btnClose;
        private readonly System.Windows.Forms.Timer _tick;
        private volatile bool _cancelled;
        private bool _running;
        private int _activeIdx = -1;
        private readonly Stopwatch _rowSw = new Stopwatch();

        public BenchCardResult LastResult { get; private set; }

        private static readonly string[] Ids = { "conv", "struct", "prose", "prefill" };
        private static readonly string[] Labels = { "Conversation", "Structured JSON", "Prose", "Prefill (16K)" };

        public BenchDialog(string host, int port, string model, string gpu)
        {
            _host = host; _port = port; _model = model; _gpu = gpu;
            Text = "NoTensorStrata Built-in Benchmark";
            ClientSize = new Size(520, 336);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Color.FromArgb(0x0A, 0x0B, 0x0B);
            ForeColor = Color.FromArgb(0xF0, 0xF1, 0xED);

            var title = new Label
            {
                Text = "4-Fixture RDNA2 Benchmark",
                Location = new Point(22, 18),
                Size = new Size(476, 28),
                Font = Fonts.UIBold(15f),
                ForeColor = ForeColor
            };
            var sub = new Label
            {
                Text = string.Format("{0}  ·  {1}", _model, _gpu),
                Location = new Point(22, 46),
                Size = new Size(476, 20),
                Font = Fonts.MonoFont(10f),
                ForeColor = Color.FromArgb(0x67, 0x6E, 0x6B)
            };
            Controls.Add(title);
            Controls.Add(sub);

            for (int i = 0; i < 4; i++)
            {
                int y = 84 + i * 42;
                var rowBg = new Panel { Location = new Point(22, y), Size = new Size(476, 36), BackColor = Color.FromArgb(0x11, 0x13, 0x13) };
                var lbl = new Label { Text = Labels[i], Location = new Point(14, 0), Size = new Size(220, 36), Font = Fonts.UI(11.5f, FontStyle.Regular), ForeColor = Color.FromArgb(0x9D, 0xA3, 0xA0), TextAlign = ContentAlignment.MiddleLeft };
                _vals[i] = new Label { Text = "pending", Location = new Point(240, 0), Size = new Size(222, 36), Font = Fonts.MonoFont(11.5f), ForeColor = Color.FromArgb(0x67, 0x6E, 0x6B), TextAlign = ContentAlignment.MiddleRight };
                rowBg.Controls.Add(lbl);
                rowBg.Controls.Add(_vals[i]);
                Controls.Add(rowBg);
            }

            _lblStatus = new Label
            {
                Text = "Runs conv → struct → prose → prefill (16K) against the live server.",
                Location = new Point(22, 260),
                Size = new Size(476, 22),
                Font = Fonts.UI(10f, FontStyle.Regular),
                ForeColor = Color.FromArgb(0x67, 0x6E, 0x6B)
            };
            Controls.Add(_lblStatus);

            _btnClose = new ConsoleBtn { Text = "Close", Bounds = new Rectangle(418, 290, 80, 30) };
            _btnClose.Click += delegate { if (_running) _cancelled = true; else Close(); };
            _btnRun = new ConsoleBtn { Text = "Run Benchmark", AccentOutline = true, Bounds = new Rectangle(276, 290, 132, 30) };
            _btnRun.Click += delegate { StartRun(); };
            Controls.Add(_btnClose);
            Controls.Add(_btnRun);

            _tick = new System.Windows.Forms.Timer { Interval = 150 };
            _tick.Tick += delegate
            {
                if (_running && _activeIdx >= 0 && _activeIdx < 4)
                    _vals[_activeIdx].Text = string.Format(CultureInfo.InvariantCulture, "{0:0.0} s", _rowSw.Elapsed.TotalSeconds);
            };
        }

        private static string BuildFiller(int chars)
        {
            uint a = 20260910u;
            string[] syl = { "ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net", "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11" };
            string[] words = { "service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon", "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access", "message", "registry", "channel" };
            var sb = new StringBuilder(chars + 64);
            while (sb.Length < chars)
            {
                int n = 3 + (int)(NextRnd(ref a) % 3);
                for (int i = 0; i < n; i++) sb.Append(syl[NextRnd(ref a) % syl.Length]);
                int port = 1 + (int)(NextRnd(ref a) % 65535);
                string proto = (NextRnd(ref a) & 1) == 0 ? "tcp" : "udp";
                sb.Append("\t\t").Append(port).Append('/').Append(proto).Append("\t\t# ").Append(words[NextRnd(ref a) % words.Length]);
                if ((NextRnd(ref a) & 1) == 0) sb.Append(' ').Append(words[NextRnd(ref a) % words.Length]);
                sb.Append('\n');
            }
            return sb.ToString(0, Math.Min(chars, sb.Length));
        }

        private static uint NextRnd(ref uint a)
        {
            unchecked
            {
                a += 0x6D2B79F5u;
                uint t = (a ^ (a >> 15)) * (1u | a);
                t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
                return t ^ (t >> 14);
            }
        }

        private void StartRun()
        {
            if (_running) return;
            _running = true;
            _cancelled = false;
            _btnRun.Enabled = false;
            _btnClose.Text = "Cancel";
            for (int i = 0; i < 4; i++) { _vals[i].Text = "pending"; _vals[i].ForeColor = Color.FromArgb(0x67, 0x6E, 0x6B); }
            _tick.Start();

            Task.Run(delegate
            {
                var result = new BenchCardResult();
                var js = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };
                string url = string.Format("http://{0}:{1}/v1/chat/completions", _host, _port);
                string nonce = DateTime.UtcNow.Ticks.ToString();

                try
                {
                    for (int i = 0; i < 4; i++)
                    {
                        if (_cancelled) break;
                        int idx = i;
                        string id = Ids[i];
                        string prompt; int maxTok; double temp;
                        if (id == "conv") { prompt = "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words."; maxTok = 1200; temp = 0.6; }
                        else if (id == "struct") { prompt = "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ]."; maxTok = 8192; temp = 0.0; }
                        else if (id == "prose") { prompt = "Write an essay on the Odyssey."; maxTok = 1200; temp = 0.6; }
                        else { prompt = "Document " + nonce + ":\n" + BuildFiller(32700) + "\n\nIn one sentence, what is this document?"; maxTok = 32; temp = 0.0; }

                        Invoke(new Action(delegate
                        {
                            _activeIdx = idx;
                            _rowSw.Restart();
                            _vals[idx].ForeColor = Color.FromArgb(0xEB, 0x6B, 0x34);
                            _lblStatus.Text = "Running " + Labels[idx] + "…";
                        }));

                        var body = new Dictionary<string, object>
                        {
                            { "model", _model },
                            { "messages", new[] { new Dictionary<string, object> { { "role", "user" }, { "content", prompt } } } },
                            { "max_tokens", maxTok },
                            { "temperature", temp },
                            { "chat_template_kwargs", new Dictionary<string, object> { { "enable_thinking", false } } }
                        };
                        byte[] payload = Encoding.UTF8.GetBytes(js.Serialize(body));
                        var req = (HttpWebRequest)WebRequest.Create(url);
                        req.Method = "POST";
                        req.ContentType = "application/json";
                        req.Timeout = 300000;
                        req.ReadWriteTimeout = 300000;
                        var sw = Stopwatch.StartNew();
                        using (var rs = req.GetRequestStream()) rs.Write(payload, 0, payload.Length);
                        string respJson;
                        using (var resp = (HttpWebResponse)req.GetResponse())
                        using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                            respJson = sr.ReadToEnd();
                        sw.Stop();

                        var root = js.DeserializeObject(respJson) as Dictionary<string, object>;
                        var tim = root != null && root.ContainsKey("timings") ? root["timings"] as Dictionary<string, object> : null;
                        var usg = root != null && root.ContainsKey("usage") ? root["usage"] as Dictionary<string, object> : null;
                        double tps = 0, accPct = -1, accLen = -1; int toks = 0;
                        if (id == "prefill")
                        {
                            if (tim != null && tim.ContainsKey("prompt_per_second") && tim["prompt_per_second"] != null) tps = Convert.ToDouble(tim["prompt_per_second"], CultureInfo.InvariantCulture);
                            if (tim != null && tim.ContainsKey("prompt_n") && tim["prompt_n"] != null) toks = Convert.ToInt32(tim["prompt_n"]);
                            else if (usg != null && usg.ContainsKey("prompt_tokens") && usg["prompt_tokens"] != null) toks = Convert.ToInt32(usg["prompt_tokens"]);
                            if (tps <= 0 && toks > 0 && sw.Elapsed.TotalSeconds > 0) tps = toks / sw.Elapsed.TotalSeconds;
                        }
                        else
                        {
                            if (tim != null && tim.ContainsKey("predicted_per_second") && tim["predicted_per_second"] != null) tps = Convert.ToDouble(tim["predicted_per_second"], CultureInfo.InvariantCulture);
                            if (tim != null && tim.ContainsKey("predicted_n") && tim["predicted_n"] != null) toks = Convert.ToInt32(tim["predicted_n"]);
                            else if (usg != null && usg.ContainsKey("completion_tokens") && usg["completion_tokens"] != null) toks = Convert.ToInt32(usg["completion_tokens"]);
                            if (tps <= 0 && toks > 0 && sw.Elapsed.TotalSeconds > 0) tps = toks / sw.Elapsed.TotalSeconds;
                            if (tim != null && tim.ContainsKey("draft_n") && tim["draft_n"] != null && tim.ContainsKey("draft_n_accepted") && tim["draft_n_accepted"] != null)
                            {
                                double dn = Convert.ToDouble(tim["draft_n"], CultureInfo.InvariantCulture);
                                double da = Convert.ToDouble(tim["draft_n_accepted"], CultureInfo.InvariantCulture);
                                if (dn > 0 && toks > da) { accPct = 100.0 * da / dn; accLen = toks / (toks - da); }
                            }
                        }

                        var rr = new BenchRowResult { Id = id, Label = Labels[i], Tps = tps, Tokens = toks, AcceptPct = accPct, AcceptLen = accLen };
                        result.Rows.Add(rr);
                        string disp = (id == "prefill" ? Math.Round(tps).ToString("N0", CultureInfo.InvariantCulture) : tps.ToString("0.0", CultureInfo.InvariantCulture)) + " tok/s";
                        Invoke(new Action(delegate
                        {
                            _vals[idx].Text = disp;
                            _vals[idx].ForeColor = Basalt.Mint;
                        }));
                    }

                    if (!_cancelled && result.Rows.Count == 4)
                    {
                        LastResult = result;
                        Invoke(new Action(delegate { _tick.Stop(); _running = false; _lblStatus.Text = "Done! Opening share card…"; Close(); }));
                    }
                    else
                    {
                        Invoke(new Action(delegate { _tick.Stop(); _running = false; _btnRun.Enabled = true; _btnClose.Text = "Close"; _lblStatus.Text = _cancelled ? "Cancelled." : "Incomplete."; }));
                    }
                }
                catch (Exception ex)
                {
                    if (!IsDisposed)
                        Invoke(new Action(delegate { _tick.Stop(); _running = false; _btnRun.Enabled = true; _btnClose.Text = "Close"; _lblStatus.Text = "Error: " + ex.Message; }));
                }
            });
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _tick != null) _tick.Dispose();
            base.Dispose(disposing);
        }
    }
}
