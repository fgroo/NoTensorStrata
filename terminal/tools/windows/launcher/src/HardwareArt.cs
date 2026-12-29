using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Clean industrial hardware renderer (pure GDI+, zero external deps).
    // Restrained dark anodized surfaces with crisp orthogonal trace lines, flat directional
    // chevrons, and sliding dash pulses (no glowing circles or endpoint rings).
    internal static class HardwareArt
    {
        public static readonly Color BgObsidian = Color.FromArgb(0x0b, 0x0c, 0x0e);
        public static readonly Color TraceBlue = Color.FromArgb(0x5b, 0x95, 0xff);
        public static readonly Color TraceCyan = Color.FromArgb(0x36, 0xd9, 0xef);
        public static readonly Color TraceAmber = Color.FromArgb(0xf5, 0xb7, 0x26);
        public static readonly Color TraceCopper = Color.FromArgb(0xc9, 0x82, 0x4b);
        public static readonly Color TraceGreen = Color.FromArgb(0x59, 0xd6, 0x88);
        public static readonly Color TraceSteel = Color.FromArgb(0x8a, 0x96, 0xa8);

        private static readonly Color MetalRim = Color.FromArgb(0x3a, 0x40, 0x49);
        private static readonly Color MetalRimActive = Color.FromArgb(0x52, 0x5a, 0x67);
        private static readonly Color Specular = Color.FromArgb(26, 0xff, 0xff, 0xff);

        public static void DrawBlueprintStage(Graphics g, RectangleF r, bool laptop, bool active, float pulse)
        {
            using (GraphicsPath clip = Ink.RoundRect(r, 7f))
            {
                Region prev = g.Clip;
                g.SetClip(clip, CombineMode.Intersect);

                using (var bg = new LinearGradientBrush(r, Color.FromArgb(0x10, 0x11, 0x14), Color.FromArgb(0x0b, 0x0c, 0x0e), 90f))
                    g.FillRectangle(bg, r);

                // Quiet architectural dot matrix
                int step = 22;
                using (var dotB = new SolidBrush(Color.FromArgb(12, 0xe8, 0xea, 0xef)))
                {
                    for (float x = r.Left + step; x < r.Right; x += step)
                        for (float y = r.Top + step; y < r.Bottom; y += step)
                            g.FillRectangle(dotB, x, y, 1f, 1f);
                }

                // Subtle top specular hairline
                using (var hi = new Pen(Color.FromArgb(14, 0xff, 0xff, 0xff), 1f))
                    g.DrawLine(hi, r.X + 7f, r.Y + 1f, r.Right - 7f, r.Y + 1f);

                g.Clip = prev;
                using (var border = new Pen(Theme.LineSoft, 1f))
                    g.DrawPath(border, clip);
            }
        }

        // Subtle ATX motherboard outline
        public static void DrawDesktopBoardOutline(Graphics g, RectangleF b, bool active)
        {
            using (var bp = Ink.RoundRect(b, 6f))
            {
                using (var fill = new SolidBrush(Color.FromArgb(0x12, 0x14, 0x18))) g.FillPath(fill, bp);
                using (var pen = new Pen(Color.FromArgb(active ? 50 : 34, 0x90, 0x9a, 0xa8), 1f)) g.DrawPath(pen, bp);
            }
            // Quiet corner standoff marks
            DrawScrew(g, b.X + 10f, b.Y + 10f);
            DrawScrew(g, b.Right - 10f, b.Y + 10f);
            DrawScrew(g, b.X + 10f, b.Bottom - 10f);
            DrawScrew(g, b.Right - 10f, b.Bottom - 10f);
        }

        // Compact matte laptop logic board silhouette (no fans, no long heatpipes)
        public static void DrawLaptopBoardOutline(Graphics g, RectangleF b, bool active)
        {
            using (var bp = Ink.RoundRect(b, 8f))
            {
                using (var fill = new SolidBrush(Color.FromArgb(0x13, 0x12, 0x14))) g.FillPath(fill, bp);
                using (var pen = new Pen(Ink.Alpha(TraceCopper, active ? 62 : 40), 1f)) g.DrawPath(pen, bp);
            }
            DrawScrew(g, b.X + 10f, b.Y + 10f);
            DrawScrew(g, b.Right - 10f, b.Y + 10f);
            DrawScrew(g, b.X + 10f, b.Bottom - 10f);
            DrawScrew(g, b.Right - 10f, b.Bottom - 10f);
        }

        private static void DrawScrew(Graphics g, float x, float y)
        {
            using (var p = new Pen(Color.FromArgb(55, 0x9a, 0x96, 0x8e), 1f))
                g.DrawRectangle(p, x - 2f, y - 2f, 4f, 4f);
        }

        // Orthogonal signal bus with clean flat dashes & small arrowheads — ZERO circles or orbs.
        public static void DrawSignalBus(Graphics g, PointF[] pts, Color color, bool active, float phase, bool bidirectional)
        {
            if (pts == null || pts.Length < 2) return;

            // Base crisp track
            using (var basePen = new Pen(Ink.Alpha(color, active ? 95 : 58), 1.4f) { LineJoin = LineJoin.Round, StartCap = LineCap.Flat, EndCap = LineCap.Flat })
            {
                if (!active)
                {
                    basePen.DashStyle = DashStyle.Custom;
                    basePen.DashPattern = new[] { 4f, 3f };
                }
                g.DrawLines(basePen, pts);
            }

            // Flat square solder pad ticks at both ends (no circles!)
            DrawPadTick(g, pts[0], color, active);
            DrawPadTick(g, pts[pts.Length - 1], color, active);

            // Animated slim linear dash pulses sliding cleanly along the wire when active
            if (active)
            {
                float total = PolylineLength(pts);
                if (total > 12f)
                {
                    float segLen = Math.Min(18f, total * 0.28f);
                    DrawLinearPulse(g, pts, total, (phase % 1f), segLen, color);
                    if (bidirectional)
                        DrawLinearPulse(g, pts, total, 1f - ((phase + 0.5f) % 1f), segLen, color);
                }
            }

            // Crisp small directional chevron(s)
            if (bidirectional)
            {
                DrawChevronAt(g, pts, 0.28f, true, color, active);
                DrawChevronAt(g, pts, 0.72f, false, color, active);
            }
            else
            {
                DrawChevronAt(g, pts, 0.92f, true, color, active);
            }
        }

        private static void DrawPadTick(Graphics g, PointF p, Color c, bool active)
        {
            using (var b = new SolidBrush(Ink.Alpha(c, active ? 185 : 95)))
                g.FillRectangle(b, p.X - 2f, p.Y - 2f, 4f, 4f);
        }

        private static void DrawLinearPulse(Graphics g, PointF[] pts, float total, float frac, float segLen, Color color)
        {
            float dEnd = frac * total;
            float dStart = Math.Max(0f, dEnd - segLen);
            if (dEnd - dStart < 2f) return;

            PointF p0 = EvalAtDist(pts, dStart);
            PointF p1 = EvalAtDist(pts, dEnd);
            using (var pen = new Pen(Ink.Blend(color, Color.White, 0.35f), 2.1f) { StartCap = LineCap.Flat, EndCap = LineCap.Flat, LineJoin = LineJoin.Round })
            {
                if (Math.Abs(p0.X - p1.X) < 0.5f || Math.Abs(p0.Y - p1.Y) < 0.5f)
                {
                    g.DrawLine(pen, p0, p1);
                }
                else
                {
                    // Multi-segment pulse across corners
                    var sub = SlicePolyline(pts, dStart, dEnd);
                    if (sub.Length >= 2) g.DrawLines(pen, sub);
                }
            }
        }

        private static void DrawChevronAt(Graphics g, PointF[] pts, float t, bool forward, Color color, bool active)
        {
            float total = PolylineLength(pts);
            if (total < 10f) return;
            float d = Math.Max(3f, Math.Min(total - 3f, t * total));
            PointF tip = EvalAtDist(pts, d);
            PointF prev = EvalAtDist(pts, forward ? Math.Max(0f, d - 3f) : Math.Min(total, d + 3f));
            float dx = tip.X - prev.X, dy = tip.Y - prev.Y;
            float len = (float)Math.Sqrt(dx * dx + dy * dy);
            if (len < 0.01f) return;
            dx /= len; dy /= len;
            float nx = -dy, ny = dx;
            float size = 3.8f;
            PointF a = new PointF(tip.X - dx * size + nx * size * 0.72f, tip.Y - dy * size + ny * size * 0.72f);
            PointF b = new PointF(tip.X - dx * size - nx * size * 0.72f, tip.Y - dy * size - ny * size * 0.72f);
            using (var pen = new Pen(Ink.Alpha(color, active ? 225 : 130), 1.4f) { StartCap = LineCap.Flat, EndCap = LineCap.Flat, LineJoin = LineJoin.Miter })
                g.DrawLines(pen, new[] { a, tip, b });
        }

        private static float PolylineLength(PointF[] pts)
        {
            float total = 0f;
            for (int i = 0; i < pts.Length - 1; i++)
            {
                float dx = pts[i + 1].X - pts[i].X, dy = pts[i + 1].Y - pts[i].Y;
                total += (float)Math.Sqrt(dx * dx + dy * dy);
            }
            return total;
        }

        private static PointF EvalAtDist(PointF[] pts, float dist)
        {
            float acc = 0f;
            for (int i = 0; i < pts.Length - 1; i++)
            {
                float dx = pts[i + 1].X - pts[i].X, dy = pts[i + 1].Y - pts[i].Y;
                float seg = (float)Math.Sqrt(dx * dx + dy * dy);
                if (acc + seg >= dist || i == pts.Length - 2)
                {
                    float f = seg > 0.01f ? Math.Max(0f, Math.Min(1f, (dist - acc) / seg)) : 0f;
                    return new PointF(pts[i].X + dx * f, pts[i].Y + dy * f);
                }
                acc += seg;
            }
            return pts[pts.Length - 1];
        }

        private static PointF[] SlicePolyline(PointF[] pts, float d0, float d1)
        {
            var list = new System.Collections.Generic.List<PointF>();
            list.Add(EvalAtDist(pts, d0));
            float acc = 0f;
            for (int i = 0; i < pts.Length - 1; i++)
            {
                float dx = pts[i + 1].X - pts[i].X, dy = pts[i + 1].Y - pts[i].Y;
                float seg = (float)Math.Sqrt(dx * dx + dy * dy);
                acc += seg;
                if (acc > d0 && acc < d1) list.Add(pts[i + 1]);
            }
            list.Add(EvalAtDist(pts, d1));
            return list.ToArray();
        }

        // ── M.2 NVMe SSD Blade ───────────────────────────────────────────────────────────────
        public static void DrawNvmeBlade(Graphics g, RectangleF r, bool active, float pulse)
        {
            using (var sh = Ink.RoundRect(new RectangleF(r.X + 2f, r.Y + 3f, r.Width, r.Height), 4f))
            using (var sb = new SolidBrush(Color.FromArgb(115, 0, 0, 0))) g.FillPath(sb, sh);

            using (var body = Ink.RoundRect(r, 4f))
            {
                using (var gb = new LinearGradientBrush(r, Color.FromArgb(0x2a, 0x2f, 0x38), Color.FromArgb(0x16, 0x19, 0x1e), 90f))
                    g.FillPath(gb, body);
                using (var hi = new Pen(Specular, 1f))
                    g.DrawLine(hi, r.X + 4f, r.Y + 1f, r.Right - 4f, r.Y + 1f);
                using (var bp = new Pen(active ? MetalRimActive : MetalRim, 1f))
                    g.DrawPath(bp, body);
            }

            // Gold M-key fingers on left edge
            using (var gold = new SolidBrush(Color.FromArgb(0xc9, 0x9f, 0x4b)))
            {
                int n = Math.Max(4, (int)(r.Height / 6.5f));
                float dy = (r.Height - 8f) / n;
                for (int i = 0; i < n; i++)
                {
                    if (i == n / 2) continue;
                    g.FillRectangle(gold, r.X - 2.5f, r.Y + 4f + i * dy, 4f, 2.2f);
                }
            }

            // Minimal machined ribs
            using (var rib = new Pen(Color.FromArgb(28, 0xff, 0xff, 0xff), 1f))
            {
                float y1 = r.Y + r.Height * 0.36f, y2 = r.Y + r.Height * 0.64f;
                g.DrawLine(rib, r.X + 9f, y1, r.Right - 13f, y1);
                g.DrawLine(rib, r.X + 9f, y2, r.Right - 13f, y2);
            }

            // Right-edge activity LED bar
            float a = active ? (155f + 90f * (float)Math.Abs(Math.Sin(pulse * Math.PI * 3.0))) : 80f;
            using (var led = new SolidBrush(Ink.Alpha(TraceBlue, (int)a)))
                g.FillRectangle(led, r.Right - 7f, r.Y + 6f, 2.4f, Math.Max(6f, r.Height - 12f));
        }

        // ── Desktop Vertical DDR DIMMs ───────────────────────────────────────────────────────
        public static void DrawDesktopDimms(Graphics g, RectangleF r, bool active, float pulse)
        {
            float gap = Math.Max(6f, r.Width * 0.14f);
            float stickW = (r.Width - gap) / 2f;
            for (int s = 0; s < 2; s++)
            {
                RectangleF sr = new RectangleF(r.X + s * (stickW + gap), r.Y, stickW, r.Height);
                using (var sh = Ink.RoundRect(new RectangleF(sr.X + 2f, sr.Y + 3f, sr.Width, sr.Height), 2.5f))
                using (var sb = new SolidBrush(Color.FromArgb(115, 0, 0, 0))) g.FillPath(sb, sh);

                using (var latch = new SolidBrush(Color.FromArgb(0x2c, 0x31, 0x38)))
                {
                    g.FillRectangle(latch, sr.X - 1.5f, sr.Y - 4f, sr.Width + 3f, 4f);
                    g.FillRectangle(latch, sr.X - 1.5f, sr.Bottom, sr.Width + 3f, 4f);
                }

                using (var body = Ink.RoundRect(sr, 2.5f))
                {
                    using (var gb = new LinearGradientBrush(sr, Color.FromArgb(0x2a, 0x30, 0x39), Color.FromArgb(0x16, 0x19, 0x1e), 0f))
                        g.FillPath(gb, body);
                    using (var bp = new Pen(active ? MetalRimActive : MetalRim, 1f))
                        g.DrawPath(bp, body);
                }

                float a = active ? (155f + 85f * (float)Math.Sin((pulse + s * 0.4f) * Math.PI * 2f)) : 70f;
                float lx = sr.X + sr.Width * 0.5f - 1.4f;
                using (var bar = new SolidBrush(Ink.Alpha(TraceCyan, (int)a)))
                    g.FillRectangle(bar, lx, sr.Y + 7f, 2.8f, sr.Height - 14f);
            }
        }

        // ── Laptop Horizontal Stacked SO-DIMMs ───────────────────────────────────────────────
        public static void DrawLaptopSodimms(Graphics g, RectangleF r, bool active, float pulse)
        {
            float gap = 5f;
            float stickH = (r.Height - gap) / 2f;
            for (int s = 0; s < 2; s++)
            {
                RectangleF sr = new RectangleF(r.X, r.Y + s * (stickH + gap), r.Width, stickH);
                using (var sh = Ink.RoundRect(new RectangleF(sr.X + 1.5f, sr.Y + 2.5f, sr.Width, sr.Height), 2.5f))
                using (var sb = new SolidBrush(Color.FromArgb(105, 0, 0, 0))) g.FillPath(sb, sh);

                using (var clip = new SolidBrush(Color.FromArgb(0x6c, 0x72, 0x7a)))
                {
                    g.FillRectangle(clip, sr.X - 3f, sr.Y + 2f, 3f, sr.Height - 4f);
                    g.FillRectangle(clip, sr.Right, sr.Y + 2f, 3f, sr.Height - 4f);
                }

                using (var body = Ink.RoundRect(sr, 2.5f))
                {
                    using (var gb = new LinearGradientBrush(sr, Color.FromArgb(0x22, 0x2a, 0x28), Color.FromArgb(0x13, 0x17, 0x16), 90f))
                        g.FillPath(gb, body);
                    using (var bp = new Pen(active ? MetalRimActive : MetalRim, 1f))
                        g.DrawPath(bp, body);
                }

                int chips = 4;
                float cg = 4f, pad = 6f;
                float cw = (sr.Width - pad * 2f - cg * (chips - 1)) / chips;
                float ch = Math.Max(6f, sr.Height - 8f);
                using (var ic = new SolidBrush(Color.FromArgb(0x0d, 0x0f, 0x12)))
                using (var icBorder = new Pen(Color.FromArgb(38, 0xff, 0xff, 0xff), 0.7f))
                {
                    for (int i = 0; i < chips; i++)
                    {
                        float cx = sr.X + pad + i * (cw + cg);
                        g.FillRectangle(ic, cx, sr.Y + 3.5f, cw, ch);
                        g.DrawRectangle(icBorder, cx, sr.Y + 3.5f, cw, ch);
                    }
                }

                float a = active ? (150f + 85f * (float)Math.Sin((pulse + s * 0.35f) * Math.PI * 2f)) : 65f;
                using (var bar = new SolidBrush(Ink.Alpha(TraceCyan, (int)a)))
                    g.FillRectangle(bar, sr.X + 5f, sr.Y + 0.5f, sr.Width - 10f, 1.8f);
            }
        }

        // ── Desktop Socketed CPU (IHS + Retention Frame + Real Part Name) ──────────────────
        public static void DrawDesktopCpu(Graphics g, RectangleF r, string partName, bool active, float pulse)
        {
            using (var sh = Ink.RoundRect(new RectangleF(r.X + 2f, r.Y + 3f, r.Width, r.Height), 5f))
            using (var sb = new SolidBrush(Color.FromArgb(120, 0, 0, 0))) g.FillPath(sb, sh);

            // Retention frame
            using (var frame = Ink.RoundRect(new RectangleF(r.X - 3f, r.Y - 3f, r.Width + 6f, r.Height + 6f), 4f))
            {
                using (var fb = new SolidBrush(Color.FromArgb(0x1b, 0x1f, 0x25))) g.FillPath(fb, frame);
                using (var fp = new Pen(Color.FromArgb(72, 0x8a, 0x94, 0xa2), 1f)) g.DrawPath(fp, frame);
            }
            using (var arm = new Pen(Color.FromArgb(135, 0xa8, 0xb2, 0xc0), 1.5f) { StartCap = LineCap.Flat, EndCap = LineCap.Flat })
                g.DrawLine(arm, r.Right + 5f, r.Y + 3f, r.Right + 5f, r.Bottom - 3f);

            // Substrate + brushed nickel IHS
            using (var sub = Ink.RoundRect(r, 3f))
            {
                using (var sb = new SolidBrush(Color.FromArgb(0x19, 0x24, 0x20))) g.FillPath(sb, sub);
                using (var sp = new Pen(active ? MetalRimActive : MetalRim, 1f)) g.DrawPath(sp, sub);
            }
            RectangleF ihs = new RectangleF(r.X + 6f, r.Y + 6f, r.Width - 12f, r.Height - 12f);
            using (var ip = Ink.RoundRect(ihs, 3f))
            {
                using (var ib = new LinearGradientBrush(ihs, Color.FromArgb(0x4a, 0x50, 0x5a), Color.FromArgb(0x28, 0x2d, 0x34), 135f))
                    g.FillPath(ib, ip);
                using (var hi = new Pen(Color.FromArgb(46, 0xff, 0xff, 0xff), 1f))
                    g.DrawLine(hi, ihs.X + 3f, ihs.Y + 1f, ihs.Right - 3f, ihs.Y + 1f);
                using (var ipen = new Pen(active ? Color.FromArgb(140, 0x9a, 0xc8, 0xdd) : Color.FromArgb(90, 0x90, 0x98, 0xa4), 1f))
                    g.DrawPath(ipen, ip);
            }

            using (var tri = new SolidBrush(Color.FromArgb(0xc9, 0x9f, 0x4b)))
                g.FillPolygon(tri, new[] { new PointF(r.X + 2f, r.Bottom - 2f), new PointF(r.X + 7f, r.Bottom - 2f), new PointF(r.X + 2f, r.Bottom - 7f) });

            DrawCenteredPartText(g, ihs, "CPU", partName, Color.FromArgb(0xec, 0xf1, 0xf6), active);
        }

        // ── Desktop Compact PCIe GPU Card (2-fan balanced card + Gold Fingers + Part Name) ───
        public static void DrawDesktopGpuCard(Graphics g, RectangleF r, string partName, bool active, float fanAngle, float pulse)
        {
            using (var sh = Ink.RoundRect(new RectangleF(r.X + 2f, r.Y + 4f, r.Width, r.Height), 5f))
            using (var sb = new SolidBrush(Color.FromArgb(135, 0, 0, 0))) g.FillPath(sb, sh);

            // 8-pin power header
            RectangleF pwr = new RectangleF(r.Right - 24f, r.Y - 4f, 14f, 5f);
            using (var pb = new SolidBrush(Color.FromArgb(0x25, 0x28, 0x2e))) g.FillRectangle(pb, pwr);
            using (var pp = new Pen(active ? Ink.Alpha(TraceAmber, 160) : MetalRim, 0.9f)) g.DrawRectangle(pp, pwr.X, pwr.Y, pwr.Width, pwr.Height);

            // Gold PCIe x16 edge connector fingers
            float pcieX = r.X + 12f, pcieW = Math.Min(r.Width * 0.58f, r.Width - 26f);
            using (var slot = new SolidBrush(Color.FromArgb(0x11, 0x13, 0x16)))
                g.FillRectangle(slot, pcieX - 2f, r.Bottom, pcieW + 4f, 4.5f);
            using (var gold = new SolidBrush(Color.FromArgb(0xc9, 0x9f, 0x4b)))
            {
                for (float x = pcieX; x < pcieX + pcieW - 2f; x += 4f)
                {
                    if (Math.Abs(x - (pcieX + 18f)) < 2.2f) continue;
                    g.FillRectangle(gold, x, r.Bottom + 0.5f, 2.2f, 3.2f);
                }
            }

            // Left I/O bracket
            using (var br = new SolidBrush(Color.FromArgb(0x3a, 0x40, 0x4a)))
                g.FillRectangle(br, r.X - 3.5f, r.Y - 2f, 3.5f, r.Height + 9f);

            // Machined card body
            using (var body = Ink.RoundRect(r, 5f))
            {
                using (var gb = new LinearGradientBrush(r, Color.FromArgb(0x28, 0x2c, 0x34), Color.FromArgb(0x14, 0x16, 0x1b), 90f))
                    g.FillPath(gb, body);
                using (var hi = new Pen(Specular, 1f))
                    g.DrawLine(hi, r.X + 5f, r.Y + 1f, r.Right - 5f, r.Y + 1f);
                using (var bp = new Pen(active ? MetalRimActive : MetalRim, 1.15f))
                    g.DrawPath(bp, body);
            }

            // Signature amber top accent strip
            float la = active ? (185f + 65f * (float)Math.Sin(pulse * Math.PI * 2f)) : 85f;
            using (var lb = new SolidBrush(Ink.Alpha(TraceAmber, (int)la)))
                g.FillRectangle(lb, r.X + 12f, r.Y + 3.5f, r.Width - 24f, 2f);

            // Two crisp subtle axial fans on the left + clean nameplate panel on the right
            float fanR = Math.Min((r.Height - 16f) * 0.48f, r.Width * 0.145f);
            float fcy = r.Y + 10f + (r.Height - 14f) * 0.5f;
            float f1x = r.X + 14f + fanR;
            float f2x = f1x + fanR * 2f + 10f;
            DrawSubtleFan(g, f1x, fcy, fanR, fanAngle, TraceAmber, active);
            DrawSubtleFan(g, f2x, fcy, fanR, fanAngle + 28f, TraceAmber, active);

            // Right nameplate badge displaying the exact GPU part name
            RectangleF plate = new RectangleF(f2x + fanR + 10f, r.Y + 10f, r.Right - (f2x + fanR + 18f), r.Height - 14f);
            if (plate.Width > 36f)
                DrawCenteredPartText(g, plate, "PCIe GPU", partName, active ? Theme.Text : Theme.Muted, active);
        }

        // ── Laptop Soldered BGA Chip (APU/CPU or GDDR6-ringed dGPU) ──────────────────────────
        public static void DrawLaptopBgaChip(Graphics g, RectangleF r, string roleLabel, string partName, bool isGpu, bool active, float pulse)
        {
            Color accent = isGpu ? TraceAmber : TraceCyan;
            using (var sh = Ink.RoundRect(new RectangleF(r.X + 2f, r.Y + 3f, r.Width, r.Height), 4f))
            using (var sb = new SolidBrush(Color.FromArgb(125, 0, 0, 0))) g.FillPath(sb, sh);

            using (var pkg = Ink.RoundRect(r, 4f))
            {
                using (var gb = new LinearGradientBrush(r, Color.FromArgb(0x23, 0x28, 0x26), Color.FromArgb(0x13, 0x17, 0x16), 135f))
                    g.FillPath(gb, pkg);
                using (var hi = new Pen(Specular, 1f))
                    g.DrawLine(hi, r.X + 4f, r.Y + 1f, r.Right - 4f, r.Y + 1f);
                using (var bp = new Pen(active ? MetalRimActive : MetalRim, 1.1f))
                    g.DrawPath(bp, pkg);
            }

            if (isGpu)
            {
                // Tiny GDDR6 memory packages lining left & right flanks
                float mw = Math.Max(5f, Math.Min(9f, r.Width * 0.055f));
                float mh = Math.Max(8f, (r.Height - 20f) / 3.4f);
                using (var vram = new SolidBrush(Color.FromArgb(0x0f, 0x11, 0x15)))
                using (var vp = new Pen(Color.FromArgb(active ? 105 : 55, 0xd8, 0xa8, 0x58), 0.7f))
                {
                    for (int i = 0; i < 3; i++)
                    {
                        float vy = r.Y + 7f + i * ((r.Height - 14f - mh) / 2f);
                        g.FillRectangle(vram, r.X + 5f, vy, mw, mh);
                        g.DrawRectangle(vp, r.X + 5f, vy, mw, mh);
                        g.FillRectangle(vram, r.Right - 5f - mw, vy, mw, mh);
                        g.DrawRectangle(vp, r.Right - 5f - mw, vy, mw, mh);
                    }
                }
            }

            float padX = isGpu ? 18f : 10f;
            float padY = 8f;
            RectangleF die = new RectangleF(r.X + padX, r.Y + padY, r.Width - padX * 2f, r.Height - padY * 2f);
            using (var dp = Ink.RoundRect(die, 2.5f))
            {
                Color d0 = isGpu ? Color.FromArgb(0x28, 0x21, 0x17) : Color.FromArgb(0x16, 0x22, 0x2a);
                Color d1 = isGpu ? Color.FromArgb(0x15, 0x18, 0x1f) : Color.FromArgb(0x1e, 0x2b, 0x35);
                using (var db = new LinearGradientBrush(die, d0, d1, 135f)) g.FillPath(db, dp);
                float a = active ? (150f + 70f * (float)Math.Abs(Math.Sin(pulse * Math.PI * 2f))) : 85f;
                using (var dpPen = new Pen(Ink.Alpha(accent, (int)a), 1f)) g.DrawPath(dpPen, dp);
            }

            DrawCenteredPartText(g, die, roleLabel, partName, active ? Theme.Text : Theme.Muted, active);
        }

        private static void DrawCenteredPartText(Graphics g, RectangleF r, string kic, string name, Color mainColor, bool active)
        {
            string top = string.IsNullOrEmpty(kic) ? "" : kic.ToUpperInvariant();
            string bot = string.IsNullOrEmpty(name) ? "" : name;
            bool compact = r.Height < 38f;
            if (compact)
            {
                TextRenderer.DrawText(g, bot.Length > 0 ? bot : top, Fonts.UISemi(9.5f),
                    Rectangle.Round(r), mainColor,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                return;
            }
            int midY = (int)(r.Y + r.Height * 0.43f);
            TextRenderer.DrawText(g, top, Fonts.UISemi(7.5f),
                new Rectangle((int)r.X + 2, (int)r.Y + 4, (int)r.Width - 4, midY - (int)r.Y - 2),
                Theme.Faint,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.Bottom | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            TextRenderer.DrawText(g, bot, Fonts.UISemi(10f),
                new Rectangle((int)r.X + 2, midY, (int)r.Width - 4, (int)r.Bottom - midY - 3),
                mainColor,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.Top | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
        }

        private static void DrawSubtleFan(Graphics g, float cx, float cy, float r, float angleDeg, Color hubAccent, bool active)
        {
            if (r < 9f) return;
            using (var hb = new SolidBrush(Color.FromArgb(0x0c, 0x0d, 0x10)))
                g.FillEllipse(hb, cx - r, cy - r, r * 2f, r * 2f);
            using (var ring = new Pen(active ? Color.FromArgb(100, 0x8a, 0x92, 0xa0) : Color.FromArgb(62, 0x60, 0x66, 0x70), 1f))
                g.DrawEllipse(ring, cx - r, cy - r, r * 2f, r * 2f);

            float hub = r * 0.28f;
            using (var bp = new Pen(Ink.Alpha(Theme.Text, active ? 130 : 65), 1.05f) { StartCap = LineCap.Flat, EndCap = LineCap.Flat })
            {
                for (int i = 0; i < 7; i++)
                {
                    double a = (angleDeg + i * (360.0 / 7.0)) * Math.PI / 180.0;
                    var p0 = new PointF(cx + (float)Math.Cos(a) * hub, cy + (float)Math.Sin(a) * hub);
                    var p1 = new PointF(cx + (float)Math.Cos(a + 0.55) * (r - 2f), cy + (float)Math.Sin(a + 0.55) * (r - 2f));
                    g.DrawLine(bp, p0, p1);
                }
            }
            using (var hb = new SolidBrush(Color.FromArgb(0x1b, 0x1d, 0x22)))
                g.FillEllipse(hb, cx - hub, cy - hub, hub * 2f, hub * 2f);
            using (var hRing = new Pen(Ink.Alpha(active ? hubAccent : MetalRim, active ? 190 : 110), 1f))
                g.DrawEllipse(hRing, cx - hub, cy - hub, hub * 2f, hub * 2f);
        }

        public static void DrawMiniGauge(Graphics g, RectangleF r, float frac, Color color)
        {
            using (var tp = Ink.RoundRect(r, r.Height / 2f))
            using (var tb = new SolidBrush(Color.FromArgb(26, 0xff, 0xff, 0xff)))
                g.FillPath(tb, tp);
            float f = Math.Max(0.02f, Math.Min(1f, frac));
            RectangleF fill = new RectangleF(r.X, r.Y, r.Width * f, r.Height);
            using (var fp = Ink.RoundRect(fill, r.Height / 2f))
            using (var fb = new SolidBrush(color))
                g.FillPath(fb, fp);
        }
    }
}
