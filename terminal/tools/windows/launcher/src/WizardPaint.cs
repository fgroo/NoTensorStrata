using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Snapshot of the model step handed to the wizard on every refresh.
    internal sealed class WizardModelInfo
    {
        public string PackFolder = "";
        public string TrunkPath = "";
        public string PlePath = "";
        public bool NoPle;
        public bool PackOk;
        public bool TrunkOk;
        public bool PleOk;
        public bool ProfileOk;
        public bool MtpOk;
        public bool PackDenseOk;
        public bool PackIndexOk;
        public bool Busy;
        public bool[] PrepDone = new bool[4];
        public int PrepCurrent;
        public string ActiveFamily = "";
        public string FamilyShort = "AUTO-DETECT";
        public bool UsesEngram = false;
        public string EngramLabel = "Auto — enabled after model detect";
        public string FormatHint = "";
        public string[] Pills = new string[] { "pack\\dense.bin (Qwen)", "*.fq4.json (Glimmer)", "*.strata (NemoChonk)", "direct .gguf (Inkling)" };
    }

    // Everything the Getting Started wizard needs to draw itself, built by LauncherForm.
    internal sealed class WizardSnapshot
    {
        public bool[] StepDone = new bool[4];
        public bool[] StepBusy = new bool[4];
        public WizardModelInfo Model = new WizardModelInfo();

        public string PythonPath = "";
        public string PythonVersion = "";
        public bool PythonOk;
        public bool PythonVenv;
        public bool PythonBusy;
        public bool PythonNumpyOk;
        public bool PythonGgufOk;

        public string TuneStatus = "checking";
        public bool TuneBusy;
        public string TuneBadge = "";
        public string TuneLibSha16 = "";
        public string TuneTunerVer = "";
        public string GpuArch = "";

        public bool LpActive;
        public bool LpBusy;
        public bool LpGrantedPending;
        public bool LpPrivilegeAssigned;
        public int LpMinKb = 4;
        public string LpDetail = "";

        // Hardware & arena telemetry for the Pre-Flight Deck
        public string GpuSummary = "";
        public string CpuSummary = "";
        public int ArenaPinGib = 11;
        public int RamKeepGib = 4;
    }

    // Small drawing vocabulary shared by the wizard pages.
    internal static class WizardPaint
    {
        public static readonly Color SubFill = Color.FromArgb(0x1a, 0x1a, 0x19);
        public static readonly Color SubLine = Color.FromArgb(0x30, 0x30, 0x2d);

        public static void RoundFill(Graphics g, RectangleF r, Color fill, Color border, float radius)
        {
            using (GraphicsPath p = Ink.RoundRect(r, radius))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                if (!border.IsEmpty)
                {
                    using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
                }
            }
        }

        public static float TrackedWidth(Graphics g, string text, Font font, float tracking)
        {
            if (string.IsNullOrEmpty(text)) return 0f;
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            {
                sf.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces | StringFormatFlags.NoWrap;
                float w = 0f;
                for (int i = 0; i < text.Length; i++)
                    w += g.MeasureString(text.Substring(i, 1), font, 1000, sf).Width + tracking;
                return w > tracking ? w - tracking : 0f;
            }
        }

        public static void Caps(Graphics g, string text, float x, float y, Color color)
        {
            Ink.DrawTracked(g, text, Fonts.UISemi(10f), color, x, y, 1.25f);
        }

        // Right-aligned capsule with a dot: the "READY / ACTION NEEDED" tag in the card header.
        public static void Pill(Graphics g, string text, Color hue, float right, float top)
        {
            Font f = Fonts.UISemi(10f);
            float tw = TrackedWidth(g, text, f, 1.15f);
            float w = 12f + 12f + tw + 12f;   // left pad + dot + gap budget + text + right pad
            RectangleF r = new RectangleF(right - w, top, w, 24f);
            Color fill = Ink.Blend(Theme.Surface, hue, 0.16f);
            Color border = Ink.Blend(Theme.Surface, hue, 0.46f);
            RoundFill(g, r, fill, border, 12f);
            Color dot = hue;
            using (var b = new SolidBrush(dot)) g.FillEllipse(b, r.X + 11f, r.Y + 9f, 6f, 6f);
            Color tc = Ink.Blend(hue, Color.White, 0.35f);
            Ink.DrawTracked(g, text, f, tc, r.X + 23f, r.Y + 6f, 1.15f);
        }

        public static void Dot(Graphics g, float cx, float cy, Color c, float radius)
        {
            using (var halo = new SolidBrush(Ink.Alpha(c, 40)))
                g.FillEllipse(halo, cx - radius - 3f, cy - radius - 3f, (radius + 3f) * 2f, (radius + 3f) * 2f);
            using (var b = new SolidBrush(c))
                g.FillEllipse(b, cx - radius, cy - radius, radius * 2f, radius * 2f);
        }

        public static void Check(Graphics g, float cx, float cy, Color c, float size)
        {
            using (var pen = new Pen(c, 2f))
            {
                pen.StartCap = LineCap.Round;
                pen.EndCap = LineCap.Round;
                pen.LineJoin = LineJoin.Round;
                float s = size / 2f;
                g.DrawLines(pen, new[]
                {
                    new PointF(cx - s, cy + s * 0.05f),
                    new PointF(cx - s * 0.25f, cy + s * 0.75f),
                    new PointF(cx + s, cy - s * 0.75f)
                });
            }
        }

        public static void Ring(Graphics g, float cx, float cy, Color c, float r)
        {
            using (var pen = new Pen(c, 1.5f))
                g.DrawEllipse(pen, cx - r, cy - r, r * 2f, r * 2f);
        }

        public static void Chevron(Graphics g, float cx, float cy, Color c, float w, float h)
        {
            Ink.DrawChevron(g, cx, cy, c, false, w, h);
        }

        // Slim progress track. indeterminate=true slides a segment using phase (0..100).
        public static void Progress(Graphics g, RectangleF r, float frac, Color hue, bool indeterminate, int phase)
        {
            RoundFill(g, r, Theme.Surface3, Color.Empty, r.Height / 2f);
            Region old = g.Clip;
            using (GraphicsPath clip = Ink.RoundRect(r, r.Height / 2f))
            {
                g.SetClip(clip, CombineMode.Intersect);
                if (indeterminate)
                {
                    float segW = Math.Max(60f, r.Width * 0.24f);
                    float x = r.X - segW + (r.Width + segW) * (phase / 100f);
                    using (var b = new SolidBrush(Ink.Blend(Theme.Surface3, hue, 0.85f)))
                        g.FillRectangle(b, x, r.Y, segW, r.Height);
                }
                else
                {
                    if (frac < 0f) frac = 0f;
                    if (frac > 1f) frac = 1f;
                    if (frac > 0f)
                    {
                        using (var b = new SolidBrush(hue))
                            g.FillRectangle(b, r.X, r.Y, Math.Max(r.Height, r.Width * frac), r.Height);
                    }
                }
            }
            g.Clip = old;
        }
    }
}
