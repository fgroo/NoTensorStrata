using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Slim "Getting Started" nudge shown at the top of Setup while any of the four one-time
    // checks is still open. Clicking anywhere opens the full Getting Started wizard.
    internal sealed class SetupNudge : Panel
    {
        private int _done, _total = 4;
        private string _summary = "";
        private bool _hover;
        private bool _busy;

        public SetupNudge()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Bg;
            Height = 36;
            Cursor = Cursors.Hand;
        }

        public void SetState(int done, int total, string summary, bool busy)
        {
            done = Math.Max(0, Math.Min(total, done));
            string s = summary ?? "";
            if (_done == done && _total == total && _summary == s && _busy == busy) return;
            _done = done; _total = total; _summary = s; _busy = busy;
            Invalidate();
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Theme.Bg);

            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, 6f))
            {
                using (var b = new SolidBrush(_hover ? Theme.Surface2 : Theme.Surface)) g.FillPath(b, p);
                using (var pen = new Pen(_hover ? Theme.LineStrong : Theme.LineSoft, 1f)) g.DrawPath(pen, p);
            }

            bool allDone = _total > 0 && _done >= _total;
            Color hue = allDone ? Theme.Mint : (_busy ? Theme.Mint : Theme.Warn);

            // status dot
            float cy = Height / 2f;
            using (var halo = new SolidBrush(Ink.Alpha(hue, 40))) g.FillEllipse(halo, 13f, cy - 6f, 12f, 12f);
            using (var dot = new SolidBrush(hue)) g.FillEllipse(dot, 16f, cy - 3f, 6f, 6f);

            // compact count + summary
            string count = _done + " of " + _total + " ready";
            Font cf = Fonts.UISemi(11.5f);
            Size cSz = TextRenderer.MeasureText(count, cf, new Size(200, 30), TextFormatFlags.NoPadding);
            TextRenderer.DrawText(g, count, cf, new Rectangle(30, 0, cSz.Width + 2, Height), Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            float x = 30f + cSz.Width + 10f;
            using (var sep = new SolidBrush(Theme.Faint)) g.FillEllipse(sep, x, cy - 1.5f, 3f, 3f);
            x += 10f;

            // CTA on the right
            string cta = allDone ? "Review →" : "Continue →";
            Size ctaSize = TextRenderer.MeasureText(cta, Fonts.UISemi(11.5f), new Size(200, 40), TextFormatFlags.NoPadding);
            int ctaX = Width - 16 - ctaSize.Width;
            Color ctaColor = _hover ? Theme.Text : Theme.Muted;
            TextRenderer.DrawText(g, cta, Fonts.UISemi(11.5f),
                new Rectangle(ctaX, 0, ctaSize.Width, Height), ctaColor,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);

            // summary between count and CTA
            int sumX = (int)x;
            int sumW = ctaX - 12 - sumX;
            if (sumW > 30 && _summary.Length > 0)
            {
                TextRenderer.DrawText(g, _summary, Fonts.UI(11.5f, FontStyle.Regular),
                    new Rectangle(sumX, 0, sumW, Height), Theme.Muted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis |
                    TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
            }
        }

        private static float TrackedWidth(Graphics g, string text, Font font, float tracking)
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
    }
}
