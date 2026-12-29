using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Globalization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // ── Shared drawing helpers ────────────────────────────────────────────────────────────────
    internal static class Ink
    {
        public static GraphicsPath RoundRect(RectangleF r, float radius)
        {
            float d = radius * 2f;
            if (d > r.Width) d = r.Width;
            if (d > r.Height) d = r.Height;
            if (d <= 0.5f) d = 1f;
            var p = new GraphicsPath();
            p.AddArc(r.X, r.Y, d, d, 180, 90);
            p.AddArc(r.Right - d, r.Y, d, d, 270, 90);
            p.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
            p.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
            p.CloseFigure();
            return p;
        }

        public static Color Blend(Color a, Color b, float t)
        {
            if (t < 0f) t = 0f;
            if (t > 1f) t = 1f;
            return Color.FromArgb(
                (int)Math.Round(a.R + (b.R - a.R) * t),
                (int)Math.Round(a.G + (b.G - a.G) * t),
                (int)Math.Round(a.B + (b.B - a.B) * t));
        }

        public static Color Alpha(Color c, int alpha)
        {
            if (alpha < 0) alpha = 0;
            if (alpha > 255) alpha = 255;
            return Color.FromArgb(alpha, c.R, c.G, c.B);
        }

        public static Color ParentBg(Control c)
        {
            if (c != null && c.Parent != null && c.Parent.BackColor.A == 255) return c.Parent.BackColor;
            return Theme.Surface;
        }

        // Uppercase "engineered" caption: tracked Mono 9.5px matching the Console cards.
        public static void DrawCaps(Graphics g, string text, float x, float y, Color color)
        {
            if (string.IsNullOrEmpty(text)) return;
            DrawTracked(g, text.ToUpperInvariant(), Fonts.MonoFont(9.5f), color, x, y, 1.15f);
        }

        public static void DrawTracked(Graphics g, string text, Font font, Color color, float x, float y, float tracking)
        {
            if (string.IsNullOrEmpty(text)) return;
            using (var b = new SolidBrush(color))
            using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
            {
                sf.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces | StringFormatFlags.NoWrap;
                float cx = x;
                for (int i = 0; i < text.Length; i++)
                {
                    string ch = text.Substring(i, 1);
                    g.DrawString(ch, font, b, cx, y, sf);
                    cx += g.MeasureString(ch, font, 1000, sf).Width + tracking;
                }
            }
        }

        public static void DrawChevron(Graphics g, float cx, float cy, Color color, bool up, float w, float h)
        {
            using (var pen = new Pen(color, 1.6f))
            {
                pen.StartCap = LineCap.Round;
                pen.EndCap = LineCap.Round;
                pen.LineJoin = LineJoin.Round;
                float s = up ? 1f : -1f;
                g.DrawLines(pen, new[]
                {
                    new PointF(cx - w, cy + h * 0.5f * s),
                    new PointF(cx, cy - h * 0.5f * s),
                    new PointF(cx + w, cy + h * 0.5f * s)
                });
            }
        }

        public static void DrawLogoMark(Graphics g, float ox, float oy, float size)
        {
            float r = Math.Max(3f, (float)Math.Round(size * 0.18f));
            using (GraphicsPath p = RoundRect(new RectangleF(ox, oy, size, size), r))
            {
                using (var bg = new SolidBrush(Theme.Surface2)) g.FillPath(bg, p);
                using (var pen = new Pen(Theme.Line, Math.Max(1f, size * 0.036f))) g.DrawPath(pen, p);
            }

            float pad = size * 0.18f;
            float inner = size - pad * 2f;
            float bh = inner * 0.17f;
            float gap = (inner - bh * 4f) / 3f;
            float rad = Math.Max(1f, bh * 0.35f);

            float[] xOff = { inner * 0.22f, 0f, inner * 0.12f, 0f };
            float[] bw = { inner * 0.78f, inner * 0.88f, inner * 0.88f, inner * 0.66f };
            Color[] cols = { Theme.Ember, Theme.Mint, Theme.Text, Theme.Faint };
            for (int i = 0; i < 4; i++)
            {
                float by = oy + pad + i * (bh + gap);
                using (GraphicsPath bp = RoundRect(new RectangleF(ox + pad + xOff[i], by, bw[i], bh), rad))
                using (var b = new SolidBrush(cols[i]))
                    g.FillPath(b, bp);
            }
        }

        public static Icon MakeAppIcon()
        {
            try
            {
                using (var bmp = new Bitmap(64, 64))
                {
                    using (Graphics g = Graphics.FromImage(bmp))
                    {
                        g.SmoothingMode = SmoothingMode.AntiAlias;
                        g.PixelOffsetMode = PixelOffsetMode.Half;
                        g.Clear(Color.Transparent);
                        DrawLogoMark(g, 2f, 2f, 60f);
                    }
                    IntPtr h = bmp.GetHicon();
                    return (Icon)Icon.FromHandle(h).Clone();
                }
            }
            catch { return null; }
        }
    }

    // ── Card: rounded surface with a tracked caps title and optional right-aligned header widgets ──
    internal class InkCard : Panel
    {
        private string _title = "";
        private readonly List<Control> _header = new List<Control>();

        public int HeaderHeight = 36;
        public int HeaderPad = 4;
        public int HeaderGap = 6;
        public float Radius = 0f;
        public Color CardFill = Theme.Bg;
        public Color CardBorder = Theme.LineSoft;
        public Color TitleColor = Theme.Muted;

        public string Title
        {
            get { return _title; }
            set { _title = value ?? ""; Invalidate(); }
        }

        public InkCard() : this("") { }

        public InkCard(string title)
        {
            _title = title ?? "";
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            // BackColor matches CardFill so header widgets (which clear with their parent's
            // BackColor) blend into the card; the card itself clears with its own parent's bg.
            BackColor = CardFill;
            Padding = new Padding(14, HeaderHeight, 14, 12);
            Margin = new Padding(0);
        }

        public void AddHeader(Control c, int width, int height)
        {
            c.Width = width;
            c.Height = height;
            _header.Add(c);
            Controls.Add(c);
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            int x = Width - HeaderPad;
            for (int i = 0; i < _header.Count; i++)
            {
                Control c = _header[i];
                x -= c.Width;
                c.Location = new Point(x, (HeaderHeight - c.Height) / 2);
                x -= HeaderGap;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(CardFill);
            // Basalt-style open section: single crisp top hairline rule, zero 4-sided box chrome.
            using (var pen = new Pen(CardBorder, 1f))
                g.DrawLine(pen, HeaderPad, 0.5f, Width - HeaderPad, 0.5f);
            if (_title.Length > 0)
            {
                g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                Ink.DrawCaps(g, _title, HeaderPad, (HeaderHeight - 10) / 2f + 2f, TitleColor);
            }
        }
    }

    // ── Vertical stack with deterministic layout and a slim dark scrollbar (left settings column) ──
    internal sealed class InkStack : Panel
    {
        private readonly List<Control> _items = new List<Control>();
        private bool _layingOut;
        private int _scroll;
        private int _contentH;
        private bool _dragging;
        private bool _hoverBar;
        private int _dragStartY;
        private int _dragStartScroll;
        public int Spacing = 8;
        private const int BarW = 6;
        private const int BarPad = 3;

        public InkStack()
        {
            AutoScroll = false;
            BackColor = Theme.Bg;
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }

        public void Append(Control c)
        {
            _items.Add(c);
            c.VisibleChanged += delegate { if (!_layingOut) PerformLayout(); };
            Controls.Add(c);
        }

        private int MaxScroll { get { return Math.Max(0, _contentH - ClientSize.Height); } }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            base.OnMouseWheel(e);
            ScrollBy(-Math.Sign(e.Delta) * 84);
        }

        private void ScrollBy(int dy)
        {
            int max = MaxScroll;
            if (max <= 0) return;
            int ns = _scroll + dy;
            if (ns < 0) ns = 0;
            if (ns > max) ns = max;
            if (ns == _scroll) return;
            _scroll = ns;
            PerformLayout();
            Invalidate();
        }

        private void ThumbMetrics(out float trackY, out float trackH, out float thumbY, out float thumbH)
        {
            trackY = BarPad;
            trackH = Math.Max(1, Height - BarPad * 2);
            int max = MaxScroll;
            if (max <= 0 || _contentH <= 0) { thumbY = trackY; thumbH = 0; return; }
            float visible = Height;
            thumbH = Math.Max(30f, trackH * (visible / Math.Max(visible, (float)_contentH)));
            if (thumbH > trackH) thumbH = trackH;
            thumbY = trackY + (trackH - thumbH) * ((float)_scroll / max);
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            int max = MaxScroll;
            if (e.Button != MouseButtons.Left || max <= 0) return;
            if (e.X < Width - BarW - BarPad - 4) return;
            float ty, th, thy, thh;
            ThumbMetrics(out ty, out th, out thy, out thh);
            if (e.Y >= thy && e.Y <= thy + thh)
            {
                _dragging = true;
                _dragStartY = e.Y;
                _dragStartScroll = _scroll;
                Capture = true;
            }
            else
            {
                // Jump so the thumb centres on the click.
                float rel = (e.Y - ty - thh / 2f) / Math.Max(1f, th - thh);
                int ns = (int)Math.Round(Math.Max(0f, Math.Min(1f, rel)) * max);
                ScrollBy(ns - _scroll);
            }
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            if (_dragging)
            {
                float ty, th, thy, thh;
                ThumbMetrics(out ty, out th, out thy, out thh);
                float span = Math.Max(1f, th - thh);
                int ns = _dragStartScroll + (int)Math.Round((e.Y - _dragStartY) * (MaxScroll / span));
                ScrollBy(ns - _scroll);
                return;
            }
            bool hot = MaxScroll > 0 && e.X >= Width - BarW - BarPad - 4;
            if (hot != _hoverBar) { _hoverBar = hot; Invalidate(); }
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            base.OnMouseUp(e);
            if (_dragging) { _dragging = false; Capture = false; }
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            base.OnMouseLeave(e);
            if (_hoverBar && !_dragging) { _hoverBar = false; Invalidate(); }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.Clear(Theme.Bg);
            if (MaxScroll <= 0) return;
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            float ty, th, thy, thh;
            ThumbMetrics(out ty, out th, out thy, out thh);
            int bx = Width - BarW - BarPad;
            using (GraphicsPath tp = Ink.RoundRect(new RectangleF(bx, ty, BarW, th), 3f))
            using (var b = new SolidBrush(Color.FromArgb(0x19, 0x19, 0x18)))
                g.FillPath(b, tp);
            Color tc = (_dragging || _hoverBar) ? Theme.LineStrong : Theme.Line;
            using (GraphicsPath hp = Ink.RoundRect(new RectangleF(bx, thy, BarW, thh), 3f))
            using (var b = new SolidBrush(tc))
                g.FillPath(b, hp);
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            if (_layingOut) { base.OnLayout(levent); return; }
            _layingOut = true;
            try
            {
                int padL = Padding.Left, padT = Padding.Top, padB = Padding.Bottom;
                int fullW = ClientSize.Width - Padding.Horizontal;
                int total = padT;
                int visibleCount = 0;
                for (int i = 0; i < _items.Count; i++)
                {
                    if (!_items[i].Visible) continue;
                    if (visibleCount > 0) total += Spacing;
                    total += _items[i].Height;
                    visibleCount++;
                }
                if (visibleCount > 0) total += padB;
                _contentH = total;
                int max = Math.Max(0, _contentH - ClientSize.Height);
                if (_scroll > max) _scroll = max;
                if (_scroll < 0) _scroll = 0;
                bool needScroll = max > 0;
                int availW = fullW - (needScroll ? (BarW + BarPad * 2 + 2) : 0);
                if (availW < 10) availW = 10;

                int y = padT - _scroll;
                for (int i = 0; i < _items.Count; i++)
                {
                    Control c = _items[i];
                    if (!c.Visible) continue;
                    c.SetBounds(padL, y, availW, c.Height);
                    y += c.Height + Spacing;
                }
            }
            finally { _layingOut = false; }
            base.OnLayout(levent);
            Invalidate();
        }
    }

    // ── Header nav: Getting Started / Setup / Launched segmented tabs ─────────────────────────
    internal sealed class NavTabs : Control
    {
        private readonly string[] _items;
        private readonly bool[] _enabled;
        private readonly bool[] _dot;
        private readonly string[] _badge;
        private readonly Color[] _badgeColor;
        private readonly int[] _w;
        private int _selected = -1, _hover = -1;
        private float _pillX, _pillW, _fromX, _fromW, _toX, _toW;
        private float _pillAnim = 1f;
        private bool _pillInit;
        private readonly Timer _pillTimer;

        public event Action<int> SelectedIndexChanged;

        public NavTabs(params string[] items)
        {
            _items = items ?? new string[0];
            _enabled = new bool[_items.Length];
            _dot = new bool[_items.Length];
            _badge = new string[_items.Length];
            _badgeColor = new Color[_items.Length];
            _w = new int[_items.Length];
            for (int i = 0; i < _enabled.Length; i++) { _enabled[i] = true; _badge[i] = ""; _badgeColor[i] = Theme.Ember; }
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor, true);
            BackColor = Theme.Bg;
            Font = Fonts.UISemi(12.5f);
            Height = 54;
            Cursor = Cursors.Hand;
            _pillTimer = new Timer { Interval = 16 };
            _pillTimer.Tick += delegate
            {
                _pillAnim += 0.14f;
                if (_pillAnim >= 1f) { _pillAnim = 1f; _pillTimer.Stop(); }
                float e = 1f - (1f - _pillAnim) * (1f - _pillAnim) * (1f - _pillAnim);
                _pillX = _fromX + (_toX - _fromX) * e;
                _pillW = _fromW + (_toW - _fromW) * e;
                Invalidate();
            };
            Remeasure();
        }

        private void GetItemSpan(int idx, out float x, out float w)
        {
            x = 0f; w = 0f;
            if (idx < 0 || idx >= _w.Length) return;
            for (int i = 0; i < idx; i++) x += _w[i];
            w = _w[idx];
        }

        private void AnimatePillTo(int idx)
        {
            float tx, tw;
            GetItemSpan(idx, out tx, out tw);
            if (!_pillInit || !IsHandleCreated || !Visible)
            {
                _pillX = tx; _pillW = tw; _toX = tx; _toW = tw; _pillAnim = 1f; _pillInit = idx >= 0;
                Invalidate();
                return;
            }
            _fromX = _pillX; _fromW = _pillW;
            _toX = tx; _toW = tw;
            _pillAnim = 0f;
            if (!_pillTimer.Enabled) _pillTimer.Start();
        }

        public int SelectedIndex
        {
            get { return _selected; }
            set
            {
                if (value < -1 || value >= _items.Length || _selected == value) return;
                _selected = value;
                AnimatePillTo(value);
            }
        }

        public void SetItemEnabled(int i, bool enabled)
        {
            if (i < 0 || i >= _items.Length || _enabled[i] == enabled) return;
            _enabled[i] = enabled;
            if (_hover == i && !enabled) _hover = -1;
            Invalidate();
        }

        public void SetItemDot(int i, bool on)
        {
            if (i < 0 || i >= _items.Length || _dot[i] == on) return;
            _dot[i] = on;
            Remeasure();
        }

        public void SetItemBadge(int i, string text, Color hue)
        {
            if (i < 0 || i >= _items.Length) return;
            string t = text ?? "";
            if (_badge[i] == t && _badgeColor[i] == hue) return;
            _badge[i] = t;
            _badgeColor[i] = hue;
            Remeasure();
        }

        private void Remeasure()
        {
            int total = 0;
            Font bf = Fonts.MonoFont(9.5f);
            for (int i = 0; i < _items.Length; i++)
            {
                Size t = TextRenderer.MeasureText(_items[i] ?? "", Font, new Size(4000, 100), TextFormatFlags.NoPadding);
                int bw = 0;
                if (!string.IsNullOrEmpty(_badge[i]))
                    bw = 8 + TextRenderer.MeasureText(_badge[i], bf, new Size(120, 40), TextFormatFlags.NoPadding).Width + 12;
                bool showDot = _dot[i] && string.IsNullOrEmpty(_badge[i]);
                _w[i] = 14 + (showDot ? 11 : 0) + t.Width + bw + 14;
                total += _w[i];
            }
            if (Width != total) Width = total;
            if (_selected >= 0) { float tx, tw; GetItemSpan(_selected, out tx, out tw); _pillX = tx; _pillW = tw; _toX = tx; _toW = tw; _pillInit = true; }
            Invalidate();
        }

        private int HitTest(int x)
        {
            int cx = 0;
            for (int i = 0; i < _w.Length; i++)
            {
                if (x >= cx && x < cx + _w[i]) return _enabled[i] ? i : -1;
                cx += _w[i];
            }
            return -1;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int h = HitTest(e.X);
            if (h != _hover) { _hover = h; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            base.OnMouseLeave(e);
            if (_hover != -1) { _hover = -1; Invalidate(); }
        }

        protected override void OnMouseClick(MouseEventArgs e)
        {
            base.OnMouseClick(e);
            if (e.Button != MouseButtons.Left) return;
            int h = HitTest(e.X);
            if (h < 0) return;
            _selected = h;
            AnimatePillTo(h);
            if (SelectedIndexChanged != null) SelectedIndexChanged(h);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Theme.Bg);

            // Subtle hover backing behind non-selected tab
            int hx = 0;
            for (int i = 0; i < _items.Length; i++)
            {
                if (_enabled[i] && i == _hover && i != _selected)
                {
                    RectangleF hr = new RectangleF(hx + 2f, 2f, _w[i] - 4f, Height - 4f);
                    using (GraphicsPath hp = Ink.RoundRect(hr, 5f))
                    using (var b = new SolidBrush(Color.FromArgb(20, 0xff, 0xff, 0xff)))
                        g.FillPath(b, hp);
                }
                hx += _w[i];
            }

            // Clean sliding Ember bottom underline flush with header hairline
            if (_selected >= 0 && _pillW > 2f)
            {
                float barW = Math.Max(24f, _pillW - 20f);
                using (var bb = new SolidBrush(Theme.Ember))
                    g.FillRectangle(bb, _pillX + (_pillW - barW) / 2f, Height - 3f, barW, 2.5f);
            }

            Font bf = Fonts.MonoFont(9.5f);
            int x = 0;
            for (int i = 0; i < _items.Length; i++)
            {
                bool sel = i == _selected;
                bool en = _enabled[i];
                bool hov = en && i == _hover;
                int w = _w[i];
                Color tc = !en ? Theme.Faint : (sel ? Theme.Text : (hov ? Theme.Text : Theme.Muted));
                int labelW = TextRenderer.MeasureText(_items[i] ?? "", Font, new Size(4000, 100), TextFormatFlags.NoPadding).Width;
                bool hasBadge = !string.IsNullOrEmpty(_badge[i]);
                bool showDot = _dot[i] && !hasBadge;
                int badgePillW = 0;
                if (hasBadge)
                    badgePillW = TextRenderer.MeasureText(_badge[i], bf, new Size(120, 40), TextFormatFlags.NoPadding).Width + 12;
                int contentW = (showDot ? 11 : 0) + labelW + (hasBadge ? 8 + badgePillW : 0);
                int tx = x + (w - contentW) / 2;
                if (showDot)
                {
                    using (var b = new SolidBrush(en ? Theme.Ok : Theme.Faint))
                        g.FillEllipse(b, tx, Height / 2f - 3f, 6f, 6f);
                    tx += 11;
                }
                TextRenderer.DrawText(g, _items[i] ?? "", Font,
                    new Rectangle(tx, 0, labelW + 2, Height), tc,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                if (hasBadge)
                {
                    int bx = tx + labelW + 8;
                    int by = (Height - 19) / 2;
                    Color bc = _badgeColor[i];
                    RectangleF br = new RectangleF(bx + 0.5f, by + 0.5f, badgePillW - 1f, 18f);
                    using (GraphicsPath bp = Ink.RoundRect(br, 3.5f))
                    {
                        using (var fill = new SolidBrush(Ink.Blend(Theme.Bg, bc, 0.14f))) g.FillPath(fill, bp);
                        using (var pen = new Pen(Ink.Blend(Theme.Bg, bc, 0.55f), 1f)) g.DrawPath(pen, bp);
                    }
                    TextRenderer.DrawText(g, _badge[i], bf,
                        new Rectangle(bx, by, badgePillW, 19), bc == Theme.Mint ? Theme.Mint : Theme.EmberBright,
                        TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
                }
                x += w;
            }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _pillTimer != null) { _pillTimer.Stop(); _pillTimer.Dispose(); }
            base.Dispose(disposing);
        }
    }

    // ── Header bar: Doto wordmark + subtitle, paints its own hairline; hosts the status pill ──
    internal sealed class HeaderBar : Panel
    {
        private Control _statusControl;
        private Control _navControl;
        public string Subtitle = "Hermetic Runtime";

        public HeaderBar()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Bg;
            Height = 54;
        }

        public void AttachStatus(Control c)
        {
            _statusControl = c;
            Controls.Add(c);
            PerformLayout();
        }

        public void AttachNav(Control c)
        {
            _navControl = c;
            Controls.Add(c);
            PerformLayout();
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            const float logoSz = 26f, logoGap = 10f;
            float wmX = 18f + logoSz + logoGap;
            float wmW = TextRenderer.MeasureText("NoTensorStrata", Fonts.UIBold(17f), new Size(4000, 100), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width;
            float s1 = TextRenderer.MeasureText("Windows Launcher", Fonts.UISemi(Theme.FsMd), new Size(4000, 100), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width;
            float s2 = TextRenderer.MeasureText(Subtitle ?? "", Fonts.MonoFont(10f), new Size(4000, 100), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width;
            float leftEnd = wmX + wmW + 14f + 14f + Math.Max(s1, s2);
            int statusLeft = Width - 20;
            if (_statusControl != null)
            {
                _statusControl.Location = new Point(Width - 20 - _statusControl.Width, (Height - _statusControl.Height) / 2);
                statusLeft = _statusControl.Left;
            }
            if (_navControl != null)
            {
                _navControl.Height = Height - 1;
                int centeredX = (Width - _navControl.Width) / 2;
                int minX = (int)leftEnd + 16;
                int maxX = Math.Max(minX, statusLeft - 16 - _navControl.Width);
                int navX = Math.Max(minX, Math.Min(maxX, centeredX));
                _navControl.Location = new Point(navX, 0);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.PixelOffsetMode = PixelOffsetMode.Half;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Theme.Bg);
            using (var pen = new Pen(Theme.LineSoft, 1f))
                g.DrawLine(pen, 0, Height - 1, Width, Height - 1);

            const float logoSz = 26f, logoGap = 10f;
            Ink.DrawLogoMark(g, 18f, (Height - logoSz) / 2f, logoSz);

            float wmX = 18f + logoSz + logoGap;
            Font wm = Fonts.UIBold(17f);
            TextFormatFlags hFlags = TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix;
            float wmW = TextRenderer.MeasureText(g, "NoTensorStrata", wm, new Size(4000, 100), TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width;
            int topY = (int)(Height / 2f - 16f);
            int botY = (int)(Height / 2f + 4f);
            TextRenderer.DrawText(g, "NoTensorStrata", wm, new Rectangle((int)wmX, topY, (int)wmW + 6, 20), Theme.Ps1Gray, hFlags);
            TextRenderer.DrawText(g, "RDNA1/2 · TheRock", Fonts.MonoFont(9.5f), new Rectangle((int)wmX + 1, botY, (int)wmW + 6, 14), Theme.Faint, hFlags);
            float x = wmX + wmW + 14f;
            using (var pen = new Pen(Theme.Line, 1f))
                g.DrawLine(pen, x, Height / 2f - 11f, x, Height / 2f + 11f);
            int rx = (int)(x + 14f);
            int rw = Math.Max(40, Width - rx - 20);
            TextRenderer.DrawText(g, "Windows Launcher", Fonts.UISemi(Theme.FsMd), new Rectangle(rx, topY + 2, rw, 16), Theme.Text, hFlags);
            TextRenderer.DrawText(g, Subtitle ?? "", Fonts.MonoFont(10f), new Rectangle(rx, botY, rw, 14), Theme.Faint, hFlags);
        }
    }

    // ── Status pill: dot + text in a tinted capsule; ForeColor carries the state hue ─────────────
    internal sealed class StatusPill : Control
    {
        public StatusPill()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor, true);
            BackColor = Theme.Bg;
            ForeColor = Theme.Muted;
            Font = Fonts.UISemi(11.5f);
            Height = 26;
            Width = 84;
            Text = "Idle";
        }

        protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Recalc(); }
        protected override void OnFontChanged(EventArgs e) { base.OnFontChanged(e); Recalc(); }
        protected override void OnForeColorChanged(EventArgs e) { base.OnForeColorChanged(e); Invalidate(); }

        private void Recalc()
        {
            Size t = TextRenderer.MeasureText(Text ?? "", Font, new Size(4000, 100), TextFormatFlags.NoPadding);
            int w = 12 + 7 + 7 + t.Width + 13;
            if (Width != w)
            {
                Width = w;
                if (Parent != null) Parent.PerformLayout();
            }
        }

        public static Color MapState(Color c)
        {
            int r = c.R, g = c.G, b = c.B;
            if (g > r + 12 && g >= b) return Theme.Ok;
            if (r > 170 && g > 115 && b < 140 && r >= g) return Theme.Warn;
            if (r > g + 25 && r > b + 10) return Theme.Err;
            return Color.Empty; // neutral
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Theme.Bg);
            Color hue = MapState(ForeColor);
            bool neutral = hue.IsEmpty;
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            Color fill = neutral ? Theme.Surface : Ink.Blend(Theme.Bg, hue, 0.16f);
            Color border = neutral ? Theme.Line : Ink.Blend(Theme.Bg, hue, 0.46f);
            Color dotC = neutral ? Theme.Muted : hue;
            Color textC = neutral ? Theme.Muted : Ink.Blend(hue, Color.White, 0.35f);
            using (GraphicsPath p = Ink.RoundRect(r, Height / 2f))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
            }
            using (var b = new SolidBrush(dotC))
                g.FillEllipse(b, 12f, Height / 2f - 3.5f, 7f, 7f);
            TextRenderer.DrawText(g, Text ?? "", Font,
                new Rectangle(26, 0, Width - 26, Height), textC,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
        }
    }

    // ── Button ────────────────────────────────────────────────────────────────────────────────
    internal enum ButtonKind { Secondary, Primary, Ghost, Blue, Danger, Warn }

    internal sealed class InkButton : Button
    {
        public enum GlyphKind { None, Play, Stop, External, Plus }

        private ButtonKind _kind = ButtonKind.Secondary;
        private GlyphKind _glyph = GlyphKind.None;
        private bool _hover, _down;

        public ButtonKind Kind { get { return _kind; } set { _kind = value; Invalidate(); } }
        public GlyphKind Glyph { get { return _glyph; } set { _glyph = value; Invalidate(); } }
        public int Radius = 6;
        public bool AlignLeft = false;
        public Color SurfaceOverride = Color.Empty;

        public InkButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            FlatStyle = FlatStyle.Flat;
            FlatAppearance.BorderSize = 0;
            UseVisualStyleBackColor = false;
            BackColor = Theme.Surface;
            ForeColor = Theme.Text;
            Font = Fonts.UISemi(12f);
            Cursor = Cursors.Hand;
            AutoSize = false;
            Height = 30;
            UseMnemonic = false;
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; _down = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseDown(MouseEventArgs mevent) { if (mevent.Button == MouseButtons.Left) { _down = true; Invalidate(); } base.OnMouseDown(mevent); }
        protected override void OnMouseUp(MouseEventArgs mevent) { _down = false; Invalidate(); base.OnMouseUp(mevent); }
        protected override void OnEnabledChanged(EventArgs e) { _hover = false; _down = false; Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { _hover = false; Invalidate(); base.OnLostFocus(e); }

        protected override void OnPaint(PaintEventArgs pevent)
        {
            Graphics g = pevent.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            Color parentBg = SurfaceOverride.IsEmpty ? Ink.ParentBg(this) : SurfaceOverride;
            g.Clear(parentBg);

            bool en = Enabled;
            Color fill, border, text;
            switch (_kind)
            {
                case ButtonKind.Primary:
                    fill = !en ? Theme.Surface2 : (_down ? Color.FromArgb(0x2e, 0x19, 0x11) : (_hover ? Color.FromArgb(0x26, 0x16, 0x0f) : Theme.EmberTint));
                    border = en ? (_hover ? Theme.Ember : Color.FromArgb(145, Theme.Ember)) : Theme.LineSoft;
                    text = en ? Theme.EmberBright : Color.FromArgb(0x6e, 0x6e, 0x68);
                    break;
                case ButtonKind.Ghost:
                    fill = !en ? parentBg : (_down ? Theme.Surface3 : (_hover ? Theme.Surface2 : parentBg));
                    border = (!en || !(_hover || _down)) ? fill : Theme.LineSoft;
                    text = en ? ((_hover || _down) ? Theme.Text : Theme.Muted) : Color.FromArgb(0x6e, 0x6e, 0x68);
                    break;
                case ButtonKind.Blue:
                    fill = !en ? Theme.Surface2 : (_down ? Theme.Surface : (_hover ? Theme.Surface3 : Theme.Surface2));
                    border = en ? (_hover ? Theme.LineStrong : Theme.Line) : Theme.LineSoft;
                    text = en ? Theme.Text : Color.FromArgb(0x6e, 0x6e, 0x68);
                    break;
                case ButtonKind.Danger:
                    fill = !en ? Theme.Surface2 : (_down ? Color.FromArgb(0x30, 0x17, 0x19) : (_hover ? Color.FromArgb(0x3c, 0x1c, 0x1f) : Color.FromArgb(0x29, 0x14, 0x16)));
                    border = en ? Color.FromArgb(0x5e, 0x2b, 0x2e) : Theme.Line;
                    text = en ? Color.FromArgb(0xff, 0xa6, 0xa1) : Color.FromArgb(0x7c, 0x7c, 0x76);
                    break;
                case ButtonKind.Warn:
                    fill = !en ? Theme.Surface2 : (_down ? Color.FromArgb(0x33, 0x23, 0x10) : (_hover ? Color.FromArgb(0x3b, 0x29, 0x13) : Theme.WarnTint));
                    border = en ? Color.FromArgb(0xb0, 0x74, 0x36) : Theme.Line;
                    text = en ? Color.FromArgb(0xff, 0xb9, 0x7a) : Color.FromArgb(0x7c, 0x7c, 0x76);
                    break;
                default:
                    fill = !en ? Color.FromArgb(0x1a, 0x1a, 0x1c) : (_down ? Theme.Surface : (_hover ? Theme.Surface3 : Theme.Surface2));
                    border = !en ? Theme.Line : ((_hover || _down) ? Theme.LineStrong : Color.FromArgb(0x3a, 0x3a, 0x38));
                    text = en ? Theme.Text : Color.FromArgb(0x7c, 0x7c, 0x76);
                    break;
            }

            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, Radius))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                if (border != fill)
                {
                    using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
                }
                if (Focused && ShowFocusCues)
                {
                    RectangleF fr = new RectangleF(2f, 2f, Width - 4f, Height - 4f);
                    using (GraphicsPath fp = Ink.RoundRect(fr, Math.Max(1f, Radius - 2f)))
                    using (var pen = new Pen(_kind == ButtonKind.Primary ? Ink.Alpha(Theme.OnAccent, 120) : Theme.LineStrong, 1f))
                        g.DrawPath(pen, fp);
                }
            }

            string label = Text ?? "";
            Font font = Font;
            bool hasGlyph = _glyph != GlyphKind.None;
            if (!hasGlyph)
            {
                if (label.Length > 0)
                {
                    TextFormatFlags align = AlignLeft ? TextFormatFlags.Left : TextFormatFlags.HorizontalCenter;
                    TextRenderer.DrawText(g, label, font,
                        new Rectangle(0, 0, Width, Height), text,
                        align | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                }
                return;
            }
            int textW = 0;
            if (label.Length > 0)
            {
                using (var sf = (StringFormat)StringFormat.GenericTypographic.Clone())
                {
                    sf.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces | StringFormatFlags.NoWrap;
                    textW = (int)Math.Ceiling(g.MeasureString(label, font, 4000, sf).Width);
                }
            }
            int glyphW = 10;
            int gap = label.Length > 0 ? 7 : 0;
            int total = glyphW + gap + textW;
            int startX = Math.Max(6, (Width - total) / 2);
            int gy = (int)Math.Round(Height * 0.5f - 5f);
            DrawGlyph(g, _glyph, startX, gy, 10, text);
            if (label.Length > 0)
            {
                int tx = startX + glyphW + gap;
                TextRenderer.DrawText(g, label, font,
                    new Rectangle(tx, 0, Math.Max(1, Width - tx), Height), text,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
        }

        private void DrawGlyph(Graphics g, GlyphKind kind, int x, int y, int s, Color color)
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var b = new SolidBrush(color))
            using (var pen = new Pen(color, 1.7f))
            {
                pen.StartCap = LineCap.Round;
                pen.EndCap = LineCap.Round;
                pen.LineJoin = LineJoin.Round;
                switch (kind)
                {
                    case GlyphKind.Play:
                        g.FillPolygon(b, new[]
                        {
                            new PointF(x + 1.5f, y + 0.5f),
                            new PointF(x + 9.5f, y + 5f),
                            new PointF(x + 1.5f, y + 9.5f)
                        });
                        break;
                    case GlyphKind.Stop:
                        using (GraphicsPath p = Ink.RoundRect(new RectangleF(x + 1, y + 1, 8, 8), 1.5f))
                            g.FillPath(b, p);
                        break;
                    case GlyphKind.External:
                        g.DrawRectangle(pen, x + 1, y + 2.5f, 6.5f, 6.5f);
                        g.DrawLine(pen, x + 4.5f, y + 5.5f, x + 9.5f, y + 0.5f);
                        g.DrawLines(pen, new[] { new PointF(x + 5.5f, y + 0.5f), new PointF(x + 9.5f, y + 0.5f), new PointF(x + 9.5f, y + 4.5f) });
                        break;
                    case GlyphKind.Plus:
                        g.DrawLine(pen, x + 5, y + 1, x + 5, y + 9);
                        g.DrawLine(pen, x + 1, y + 5, x + 9, y + 5);
                        break;
                }
            }
        }
    }

    // ── CheckBox rendered as a small switch; checked == on ────────────────────────────────────
    internal sealed class InkToggle : CheckBox
    {
        private bool _hover;
        private float _t;
        private float _target;
        private readonly Timer _anim;

        public InkToggle()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor, true);
            AutoSize = false;
            UseVisualStyleBackColor = false;
            UseMnemonic = false;
            ForeColor = Theme.Text;
            Font = Fonts.UI(Theme.FsMd, FontStyle.Regular);
            BackColor = Theme.Surface;
            Height = 24;
            Width = 170;
            Cursor = Cursors.Hand;
            _anim = new Timer { Interval = 16 };
            _anim.Tick += delegate
            {
                float step = 0.19f;
                if (Math.Abs(_target - _t) <= step) { _t = _target; _anim.Stop(); }
                else _t += (_target > _t ? step : -step);
                Invalidate();
            };
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnCheckedChanged(EventArgs e)
        {
            _target = Checked ? 1f : 0f;
            if (!IsHandleCreated || !Visible) { _t = _target; Invalidate(); }
            else if (!_anim.Enabled) _anim.Start();
            base.OnCheckedChanged(e);
        }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { _hover = false; Invalidate(); base.OnLostFocus(e); }

        protected override void OnPaint(PaintEventArgs pevent)
        {
            Graphics g = pevent.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));

            bool en = Enabled;
            bool on = Checked;
            float e = _t * _t * (3f - 2f * _t); // smoothstep
            float sw = 26f, sh = 14f;
            float sy = (Height - sh) / 2f;
            RectangleF track = new RectangleF(0.5f, sy - 0.5f, sw, sh);
            Color offFill = en && _hover ? Theme.Surface3 : Theme.Surface2;
            Color onFill = en ? (_hover ? Color.FromArgb(0x52, 0xe4, 0xa8) : Theme.Mint) : Theme.Surface3;
            Color trackFill = Ink.Blend(offFill, onFill, e);
            Color offBorder = !en ? Theme.LineSoft : ((_hover || Focused) ? Theme.LineStrong : Theme.Line);
            Color trackBorder = Ink.Blend(offBorder, onFill, e);
            using (GraphicsPath p = Ink.RoundRect(track, sh / 2f))
            {
                using (var b = new SolidBrush(trackFill)) g.FillPath(b, p);
                using (var pen = new Pen(trackBorder, 1f)) g.DrawPath(pen, p);
            }
            float knobD = 10f;
            float knobX = (track.Left + 2f) + ((track.Right - 2f - knobD) - (track.Left + 2f)) * e;
            Color knobColor = !en ? Theme.Faint : Ink.Blend(Color.FromArgb(0x9c, 0x9c, 0x96), Theme.OnAccent, e);
            using (var b = new SolidBrush(knobColor))
                g.FillEllipse(b, knobX, sy + (sh - knobD) / 2f, knobD, knobD);

            Color tc = !en ? Theme.Faint : (on ? Theme.Text : Theme.Muted);
            if (en && _hover && !on) tc = Theme.Text;
            TextRenderer.DrawText(g, Text ?? "", Font,
                new Rectangle(35, 0, Math.Max(0, Width - 35), Height), tc,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _anim != null) { _anim.Stop(); _anim.Dispose(); }
            base.Dispose(disposing);
        }
    }

    // ── RadioButton rendered as a pill segment (Fast / Strict / Custom) ─────────────────────────
    internal sealed class InkSegment : RadioButton
    {
        private bool _hover;

        public InkSegment()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor, true);
            AutoSize = false;
            UseVisualStyleBackColor = false;
            UseMnemonic = false;
            Font = Fonts.UISemi(12f);
            BackColor = Theme.Bg;
            Height = 30;
            Width = 100;
            Cursor = Cursors.Hand;
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnCheckedChanged(EventArgs e) { Invalidate(); base.OnCheckedChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { _hover = false; Invalidate(); base.OnLostFocus(e); }

        protected override void OnPaint(PaintEventArgs pevent)
        {
            Graphics g = pevent.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            bool on = Checked;
            Color fill, border, text;
            if (on)
            {
                fill = _hover ? Color.FromArgb(0x2a, 0x2c, 0x31) : Color.FromArgb(0x23, 0x25, 0x2a);
                border = Color.FromArgb(0x54, 0x58, 0x62);
                text = Theme.Text;
            }
            else
            {
                fill = _hover ? Color.FromArgb(0x1c, 0x1d, 0x20) : Color.FromArgb(0x14, 0x15, 0x17);
                border = (_hover || Focused) ? Theme.Line : Color.FromArgb(0x24, 0x25, 0x28);
                text = _hover ? Theme.Text : Theme.Muted;
            }
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, 6f))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                if (on)
                {
                    using (var hi = new Pen(Color.FromArgb(24, 0xff, 0xff, 0xff), 1f))
                        g.DrawLine(hi, r.X + 6f, r.Y + 1f, r.Right - 6f, r.Y + 1f);
                }
                using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
            }
            int tx = 0;
            if (on)
            {
                using (var dot = new SolidBrush(Theme.Compute))
                    g.FillEllipse(dot, 13f, Height / 2f - 3f, 6f, 6f);
                tx = 8;
            }
            TextRenderer.DrawText(g, Text ?? "", Font,
                new Rectangle(tx, 0, Width - tx, Height), text,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
        }
    }

    // ── Chip: tiny status tag used by the model card part checklist ────────────────────────────
    internal sealed class InkChip : Control
    {
        private bool _on;

        public bool On
        {
            get { return _on; }
            set { if (_on != value) { _on = value; Invalidate(); } }
        }

        public InkChip(string text)
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor, true);
            BackColor = Theme.Surface;
            Font = Fonts.UISemi(11f);
            Height = 22;
            Text = text ?? "";
            Width = MeasureW();
        }

        protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Width = MeasureW(); Invalidate(); }

        private int MeasureW()
        {
            Size t = TextRenderer.MeasureText(Text ?? "", Font, new Size(4000, 100), TextFormatFlags.NoPadding);
            return 10 + 8 + 6 + t.Width + 11;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            Color fill, border, mark, text;
            if (_on)
            {
                fill = Ink.Blend(Theme.Surface, Theme.Ok, 0.16f);
                border = Ink.Blend(Theme.Surface, Theme.Ok, 0.42f);
                mark = Theme.Ok;
                text = Ink.Blend(Theme.Ok, Color.White, 0.45f);
            }
            else
            {
                fill = Theme.Surface2;
                border = Theme.Line;
                mark = Theme.Faint;
                text = Theme.Muted;
            }
            using (GraphicsPath p = Ink.RoundRect(r, Height / 2f))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
            }
            float cy = Height / 2f;
            if (_on)
            {
                using (var pen = new Pen(mark, 1.7f))
                {
                    pen.StartCap = LineCap.Round;
                    pen.EndCap = LineCap.Round;
                    pen.LineJoin = LineJoin.Round;
                    g.DrawLines(pen, new[]
                    {
                        new PointF(10f, cy + 0.5f),
                        new PointF(13f, cy + 3.5f),
                        new PointF(18f, cy - 3f)
                    });
                }
            }
            else
            {
                using (var b = new SolidBrush(mark)) g.FillEllipse(b, 12f, cy - 2.5f, 5f, 5f);
            }
            TextRenderer.DrawText(g, Text ?? "", Font,
                new Rectangle(24, 0, Width - 24, Height), text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
        }
    }

    // ── Input host: rounded dark field that wraps a borderless TextBox ─────────────────────────
    internal sealed class FieldBox : Panel
    {
        public readonly TextBox Inner;
        private bool _hover;

        public FieldBox() : this(28) { }

        public FieldBox(int height)
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Theme.Surface;
            Padding = new Padding(9, 0, 8, 0);
            Inner = new TextBox
            {
                BorderStyle = BorderStyle.None,
                BackColor = Theme.Surface2,
                ForeColor = Theme.Text,
                Font = Fonts.UI(Theme.FsMd, FontStyle.Regular),
                TabIndex = 0
            };
            Controls.Add(Inner);
            Inner.GotFocus += delegate { Invalidate(); };
            Inner.LostFocus += delegate { Invalidate(); };
            Inner.MouseEnter += delegate { _hover = true; Invalidate(); };
            Inner.MouseLeave += delegate { _hover = false; Invalidate(); };
            Click += delegate { Inner.Focus(); };
            Height = height;
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            if (Inner == null) return;
            int h = Inner.PreferredHeight;
            Inner.SetBounds(Padding.Left, Math.Max(0, (Height - h) / 2), Math.Max(10, Width - Padding.Horizontal), h);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            bool focus = Inner.Focused;
            using (GraphicsPath p = Ink.RoundRect(r, 5f))
            {
                using (var b = new SolidBrush(Theme.Surface2)) g.FillPath(b, p);
                Color bc = !Inner.Enabled ? Theme.LineSoft : ((focus || _hover) ? Theme.LineStrong : Theme.Line);
                using (var pen = new Pen(bc, 1f)) g.DrawPath(pen, p);
            }
        }
    }

    // ── ComboBox: fully owner-drawn; supports DropDownList and editable flavours ───────────────
    internal sealed class InkCombo : Control
    {
        public sealed class ItemList
        {
            private readonly InkCombo _owner;
            internal ItemList(InkCombo o) { _owner = o; }
            public int Count { get { return _owner._items.Count; } }
            public string this[int i] { get { return _owner._items[i]; } }
            public void Add(string s) { _owner._items.Add(s ?? ""); _owner.OnItemsChanged(); }
            public void AddRange(IEnumerable<string> ss) { foreach (string s in ss) _owner._items.Add(s ?? ""); _owner.OnItemsChanged(); }
            public void Clear() { _owner._items.Clear(); _owner.OnItemsChanged(); }
            public bool Contains(string s) { return _owner._items.Contains(s); }
        }

        private readonly List<string> _items = new List<string>();
        private readonly ItemList _itemsView;
        private readonly bool _editable;
        private readonly TextBox _edit;
        private int _selectedIndex = -1;
        private string _textOverride = "";
        private bool _hover, _dropOpen, _suppressEdit;

        private ToolStripDropDown _drop;
        private ToolStripControlHost _host;
        private ListBox _list;
        private int _hotIndex = -1;

        public event EventHandler SelectedIndexChanged;
        public new event EventHandler TextChanged;

        public InkCombo() : this(false) { }

        public InkCombo(bool editable)
        {
            _editable = editable;
            _itemsView = new ItemList(this);
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor | ControlStyles.Selectable, true);
            BackColor = Theme.Surface;
            Font = Fonts.UI(Theme.FsMd, FontStyle.Regular);
            Height = 28;
            Width = 100;
            TabStop = true;
            Cursor = Cursors.Hand;
            if (_editable)
            {
                _edit = new TextBox
                {
                    BorderStyle = BorderStyle.None,
                    BackColor = Theme.Surface2,
                    ForeColor = Theme.Text,
                    Font = Fonts.UI(Theme.FsMd, FontStyle.Regular)
                };
                _edit.TextChanged += delegate
                {
                    if (_suppressEdit) return;
                    if (TextChanged != null) TextChanged(this, EventArgs.Empty);
                    Invalidate();
                };
                _edit.GotFocus += delegate { Invalidate(); };
                _edit.LostFocus += delegate { Invalidate(); };
                _edit.KeyDown += OnEditKeyDown;
                Controls.Add(_edit);
            }
        }

        public ItemList Items { get { return _itemsView; } }
        public bool Editable { get { return _editable; } }

        public override string Text
        {
            get
            {
                if (_editable && _edit != null) return _edit.Text;
                if (_selectedIndex >= 0 && _selectedIndex < _items.Count) return _items[_selectedIndex];
                return _textOverride ?? "";
            }
            set
            {
                value = value ?? "";
                if (_editable && _edit != null) { _edit.Text = value; return; }
                int idx = _items.IndexOf(value);
                if (idx >= 0) SelectedIndex = idx;
                else { _selectedIndex = -1; _textOverride = value; Invalidate(); }
            }
        }

        public int SelectedIndex
        {
            get { return _selectedIndex; }
            set
            {
                int idx = value;
                if (idx < -1) idx = -1;
                if (idx >= _items.Count) idx = _items.Count - 1;
                if (idx == _selectedIndex) return;
                _selectedIndex = idx;
                _textOverride = "";
                if (_editable && _edit != null)
                {
                    string t = idx >= 0 ? _items[idx] : "";
                    if (_edit.Text != t)
                    {
                        _suppressEdit = true;
                        _edit.Text = t;
                        _suppressEdit = false;
                        if (TextChanged != null) TextChanged(this, EventArgs.Empty);
                    }
                }
                Invalidate();
                if (SelectedIndexChanged != null) SelectedIndexChanged(this, EventArgs.Empty);
            }
        }

        public object SelectedItem
        {
            get { return (_selectedIndex >= 0 && _selectedIndex < _items.Count) ? (object)_items[_selectedIndex] : null; }
            set
            {
                if (value == null) { SelectedIndex = -1; return; }
                string s = value.ToString();
                int idx = _items.IndexOf(s);
                if (idx >= 0) SelectedIndex = idx;
                else if (_editable) Text = s;
            }
        }

        private void OnItemsChanged()
        {
            if (_selectedIndex >= _items.Count) _selectedIndex = _items.Count - 1;
            Invalidate();
        }

        protected override void OnEnabledChanged(EventArgs e)
        {
            base.OnEnabledChanged(e);
            if (_edit != null) _edit.Enabled = Enabled;
            if (!Enabled) CloseDrop();
            Invalidate();
        }

        protected override void OnResize(EventArgs e)
        {
            base.OnResize(e);
            PositionEdit();
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            PositionEdit();
        }

        private void PositionEdit()
        {
            if (_edit == null) return;
            int w = Math.Max(10, Width - 8 - 22);
            int h = _edit.Height;
            _edit.SetBounds(9, Math.Max(0, (Height - h) / 2), w, h);
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { _hover = false; Invalidate(); base.OnLostFocus(e); }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left || !Enabled) return;
            if (_editable)
            {
                OpenDrop();
                _edit.Focus();
            }
            else
            {
                Focus();
                if (_dropOpen) CloseDrop(); else OpenDrop();
            }
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            base.OnMouseWheel(e);
            if (_items.Count == 0 || !Enabled) return;
            int idx = _selectedIndex + (e.Delta > 0 ? -1 : 1);
            if (idx < 0) idx = 0;
            if (idx >= _items.Count) idx = _items.Count - 1;
            SelectedIndex = idx;
        }

        protected override bool IsInputKey(Keys keyData)
        {
            if (keyData == Keys.Down || keyData == Keys.Up) return true;
            return base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (!Enabled) return;
            if (e.KeyCode == Keys.F4 || (e.Alt && e.KeyCode == Keys.Down) || e.KeyCode == Keys.Space || e.KeyCode == Keys.Enter)
            {
                if (_dropOpen) CloseDrop(); else OpenDrop();
                e.Handled = true;
                return;
            }
            if (!_dropOpen && (e.KeyCode == Keys.Down || e.KeyCode == Keys.Up))
            {
                int idx = _selectedIndex + (e.KeyCode == Keys.Down ? 1 : -1);
                if (idx < 0) idx = 0;
                if (idx >= _items.Count) idx = _items.Count - 1;
                SelectedIndex = idx;
                e.Handled = true;
            }
        }

        private void OnEditKeyDown(object sender, KeyEventArgs e)
        {
            if (!Enabled) return;
            if (e.KeyCode == Keys.Down || e.KeyCode == Keys.F4 || (e.Alt && e.KeyCode == Keys.Down))
            {
                OpenDrop();
                e.Handled = true;
                e.SuppressKeyPress = true;
            }
        }

        private void EnsureDrop()
        {
            if (_drop != null) return;
            _drop = new ToolStripDropDown
            {
                Padding = Padding.Empty,
                Margin = Padding.Empty,
                AutoSize = true,
                DropShadowEnabled = true,
                BackColor = Theme.Surface
            };
            _list = new ListBox
            {
                BorderStyle = BorderStyle.None,
                DrawMode = DrawMode.OwnerDrawFixed,
                ItemHeight = 26,
                IntegralHeight = false,
                BackColor = Theme.Surface,
                ForeColor = Theme.Text,
                Font = Fonts.UI(Theme.FsMd, FontStyle.Regular)
            };
            _list.DrawItem += OnListDrawItem;
            _list.Click += delegate { CommitList(); };
            _list.KeyDown += delegate(object s, KeyEventArgs e)
            {
                if (e.KeyCode == Keys.Enter) { CommitList(); e.Handled = true; e.SuppressKeyPress = true; }
                else if (e.KeyCode == Keys.Escape) { CloseDrop(); e.Handled = true; e.SuppressKeyPress = true; }
            };
            _list.MouseMove += delegate(object s, MouseEventArgs e)
            {
                int idx = _list.IndexFromPoint(e.Location);
                if (idx != _hotIndex) { _hotIndex = idx; _list.Invalidate(); }
            };
            _list.MouseLeave += delegate { if (_hotIndex != -1) { _hotIndex = -1; _list.Invalidate(); } };
            _host = new ToolStripControlHost(_list)
            {
                AutoSize = false,
                Margin = Padding.Empty,
                Padding = Padding.Empty,
                BackColor = Theme.Surface
            };
            _drop.Items.Add(_host);
            _drop.Closed += delegate
            {
                _dropOpen = false;
                Invalidate();
            };
        }

        private void OnListDrawItem(object sender, DrawItemEventArgs e)
        {
            if (e.Index < 0) return;
            bool hot = e.Index == _hotIndex || (e.State & DrawItemState.Selected) == DrawItemState.Selected;
            using (var b = new SolidBrush(hot ? Theme.Surface3 : Theme.Surface))
                e.Graphics.FillRectangle(b, e.Bounds);
            string s = _list.Items[e.Index] != null ? _list.Items[e.Index].ToString() : "";
            TextRenderer.DrawText(e.Graphics, s, _list.Font,
                new Rectangle(e.Bounds.X + 9, e.Bounds.Y, e.Bounds.Width - 14, e.Bounds.Height),
                hot ? Theme.Text : Theme.Muted,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
        }

        private void OpenDrop()
        {
            if (_dropOpen || _items.Count == 0 || !Enabled) return;
            EnsureDrop();
            _list.BeginUpdate();
            _list.Items.Clear();
            for (int i = 0; i < _items.Count; i++) _list.Items.Add(_items[i]);
            _list.EndUpdate();
            int w = Math.Max(Width, 150);
            int rows = Math.Min(_items.Count, 9);
            int h = rows * _list.ItemHeight + 2;
            _list.Size = new Size(w, h);
            _host.Size = new Size(w, h);
            _hotIndex = -1;
            _list.SelectedIndex = (_selectedIndex >= 0 && _selectedIndex < _items.Count) ? _selectedIndex : 0;
            _dropOpen = true;
            _drop.Show(this, new Point(0, Height + 2));
            _list.Focus();
            Invalidate();
        }

        private void CommitList()
        {
            if (_list == null) return;
            int i = _list.SelectedIndex;
            CloseDrop();
            if (i >= 0 && i < _items.Count) SelectedIndex = i;
            if (_editable && _edit != null) _edit.Focus(); else Focus();
        }

        private void CloseDrop()
        {
            if (_drop != null && _drop.Visible) _drop.Close();
            _dropOpen = false;
            Invalidate();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            bool en = Enabled;
            bool focused = Focused || (_edit != null && _edit.Focused);
            Color fill = !en ? Theme.Surface2 : (_editable ? Theme.Surface2 : ((_dropOpen || _hover) ? Theme.Surface3 : Theme.Surface2));
            Color border = !en ? Theme.LineSoft : ((focused || _dropOpen) ? Theme.LineStrong : (_hover ? Theme.LineStrong : Theme.Line));
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, 5f))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, p);
                using (var pen = new Pen(border, 1f)) g.DrawPath(pen, p);
            }
            int arrowW = 22;
            if (!_editable)
            {
                string t = Text;
                if (t.Length > 0)
                {
                    TextRenderer.DrawText(g, t, Font,
                        new Rectangle(9, 0, Width - 9 - arrowW, Height), en ? Theme.Text : Theme.Faint,
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                }
            }
            Ink.DrawChevron(g, Width - 12f, Height / 2f, en ? Theme.Muted : Theme.Faint, _dropOpen, 4f, 4f);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _drop != null)
            {
                try { _drop.Dispose(); } catch { }
                _drop = null;
            }
            base.Dispose(disposing);
        }
    }

    // ── Numeric stepper: rounded field with a chevron pair on the right ────────────────────────
    internal sealed class InkSpin : Control
    {
        private decimal _value, _min, _max = 100;
        private bool _hover, _hoverUp, _hoverDown;

        public event EventHandler ValueChanged;

        public InkSpin()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw |
                     ControlStyles.SupportsTransparentBackColor | ControlStyles.Selectable, true);
            BackColor = Theme.Surface;
            Font = Fonts.UI(Theme.FsMd, FontStyle.Regular);
            Height = 28;
            Width = 84;
            TabStop = true;
            Cursor = Cursors.Hand;
        }

        public decimal Minimum
        {
            get { return _min; }
            set { _min = value; if (_max < _min) _max = _min; if (_value < _min) _value = _min; Invalidate(); }
        }

        public decimal Maximum
        {
            get { return _max; }
            set { _max = value; if (_min > _max) _min = _max; if (_value > _max) _value = _max; Invalidate(); }
        }

        public decimal Value
        {
            get { return _value; }
            set
            {
                decimal v = Math.Truncate(value);
                if (v < _min) v = _min;
                if (v > _max) v = _max;
                if (v == _value) return;
                _value = v;
                Invalidate();
                if (ValueChanged != null) ValueChanged(this, EventArgs.Empty);
            }
        }

        private void Step(decimal delta)
        {
            if (!Enabled) return;
            Value = _value + delta;
        }

        private void UpdateZone(Point p)
        {
            bool right = p.X >= Width - 20;
            bool up = right && p.Y < Height / 2;
            bool down = right && p.Y >= Height / 2;
            if (up != _hoverUp || down != _hoverDown)
            {
                _hoverUp = up;
                _hoverDown = down;
                Invalidate();
            }
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; _hoverUp = false; _hoverDown = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseMove(MouseEventArgs e) { UpdateZone(e.Location); base.OnMouseMove(e); }
        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left || !Enabled) return;
            Focus();
            UpdateZone(e.Location);
            if (e.X >= Width - 20) Step(e.Y < Height / 2 ? 1 : -1);
        }
        protected override void OnMouseWheel(MouseEventArgs e)
        {
            base.OnMouseWheel(e);
            Step(e.Delta > 0 ? 1 : -1);
        }
        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (e.KeyCode == Keys.Up) { Step(1); e.Handled = true; }
            else if (e.KeyCode == Keys.Down) { Step(-1); e.Handled = true; }
            else if (e.KeyCode == Keys.PageUp) { Step(10); e.Handled = true; }
            else if (e.KeyCode == Keys.PageDown) { Step(-10); e.Handled = true; }
            else if (e.KeyCode == Keys.Home) { Value = _min; e.Handled = true; }
            else if (e.KeyCode == Keys.End) { Value = _max; e.Handled = true; }
        }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { _hoverUp = false; _hoverDown = false; Invalidate(); base.OnLostFocus(e); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            bool en = Enabled;
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (GraphicsPath p = Ink.RoundRect(r, 5f))
            {
                using (var b = new SolidBrush(Theme.Surface2)) g.FillPath(b, p);
                if (en && (_hoverUp || _hoverDown))
                {
                    Region old = g.Clip;
                    g.SetClip(p);
                    using (var b = new SolidBrush(Theme.Surface3))
                    {
                        if (_hoverUp) g.FillRectangle(b, Width - 20, 1, 19, Height / 2f);
                        if (_hoverDown) g.FillRectangle(b, Width - 20, Height / 2f, 19, Height / 2f);
                    }
                    g.Clip = old;
                }
                Color bc = !en ? Theme.LineSoft : ((Focused || _hover) ? Theme.LineStrong : Theme.Line);
                using (var pen = new Pen(bc, 1f)) g.DrawPath(pen, p);
            }
            string text = ((int)_value).ToString(CultureInfo.InvariantCulture);
            TextRenderer.DrawText(g, text, Font,
                new Rectangle(9, 0, Width - 29, Height), en ? Theme.Text : Theme.Faint,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            float cx = Width - 10.5f;
            Color upC = !en ? Theme.Faint : (_hoverUp ? Theme.Text : Theme.Muted);
            Color dnC = !en ? Theme.Faint : (_hoverDown ? Theme.Text : Theme.Muted);
            Ink.DrawChevron(g, cx, Height / 2f - 4f, upC, true, 3.6f, 3.6f);
            Ink.DrawChevron(g, cx, Height / 2f + 4f, dnC, false, 3.6f, 3.6f);
        }
    }
}
