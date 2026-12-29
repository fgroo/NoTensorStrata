using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Games-launcher style model presets library rendering canonical raster mascot art
    // from docs/media/mascots/{q40,q38,glimmer15,nemochonk,ink}.png (copied to bin/assets/mascots/).
    internal sealed class PresetCardItem
    {
        public string Id;
        public string Title;
        public string Subtitle;
        public string Meta;
        public string Speed;
        public Color Accent;
        public bool Ready;
    }

    internal sealed class PresetsScreen : Panel
    {
        public event Action<string, string> LaunchRequested;
        public event Action<string> ConfigureRequested;

        private readonly InkCombo _presetCombo;
        private readonly Panel _grid;
        private readonly Panel _topBar;
        private readonly Label _lblMode;
        private readonly List<PresetCardItem> _items = new List<PresetCardItem>();

        public PresetsScreen()
        {
            BackColor = Theme.Bg;
            Padding = new Padding(22, 12, 22, 12);

            _topBar = new Panel { Dock = DockStyle.Top, Height = 48, BackColor = Theme.Bg };
            var topBar = _topBar;
            var lblTitle = new Label
            {
                Text = "MODEL LIBRARY · PRESETS",
                Font = Fonts.MonoFont(11.5f),
                ForeColor = Theme.Muted,
                AutoSize = true,
                Location = new Point(2, 6)
            };
            var lblSub = new Label
            {
                Text = "Pick a mascot card, choose a preset posture, and launch straight onto RDNA1/2.",
                Font = Fonts.UI(12.5f, FontStyle.Regular),
                ForeColor = Theme.Faint,
                AutoSize = true,
                Location = new Point(2, 24)
            };
            _lblMode = new Label
            {
                Text = "Preset:",
                Font = Fonts.MonoFont(11f),
                ForeColor = Theme.Muted,
                AutoSize = true,
                Anchor = AnchorStyles.Top | AnchorStyles.Right
            };
            _presetCombo = new InkCombo
            {
                Width = 210,
                Height = 28,
                Anchor = AnchorStyles.Top | AnchorStyles.Right
            };
            _presetCombo.Items.AddRange(new string[] { "Balanced", "Fast Prefill", "Long Context", "Strict Parity (FP16 ref)" });
            _presetCombo.SelectedIndex = 0;

            topBar.Resize += delegate
            {
                _presetCombo.Location = new Point(topBar.Width - _presetCombo.Width - 2, 10);
                _lblMode.Location = new Point(_presetCombo.Left - _lblMode.Width - 8, 16);
            };
            topBar.Controls.Add(lblTitle);
            topBar.Controls.Add(lblSub);
            topBar.Controls.Add(_lblMode);
            topBar.Controls.Add(_presetCombo);

            _grid = new Panel
            {
                Dock = DockStyle.Fill,
                AutoScroll = true,
                BackColor = Theme.Bg
            };
            _grid.Resize += delegate { LayoutCards(); };

            Controls.Add(_grid);
            Controls.Add(topBar);
        }

        public void SetModels(IEnumerable<PresetCardItem> items)
        {
            _items.Clear();
            if (items != null) _items.AddRange(items);
            RebuildCards();
        }

        private string SelectedPresetKey()
        {
            int idx = _presetCombo != null ? _presetCombo.SelectedIndex : 0;
            if (idx == 1) return "fast_prefill";
            if (idx == 2) return "long_context";
            if (idx == 3) return "strict_parity";
            return "balanced";
        }

        private void RebuildCards()
        {
            _grid.SuspendLayout();
            while (_grid.Controls.Count > 0)
            {
                Control old = _grid.Controls[0];
                _grid.Controls.RemoveAt(0);
                old.Dispose();
            }
            for (int i = 0; i < _items.Count; i++)
            {
                PresetCardItem item = _items[i];
                var card = new MascotPosterCard(item);
                card.LaunchClicked += delegate(string id)
                {
                    if (LaunchRequested != null) LaunchRequested(id, SelectedPresetKey());
                };
                card.ConfigureClicked += delegate(string id)
                {
                    if (ConfigureRequested != null) ConfigureRequested(id);
                };
                _grid.Controls.Add(card);
            }
            _grid.ResumeLayout(true);
            LayoutCards();
        }

        private void LayoutCards()
        {
            int n = _grid.Controls.Count;
            if (n == 0) return;
            int w = _grid.ClientSize.Width;
            if (w < 260) return;
            const int gapX = 16, gapY = 10, maxCardW = 330, minCardW = 220, cardH = 282;
            int cols = w >= 720 ? 3 : (w >= 480 ? 2 : 1);
            int cardW = Math.Max(minCardW, Math.Min(maxCardW, (w - gapX * (cols - 1)) / cols));
            int totalGridW = cols * cardW + (cols - 1) * gapX;
            int gridStartX = Math.Max(0, (w - totalGridW) / 2);
            for (int i = 0; i < n; i++)
            {
                int row = i / cols;
                int col = i % cols;
                int inRow = Math.Min(cols, n - row * cols);
                int rowW = inRow * cardW + (inRow - 1) * gapX;
                int rowX = Math.Max(0, (w - rowW) / 2);
                Control c = _grid.Controls[i];
                c.SetBounds(rowX + col * (cardW + gapX), 8 + row * (cardH + gapY), cardW, cardH);
            }
            if (_presetCombo != null && _topBar != null)
            {
                int rightEdge = Math.Min(_topBar.Width - 2, gridStartX + totalGridW);
                _presetCombo.Location = new Point(rightEdge - _presetCombo.Width, 10);
                if (_lblMode != null) _lblMode.Location = new Point(_presetCombo.Left - _lblMode.Width - 8, 16);
            }
        }

        private sealed class MascotPosterCard : Panel
        {
            public event Action<string> LaunchClicked;
            public event Action<string> ConfigureClicked;

            private readonly PresetCardItem _item;
            private bool _hover;

            public MascotPosterCard(PresetCardItem item)
            {
                _item = item;
                Size = new Size(234, 296);
                Margin = new Padding(0, 0, 14, 12);
                BackColor = Theme.Surface;
                SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);

                var btnPlay = new InkButton
                {
                    Text = item.Ready ? "PLAY" : "Engine?",
                    Kind = ButtonKind.Primary,
                    Size = new Size(102, 30),
                    Location = new Point(12, 256),
                    Enabled = true
                };
                btnPlay.Click += delegate { if (LaunchClicked != null) LaunchClicked(_item.Id); };

                var btnCfg = new InkButton
                {
                    Text = "Configure",
                    Kind = ButtonKind.Secondary,
                    Size = new Size(102, 30),
                    Location = new Point(120, 256)
                };
                btnCfg.Click += delegate { if (ConfigureClicked != null) ConfigureClicked(_item.Id); };

                Resize += delegate
                {
                    int inner = Math.Max(120, Width - 24);
                    int bw = (inner - 8) / 2;
                    btnPlay.SetBounds(12, Height - 40, bw, 30);
                    btnCfg.SetBounds(12 + bw + 8, Height - 40, inner - bw - 8, 30);
                };

                Controls.Add(btnPlay);
                Controls.Add(btnCfg);
                MouseEnter += delegate { _hover = true; Invalidate(); };
                MouseLeave += delegate { _hover = false; Invalidate(); };
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                Graphics g = e.Graphics;
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                g.Clear(Theme.Surface);

                RectangleF border = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
                using (var bp = new Pen(_hover ? Theme.LineStrong : Theme.LineSoft, 1f))
                    g.DrawRectangle(bp, border.X, border.Y, border.Width, border.Height);
                using (var acc = new SolidBrush(_item.Accent))
                    g.FillRectangle(acc, 0, 0, Width, 3);

                // Mascot artwork banner (canonical 640x440 PNG, uncropped so yuzu/ears stay intact)
                RectangleF artR = new RectangleF(1, 3, Width - 2, 134);
                DrawMascotPng(g, artR, _item.Id);

                // Hairline under art
                using (var hp = new Pen(Theme.LineSoft, 1f))
                    g.DrawLine(hp, 0, 137, Width, 137);

                // Text body
                TextRenderer.DrawText(g, _item.Title, Fonts.UIBold(13.5f), new Rectangle(12, 144, Width - 24, 20), Theme.Text, TextFormatFlags.Left | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
                TextRenderer.DrawText(g, _item.Subtitle, Fonts.MonoFont(9.5f), new Rectangle(12, 165, Width - 24, 15), Theme.Muted, TextFormatFlags.Left | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);

                string badge = _item.Ready ? "READY" : "NEEDS ENGINE";
                Color bc = _item.Ready ? Theme.Mint : Theme.Warn;
                TextRenderer.DrawText(g, badge, Fonts.MonoFont(9.5f), new Rectangle(12, 184, 140, 15), bc, TextFormatFlags.Left | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);

                TextRenderer.DrawText(g, _item.Meta, Fonts.MonoFont(9f), new Rectangle(12, 202, Width - 24, 15), Theme.Faint, TextFormatFlags.Left | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
                TextRenderer.DrawText(g, _item.Speed, Fonts.MonoFont(9.5f), new Rectangle(12, 219, Width - 24, 15), Theme.Text, TextFormatFlags.Left | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
            }
        }

        private static readonly Dictionary<string, Image> _mascotCache = new Dictionary<string, Image>(StringComparer.OrdinalIgnoreCase);

        private static Image LoadMascotImage(string id)
        {
            if (string.IsNullOrWhiteSpace(id)) return null;
            Image cached;
            if (_mascotCache.TryGetValue(id, out cached)) return cached;
            string binDir = AppDomain.CurrentDomain.BaseDirectory;
            var cur = new DirectoryInfo(binDir);
            string[] cands = new string[4];
            cands[0] = Path.Combine(binDir, "assets", "mascots", id + ".png");
            cands[1] = "";
            cands[2] = "";
            cands[3] = "";
            for (int depth = 0; depth < 6 && cur != null; depth++, cur = cur.Parent)
            {
                string p = Path.Combine(cur.FullName, "docs", "media", "mascots", id + ".png");
                if (File.Exists(p)) { cands[1] = p; break; }
            }
            Image img = null;
            for (int i = 0; i < cands.Length; i++)
            {
                if (!string.IsNullOrEmpty(cands[i]) && File.Exists(cands[i]))
                {
                    try
                    {
                        byte[] bytes = File.ReadAllBytes(cands[i]);
                        var ms = new MemoryStream(bytes);
                        img = Image.FromStream(ms);
                        break;
                    }
                    catch { }
                }
            }
            _mascotCache[id] = img;
            return img;
        }

        private static void DrawMascotPng(Graphics g, RectangleF r, string id)
        {
            var gState = g.Save();
            g.SetClip(r);
            using (var bg = new SolidBrush(Color.FromArgb(0x0d, 0x0f, 0x0f)))
                g.FillRectangle(bg, r);
            Image img = LoadMascotImage(id);
            if (img != null && img.Width > 0 && img.Height > 0)
            {
                g.InterpolationMode = (id == "nemochonk") ? InterpolationMode.NearestNeighbor : InterpolationMode.HighQualityBicubic;
                g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                float scale = Math.Min(r.Width / img.Width, r.Height / img.Height);
                float dw = img.Width * scale;
                float dh = img.Height * scale;
                float dx = r.X + (r.Width - dw) * 0.5f;
                float dy = r.Y + (r.Height - dh) * 0.5f;
                g.DrawImage(img, dx, dy, dw, dh);
            }
            g.Restore(gState);
        }
    }
}
