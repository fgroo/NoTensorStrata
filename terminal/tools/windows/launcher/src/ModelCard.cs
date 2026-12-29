using System;
using System.Collections.Generic;
using System.Drawing;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // The model-setup hub (hybrid in-place stepper). One card, four body states:
    //   Empty    — "No model loaded" + three ways in (open prepared folder / prepare shard / guidance).
    //   Guidance — where to get a model (links per policy), watch a download folder, verify shards.
    //   Steps    — 4-step prepare progress (split / IQ pack / MTP / profile), updated by the form.
    //   Ready    — parts checklist + pre-flight badges + change/open actions.
    // Plain WinForms controls only: no extra memory, no GPU.
    internal sealed class ModelCard : InkCard
    {
        public enum CardState { Empty, Guidance, Steps, Ready }

        public event Action LocateRequested;
        public event Action PrepareRequested;
        public event Action<string> GuidanceScanRequested;   // folder path
        public event Action<string> UseFolderRequested;      // folder path
        public event Action AddModelRequested;
        public event Action<int> RegistryChanged;            // index
        public event Action RemoveModelRequested;
        public event Action AdvancedToggled;
        public event Action OpenFolderRequested;
        public event Action ChangeRequested;

        private readonly Label _lblEmptyBig, _lblEmptyHint, _lblGuidanceStatus, _lblReadyLine, _lblPreflight;
        private readonly InkCombo _cmbModels;
        private readonly InkButton _btnAddModel, _btnRemoveModel, _btnAdvanced, _btnLocate, _btnPrepare, _btnHowTo,
            _btnBrowseDl, _btnScan, _btnUseFolder, _btnChange, _btnOpenFolder;
        private readonly FieldBox _dlField = new FieldBox(28);
        private readonly TextBox _tbDlFolder;
        private readonly Panel _pnlEmpty, _pnlGuidance, _pnlSteps, _pnlReady;
        private readonly Label[] _stepNames = new Label[4];
        private readonly Label[] _stepStates = new Label[4];
        private readonly InkChip[] _partChips = new InkChip[5];
        private readonly List<LinkLabel> _links = new List<LinkLabel>();
        private bool _updatingRegistry;

        private static readonly string[] StepNames = { "Split raw GGUF", "IQ pack experts", "MTP draft", "Expert profile" };
        private static readonly string[] PartNames = { "Pack", "Model GGUF", "PLE", "Python", "Profile / MTP" };

        public ModelCard() : base("MODEL PROFILE")
        {
            CardFill = Theme.Surface;
            CardBorder = Theme.LineSoft;
            BackColor = Theme.Surface;
            HeaderHeight = 40;
            HeaderPad = 14;
            Height = 166;
            Padding = new Padding(14, 42, 14, 12);

            // Header widgets, laid out right-to-left by InkCard: Remove | + Add | model picker.
            _btnAdvanced = new InkButton { Text = "Paths", Kind = ButtonKind.Ghost, Font = Fonts.UISemi(11f), Visible = false };
            _btnRemoveModel = new InkButton { Text = "Remove", Kind = ButtonKind.Ghost, Font = Fonts.UISemi(11f), SurfaceOverride = Theme.Surface };
            _btnAddModel = new InkButton { Text = "+ Add", Kind = ButtonKind.Secondary, Font = Fonts.UISemi(11f), SurfaceOverride = Theme.Surface };
            _cmbModels = new InkCombo(false) { Font = Fonts.UI(Theme.FsMd, FontStyle.Regular) };
            _btnAdvanced.Click += delegate { if (AdvancedToggled != null) AdvancedToggled(); };
            _btnRemoveModel.Click += delegate { if (RemoveModelRequested != null) RemoveModelRequested(); };
            _btnAddModel.Click += delegate { if (AddModelRequested != null) AddModelRequested(); };
            _cmbModels.SelectedIndexChanged += delegate
            {
                if (_updatingRegistry) return;
                int i = _cmbModels.SelectedIndex;
                if (i >= 0 && RegistryChanged != null) RegistryChanged(i);
            };
            _btnRemoveModel.Enabled = false;
            AddHeader(_btnRemoveModel, 60, 26);
            AddHeader(_btnAddModel, 54, 26);
            AddHeader(_cmbModels, 198, 26);

            // ── Empty ───────────────────────────────────────────────────────────────────────
            _pnlEmpty = MakeBodyPanel();
            _lblEmptyBig = new Label
            {
                Text = "No model loaded",
                AutoSize = false,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UISemi(20f),
                ForeColor = Theme.Text,
                BackColor = Theme.Surface
            };
            _lblEmptyHint = new Label
            {
                Text = "Open a pack, .fq4.json, .strata, or direct GGUF — or pick a model preset.",
                AutoSize = false,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UI(12.5f, FontStyle.Regular),
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface
            };
            _btnLocate = new InkButton { Text = "Open prepared folder…", Kind = ButtonKind.Primary, Height = 32 };
            _btnPrepare = new InkButton { Text = "Split Qwen4 GGUF…", Kind = ButtonKind.Secondary, Height = 32 };
            _btnHowTo = new InkButton { Text = "How to get a model?", Kind = ButtonKind.Blue, Height = 32 };
            _btnLocate.Click += delegate { if (LocateRequested != null) LocateRequested(); };
            _btnPrepare.Click += delegate { if (PrepareRequested != null) PrepareRequested(); };
            _btnHowTo.Click += delegate { SetState(CardState.Guidance); };
            _pnlEmpty.Controls.Add(_lblEmptyBig);
            _pnlEmpty.Controls.Add(_lblEmptyHint);
            _pnlEmpty.Controls.Add(_btnLocate);
            _pnlEmpty.Controls.Add(_btnPrepare);
            _pnlEmpty.Controls.Add(_btnHowTo);
            _pnlEmpty.Layout += delegate
            {
                int w = _pnlEmpty.ClientSize.Width;
                _lblEmptyBig.SetBounds(0, 4, w, 28);
                _lblEmptyHint.SetBounds(1, 33, w - 2, 18);
                int y = 60, gap = 8;
                int bw = Math.Max(120, (w - gap * 2) / 3);
                _btnLocate.SetBounds(0, y, bw, 32);
                _btnPrepare.SetBounds(bw + gap, y, bw, 32);
                _btnHowTo.SetBounds((bw + gap) * 2, y, Math.Max(120, w - (bw + gap) * 2), 32);
            };

            // ── Guidance ────────────────────────────────────────────────────────────────────
            _pnlGuidance = MakeBodyPanel();
            _pnlGuidance.Controls.Add(MakeLink("ISTA-DASLab · Qwen3.8-Flash-Next (recommended)", "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"));
            _pnlGuidance.Controls.Add(MakeLink("Unsloth · same model, more bits", "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF"));
            _pnlGuidance.Controls.Add(MakeLink("Gyro · memory-saving fallback (slower)", "https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF"));
            _tbDlFolder = _dlField.Inner;
            var lblDl = new Label
            {
                Text = "Download folder",
                AutoSize = false,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UI(Theme.FsSm, FontStyle.Regular),
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface
            };
            _btnBrowseDl = new InkButton { Text = "Browse…", Kind = ButtonKind.Secondary, Height = 28 };
            _btnScan = new InkButton { Text = "Scan & verify", Kind = ButtonKind.Secondary, Height = 28 };
            _btnUseFolder = new InkButton { Text = "Use this folder", Kind = ButtonKind.Primary, Height = 28 };
            _btnBrowseDl.Click += delegate
            {
                using (var fbd = new FolderBrowserDialog())
                {
                    if (fbd.ShowDialog(this) == DialogResult.OK) _tbDlFolder.Text = fbd.SelectedPath;
                }
            };
            _btnScan.Click += delegate
            {
                if (GuidanceScanRequested != null) GuidanceScanRequested(_tbDlFolder.Text.Trim());
            };
            _btnUseFolder.Click += delegate
            {
                string f = _tbDlFolder.Text.Trim();
                if (f.Length > 0 && UseFolderRequested != null) UseFolderRequested(f);
            };
            _lblGuidanceStatus = new Label
            {
                Text = "",
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UI(Theme.FsSm, FontStyle.Regular),
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface
            };
            _pnlGuidance.Controls.Add(lblDl);
            _pnlGuidance.Controls.Add(_dlField);
            _pnlGuidance.Controls.Add(_btnBrowseDl);
            _pnlGuidance.Controls.Add(_btnScan);
            _pnlGuidance.Controls.Add(_btnUseFolder);
            _pnlGuidance.Controls.Add(_lblGuidanceStatus);
            Label capDl = lblDl;
            _pnlGuidance.Layout += delegate
            {
                int w = _pnlGuidance.ClientSize.Width;
                for (int i = 0; i < _links.Count; i++)
                    _links[i].Location = new Point(0, i * 20);
                int y = 62;
                capDl.SetBounds(0, y, 98, 28);
                _dlField.SetBounds(100, y, 144, 28);
                _btnBrowseDl.SetBounds(250, y, 62, 28);
                _btnScan.SetBounds(318, y, 86, 28);
                _btnUseFolder.SetBounds(410, y, 102, 28);
                _lblGuidanceStatus.SetBounds(0, y + 31, w, 17);
            };

            // ── Steps ───────────────────────────────────────────────────────────────────────
            _pnlSteps = MakeBodyPanel();
            for (int i = 0; i < 4; i++)
            {
                _stepNames[i] = new Label
                {
                    Text = (i + 1) + ". " + StepNames[i],
                    AutoSize = false,
                    TextAlign = ContentAlignment.MiddleLeft,
                    Font = Fonts.UISemi(Theme.FsMd),
                    ForeColor = Theme.Text,
                    BackColor = Theme.Surface
                };
                _stepStates[i] = new Label
                {
                    Text = "waiting",
                    AutoSize = false,
                    TextAlign = ContentAlignment.MiddleRight,
                    Font = Fonts.UI(Theme.FsSm, FontStyle.Regular),
                    ForeColor = Theme.Muted,
                    BackColor = Theme.Surface
                };
                _pnlSteps.Controls.Add(_stepNames[i]);
                _pnlSteps.Controls.Add(_stepStates[i]);
            }
            _pnlSteps.Layout += delegate
            {
                int w = _pnlSteps.ClientSize.Width;
                for (int i = 0; i < 4; i++)
                {
                    int y = 2 + i * 25;
                    _stepNames[i].SetBounds(0, y, w - 130, 22);
                    _stepStates[i].SetBounds(w - 130, y, 130, 22);
                }
            };

            // ── Ready ───────────────────────────────────────────────────────────────────────
            _pnlReady = MakeBodyPanel();
            for (int i = 0; i < 5; i++)
            {
                InkChip chip = new InkChip(PartNames[i]);
                _partChips[i] = chip;
                _pnlReady.Controls.Add(chip);
            }
            _lblReadyLine = new Label
            {
                Text = "",
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UI(11.5f, FontStyle.Regular),
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface
            };
            _lblPreflight = new Label
            {
                Text = "",
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft,
                Font = Fonts.UISemi(Theme.FsMd),
                ForeColor = Theme.Ok,
                BackColor = Theme.Surface
            };
            _btnChange = new InkButton { Text = "Change model…", Kind = ButtonKind.Secondary, Height = 28 };
            _btnOpenFolder = new InkButton { Text = "Open folder", Kind = ButtonKind.Ghost, Height = 28 };
            _btnChange.Click += delegate { if (ChangeRequested != null) ChangeRequested(); };
            _btnOpenFolder.Click += delegate { if (OpenFolderRequested != null) OpenFolderRequested(); };
            _pnlReady.Controls.Add(_lblReadyLine);
            _pnlReady.Controls.Add(_lblPreflight);
            _pnlReady.Controls.Add(_btnChange);
            _pnlReady.Controls.Add(_btnOpenFolder);
            _pnlReady.Layout += delegate
            {
                int w = _pnlReady.ClientSize.Width;
                int x = 0;
                for (int i = 0; i < 5; i++)
                {
                    _partChips[i].Location = new Point(x, 0);
                    x += _partChips[i].Width + 6;
                }
                _lblReadyLine.SetBounds(1, 26, w - 2, 18);
                _lblPreflight.SetBounds(1, 46, w - 2, 18);
                _btnChange.SetBounds(0, 72, 118, 28);
                _btnOpenFolder.SetBounds(124, 72, 96, 28);
            };

            Controls.Add(_pnlEmpty);
            Controls.Add(_pnlGuidance);
            Controls.Add(_pnlSteps);
            Controls.Add(_pnlReady);
            SetState(CardState.Empty);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            System.Drawing.Graphics g = e.Graphics;
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            g.Clear(Ink.ParentBg(this));
            RectangleF r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (System.Drawing.Drawing2D.GraphicsPath p = Ink.RoundRect(r, 8f))
            {
                using (var br = new SolidBrush(Theme.Surface)) g.FillPath(br, p);
                using (var pen = new Pen(Theme.LineSoft, 1f)) g.DrawPath(pen, p);
            }
            if (Title.Length > 0)
            {
                g.TextRenderingHint = System.Drawing.Text.TextRenderingHint.ClearTypeGridFit;
                Ink.DrawCaps(g, Title, HeaderPad, (HeaderHeight - 10) / 2f + 1f, Theme.Faint);
            }
        }

        private Panel MakeBodyPanel()
        {
            var p = new Panel { Dock = DockStyle.Fill, BackColor = Theme.Surface, Visible = false };
            return p;
        }

        private LinkLabel MakeLink(string text, string url)
        {
            var l = new LinkLabel
            {
                Text = text,
                AutoSize = true,
                LinkColor = Theme.Storage,
                ActiveLinkColor = Color.White,
                VisitedLinkColor = Theme.Storage,
                LinkBehavior = LinkBehavior.HoverUnderline,
                BackColor = Theme.Surface,
                Font = Fonts.UISemi(Theme.FsMd)
            };
            string target = url;
            l.LinkClicked += delegate
            {
                try { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(target) { UseShellExecute = true }); }
                catch { }
            };
            _links.Add(l);
            return l;
        }

        // ── Form-facing API ───────────────────────────────────────────────────────────────
        public void SetAdvanced(bool open)
        {
            string t = open ? "Hide paths" : "Advanced…";
            if (_btnAdvanced.Text != t) _btnAdvanced.Text = t;
        }

        public void SetState(CardState s)
        {
            _pnlEmpty.Visible = s == CardState.Empty;
            _pnlGuidance.Visible = s == CardState.Guidance;
            _pnlSteps.Visible = s == CardState.Steps;
            _pnlReady.Visible = s == CardState.Ready;
            if (s == CardState.Ready) _pnlReady.PerformLayout();
            if (s == CardState.Guidance) _pnlGuidance.PerformLayout();
        }

        public void SetRegistry(List<string> names, int selected)
        {
            _updatingRegistry = true;
            try
            {
                _cmbModels.Items.Clear();
                if (names != null)
                {
                    foreach (string n in names) _cmbModels.Items.Add(n);
                }
                bool hasSelection = names != null && selected >= 0 && selected < names.Count;
                if (hasSelection)
                {
                    _cmbModels.SelectedIndex = selected;
                    _cmbModels.Text = names[selected];
                }
                else
                {
                    _cmbModels.SelectedIndex = -1;
                    _cmbModels.Text = "No models yet";
                    _btnRemoveModel.Enabled = false;
                }
                _btnRemoveModel.Enabled = hasSelection;
                _cmbModels.Invalidate();
            }
            finally { _updatingRegistry = false; }
        }

        public void SetSteps(bool[] done, int current)
        {
            for (int i = 0; i < 4; i++)
            {
                bool d = done != null && i < done.Length && done[i];
                _stepStates[i].Text = d ? "done" : (i == current ? "working…" : "waiting");
                _stepStates[i].ForeColor = d ? Theme.Ok : (i == current ? Theme.Compute : Theme.Muted);
            }
        }

        public void SetParts(bool[] ok)
        {
            for (int i = 0; i < 5; i++)
            {
                bool has = ok != null && i < ok.Length && ok[i];
                _partChips[i].On = has;
            }
            _pnlReady.PerformLayout();
        }

        public void SetReadyLine(string text) { _lblReadyLine.Text = text; }
        public void SetGuidanceStatus(string text, Color color) { _lblGuidanceStatus.Text = text; _lblGuidanceStatus.ForeColor = color; }
        public void SetPreflight(string text, Color color) { _lblPreflight.Text = text; _lblPreflight.ForeColor = color; }
        public void SetDlFolder(string path) { _tbDlFolder.Text = path; }
        public string DlFolder { get { return _tbDlFolder.Text.Trim(); } }
    }
}
