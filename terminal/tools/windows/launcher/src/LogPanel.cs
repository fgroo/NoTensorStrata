using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Text;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Scrollable, colour-coded terminal surface with ANSI/CR sanitization,
    // bounded ring replay across lazy WinForms handle creation, and auto-follow.
    // CPU-rasterised only.
    internal sealed class LogPanel : UserControl
    {
        private const int MaxLines = 5000;
        private static readonly Regex AnsiRe = new Regex(
            @"\x1B(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1B]*(?:\x07|\x1B\\)|[@-Z\\-_])",
            RegexOptions.Compiled);

        private readonly RichTextBox _box;
        private readonly List<string> _ring = new List<string>();
        private readonly List<string> _times = new List<string>();
        private readonly List<Color> _colors = new List<Color>();
        private bool _follow = true;
        private bool _appending;

        public int LineCount { get { return _ring.Count; } }

        public LogPanel()
        {
            BackColor = Theme.LogBg;
            Padding = new Padding(12, 8, 6, 8);
            _box = new RichTextBox
            {
                Dock = DockStyle.Fill,
                ReadOnly = true,
                BackColor = Theme.LogBg,
                ForeColor = Theme.LogText,
                Font = Fonts.MonoFont(11.5f),
                BorderStyle = BorderStyle.None,
                WordWrap = true,
                DetectUrls = false,
                ScrollBars = RichTextBoxScrollBars.Vertical
            };
            Controls.Add(_box);

            _box.HandleCreated += delegate { ReplayIfEmpty(); };
            _box.MouseWheel += delegate { _follow = AtBottom(); };
            _box.MouseUp += delegate { _follow = AtBottom(); };
            _box.VScroll += delegate { _follow = AtBottom(); };
        }

        public static string SanitizeLine(string raw)
        {
            if (string.IsNullOrEmpty(raw)) return "";
            string s = AnsiRe.Replace(raw, "");
            if (s.IndexOf('\r') >= 0)
            {
                s = s.Replace("\r\n", "\n");
                int cr = s.LastIndexOf('\r');
                if (cr >= 0 && cr + 1 < s.Length) s = s.Substring(cr + 1);
                else s = s.Replace("\r", "");
            }
            StringBuilder sb = null;
            for (int i = 0; i < s.Length; i++)
            {
                char ch = s[i];
                if (ch < 0x20 && ch != '\t')
                {
                    if (sb == null) { sb = new StringBuilder(s.Length); sb.Append(s, 0, i); }
                    continue;
                }
                if (sb != null) sb.Append(ch);
            }
            return sb != null ? sb.ToString() : s;
        }

        private bool AtBottom()
        {
            return _box.SelectionStart >= _box.TextLength - 4;
        }

        private void ReplayIfEmpty()
        {
            if (!_box.IsHandleCreated || _box.TextLength > 0 || _ring.Count == 0) return;
            _appending = true;
            try
            {
                for (int i = 0; i < _ring.Count; i++)
                    WriteStructuredLine(_times[i], _ring[i], _colors[i]);
                if (_follow)
                {
                    _box.SelectionStart = _box.TextLength;
                    _box.ScrollToCaret();
                }
            }
            finally { _appending = false; }
        }

        public void Append(string line, Color color)
        {
            if (IsDisposed) return;
            if (InvokeRequired) { try { BeginInvoke(new Action<string, Color>(Append), line, color); } catch { } return; }

            string clean = SanitizeLine(line);
            string ts = DateTime.Now.ToString("HH:mm:ss", CultureInfo.InvariantCulture);
            _ring.Add(clean);
            _times.Add(ts);
            _colors.Add(color);
            if (_ring.Count > MaxLines)
            {
                int drop = _ring.Count - MaxLines;
                _ring.RemoveRange(0, drop);
                _times.RemoveRange(0, drop);
                _colors.RemoveRange(0, drop);
                TrimIfNeeded();
            }
            if (_box.IsHandleCreated) AppendColoured(ts, clean, color);
        }

        public void AppendInfo(string line) { Append(line, Theme.LogLevelInfo); }
        public void AppendOk(string line) { Append(line, Theme.LogLevelOk); }
        public void AppendWarn(string line) { Append(line, Theme.LogLevelWarn); }
        public void AppendErr(string line) { Append(line, Theme.LogLevelErr); }

        private void WriteStructuredLine(string ts, string line, Color color)
        {
            _box.SelectionStart = _box.TextLength;
            _box.SelectionLength = 0;
            _box.SelectionColor = Theme.Faint;
            _box.AppendText(ts + "  ");

            string body = line;
            if (!string.IsNullOrEmpty(line) && line[0] == '[')
            {
                int close = line.IndexOf(']');
                if (close > 1 && close <= 24)
                {
                    string tag = line.Substring(0, close + 1);
                    body = line.Substring(close + 1);
                    _box.SelectionStart = _box.TextLength;
                    _box.SelectionLength = 0;
                    _box.SelectionColor = (color == Theme.LogLevelInfo) ? Theme.Muted : color;
                    _box.AppendText(tag);
                }
            }

            _box.SelectionStart = _box.TextLength;
            _box.SelectionLength = 0;
            _box.SelectionColor = (color == Theme.LogLevelInfo) ? Theme.LogText : color;
            _box.AppendText(body + Environment.NewLine);
        }

        private void AppendColoured(string ts, string line, Color color)
        {
            _appending = true;
            try
            {
                WriteStructuredLine(ts, line, color);
                if (_follow)
                {
                    _box.SelectionStart = _box.TextLength;
                    _box.ScrollToCaret();
                }
            }
            finally { _appending = false; }
        }

        private void TrimIfNeeded()
        {
            if (_appending || !_box.IsHandleCreated) return;
            if (_box.Lines.Length <= MaxLines + 50) return;
            _box.Clear();
            ReplayIfEmpty();
        }

        public void CopyAll()
        {
            try
            {
                string txt = _box.IsHandleCreated && _box.TextLength > 0
                    ? _box.Text
                    : string.Join(Environment.NewLine, _ring.ToArray());
                Clipboard.SetText(txt);
            }
            catch { }
        }

        public void Clear()
        {
            _ring.Clear();
            _times.Clear();
            _colors.Clear();
            _follow = true;
            if (_box.IsHandleCreated) _box.Clear();
        }
    }

    // Unified framed console component shared by Setup and Launched -> Logs:
    // top hairline rule, tracked CONSOLE title + live line count, Copy/Clear ConsoleBtn actions,
    // and a 1px bordered LogPanel surface.
    internal sealed class ConsoleLogBox : Panel
    {
        public event Action CopyRequested;
        public event Action ClearRequested;

        private readonly LogPanel _log;
        private readonly Panel _header;
        private readonly ConsoleBtn _btnCopy;
        private readonly ConsoleBtn _btnClear;
        private readonly Panel _logWrap;
        private readonly Color _surface;
        private readonly Color _border;
        private readonly bool _showTopLine;
        private string _title;
        private int _count;

        public LogPanel Log { get { return _log; } }

        public ConsoleLogBox(string title, Color surface, Color border, bool showTopLine, int padX, int padBot)
        {
            _title = title ?? "CONSOLE";
            _surface = surface;
            _border = border;
            _showTopLine = showTopLine;
            BackColor = surface;
            Padding = new Padding(padX, 0, padX, padBot);
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);

            _header = new Panel { Dock = DockStyle.Top, Height = 36, BackColor = surface };
            _header.Paint += PaintHeader;

            _btnCopy = new ConsoleBtn { Text = "Copy", Size = new Size(62, 24), BackColor = surface, Font = Fonts.UISemi(11.5f) };
            _btnClear = new ConsoleBtn { Text = "Clear", Size = new Size(62, 24), BackColor = surface, Font = Fonts.UISemi(11.5f) };
            _btnCopy.Click += delegate { if (CopyRequested != null) CopyRequested(); else _log.CopyAll(); };
            _btnClear.Click += delegate { if (ClearRequested != null) ClearRequested(); else { _log.Clear(); SetCount(0); } };
            _header.Controls.Add(_btnCopy);
            _header.Controls.Add(_btnClear);
            _header.Resize += delegate { LayoutHeaderButtons(); };

            _logWrap = new Panel { Dock = DockStyle.Fill, BackColor = border, Padding = new Padding(1) };
            _log = new LogPanel { Dock = DockStyle.Fill };
            _logWrap.Controls.Add(_log);

            Controls.Add(_logWrap);
            Controls.Add(_header);
            LayoutHeaderButtons();
        }

        public void SetCount(int count)
        {
            if (_count == count) return;
            _count = count;
            _header.Invalidate();
        }

        private void LayoutHeaderButtons()
        {
            int y = (_header.Height - 24) / 2;
            _btnClear.Location = new Point(_header.Width - 62, y);
            _btnCopy.Location = new Point(_header.Width - 130, y);
        }

        private void PaintHeader(object sender, PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(_surface);
            if (_showTopLine)
            {
                using (var pen = new Pen(_border, 1f))
                    g.DrawLine(pen, 0, 0.5f, _header.Width, 0.5f);
            }
            float y = (_header.Height - 10) * 0.5f + 1f;
            Ink.DrawCaps(g, _title, 0, y, Theme.Muted);
            if (_count > 0)
            {
                string ct = _count.ToString(CultureInfo.InvariantCulture) + " lines";
                TextRenderer.DrawText(g, ct, Fonts.MonoFont(10f),
                    new Rectangle(76, 0, Math.Max(40, _header.Width - 220), _header.Height), Theme.Faint,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            }
        }
    }
}
