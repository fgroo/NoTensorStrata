using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    internal static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        private static int Main(string[] args)
        {
            SetProcessDPIAware();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool smokeUi = false;
            bool expandOpt = false;
            string testConfig = null;
            string screenshotPath = null;
            string deviceClass = "";
            string screenArg = "";
            string wizardFolder = "";
            int wizardStepArg = -1;
            int setupTabArg = -1;
            string launchedTab = "";
            bool hexActive = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (string.Equals(args[i], "--smoke-ui", StringComparison.OrdinalIgnoreCase))
                    smokeUi = true;
                else if (string.Equals(args[i], "--expand-optional", StringComparison.OrdinalIgnoreCase))
                    expandOpt = true;
                else if (string.Equals(args[i], "--hex-active", StringComparison.OrdinalIgnoreCase))
                    hexActive = true;
                else if (string.Equals(args[i], "--test-config", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    testConfig = args[++i];
                else if (string.Equals(args[i], "--screenshot", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    screenshotPath = args[++i];
                else if (string.Equals(args[i], "--device", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    deviceClass = args[++i];
                else if (string.Equals(args[i], "--screen", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    screenArg = args[++i];
                else if (string.Equals(args[i], "--wizard-folder", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    wizardFolder = args[++i];
                else if (string.Equals(args[i], "--wizard-step", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                { int ws; if (int.TryParse(args[++i], out ws)) wizardStepArg = ws; }
                else if (string.Equals(args[i], "--setup-tab", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                { int st; if (int.TryParse(args[++i], out st)) setupTabArg = st; }
                else if (string.Equals(args[i], "--launched-tab", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    launchedTab = args[++i];
            }

            string deviceNorm = "";
            if (string.Equals(deviceClass, "laptop", StringComparison.OrdinalIgnoreCase)) deviceNorm = "Laptop";
            else if (string.Equals(deviceClass, "desktop", StringComparison.OrdinalIgnoreCase)) deviceNorm = "Desktop";
            using (var form = new LauncherForm(smokeUi, testConfig, screenshotPath, expandOpt, deviceNorm, screenArg, wizardFolder, launchedTab, hexActive, wizardStepArg, setupTabArg))
            {
                Application.Run(form);
                if (form.ExitCode != 0) return form.ExitCode;
            }
            return 0;
        }
    }

    internal sealed partial class LauncherForm : Form
    {
        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AttachConsole(uint dwProcessId);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool FreeConsole();

        private delegate bool ConsoleCtrlDelegate(uint ctrlType);
        private static readonly ConsoleCtrlDelegate IgnoreCtrlHandler = delegate(uint ctrlType) { return true; };

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetConsoleCtrlHandler(ConsoleCtrlDelegate handlerRoutine, bool add);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool GenerateConsoleCtrlEvent(uint dwCtrlEvent, uint dwProcessGroupId);

        private const uint CTRL_C_EVENT = 0;
        private const uint CTRL_BREAK_EVENT = 1;
        private volatile bool _serverStopping;

        private readonly List<Action> _pendingUi = new List<Action>();

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            // Dark title bar on Windows 10 20H1+ (attr 20) / 11; ignored elsewhere.
            try
            {
                int one = 1;
                if (DwmSetWindowAttribute(Handle, 20, ref one, 4) != 0)
                    DwmSetWindowAttribute(Handle, 19, ref one, 4);
            }
            catch { }
            FlushPendingUi();
        }

        // Marshal work to the UI thread. Background probes can finish before the handle exists
        // (early in startup); those callbacks are queued and flushed on OnHandleCreated.
        private void PostToUi(Action a)
        {
            if (a == null || IsDisposed) return;
            if (IsHandleCreated)
            {
                try { BeginInvoke(a); } catch { }
                return;
            }
            lock (_pendingUi) _pendingUi.Add(a);
        }

        private void FlushPendingUi()
        {
            Action[] copy;
            lock (_pendingUi)
            {
                if (_pendingUi.Count == 0) return;
                copy = _pendingUi.ToArray();
                _pendingUi.Clear();
            }
            foreach (Action a in copy)
            {
                try { BeginInvoke(a); } catch { }
            }
        }

        private readonly string _binDir;
        private readonly string _repoRoot;
        private readonly string _stateDir;
        private readonly string _stateFile;
        private readonly bool _smokeUi;
        private readonly string _testConfig;
        private readonly string _screenshotPath;
        private bool _isLoadingState;
        public int ExitCode { get; private set; }
        private readonly string _deviceClassArg;

        private RadioButton _rbFast;
        private RadioButton _rbStrict;
        private RadioButton _rbCustom;
        private bool _updatingPreset;

        private TextBox _tbPack;
        private TextBox _tbTrunk;
        private TextBox _tbPle;
        private TextBox _tbProfile;
        private TextBox _tbMtp;
        private TextBox _tbTokenizer;
        private TextBox _tbMmproj;
        private TextBox _tbVisionExe;
        private TextBox _tbPythonExe;

        private CheckBox _cbUseDenseSameAsTrunk;
        private CheckBox _cbNoPle;
        private InkCombo _cmbPleIo;
        private CheckBox _cbEnableMtp;
        private InkCombo _cmbDrafter;
        private CheckBox _cbDraftBuiltin;
        private Panel _specMinPRow;
        private InkSpin _nudSpec;
        private TextBox _tbSpecMinP;
        private CheckBox _cbVision;
        private InkButton _btnSetupVenv;

        private InkCombo _cmbKv;
        private InkCombo _cmbMaxCtx;
        private InkCombo _cmbKvRes;
        private InkSpin _nudPrefill;
        private InkSpin _nudVramRes;
        private InkSpin _nudConvCache;
        private InkSpin _nudParallel;
        private InkCombo _cmbEffort;

        private CheckBox _cbExperimental;
        private CheckBox _cbPrefillMmq;
        private CheckBox _cbDenseI8;
        private CheckBox _cbExpdec;
        private CheckBox _cbExpdecDown;
        private CheckBox _cbLayerMajor;
        private InkSpin _nudExpdecR;
        private InkSpin _nudExpdecDR;
        private InkSpin _nudExpdecMinB;
        private CheckBox _cbProvenSafe;
        private CheckBox _cbShStreamOff;
        private CheckBox _cbDeterministic;
        private InkSpin _nudArenaPin;
        private InkSpin _nudRamKeep;

        private TextBox _tbHost;
        private InkSpin _nudPort;
        private CheckBox _cbOpenBrowser;

        private InkButton _btnStart;
        private InkButton _btnStop;
        private InkButton _btnOpenUi;
        private InkButton _btnLargePages;
        private InkButton _btnBenchmark;
        private InkButton _btnTuneRocblas;
        private Label _lblLargePages;
        private Label _lblRocblasTuning;
        private Label _lblEndpoint;
        private StatusPill _lblStatus;
        private LogPanel _logBox;
        private MachineGraph _graph;
        private InkCombo _cmbDeviceClass;
        private volatile bool _benchmarkRunning;
        private volatile bool _tuneRocblasRunning;
        private volatile bool _serverLaunchActive;
        private bool _dismissedMissingTuningPrompt;
        private string _rocblasArch = "";
        private string _rocblasMp = "";
        private string _rocblasVersionTag = "";
        private string _rocblasLibSha16 = "";
        private string _rocblasTunerExe = "";
        private string _rocblasTunerVer = "";
        private string _rocblasTablesOutDir = "";
        private string[] _rocblasTuneArgs = new string[0];
        private bool _rocblasNeedsCustomCases;
        private string _rocblasTableStatus = "checking";
        private string _detectedVramText = "";
        private string _detectedArch = "";
        private double _detectedTotalRamGib;

        private InkStack _leftStack;
        private InkStack _rightStack;
        private Panel _graphCard;
        private int _liveStage;
        private float _liveRamFrac;
        private string _liveRamText = "";
        private float _liveVramFrac;
        private string _liveVramText = "";
        private Panel _launchStrip;
        private Panel _setupCtrlCard;
        private Label _lblCliPreview;
        private Label _lblPresetSummary;
        private ConsoleTabBar _setupTabs;
        private Panel _setupTabHost;
        private Panel[] _setupTabPanels;
        private Label _lblMemHint;
        private ConsoleLogBox _consoleBox;
        private InkCard _modelFilesCard;
        private InkCard _modelGroupRef;
        private Panel _modelBody;
        private Panel _optionalPanel;
        private ModelCard _modelCard;
        private InkButton _btnToggleOptional;
        private bool _showOptional;
        private bool _modelAdvanced;
        private readonly List<string[]> _models = new List<string[]>();
        private int _currentModel = -1;
        private string _activeModelFamily = "";
        private string _uiPresetKey = "balanced";
        private readonly Dictionary<string, Dictionary<string, object>> _profileCache = new Dictionary<string, Dictionary<string, object>>(StringComparer.OrdinalIgnoreCase);
        private Label _lblPresetHint;
        private System.Windows.Forms.Timer _dlWatchTimer;
        private string _dlWatchFolder = "";

        // Four-screen shell: Getting Started wizard / Setup / Launched dashboard / Presets library.
        private Panel _screenHost;
        private Panel _setupScreen;
        private GettingStartedScreen _wizard;
        private LaunchedScreen _launched;
        private PresetsScreen _presets;
        private NavTabs _nav;
        private SetupNudge _nudge;
        private bool _nudgeShown;
        private int _currentScreen = -1;
        private Panel _transitionOverlay;
        private Bitmap _transitionBmp;
        private System.Windows.Forms.Timer _transitionTimer;
        private float _transitionT;
        private int _transitionDir = 1;
        private int _wizardStep;
        private bool _wizardDone;
        private bool _wizardDoneLoaded;
        private bool _closing;
        private bool _launchedPreview;
        private readonly string _screenArg;
        private readonly string _wizardFolderArg;
        private readonly string _launchedTabArg;
        private readonly bool _hexActiveArg;
        private readonly int _wizardStepArg;
        private readonly int _setupTabArg;
        private string _detectedPyVersion = "";
        private bool _metricsPolling;
        private int _expertHeatTick;
        private double _bestDecodeSeen;
        private double _bestPrefillSeen;
        private DateTime _launchStartedUtc;
        private System.Windows.Forms.Timer _sessionTimer;

        // One-time check states surfaced by the wizard + nudge.
        private bool _venvBusy;
        private bool _prepRunning;
        private bool[] _prepDone = new bool[] { false, false, false, false };
        private int _prepCurrent;
        private string _tuneBadge = "";
        private bool _lpActive;
        private bool _lpBusy;
        private bool _lpAssigned;
        private bool _lpGrantedPending;
        private bool _lpGrantRunOk;
        private bool _lpNotifyAfterProbe;
        private int _lpMinKb = 4;
        private string _lpDetail = "";

        private const int ModelFilesCollapsedH = 178;
        private const int ModelFilesExpandedH = 350;
        private const int PathLabelW = 112;

        private sealed class PathRow
        {
            public Panel Row;
            public Label Label;
            public FieldBox Field;
            public Panel Extra;
            public InkButton Browse;
            public int ExtraWidth;
        }
        private PathRow[] _coreRows;
        private PathRow[] _optRows;

        private Process _serverProc;
        private CancellationTokenSource _healthCts;
        private CancellationTokenSource _telemetryCts;
        private double _lastTokS;

        private static readonly Color BgDark = Theme.Bg;
        private static readonly Color PanelDark = Theme.Surface;
        private static readonly Color InputDark = Theme.Surface2;
        private static readonly Color BorderDark = Theme.Line;
        private static readonly Color TextLight = Theme.Text;
        private static readonly Color MutedText = Theme.Muted;
        private static readonly Color AccentGreen = Theme.Ok;
        private static readonly Color AccentBlue = Theme.Storage;
        private static readonly Color AccentRed = Theme.Err;

        public LauncherForm(bool smokeUi, string testConfig, string screenshotPath, bool expandOpt, string deviceClassArg, string screenArg, string wizardFolderArg = "", string launchedTabArg = "", bool hexActiveArg = false, int wizardStepArg = -1, int setupTabArg = -1)
        {
            _smokeUi = smokeUi;
            _testConfig = testConfig;
            _screenshotPath = screenshotPath;
            _deviceClassArg = deviceClassArg;
            _screenArg = screenArg ?? "";
            _wizardFolderArg = wizardFolderArg ?? "";
            _launchedTabArg = launchedTabArg ?? "";
            _hexActiveArg = hexActiveArg;
            _wizardStepArg = wizardStepArg;
            _setupTabArg = setupTabArg;
            _binDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            _repoRoot = ResolveRepoRoot(_binDir);
            _stateDir = ResolveStateDir();
            _stateFile = Path.Combine(_stateDir, "launcher_state.json");

            Text = "NoTensorStrata Launcher — AMD RDNA1/2";
            Size = new Size(1280, 855);
            MinimumSize = new Size(1100, 745);
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = BgDark;
            ForeColor = TextLight;
            Font = Fonts.UI(Theme.FsBody, FontStyle.Regular);
            try { Icon = Ink.MakeAppIcon(); } catch { }

            BuildUi();
            ApplyPresetFast();
            AutoDetectPython();
            LoadState();
            AutoFillVisionExe(false);
            if (expandOpt) SetOptionalExpanded(true);
            HookAutoPersist();
            _tbPythonExe.TextChanged += delegate { if (!_isLoadingState) RefreshGuide(); };
            RefreshLargePagesStatusAsync();
            RefreshRocblasTuningStatusAsync(true);
            DetectDeviceClass();
            _detectedTotalRamGib = ReadTotalRamGib();
            if (_detectedTotalRamGib > 0 && _detectedTotalRamGib < 20.0 && !_isLoadingState)
            {
                int safePin = Math.Max(0, (int)Math.Floor(_detectedTotalRamGib - 8.0));
                if (_nudArenaPin.Value > safePin) SetNumClamped(_nudArenaPin, safePin);
            }
            ProbeDeviceVramAsync();
            if (!string.IsNullOrEmpty(_deviceClassArg))
                _cmbDeviceClass.SelectedIndex = string.Equals(_deviceClassArg, "Laptop", StringComparison.OrdinalIgnoreCase) ? 2 : 1;
            RefreshModelCard();
            InitializeScreens();

            _sessionTimer = new System.Windows.Forms.Timer { Interval = 1000 };
            _sessionTimer.Tick += delegate
            {
                if (_launched != null && (_serverProc != null && !_serverProc.HasExited || _launchedPreview))
                {
                    _launched.SetElapsed((int)(DateTime.UtcNow - _launchStartedUtc).TotalSeconds);
                    if (!_launchedPreview && IsServerAlive()) PollMetricsAsync();
                }
            };

            FormClosing += delegate
            {
                _closing = true;
                if (_sessionTimer != null) _sessionTimer.Stop();
                if (string.IsNullOrEmpty(_testConfig) && !_smokeUi && string.IsNullOrEmpty(_screenshotPath)) SaveState();
                StopServerInternal();
            };

            if (!_smokeUi && string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("NOTENSOR_STATE_DIR")) && Directory.Exists(@"C:\notensor-windows"))
            {
                AppendLog(@"[notice] Legacy C:\notensor-windows detected. New state dir is " + _stateDir + @" (see docs\guides\UPDATE.md before removing old files).");
            }
            if (!string.IsNullOrEmpty(_screenshotPath))
            {
                Shown += delegate
                {
                    PerformLayout();
                    Refresh();
                    BeginInvoke(new Action(delegate
                    {
                        using (var bmp = new Bitmap(Width, Height))
                        {
                            DrawToBitmap(bmp, new Rectangle(0, 0, Width, Height));
                            bmp.Save(_screenshotPath, System.Drawing.Imaging.ImageFormat.Png);
                        }
                        Close();
                    }));
                };
            }
            else if (_smokeUi)
            {
                Shown += delegate
                {
                    AppendLog("[smoke-ui] Window initialized cleanly; verifying screens and presets.");
                    ApplyPresetStrict();
                    ApplyPresetFast();
                    var cfg = BuildConfigDict(true);
                    AppendLog("[smoke-ui] Built config keys=" + cfg.Count + ", kv=" + _cmbKv.Text + " verified.");
                    foreach (int s in new int[] { 0, 1, 2, 1, 0, 1 })
                    {
                        if (s == 2) EnterLaunchedPreview();
                        ShowScreen(s);
                        Application.DoEvents();
                    }
                    ExitLaunchedPreview();
                    ShowScreen(1);
                    AppendLog("[smoke-ui] Getting Started, Setup and Launched screens rendered; closing.");
                    BeginInvoke(new Action(Close));
                };
            }
            else if (!string.IsNullOrEmpty(_testConfig))
            {
                Shown += delegate { RunAutomatedTestAsync(_testConfig); };
            }
        }

        private static string ResolveRepoRoot(string binDir)
        {
            var cur = new DirectoryInfo(binDir);
            while (cur != null)
            {
                if (File.Exists(Path.Combine(cur.FullName, "terminal", "serve", "server.py")))
                    return cur.FullName;
                cur = cur.Parent;
            }
            return Directory.GetParent(binDir) != null ? Directory.GetParent(binDir).FullName : binDir;
        }

        private static string ResolveStateDir()
        {
            string env = Environment.GetEnvironmentVariable("NOTENSOR_STATE_DIR");
            if (!string.IsNullOrWhiteSpace(env))
            {
                try { Directory.CreateDirectory(env.Trim()); } catch { }
                return env.Trim();
            }
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string dir = Path.Combine(home, ".notensor");
            try { Directory.CreateDirectory(dir); } catch { }
            return dir;
        }

        private string ResolveTheRockBin()
        {
            string trRoot = Environment.GetEnvironmentVariable("STRATA_THEROCK_ROOT");
            string[] cands = new[]
            {
                string.IsNullOrWhiteSpace(trRoot) ? "" : Path.Combine(trRoot.Trim(), "current", "bin"),
                Path.Combine(_repoRoot, "therock", "current", "bin"),
                Path.Combine(_binDir, "rocm", "bin")
            };
            foreach (string c in cands)
                if (!string.IsNullOrEmpty(c) && Directory.Exists(c)) return c;
            return Path.Combine(_binDir, "rocm", "bin");
        }

        private void BuildUi()
        {
            SuspendLayout();

            var tips = new ToolTip
            {
                AutoPopDelay = 12000,
                InitialDelay = 350,
                ReshowDelay = 120,
                ShowAlways = true
            };

            // ── Header bar: wordmark + subtitle + screen tabs + status pill ───────────────
            var header = new HeaderBar { Dock = DockStyle.Top };
            _lblStatus = new StatusPill { Text = "Idle", ForeColor = MutedText };
            _nav = new NavTabs("Getting Started", "Setup", "Launched", "Presets");
            _nav.SelectedIndexChanged += delegate(int i) { ShowScreen(i); };
            header.AttachNav(_nav);
            header.AttachStatus(_lblStatus);

            // ── Right pane: nudge + framed control/CLI preview card + framed console ─────
            var rightPane = new Panel { Dock = DockStyle.Fill, BackColor = BgDark, Padding = new Padding(14, 0, 0, 0) };
            _rightStack = new InkStack { Dock = DockStyle.Fill, Spacing = 10, Padding = new Padding(0) };

            _nudge = new SetupNudge();
            _nudge.Click += delegate { ShowScreen(0); };
            tips.SetToolTip(_nudge, "One-time setup checklist (model, Python, rocBLAS tuning, Large Pages). Click to open Getting Started.");
            _rightStack.Append(_nudge);

            _graphCard = new Panel { Height = 248, BackColor = BgDark, Padding = new Padding(0) };
            _graph = new MachineGraph { Dock = DockStyle.Fill };
            _cmbDeviceClass = new InkCombo(false);
            _cmbDeviceClass.Font = Fonts.UI(10.5f, FontStyle.Regular);
            _cmbDeviceClass.Items.AddRange(new string[] { "Auto", "Desktop", "Laptop" });
            _cmbDeviceClass.Size = new Size(88, 24);
            _cmbDeviceClass.SelectedIndexChanged += delegate
            {
                MachineGraph.DeviceClass dc = MachineGraph.DeviceClass.Auto;
                if (_cmbDeviceClass.SelectedIndex == 1) dc = MachineGraph.DeviceClass.Desktop;
                else if (_cmbDeviceClass.SelectedIndex == 2) dc = MachineGraph.DeviceClass.Laptop;
                _graph.Class = dc;
                _graph.Invalidate();
            };
            _cmbDeviceClass.SelectedIndex = 0;
            _graphCard.Controls.Add(_graph);
            _graphCard.Controls.Add(_cmbDeviceClass);
            _cmbDeviceClass.BringToFront();
            _graphCard.Layout += delegate
            {
                _cmbDeviceClass.Location = new Point(Math.Max(8, _graphCard.ClientSize.Width - _cmbDeviceClass.Width - 10), 8);
            };

            // Framed Control + Live CLI Preview Card
            _setupCtrlCard = new Panel { Height = 122, BackColor = BgDark };
            _setupCtrlCard.Paint += delegate(object s, PaintEventArgs pe)
            {
                Graphics g = pe.Graphics;
                g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
                g.Clear(BgDark);
                RectangleF cr = new RectangleF(0.5f, 0.5f, _setupCtrlCard.Width - 1f, _setupCtrlCard.Height - 1f);
                using (System.Drawing.Drawing2D.GraphicsPath p = Ink.RoundRect(cr, 8f))
                {
                    using (var br = new SolidBrush(Theme.Surface)) g.FillPath(br, p);
                    using (var pen = new Pen(Theme.LineSoft, 1f)) g.DrawPath(pen, p);
                }
                RectangleF cmdR = new RectangleF(14.5f, 56.5f, Math.Max(40f, _setupCtrlCard.Width - 29f), 51f);
                using (System.Drawing.Drawing2D.GraphicsPath cp = Ink.RoundRect(cmdR, 5f))
                {
                    using (var cb = new SolidBrush(Color.FromArgb(0x09, 0x0a, 0x0a))) g.FillPath(cb, cp);
                    using (var cpen = new Pen(Theme.LineSoft, 1f)) g.DrawPath(cpen, cp);
                }
            };

            _launchStrip = new Panel { BackColor = Theme.Surface };
            _btnStart = new InkButton { Text = "Start Server", Kind = ButtonKind.Primary, Glyph = InkButton.GlyphKind.Play, Font = Fonts.UISemi(12f), SurfaceOverride = Theme.Surface };
            _btnStop = new InkButton { Text = "Stop", Kind = ButtonKind.Danger, Glyph = InkButton.GlyphKind.Stop, Enabled = false, Font = Fonts.UISemi(12f), SurfaceOverride = Theme.Surface };
            _btnOpenUi = new InkButton { Text = "↗ Open Chat", Kind = ButtonKind.Secondary, Font = Fonts.UISemi(12f), SurfaceOverride = Theme.Surface };
            _btnStart.Click += delegate
            {
                if (IsServerAlive() || _launchedPreview) { ShowScreen(2); return; }
                StartServerAsync();
            };
            _btnStop.Click += delegate { StopServerInternal(); };
            _btnOpenUi.Click += delegate { OpenWebUi(); };
            _lblEndpoint = new Label
            {
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleRight,
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface,
                Font = Fonts.MonoFont(9f),
                UseMnemonic = false,
                UseCompatibleTextRendering = false
            };
            _launchStrip.Controls.AddRange(new Control[] { _btnStart, _btnStop, _btnOpenUi, _lblEndpoint });
            _launchStrip.Layout += delegate
            {
                int w = _launchStrip.ClientSize.Width;
                int gap = 8;
                int avail = Math.Max(240, w);
                int sw = Math.Max(92, (int)(avail * 0.40));
                int tw = Math.Max(58, (int)(avail * 0.24));
                int ow = Math.Max(82, avail - sw - tw - gap * 2);
                _btnStart.SetBounds(0, 0, sw, 34);
                _btnStop.SetBounds(sw + gap, 0, tw, 34);
                _btnOpenUi.SetBounds(sw + gap + tw + gap, 0, ow, 34);
                _lblEndpoint.SetBounds(avail, 0, 0, 34);
                UpdateEndpointHint();
            };

            _lblCliPreview = new Label
            {
                AutoSize = false,
                Text = "strata-qwen4 --kv nvfp4 --ctx 262144 --vram-reserve-mib 2048",
                ForeColor = Theme.Mint,
                BackColor = Color.FromArgb(0x09, 0x0a, 0x0a),
                Font = Fonts.MonoFont(10.5f),
                TextAlign = ContentAlignment.MiddleLeft,
                UseMnemonic = false
            };
            _setupCtrlCard.Controls.Add(_launchStrip);
            _setupCtrlCard.Controls.Add(_lblCliPreview);
            _setupCtrlCard.Layout += delegate
            {
                int w = _setupCtrlCard.ClientSize.Width;
                _launchStrip.SetBounds(14, 12, Math.Max(120, w - 28), 34);
                _lblCliPreview.SetBounds(22, 59, Math.Max(60, w - 44), 46);
            };
            tips.SetToolTip(_btnStart, "Start the local NoTensorStrata server with the current settings.");
            tips.SetToolTip(_btnStop, "Stop the running server.");
            tips.SetToolTip(_btnOpenUi, "Open the chat UI in your browser.");

            // Unified framed Console panel (shares chrome & sanitization with Launched -> Logs)
            _consoleBox = new ConsoleLogBox("CONSOLE", Theme.Surface, Theme.LineSoft, true, 14, 12);
            _consoleBox.CopyRequested += delegate { if (_logBox != null) _logBox.CopyAll(); };
            _consoleBox.ClearRequested += delegate { ClearAllLogs(); };
            _logBox = _consoleBox.Log;

            _rightStack.Append(_setupCtrlCard);
            _rightStack.Append(_consoleBox);
            _rightStack.Resize += delegate { LayoutRightPane(); };
            rightPane.Controls.Add(_rightStack);

            // ── Left pane: preset bar + MODEL PROFILE card + 3-tab settings panel ─────────
            var leftPane = new Panel { Dock = DockStyle.Left, Width = 626, BackColor = BgDark };
            _leftStack = new InkStack { Dock = DockStyle.Fill, Spacing = 10, Padding = new Padding(0, 0, 14, 8) };

            var presetRow = new Panel { Height = 36, BackColor = BgDark };
            _rbFast = new InkSegment { Text = "Fast", Width = 86, Height = 32 };
            _rbStrict = new InkSegment { Text = "Strict", Width = 78, Height = 32 };
            _rbCustom = new InkSegment { Text = "Custom", Width = 82, Height = 32 };
            _rbFast.Checked = true;
            _lblPresetSummary = new Label
            {
                Text = "RDNA2 hybrid · nvfp4 · 262k ctx",
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft,
                ForeColor = Theme.Muted,
                BackColor = BgDark,
                Font = Fonts.MonoFont(10.5f),
                UseMnemonic = false
            };
            _lblPresetHint = new Label
            {
                Text = "edited",
                AutoSize = false,
                Visible = false,
                BackColor = BgDark,
                ForeColor = Theme.Warn
            };
            _rbFast.CheckedChanged += delegate
            {
                if (_rbFast.Checked && !_updatingPreset) { ApplyPresetFast(); UpdateCliPreview(); }
            };
            _rbStrict.CheckedChanged += delegate
            {
                if (_rbStrict.Checked && !_updatingPreset) { ApplyPresetStrict(); UpdateCliPreview(); }
            };
            _rbCustom.CheckedChanged += delegate
            {
                if (!_updatingPreset) UpdateCliPreview();
            };
            presetRow.Controls.AddRange(new Control[] { _rbFast, _rbStrict, _rbCustom, _lblPresetSummary, _lblPresetHint });
            presetRow.Layout += delegate
            {
                int w = presetRow.ClientSize.Width;
                _rbFast.SetBounds(0, 2, 86, 32);
                _rbStrict.SetBounds(92, 2, 78, 32);
                _rbCustom.SetBounds(176, 2, 82, 32);
                _lblPresetSummary.SetBounds(272, 2, Math.Max(40, w - 272), 32);
            };
            _leftStack.Append(presetRow);

            // Model profile card (rounded #111313)
            _modelCard = new ModelCard();
            WireModelCard();
            _leftStack.Append(_modelCard);

            // Tabbed settings header (Model & Paths | Memory & Cache | Advanced · EXPDEC)
            var setupTabWrap = new Panel { Height = 34, BackColor = BgDark };
            setupTabWrap.Paint += delegate(object s, PaintEventArgs pe)
            {
                using (var pen = new Pen(Theme.LineSoft, 1f))
                    pe.Graphics.DrawLine(pen, 0, setupTabWrap.Height - 1, setupTabWrap.Width, setupTabWrap.Height - 1);
            };
            _setupTabs = new ConsoleTabBar("Model & Paths", "Memory & Cache", "Advanced · EXPDEC") { Dock = DockStyle.Fill };
            setupTabWrap.Controls.Add(_setupTabs);
            _leftStack.Append(setupTabWrap);

            _setupTabHost = new Panel { Height = 382, BackColor = BgDark };
            _setupTabPanels = new Panel[3];
            for (int ti = 0; ti < 3; ti++)
            {
                _setupTabPanels[ti] = new Panel { Dock = DockStyle.Fill, BackColor = BgDark, Visible = (ti == 0) };
                _setupTabHost.Controls.Add(_setupTabPanels[ti]);
            }
            _setupTabs.TabChanged += delegate(int idx)
            {
                for (int ti = 0; ti < 3; ti++) _setupTabPanels[ti].Visible = (ti == idx);
                if (_setupTabHost != null)
                {
                    _setupTabHost.Height = idx == 0 ? (_showOptional ? 446 : 274) : (idx == 1 ? 260 : 382);
                }
                if (_leftStack != null) _leftStack.PerformLayout();
                _setupTabHost.Invalidate(true);
            };

            // Tab 0: Model & Paths (always visible inside tab, collapsible optional rows)
            _modelFilesCard = new InkCard("")
            {
                HeaderHeight = 0,
                CardFill = BgDark,
                CardBorder = Color.Empty,
                BackColor = BgDark,
                Padding = new Padding(0),
                Dock = DockStyle.Fill,
                Visible = true
            };
            _modelBody = new Panel { Dock = DockStyle.Fill, BackColor = BgDark };
            _modelFilesCard.Controls.Add(_modelBody);
            _optionalPanel = new Panel { BackColor = BgDark, Visible = false };
            BuildModelPathRows(tips);
            for (int i = 0; i < _coreRows.Length; i++)
            {
                _coreRows[i].Row.BackColor = BgDark;
                _coreRows[i].Label.BackColor = BgDark;
                _coreRows[i].Extra.BackColor = BgDark;
            }
            for (int i = 0; i < _optRows.Length; i++)
            {
                _optRows[i].Row.BackColor = BgDark;
                _optRows[i].Label.BackColor = BgDark;
                _optRows[i].Extra.BackColor = BgDark;
            }
            _btnToggleOptional = new InkButton { Text = "OPTIONAL · EXPERT PROFILE, TOKENIZER & VISION    SHOW ▸", Kind = ButtonKind.Ghost, Font = Fonts.MonoFont(9.5f), SurfaceOverride = BgDark };
            _btnToggleOptional.Click += delegate { SetOptionalExpanded(!_showOptional); };
            _modelBody.Controls.Add(_btnToggleOptional);
            _modelBody.Layout += delegate { LayoutModelRows(); };
            _optionalPanel.Layout += delegate { LayoutPathRowList(_optRows, _optionalPanel.ClientSize.Width, 0); };
            _modelGroupRef = _modelFilesCard;
            _setupTabPanels[0].Controls.Add(_modelFilesCard);

            // Tab 1: Memory & Cache (clean 3-column grid + focus hint box)
            var memBody = _setupTabPanels[1];
            _cmbKv = MakeCombo("nvfp4", "q8_0", "q4_0", "k8v4", "int8", "fp16", "fp8");
            _cmbMaxCtx = MakeEditableCombo("262144", "524288", "131072", "65536", "32768", "16384");
            _cmbKvRes = MakeEditableCombo("32768", "20480", "36864", "0");
            _cmbEffort = MakeCombo("xhigh", "high", "medium", "low", "off");
            _cmbEffort.SelectedItem = "high";
            _nudPrefill = MakeNum(512, 16384, 4096);
            _nudVramRes = MakeNum(64, 4096, 2048);
            _nudConvCache = MakeNum(0, 16384, 2048);
            _nudParallel = MakeNum(1, 8, 1);
            _nudArenaPin = MakeNum(0, 64, 11);
            _nudRamKeep = MakeNum(0, 64, 4);

            var arenaPair = new Panel { BackColor = BgDark };
            arenaPair.Controls.Add(_nudArenaPin);
            arenaPair.Controls.Add(_nudRamKeep);
            arenaPair.Layout += delegate
            {
                int hw = (arenaPair.ClientSize.Width - 8) / 2;
                _nudArenaPin.SetBounds(0, 0, Math.Max(30, hw), 30);
                _nudRamKeep.SetBounds(hw + 8, 0, Math.Max(30, arenaPair.ClientSize.Width - hw - 8), 30);
            };

            Control[][] memCells = new Control[][]
            {
                MakeCell("KV CACHE", _cmbKv, tips, "KV cache quantisation (--kv). nvfp4 is the RDNA2-tuned default."),
                MakeCell("MAX CONTEXT", _cmbMaxCtx, tips, "Maximum context length (--max-context). 262144 = 256K."),
                MakeCell("KV VRAM CELLS", _cmbKvRes, tips, "KV cache VRAM cells (--kv-resident). 20480 = 20 GiB."),
                MakeCell("THINKING", _cmbEffort, tips, "Thinking effort level: xhigh / high / medium / low / off."),
                MakeCell("PREFILL TOKENS", _nudPrefill, tips, "Prefill chunk size in tokens (--prefill)."),
                MakeCell("VRAM RESERVE (MIB)", _nudVramRes, tips, "VRAM kept free for desktop apps (--vram-reserve-mib)."),
                MakeCell("CONV CACHE (MIB)", _nudConvCache, tips, "Conversation cache size in MiB (--conversation-cache-mib)."),
                MakeCell("PARALLEL SLOTS", _nudParallel, tips, "Concurrent request slots (--parallel)."),
                MakeCell("ARENA PIN / KEEP (GIB)", arenaPair, tips, "STRATA_ARENA_PIN_GIB / STRATA_RAM_KEEP_GIB for host RAM experts.")
            };
            string[] memHints = new string[]
            {
                "--kv: KV cache quantization. nvfp4 keeps 256K context compact on discrete RDNA2 GPUs.",
                "--max-context: Maximum sequence length. 262144 tokens = full 256K context window.",
                "--kv-resident: Resident KV VRAM cells (20480 = ~2.0 GiB on nvfp4).",
                "--thinking: Reasoning budget (high / xhigh / medium / low / off).",
                "--prefill: Prefill batch tokens per pass. 4096 balances throughput and latency.",
                "--vram-reserve-mib: Free VRAM headroom for Windows compositor (2048 MiB recommended on 12+ GiB discrete GPUs).",
                "--conversation-cache-mib: Prefix/KV reuse buffer across turns.",
                "--parallel: Concurrent serving slots (1 recommended for 12 GiB VRAM).",
                "STRATA_ARENA_PIN_GIB / RAM_KEEP_GIB: Pinned host expert arena and OS RAM reserve."
            };

            _lblMemHint = new Label
            {
                Text = "Focus any field to see its CLI flag and RDNA2 tuning role.",
                AutoSize = false,
                ForeColor = Theme.Muted,
                BackColor = Theme.Surface,
                Font = Fonts.MonoFont(10.5f),
                Padding = new Padding(12, 0, 12, 0),
                TextAlign = ContentAlignment.MiddleLeft,
                UseMnemonic = false
            };
            var memHintWrap = new Panel { BackColor = Theme.Surface };
            memHintWrap.Paint += delegate(object s, PaintEventArgs pe)
            {
                using (var pen = new Pen(Theme.LineSoft, 1f))
                    pe.Graphics.DrawRectangle(pen, 0, 0, memHintWrap.Width - 1, memHintWrap.Height - 1);
            };
            _lblMemHint.Dock = DockStyle.Fill;
            memHintWrap.Controls.Add(_lblMemHint);
            memBody.Controls.Add(memHintWrap);

            for (int i = 0; i < memCells.Length; i++)
            {
                memCells[i][0].BackColor = BgDark;
                memBody.Controls.Add(memCells[i][0]);
                memBody.Controls.Add(memCells[i][1]);
                string hTxt = memHints[i];
                memCells[i][1].MouseEnter += delegate { _lblMemHint.Text = hTxt; };
                memCells[i][1].GotFocus += delegate { _lblMemHint.Text = hTxt; };
            }
            memBody.Layout += delegate
            {
                int w = memBody.ClientSize.Width;
                int gap = 14;
                int cw = Math.Max(80, (w - gap * 2) / 3);
                for (int i = 0; i < memCells.Length; i++)
                {
                    int col = i % 3, row = i / 3;
                    int x = col * (cw + gap), y = 10 + row * 64;
                    int cellW = (col == 2) ? Math.Max(80, w - x) : cw;
                    memCells[i][0].SetBounds(x, y, cellW, 16);
                    memCells[i][1].SetBounds(x, y + 20, cellW, 30);
                }
                memHintWrap.SetBounds(0, 210, w, 40);
            };

            // Tab 2: Advanced · EXPDEC (3 EXPDEC spins + all 9 kernel toggles + Server & Tools)
            var advBody = _setupTabPanels[2];
            _nudExpdecR = MakeNum(1, 8, 2);
            _nudExpdecDR = MakeNum(1, 8, 4);
            _nudExpdecMinB = MakeNum(1, 16, 2);
            Control[][] expCells = new Control[][]
            {
                MakeCell("EXPDEC R", _nudExpdecR, tips, "EXPDEC gate/up rank (STRATA_EXPDEC_R)."),
                MakeCell("EXPDEC DR", _nudExpdecDR, tips, "EXPDEC down rank (STRATA_EXPDEC_DR)."),
                MakeCell("EXPDEC MINB", _nudExpdecMinB, tips, "EXPDEC minimum batch (STRATA_EXPDEC_MINB).")
            };
            for (int i = 0; i < expCells.Length; i++)
            {
                expCells[i][0].BackColor = BgDark;
                advBody.Controls.Add(expCells[i][0]);
                advBody.Controls.Add(expCells[i][1]);
            }

            _cbExperimental = MakeCheck("RDNA2 fast defaults", true);
            _cbPrefillMmq = MakeCheck("STRATA_PREFILL_MMQ — Wave32 FDOT2 prefill", true);
            _cbDenseI8 = MakeCheck("STRATA_DENSE_I8", true);
            _cbProvenSafe = MakeCheck("Verified RDNA2 flags", true);
            _cbExpdec = MakeCheck("EXPDEC gate/up", true);
            _cbExpdecDown = MakeCheck("EXPDEC down", true);
            _cbLayerMajor = MakeCheck("Layer-major prefill", true);
            _cbShStreamOff = MakeCheck("SH_STREAM=0", true);
            _cbDeterministic = MakeCheck("Deterministic", false);
            CheckBox[] kernToggles = new CheckBox[]
            {
                _cbPrefillMmq, _cbExperimental, _cbDenseI8,
                _cbProvenSafe, _cbExpdec, _cbExpdecDown,
                _cbLayerMajor, _cbShStreamOff, _cbDeterministic
            };
            for (int i = 0; i < kernToggles.Length; i++)
            {
                kernToggles[i].BackColor = BgDark;
                advBody.Controls.Add(kernToggles[i]);
                kernToggles[i].CheckedChanged += delegate { if (!_updatingPreset) { _rbCustom.Checked = true; _uiPresetKey = "balanced"; UpdateCliPreview(); } };
            }

            // Server endpoint + Tools compactly integrated at bottom of Advanced tab
            var hostField = new FieldBox(28) { BackColor = BgDark };
            _tbHost = hostField.Inner;
            _tbHost.Text = "127.0.0.1";
            _nudPort = MakeNum(1024, 65535, 23420);
            _cbOpenBrowser = MakeCheck("Open browser", false);
            _cbOpenBrowser.BackColor = BgDark;
            Label lblHost = MakeCellLabel("HOST"); lblHost.BackColor = BgDark;
            Label lblPort = MakeCellLabel("PORT"); lblPort.BackColor = BgDark;
            _tbHost.TextChanged += delegate { UpdateEndpointHint(); UpdateCliPreview(); };
            _nudPort.ValueChanged += delegate { UpdateEndpointHint(); UpdateCliPreview(); };

            _btnLargePages = MakeButton("Large Pages…", ButtonKind.Secondary, delegate { EnableLargePagesAsync(); });
            _btnLargePages.Font = Fonts.UISemi(11f);
            _lblLargePages = new Label { Text = "LP: checking...", AutoSize = false, AutoEllipsis = true, TextAlign = ContentAlignment.MiddleLeft, ForeColor = MutedText, BackColor = BgDark, Font = Fonts.MonoFont(10f) };
            _btnTuneRocblas = MakeButton("Tune rocBLAS", ButtonKind.Secondary, delegate { RunTuneRocblasAsync(); });
            _btnTuneRocblas.Font = Fonts.UISemi(11f);
            _lblRocblasTuning = new Label { Text = "Tuning: checking...", AutoSize = false, AutoEllipsis = true, TextAlign = ContentAlignment.MiddleLeft, ForeColor = MutedText, BackColor = BgDark, Font = Fonts.MonoFont(10f) };

            _btnBenchmark = MakeButton("Benchmark", ButtonKind.Secondary, delegate { RunBenchmarkAsync(); });
            InkButton[] toolBtns = new InkButton[]
            {
                MakeButton("Auto-Detect…", ButtonKind.Secondary, delegate { AutoDetectModelFolder(); }),
                MakeButton("Split Qwen4…", ButtonKind.Secondary, delegate { PrepareRawGgufAsync(); }),
                MakeButton("Unpack Files", ButtonKind.Secondary, delegate { EnsureComgrUnpackedAsync(); }),
                MakeButton("Check Device", ButtonKind.Secondary, delegate { RunUtilityExe("strata-device.exe", "", _binDir); }),
                MakeButton("Parity Tests", ButtonKind.Secondary, delegate { RunUtilityBatch(Path.Combine(_binDir, "tests", "run_tests.bat")); }),
                MakeButton("Load config…", ButtonKind.Secondary, delegate { LoadConfigDialog(); }),
                MakeButton("Save config…", ButtonKind.Secondary, delegate { SaveConfigDialog(); }),
                _btnBenchmark,
                MakeButton("Doctor", ButtonKind.Secondary, delegate { RunDoctorAsync(); }),
                MakeButton("Migrate Cfg", ButtonKind.Secondary, delegate { RunMigrateCheckAsync(); }),
                MakeButton("Profile Env", ButtonKind.Secondary, delegate { ShowProfileEnvDialog(); }),
                MakeButton("Tune Plan", ButtonKind.Secondary, delegate { RunTunePlanAsync(); }),
                MakeButton("Diag Bundle", ButtonKind.Secondary, delegate { RunDiagnosticsBundleAsync(); })
            };
            for (int i = 0; i < toolBtns.Length; i++) toolBtns[i].Font = Fonts.UISemi(11f);
            advBody.Controls.AddRange(new Control[]
            {
                lblHost, hostField, lblPort, _nudPort, _cbOpenBrowser,
                _btnLargePages, _lblLargePages, _btnTuneRocblas, _lblRocblasTuning
            });
            advBody.Controls.AddRange(toolBtns);

            advBody.Layout += delegate
            {
                int w = advBody.ClientSize.Width;
                int gap = 12;
                int cw3 = Math.Max(80, (w - gap * 2) / 3);
                for (int i = 0; i < expCells.Length; i++)
                {
                    int ex = i * (cw3 + gap);
                    int ew = (i == 2) ? Math.Max(80, w - ex) : cw3;
                    expCells[i][0].SetBounds(ex, 10, ew, 16);
                    expCells[i][1].SetBounds(ex, 30, ew, 30);
                }
                // Row 0 full width for PREFILL_MMQ description; remaining 8 in 3-col grid
                _cbPrefillMmq.SetBounds(0, 74, w, 24);
                for (int i = 1; i < kernToggles.Length; i++)
                {
                    int idx = i - 1;
                    int col = idx % 3, row = idx / 3;
                    int tx = col * (cw3 + gap);
                    int tw = (col == 2) ? Math.Max(80, w - tx) : cw3;
                    kernToggles[i].SetBounds(tx, 104 + row * 28, tw, 24);
                }
                // Endpoint + LP/rocBLAS + tools (all rows flush right at w)
                lblHost.SetBounds(0, 192, 110, 14);
                hostField.SetBounds(0, 208, 110, 28);
                lblPort.SetBounds(120, 192, 74, 14);
                _nudPort.SetBounds(120, 208, 74, 28);
                _cbOpenBrowser.SetBounds(206, 210, 116, 24);
                int lpW = 144, tuneW = 108, btnGap = 8;
                _btnTuneRocblas.SetBounds(w - tuneW, 208, tuneW, 28);
                _btnLargePages.SetBounds(w - tuneW - btnGap - lpW, 208, lpW, 28);
                _lblLargePages.SetBounds(0, 240, w / 2 - 6, 18);
                _lblRocblasTuning.TextAlign = ContentAlignment.MiddleRight;
                _lblRocblasTuning.SetBounds(w / 2 + 6, 240, w - (w / 2 + 6), 18);

                int g4 = 8;
                int cw4 = Math.Max(60, (w - g4 * 3) / 4);
                int cw5 = Math.Max(56, (w - g4 * 4) / 5);
                for (int i = 0; i < toolBtns.Length; i++)
                {
                    if (i < 8)
                    {
                        int col = i % 4, row = i / 4;
                        int bx = col * (cw4 + g4);
                        int bw = (col == 3) ? Math.Max(60, w - bx) : cw4;
                        toolBtns[i].SetBounds(bx, 266 + row * 34, bw, 28);
                    }
                    else
                    {
                        int col = i - 8;
                        int bx = col * (cw5 + g4);
                        int bw = (col == 4) ? Math.Max(56, w - bx) : cw5;
                        toolBtns[i].SetBounds(bx, 266 + 2 * 34, bw, 28);
                    }
                }
            };

            _leftStack.Append(_setupTabHost);
            leftPane.Controls.Add(_leftStack);

            // Live CLI Preview listeners on Memory & Cache knobs
            _cmbKv.SelectedIndexChanged += delegate { UpdateCliPreview(); };
            _cmbMaxCtx.TextChanged += delegate { UpdateCliPreview(); };
            _cmbEffort.SelectedIndexChanged += delegate { UpdateCliPreview(); };
            _nudPrefill.ValueChanged += delegate { UpdateCliPreview(); };
            _nudVramRes.ValueChanged += delegate { UpdateCliPreview(); };
            _nudParallel.ValueChanged += delegate { UpdateCliPreview(); };
            _nudArenaPin.ValueChanged += delegate { UpdateCliPreview(); };

            var container = new Panel
            {
                Dock = DockStyle.Fill,
                Padding = new Padding(20, 14, 20, 14),
                BackColor = BgDark
            };
            container.Controls.Add(rightPane);   // Fill first
            container.Controls.Add(leftPane);    // Left, docked before Fill
            _setupScreen = new Panel { Dock = DockStyle.Fill, BackColor = BgDark };
            _setupScreen.Controls.Add(container);

            _wizard = new GettingStartedScreen { Dock = DockStyle.Fill, Visible = false };
            WireWizard();
            _launched = new LaunchedScreen { Dock = DockStyle.Fill, Visible = false };
            WireLaunched();
            _presets = new PresetsScreen { Dock = DockStyle.Fill, Visible = false };
            WirePresets();

            _screenHost = new Panel { Dock = DockStyle.Fill, BackColor = BgDark };
            _screenHost.Controls.Add(_setupScreen);
            _screenHost.Controls.Add(_wizard);
            _screenHost.Controls.Add(_launched);
            _screenHost.Controls.Add(_presets);
            Controls.Add(_screenHost);           // Fill
            Controls.Add(header);                // Top, docked first

            UpdateEndpointHint();
            UpdateCliPreview();
            ApplyEngramUiState();
            RefreshModelLayout();
            ResumeLayout(true);
        }

        private void UpdateCliPreview()
        {
            if (_lblCliPreview == null || _cmbKv == null) return;
            string kv = string.IsNullOrEmpty(_cmbKv.Text) ? "nvfp4" : _cmbKv.Text;
            string ctx = string.IsNullOrEmpty(_cmbMaxCtx.Text) ? "262144" : _cmbMaxCtx.Text.Trim();
            if (string.IsNullOrEmpty(_activeModelFamily))
            {
                _lblCliPreview.Text = "No model selected — pick a folder in Getting Started or a card in Presets.";
                if (_lblPresetSummary != null)
                {
                    string mode0 = _rbStrict.Checked ? "Strict exact" : (_rbCustom.Checked ? "Custom" : "RDNA2 hybrid");
                    _lblPresetSummary.Text = mode0 + " · auto-detect model";
                }
                return;
            }
            string eff = string.IsNullOrEmpty(_cmbEffort.Text) ? "high" : _cmbEffort.Text;
            _lblCliPreview.Text = string.Format(
                "{0} --kv {1} --max-context {2} --kv-resident {3} --prefill {4} --vram-reserve-mib {5}",
                Path.GetFileName(ResolveEngineExe(_activeModelFamily)),
                kv, ctx, string.IsNullOrWhiteSpace(_cmbKvRes.Text) ? "32768" : _cmbKvRes.Text.Trim(),
                (int)_nudPrefill.Value, (int)_nudVramRes.Value);
            if (_lblPresetSummary != null)
            {
                string mode = _rbStrict.Checked ? "Strict exact" : (_rbCustom.Checked ? "Custom" : "RDNA2 hybrid");
                string ctxK = ctx;
                long cNum;
                if (long.TryParse(ctx, out cNum) && cNum >= 1024) ctxK = (cNum / 1024) + "k";
                _lblPresetSummary.Text = string.Format("{0} · {1} · {2} ctx", mode, kv, ctxK);
            }
        }

        // Right column: nudge + framed control/CLI preview card + full-height console.
        private void LayoutRightPane()
        {
            if (_rightStack == null || _consoleBox == null || _setupCtrlCard == null) return;
            int nudgeH = _nudgeShown ? _nudge.Height + _rightStack.Spacing : 0;
            int h = _rightStack.ClientSize.Height - nudgeH - _setupCtrlCard.Height - _rightStack.Spacing;
            if (h < 220) h = 220;
            if (_consoleBox.Height != h) _consoleBox.Height = h;
            _rightStack.PerformLayout();
        }

        // ── Screens: Getting Started / Setup / Launched ─────────────────────────────────────
        private void WireWizard()
        {
            _wizard.StepChanged += delegate(int s) { _wizardStep = s; };
            _wizard.FolderCheckRequested += delegate(string dir) { InspectFolderForWizard(dir); };
            _wizard.FolderUseRequested += delegate(string dir) { UseWizardFolder(dir); };
            _wizard.RemakeRequested += delegate(string shard)
            {
                if (!string.IsNullOrEmpty(shard) && shard.StartsWith("__INFO__:", StringComparison.Ordinal))
                {
                    ShowRelayoutCommandsDialog(shard.Substring("__INFO__:".Length));
                    return;
                }
                if (!string.IsNullOrEmpty(shard) && File.Exists(shard)) PrepareRawGgufAsync(shard);
                else PrepareRawGgufAsync();
            };
            _wizard.ModelFileChanged += delegate(string path)
            {
                if (_tbTrunk.Text != path) _tbTrunk.Text = path;
                RefreshModelCard();
            };
            _wizard.PleFileChanged += delegate(string path)
            {
                if (_tbPle.Text != path) _tbPle.Text = path;
                if (path.Length > 0 && _cbNoPle.Checked) _cbNoPle.Checked = false;
                RefreshModelCard();
            };
            _wizard.NoPleChanged += delegate(bool on)
            {
                if (_cbNoPle.Checked != on) _cbNoPle.Checked = on;
                RefreshModelCard();
            };
            _wizard.PythonPathChanged += delegate(string path)
            {
                if (_tbPythonExe.Text != path) _tbPythonExe.Text = path;
                RefreshGuide();
            };
            _wizard.AutoDetectPythonRequested += delegate { AutoDetectPython(); RefreshGuide(); };
            _wizard.SetupVenvRequested += delegate { SetupTerminalVenvAsync(); };
            _wizard.TuneRequested += delegate { RunTuneRocblasAsync(); };
            _wizard.EnableLargePagesRequested += delegate { EnableLargePagesAsync(); };
            _wizard.RecheckLargePagesRequested += delegate { RefreshLargePagesStatusAsync(); };
            _wizard.ExitToSetupRequested += delegate
            {
                _wizardDone = true; _wizardDoneLoaded = true;
                SaveState();
                ShowScreen(1);
            };
            _wizard.FinishRequested += delegate
            {
                _wizardDone = true; _wizardDoneLoaded = true;
                SaveState();
                ShowScreen(1);
            };
        }

        private void WirePresets()
        {
            var cards = LoadCatalogCards();
            _presets.SetModels(cards);
            _presets.ConfigureRequested += delegate(string modelId)
            {
                SelectModelFamily(modelId);
                AppendLog("[presets] Selected " + modelId + " (" + Path.GetFileName(ResolveEngineExe(modelId)) + ") for Setup");
                ShowScreen(1);
            };
            _presets.LaunchRequested += delegate(string modelId, string presetKey)
            {
                string pk = string.IsNullOrWhiteSpace(presetKey) ? "balanced" : presetKey.Trim().ToLowerInvariant();
                string famNorm = string.IsNullOrWhiteSpace(modelId) ? "q40" : modelId.Trim().ToLowerInvariant();
                if (pk == "strict_parity")
                {
                    ApplyPresetStrict();
                }
                else
                {
                    ApplyPresetFast();
                }
                SelectModelFamily(famNorm);
                if (pk == "strict_parity" || pk == "fast_prefill" || pk == "long_context")
                {
                    _uiPresetKey = pk;
                }
                else
                {
                    _uiPresetKey = "balanced";
                }
                if (pk == "long_context")
                {
                    if (famNorm == "q40" || famNorm == "q38")
                    {
                        if (_cmbKv.Items.Contains("nvfp4")) _cmbKv.SelectedItem = "nvfp4";
                        _cmbMaxCtx.Text = "1048576";
                        _cmbKvRes.Text = "32768";
                    }
                    else if (famNorm == "nemochonk")
                    {
                        _cmbMaxCtx.Text = "1048576";
                    }
                }
                UpdateCliPreview();
                AppendLog("[presets] Prepared " + famNorm + " (" + _uiPresetKey + ", " + Path.GetFileName(ResolveEngineExe(famNorm)) + ")");
                ShowScreen(1);
            };
        }

        private void WireLaunched()
        {
            _launched.OpenChatRequested += delegate { OpenWebUi(); };
            _launched.StopServerRequested += delegate { StopServerInternal(); };
            _launched.CopyLogRequested += delegate { if (_logBox != null) _logBox.CopyAll(); };
            _launched.ClearLogRequested += delegate { ClearAllLogs(); };
            _launched.SetupRequested += delegate { ShowScreen(1); };
            _launched.BenchRequested += delegate { OpenBenchDialog(); };
            _launched.ShareRequested += delegate { OpenShareCardDialog(null); };
        }

        private void ClearAllLogs()
        {
            if (_logBox != null) _logBox.Clear();
            if (_consoleBox != null) _consoleBox.SetCount(0);
            if (_launched != null) _launched.ClearLog();
        }

        private void OpenBenchDialog()
        {
            string host = _tbHost.Text.Trim();
            if (host.Length == 0 || host == "0.0.0.0") host = "127.0.0.1";
            int port = (int)_nudPort.Value;
            string model = DeriveModelName();
            string gpu = _graph != null && !string.IsNullOrEmpty(_graph.GpuLabel) ? _graph.GpuLabel : "AMD Radeon GPU";
            if (!string.IsNullOrEmpty(_detectedVramText)) gpu += " · " + _detectedVramText;
            if (!string.IsNullOrEmpty(_detectedArch)) gpu += " · " + _detectedArch;
            string cpu = _graph != null && !string.IsNullOrEmpty(_graph.CpuLabel) ? _graph.CpuLabel : "";
            if (_detectedTotalRamGib > 0) cpu += (cpu.Length > 0 ? " · " : "") + string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0:0.0} GiB RAM", _detectedTotalRamGib);

            using (var dlg = new BenchDialog(host, port, model, gpu))
            {
                dlg.ShowDialog(this);
                if (dlg.LastResult != null)
                    OpenShareCardDialog(dlg.LastResult);
            }
        }

        private void OpenShareCardDialog(BenchCardResult bench)
        {
            string model = DeriveModelName();
            string gpu = _graph != null && !string.IsNullOrEmpty(_graph.GpuLabel) ? _graph.GpuLabel : "AMD Radeon GPU";
            if (!string.IsNullOrEmpty(_detectedVramText)) gpu += " · " + _detectedVramText;
            if (!string.IsNullOrEmpty(_detectedArch)) gpu += " · " + _detectedArch;
            string cpu = _graph != null && !string.IsNullOrEmpty(_graph.CpuLabel) ? _graph.CpuLabel : "";
            if (_detectedTotalRamGib > 0) cpu += (cpu.Length > 0 ? " · " : "") + string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0:0.0} GiB RAM", _detectedTotalRamGib);

            double? dec = _bestDecodeSeen > 0 ? (double?)_bestDecodeSeen : null;
            double? pre = _bestPrefillSeen > 0 ? (double?)_bestPrefillSeen : null;
            var data = new ShareCardData
            {
                Model = string.IsNullOrWhiteSpace(model) ? "Qwen4-35B-A3B" : model,
                Gpu = gpu,
                Cpu = cpu,
                Build = "TheRock · RDNA1/2",
                DateText = DateTime.Now.ToString("d MMM yyyy", System.Globalization.CultureInfo.InvariantCulture),
                Site = "NOTENSORSTRATA · LOCAL MOE",
                BestDecode = dec,
                BestPrefill = pre,
                Bench = bench
            };
            using (var dlg = new ShareCardDialog(data))
            {
                dlg.ShowDialog(this);
                if (dlg.RunBenchRequested)
                    BeginInvoke(new Action(OpenBenchDialog));
            }
        }

        private void InitializeScreens()
        {
            _wizard.ShowStep(Math.Max(0, Math.Min(3, _wizardStep)));
            bool modelReady = HasUsableModel();
            int start = 1;
            string req = (_screenArg ?? "").Trim().ToLowerInvariant();
            if (req == "getting-started" || req == "gettingstarted" || req == "wizard" || req == "0") start = 0;
            else if (req == "setup" || req == "1") start = 1;
            else if (req == "launched" || req == "launch" || req == "2") start = 2;
            else if (req == "presets" || req == "library" || req == "3") start = 3;
            else if (!modelReady && !(_wizardDoneLoaded && _wizardDone)) start = 0;
            if (start == 2)
            {
                EnterLaunchedPreview();
                ShowScreen(2);
            }
            else
            {
                ShowScreen(start);
            }
            RefreshGuide();
            if (_wizardStepArg >= 0 && _wizardStepArg <= 3 && _wizard != null)
                _wizard.ShowStep(_wizardStepArg);
            if (_setupTabArg >= 0 && _setupTabArg <= 2 && _setupTabs != null)
                _setupTabs.SelectedIndex = _setupTabArg;
            if (_wizardFolderArg.Length > 0 && _wizard != null)
            {
                _wizard.ShowStep(0);
                _wizard.SetFolderText(_wizardFolderArg);
                InspectFolderForWizard(_wizardFolderArg);
            }
        }

        // Preview dashboard state for --screen launched / --smoke-ui (no server process is started).
        private void EnterLaunchedPreview()
        {
            _launchedPreview = true;
            _launchStartedUtc = DateTime.UtcNow.AddSeconds(-73);
            _lastTokS = 93.2;
            string host = _tbHost.Text.Trim();
            if (host.Length == 0) host = "127.0.0.1";
            string ep = string.Format("http://{0}:{1}", host, (int)_nudPort.Value);
            _launched.SetSession(CurrentModelName(), ep, "4242");
            _launched.SetState("READY · PREVIEW", Theme.Ok);
            _launched.SetElapsed(73);
            _launched.SetReadout(93.2, true);
            _launched.SeedPreviewHistory(93.2);
            _launched.SetLiveTelemetry(4, 1f, "11.28 GiB · 2.50 GiB/s", 1f, "5269 exp · 5.80 GiB");
            _launched.SetRunning(true);
            AppendLog("[preview] Launched screen preview — server is not actually running.");
            AppendLog("[launch] Started PID=4242 config=" + Path.Combine(_stateDir, "active_launch_config.json"));
            AppendLog("[server] Loading weights and warming kernels on " + (string.IsNullOrEmpty(_detectedArch) ? "gfx1030" : _detectedArch) + "...");
            AppendLog("[server] READY · http://" + host + ":" + (int)_nudPort.Value + "/");
            _launched.SetLiveTelemetry(4, 1f, "11.28 GiB · 2.50 GiB/s", 1f, "5269 exp · 5.80 GiB");
            _launched.SetRunning(true);

            // Rich preview telemetry (preview mode only)
            var snap = new ConsoleTelemetrySnapshot
            {
                HasData = true,
                State = _hexActiveArg ? "generating" : "idle",
                SlotsTotal = Math.Max(1, (int)_nudParallel.Value),
                SlotsActive = _hexActiveArg ? 1 : 0,
                Queued = 0,
                DecodeTokS = 93.2,
                HasDecode = true,
                PrefillTokS = 1277.6,
                HasPrefill = true,
                PrefillSub = "last prompt 4,096 tok in 3.21 s · 0% cached",
                HasExpertSplit = true,
                VramShare = 0.366f,
                ExpertSlots = 5269,
                ExpertTotal = 14400,
                RequestsServed = 12,
                TokensWritten = 14820,
                PromptTokens = 48192,
                ReusedTokens = 18432,
                TotalPromptMs = 37700,
                TotalDecodeMs = 159000,
                AvgDecodeTokS = 93.1,
                AvgPrefillTokS = 1277.6,
                BestDecodeTokS = 93.8,
                BestPrefillTokS = 1312.0,
                UptimeS = 73
            };
            var recent = new List<ConsoleRequestRow>
            {
                new ConsoleRequestRow { Time = "23:44:12", Id = "r_012", Note = _hexActiveArg ? "live" : "stop", Slot = "s0", Endpoint = "chat", PromptTokens = 4096, ReusedTokens = 0, OutputTokens = 1024, DecodeTokS = 93.2, PrefillTokS = 1277.6, PromptMs = 3206, DurationS = 14.2, IsLive = _hexActiveArg },
                new ConsoleRequestRow { Time = "23:42:08", Id = "r_011", Note = "length", Slot = "s0", Endpoint = "chat", PromptTokens = 8192, ReusedTokens = 4096, OutputTokens = 2048, DecodeTokS = 92.8, PrefillTokS = 1261.0, PromptMs = 3248, DurationS = 25.3 },
                new ConsoleRequestRow { Time = "23:39:41", Id = "r_010", Note = "", Slot = "s0", Endpoint = "chat", PromptTokens = 2048, ReusedTokens = 0, OutputTokens = 512, DecodeTokS = 93.8, PrefillTokS = 1312.0, PromptMs = 1561, DurationS = 7.0 },
                new ConsoleRequestRow { Time = "23:37:19", Id = "r_009", Note = "", Slot = "s0", Endpoint = "api", PromptTokens = 6144, ReusedTokens = 2048, OutputTokens = 1536, DecodeTokS = 91.9, PrefillTokS = 1244.5, PromptMs = 3291, DurationS = 20.0 },
                new ConsoleRequestRow { Time = "23:35:02", Id = "r_008", Note = "stop", Slot = "s0", Endpoint = "chat", PromptTokens = 1024, ReusedTokens = 0, OutputTokens = 384, DecodeTokS = 93.5, PrefillTokS = 1290.4, PromptMs = 794, DurationS = 4.9 },
                new ConsoleRequestRow { Time = "23:32:44", Id = "r_007", Note = "", Slot = "s0", Endpoint = "chat", PromptTokens = 4096, ReusedTokens = 1024, OutputTokens = 1280, DecodeTokS = 92.6, PrefillTokS = 1272.1, PromptMs = 2414, DurationS = 16.2 }
            };
            snap.Recent = recent;
            snap.LastRequest = recent[0];
            _launched.SetConsoleSnapshot(snap);
            _launched.SetHardwareSnapshot(BuildPreviewHardware());
            if (_hexActiveArg) _launched.SeedActiveHexPreview(0.45f);
            if (!string.IsNullOrEmpty(_launchedTabArg))
            {
                string lt = _launchedTabArg.Trim().ToLowerInvariant();
                if (lt == "1" || lt == "hardware" || lt == "hw") _launched.SelectConsoleTab(1);
                else if (lt == "2" || lt == "logs" || lt == "log") _launched.SelectConsoleTab(2);
                else if (lt == "3" || lt == "params" || lt == "param") _launched.SelectConsoleTab(3);
                else _launched.SelectConsoleTab(0);
            }

            SetStatus("Live · 93.2 tok/s", Theme.Mint);
            RefreshGuide();
            RefreshLaunchedParams();
            UpdateGraph();
        }

        private ConsoleHardwareSnapshot BuildPreviewHardware()
        {
            const double GiB = 1024.0 * 1024.0 * 1024.0;
            var gpu = new ConsoleGpuSample
            {
                Index = 0,
                Name = string.IsNullOrEmpty(_graph.GpuLabel) ? "AMD Radeon GPU" : _graph.GpuLabel,
                Util = _hexActiveArg ? 94 : 12,
                MemUsedBytes = 10.6 * GiB,
                MemTotalBytes = 12.0 * GiB,
                TempC = _hexActiveArg ? 76 : 58,
                PowerW = _hexActiveArg ? 142 : 24,
                PowerLimitW = 145,
                PcieGen = 3,
                PcieWidth = 8,
                SmClockMhz = _hexActiveArg ? 2285 : 700,
                MemClockMhz = 2000,
                ExpertSlots = 5269,
                UtilHist = new double[] { 8, 12, 10, 15, 62, 88, 95, 92, 97, 94, 96, 91, 95, 93, _hexActiveArg ? 94 : 12 },
                PowerHist = new double[] { 22, 24, 23, 28, 86, 128, 139, 141, 144, 140, 143, 138, 142, 141, _hexActiveArg ? 142 : 24 },
                TempHist = new double[] { 56, 56, 57, 58, 63, 68, 72, 74, 75, 76, 76, 75, 76, 76, _hexActiveArg ? 76 : 58 }
            };
            var hw = new ConsoleHardwareSnapshot
            {
                HasData = true,
                CpuName = string.IsNullOrEmpty(_graph.CpuLabel) ? "Host CPU" : _graph.CpuLabel,
                CpuPct = _hexActiveArg ? 48 : 14,
                RamUsedBytes = 19.7 * GiB,
                RamTotalBytes = 31.4 * GiB,
                RamExpertsBytes = 11.28 * GiB,
                RamOtherBytes = 8.42 * GiB,
                VramExpertsBytes = 5.80 * GiB,
                VramKvBytes = 1.95 * GiB,
                VramOtherBytes = 2.85 * GiB,
                DiskReadMbS = 0.4,
                DiskHist = new double[] { 0.2, 0.3, 1.8, 0.5, 0.2, 0.4, 0.3, 0.2, 0.4, 0.5, 0.3, 0.4 },
                ExpertSlots = 5269,
                ExpertTotal = 14400,
                UptimeS = 73,
                Driver = "ROCm / ADL2",
                EngineVersion = "NoTensorStrata",
                DeviceClass = _graph.Class == MachineGraph.DeviceClass.Desktop ? "Desktop" : "Laptop",
                ArenaInfo = ((int)_nudArenaPin.Value) + " GiB pinned",
                LargePages = _lpActive ? "2 MiB active" : "4 KB (off)"
            };
            hw.Gpus.Add(gpu);
            return hw;
        }

        private void PollMetricsAsync()
        {
            if (_metricsPolling || _closing) return;
            string host = _tbHost.Text.Trim();
            if (host.Length == 0 || host == "0.0.0.0") host = "127.0.0.1";
            int port = (int)_nudPort.Value;
            string url = string.Format("http://{0}:{1}/metrics", host, port);
            bool fetchHeat = (++_expertHeatTick % 15 == 1);
            string heatUrl = string.Format("http://{0}:{1}/api/expert-heat", host, port);
            _metricsPolling = true;
            Task.Factory.StartNew(delegate
            {
                string json = null;
                string heatJson = null;
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(url);
                    req.Method = "GET";
                    req.Timeout = 900;
                    req.ReadWriteTimeout = 900;
                    using (var resp = (HttpWebResponse)req.GetResponse())
                    using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    {
                        json = sr.ReadToEnd();
                    }
                }
                catch { }

                if (fetchHeat && !string.IsNullOrEmpty(json))
                {
                    try
                    {
                        var hreq = (HttpWebRequest)WebRequest.Create(heatUrl);
                        hreq.Method = "GET";
                        hreq.Timeout = 900;
                        hreq.ReadWriteTimeout = 900;
                        using (var hresp = (HttpWebResponse)hreq.GetResponse())
                        using (var hsr = new StreamReader(hresp.GetResponseStream(), Encoding.UTF8))
                        {
                            heatJson = hsr.ReadToEnd();
                        }
                    }
                    catch { }
                }

                ConsoleTelemetrySnapshot snap = null;
                ConsoleHardwareSnapshot hwSnap = null;
                int[] ranks = null;
                int rankedCount = 0;
                if (!string.IsNullOrEmpty(json))
                {
                    try { snap = ParseMetricsJson(json, out hwSnap); } catch { }
                }
                if (!string.IsNullOrEmpty(heatJson))
                {
                    try
                    {
                        var js = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };
                        var hr = js.DeserializeObject(heatJson) as Dictionary<string, object>;
                        if (hr != null && hr.ContainsKey("rank"))
                        {
                            var arr = JsonList(hr["rank"]);
                            if (arr != null && arr.Count > 0)
                            {
                                ranks = new int[arr.Count];
                                for (int i = 0; i < arr.Count; i++) ranks[i] = Convert.ToInt32(arr[i]);
                                rankedCount = (int)JsonLong(hr, "ranked", 0);
                            }
                        }
                    }
                    catch { }
                }

                PostToUi(delegate
                {
                    _metricsPolling = false;
                    if (_closing || _launchedPreview || _launched == null || snap == null) return;
                    _launched.SetConsoleSnapshot(snap);
                    if (hwSnap != null) _launched.SetHardwareSnapshot(hwSnap);
                    if (ranks != null && rankedCount > 0) _launched.SetExpertRanks(ranks, rankedCount);
                    if (snap.HasDecode && snap.DecodeTokS > 0) _lastTokS = snap.DecodeTokS;
                    if (snap.State == "generating")
                    {
                        _launched.SetState("GENERATING · LIVE", Basalt.Mint);
                        SetStatus(string.Format("Live · {0:0.0} tok/s", _lastTokS), Theme.Mint);
                    }
                    else if (snap.State == "reading")
                    {
                        _launched.SetState("READING PROMPT", Basalt.Warn);
                        SetStatus("Reading prompt…", Theme.Warn);
                    }
                    else if (snap.State == "idle")
                    {
                        _launched.SetState("READY · IDLE", Theme.Ok);
                        SetStatus("Ready", Theme.Mint);
                    }
                });
            });
        }

        private static double JsonDouble(Dictionary<string, object> d, string key, double def = 0)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return def;
            try { return Convert.ToDouble(v, System.Globalization.CultureInfo.InvariantCulture); } catch { return def; }
        }

        private static long JsonLong(Dictionary<string, object> d, string key, long def = 0)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return def;
            try { return Convert.ToInt64(v, System.Globalization.CultureInfo.InvariantCulture); } catch { return def; }
        }

        private static string JsonString(Dictionary<string, object> d, string key, string def = "")
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return def;
            return Convert.ToString(v);
        }

        private static System.Collections.IList JsonList(object v)
        {
            return v as System.Collections.IList;
        }

        private static double[] JsonDoubleArray(Dictionary<string, object> d, string key)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return new double[0];
            var list = JsonList(v);
            if (list == null) return new double[0];
            var res = new double[list.Count];
            for (int i = 0; i < list.Count; i++)
            {
                if (list[i] == null) { res[i] = double.NaN; continue; }
                try { res[i] = Convert.ToDouble(list[i], System.Globalization.CultureInfo.InvariantCulture); } catch { res[i] = double.NaN; }
            }
            return res;
        }

        private ConsoleTelemetrySnapshot ParseMetricsJson(string json, out ConsoleHardwareSnapshot hwOut)
        {
            hwOut = null;
            var js = new JavaScriptSerializer { MaxJsonLength = 4 * 1024 * 1024 };
            var root = js.DeserializeObject(json) as Dictionary<string, object>;
            if (root == null) return null;

            var eng = root.ContainsKey("engine") ? root["engine"] as Dictionary<string, object> : null;
            var live = root.ContainsKey("live") ? root["live"] as Dictionary<string, object> : null;
            var totals = root.ContainsKey("totals") ? root["totals"] as Dictionary<string, object> : null;
            var hist = root.ContainsKey("history") ? root["history"] as Dictionary<string, object> : null;
            var reqArr = root.ContainsKey("requests") ? JsonList(root["requests"]) : null;
            var hw = root.ContainsKey("hardware") ? root["hardware"] as Dictionary<string, object> : null;
            var hwStatic = root.ContainsKey("hardware_static") ? root["hardware_static"] as Dictionary<string, object> : null;

            var snap = new ConsoleTelemetrySnapshot { HasData = true };
            if (live != null)
            {
                snap.State = JsonString(live, "state", "idle");
                snap.Queued = (int)JsonLong(live, "queued", 0);
                int par = (int)JsonLong(live, "parallel", 1);
                snap.SlotsTotal = par > 0 ? par : 1;
                snap.SlotsActive = (int)JsonLong(live, "running", snap.State == "generating" || snap.State == "reading" ? 1 : 0);
                double lt = JsonDouble(live, "tok_s", -1);
                if (snap.State == "generating" && lt > 0)
                {
                    snap.DecodeTokS = lt;
                    snap.HasDecode = true;
                    if (lt > _bestDecodeSeen) _bestDecodeSeen = lt;
                }
                double lp = JsonDouble(live, "prefill_tok_s_mean", -1);
                if (snap.State == "reading" && lp > 0)
                {
                    snap.PrefillTokS = lp;
                    snap.HasPrefill = true;
                    if (lp > _bestPrefillSeen) _bestPrefillSeen = lp;
                }
            }

            if (eng != null)
            {
                int slots = (int)JsonLong(eng, "expert_slots", 0);
                int total = (int)JsonLong(eng, "expert_total", 0);
                if (slots > 0) snap.ExpertSlots = slots;
                if (total > 0) snap.ExpertTotal = total;
                if (slots > 0 && total > 0)
                {
                    snap.HasExpertSplit = true;
                    snap.ExpertSlots = Math.Min(slots, total);
                    snap.VramShare = (float)snap.ExpertSlots / total;
                }
            }

            if (hist != null)
            {
                snap.DecodeHistory = JsonDoubleArray(hist, "tok_s");
                snap.PrefillHistory = JsonDoubleArray(hist, "prefill_tok_s_mean");
            }

            if (reqArr != null)
            {
                for (int i = 0; i < reqArr.Count; i++)
                {
                    var r = reqArr[i] as Dictionary<string, object>;
                    if (r == null) continue;
                    double ts = JsonDouble(r, "time", 0);
                    string tm = ts > 0 ? new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc).AddSeconds(ts).ToLocalTime().ToString("HH:mm:ss") : "—";
                    double dec = JsonDouble(r, "decode_tok_s", 0);
                    double pMs = JsonDouble(r, "prompt_ms", 0);
                    int pTok = (int)JsonLong(r, "prompt_tokens", 0);
                    int reused = (int)JsonLong(r, "reused", 0);
                    int outTok = (int)JsonLong(r, "output_tokens", 0);
                    int unread = Math.Max(0, pTok - reused);
                    double pre = pMs > 0 && unread > 0 ? unread / (pMs / 1000.0) : 0;
                    double durS = (pMs + JsonDouble(r, "decode_ms", 0)) / 1000.0;
                    string ep = JsonString(r, "endpoint", "chat");
                    if (ep.Contains("messages")) ep = "anth";
                    else if (ep.Contains("chat")) ep = "chat";
                    else if (ep.Length > 6) ep = ep.Substring(0, 6);

                    var row = new ConsoleRequestRow
                    {
                        Time = tm,
                        Id = JsonString(r, "id", "r_" + (reqArr.Count - i)),
                        Note = JsonString(r, "finish", JsonString(r, "stop_reason", "")),
                        Slot = "s" + JsonLong(r, "slot", 0),
                        Endpoint = ep,
                        PromptTokens = pTok,
                        ReusedTokens = reused,
                        OutputTokens = outTok,
                        DecodeTokS = dec,
                        PrefillTokS = pre,
                        PromptMs = pMs,
                        DurationS = durS
                    };
                    snap.Recent.Add(row);
                    if (dec > _bestDecodeSeen) _bestDecodeSeen = dec;
                    if (pre > _bestPrefillSeen) _bestPrefillSeen = pre;
                    if (!snap.HasDecode && dec > 0) { snap.DecodeTokS = dec; snap.HasDecode = true; }
                    if (!snap.HasPrefill && pre > 0) { snap.PrefillTokS = pre; snap.HasPrefill = true; }
                }
                if (snap.Recent.Count > 0)
                {
                    snap.LastRequest = snap.Recent[0];
                    // If server.py didn't report expert_total, drive the honeycomb VRAM/RAM split directly from the last request's real hit_rate!
                    if (!snap.HasExpertSplit && reqArr != null && reqArr.Count > 0)
                    {
                        var r0 = reqArr[0] as Dictionary<string, object>;
                        double hr = JsonDouble(r0, "hit_rate", -1);
                        double ssd = JsonDouble(r0, "ssd_share", 0);
                        if (hr >= 0 && hr <= 1.0)
                        {
                            snap.HasExpertSplit = true;
                            snap.VramShare = (float)hr;
                            snap.SsdShare = (float)Math.Max(0.0, Math.Min(1.0 - hr, ssd));
                        }
                    }
                    if (snap.LastRequest.PromptTokens > 0)
                    {
                        int hit = (int)Math.Round(100.0 * snap.LastRequest.ReusedTokens / snap.LastRequest.PromptTokens);
                        snap.PrefillSub = snap.LastRequest.PromptMs > 0
                            ? string.Format(System.Globalization.CultureInfo.InvariantCulture, "last prompt {0:N0} tok in {1:0.00} s · {2}% cached",
                                snap.LastRequest.PromptTokens, snap.LastRequest.PromptMs / 1000.0, hit)
                            : string.Format(System.Globalization.CultureInfo.InvariantCulture, "last prompt {0:N0} tok · {1}% cached",
                                snap.LastRequest.PromptTokens, hit);
                    }
                }
            }

            if (totals != null)
            {
                snap.RequestsServed = (int)JsonLong(totals, "requests", 0);
                snap.TokensWritten = JsonLong(totals, "output_tokens", 0);
                snap.PromptTokens = JsonLong(totals, "prompt_tokens", 0);
                snap.ReusedTokens = JsonLong(totals, "reused", 0);
                snap.TotalPromptMs = JsonDouble(totals, "prompt_ms", 0);
                snap.TotalDecodeMs = JsonDouble(totals, "decode_ms", 0);
                double since = JsonDouble(totals, "since", 0);
                if (since > 0)
                {
                    double now = (DateTime.UtcNow - new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc)).TotalSeconds;
                    snap.UptimeS = Math.Max(0, now - since);
                }
                if (snap.TotalDecodeMs > 0 && snap.TokensWritten > 0)
                    snap.AvgDecodeTokS = snap.TokensWritten / (snap.TotalDecodeMs / 1000.0);
                long unreadTot = Math.Max(0, snap.PromptTokens - snap.ReusedTokens);
                if (snap.TotalPromptMs > 0 && unreadTot > 0)
                    snap.AvgPrefillTokS = unreadTot / (snap.TotalPromptMs / 1000.0);
            }
            snap.BestDecodeTokS = _bestDecodeSeen;
            snap.BestPrefillTokS = _bestPrefillSeen;

            // Parse live Hardware tab snapshot from Strata's /metrics hardware + hardware_static + history.gpus
            hwOut = new ConsoleHardwareSnapshot
            {
                HasData = hw != null,
                FallbackGpuName = _graph.GpuLabel,
                CpuName = hwStatic != null ? JsonString(hwStatic, "cpu_name", _graph.CpuLabel) : _graph.CpuLabel,
                CpuPct = hw != null ? JsonDouble(hw, "cpu", -1) : -1,
                RamUsedBytes = hw != null ? JsonDouble(hw, "ram_used", -1) : -1,
                RamTotalBytes = hw != null ? JsonDouble(hw, "ram_total", -1) : -1,
                DiskReadMbS = hw != null ? JsonDouble(hw, "disk_read_mb", -1) : -1,
                DiskHist = hw != null ? JsonDoubleArray(hw, "disk_hist") : new double[0],
                ExpertSlots = snap.ExpertSlots,
                ExpertTotal = snap.ExpertTotal,
                UptimeS = snap.UptimeS,
                Driver = hwStatic != null ? JsonString(hwStatic, "driver", "ADL2") : "ADL2",
                EngineVersion = eng != null && !string.IsNullOrEmpty(JsonString(eng, "version", "")) ? "NoTensorStrata " + JsonString(eng, "version", "") : "NoTensorStrata",
                DeviceClass = _graph.Class == MachineGraph.DeviceClass.Desktop ? "Desktop" : (_graph.Class == MachineGraph.DeviceClass.Laptop ? "Laptop" : (_graph.DetectedClass ?? "")),
                ArenaInfo = ((int)_nudArenaPin.Value) + " GiB pinned",
                LargePages = _lpActive ? "2 MiB active" : "4 KB (off)"
            };
            if (hw != null && hw.ContainsKey("gpus"))
            {
                var gpuNames = new Dictionary<int, string>();
                if (hwStatic != null && hwStatic.ContainsKey("gpus"))
                {
                    var sGpus = JsonList(hwStatic["gpus"]);
                    if (sGpus != null)
                        foreach (var sgObj in sGpus)
                        {
                            var sg = sgObj as Dictionary<string, object>;
                            if (sg != null) gpuNames[(int)JsonLong(sg, "index", 0)] = JsonString(sg, "name", "");
                        }
                }
                var gpuHists = new Dictionary<int, Dictionary<string, object>>();
                if (hist != null && hist.ContainsKey("gpus"))
                {
                    var hGpus = JsonList(hist["gpus"]);
                    if (hGpus != null)
                        foreach (var hgObj in hGpus)
                        {
                            var hg = hgObj as Dictionary<string, object>;
                            if (hg != null) gpuHists[(int)JsonLong(hg, "index", 0)] = hg;
                        }
                }
                var gpus = JsonList(hw["gpus"]);
                if (gpus != null)
                {
                    foreach (var gObj in gpus)
                    {
                        var gd = gObj as Dictionary<string, object>;
                        if (gd == null) continue;
                        int idx = (int)JsonLong(gd, "index", 0);
                        Dictionary<string, object> gh;
                        gpuHists.TryGetValue(idx, out gh);
                        string gn;
                        gpuNames.TryGetValue(idx, out gn);
                        hwOut.Gpus.Add(new ConsoleGpuSample
                        {
                            Index = idx,
                            Name = !string.IsNullOrEmpty(gn) ? gn : _graph.GpuLabel,
                            Util = JsonDouble(gd, "util", -1),
                            MemUsedBytes = JsonDouble(gd, "mem_used", -1),
                            MemTotalBytes = JsonDouble(gd, "mem_total", -1),
                            TempC = JsonDouble(gd, "temp", -1),
                            PowerW = JsonDouble(gd, "power", -1),
                            PowerLimitW = JsonDouble(gd, "power_limit", -1),
                            PcieGen = (int)JsonLong(gd, "pcie_gen", 0),
                            PcieWidth = (int)JsonLong(gd, "pcie_width", 0),
                            SmClockMhz = JsonDouble(gd, "sm_clock", -1),
                            MemClockMhz = JsonDouble(gd, "mem_clock", -1),
                            ExpertSlots = (int)JsonLong(gd, "expert_slots", snap.ExpertSlots),
                            UtilHist = gh != null ? JsonDoubleArray(gh, "util") : new double[0],
                            PowerHist = gh != null ? JsonDoubleArray(gh, "power") : new double[0],
                            TempHist = gh != null ? JsonDoubleArray(gh, "temp") : new double[0]
                        });
                    }
                }
            }
            // Fallback: single-GPU servers often emit flat gpu_* keys on hardware/history without a gpus[] array
            if (hw != null && hwOut.Gpus.Count == 0 && (hw.ContainsKey("gpu_util") || hw.ContainsKey("gpu_mem_used") || hw.ContainsKey("gpu_temp") || hw.ContainsKey("gpu_power")))
            {
                double util = JsonDouble(hw, "gpu_util", -1);
                double memUsed = JsonDouble(hw, "gpu_mem_used", -1);
                double memTotal = JsonDouble(hw, "gpu_mem_total", -1);
                double temp = JsonDouble(hw, "gpu_temp", -1);
                double power = JsonDouble(hw, "gpu_power", -1);
                if (util >= 0 || memUsed >= 0 || temp >= 0 || power >= 0)
                {
                    hwOut.Gpus.Add(new ConsoleGpuSample
                    {
                        Index = 0,
                        Name = hwStatic != null ? JsonString(hwStatic, "gpu_name", _graph.GpuLabel) : _graph.GpuLabel,
                        Util = util,
                        MemUsedBytes = memUsed,
                        MemTotalBytes = memTotal,
                        TempC = temp,
                        PowerW = power,
                        PowerLimitW = JsonDouble(hw, "gpu_power_limit", -1),
                        PcieGen = (int)JsonLong(hw, "gpu_pcie_gen", 0),
                        PcieWidth = (int)JsonLong(hw, "gpu_pcie_width", 0),
                        SmClockMhz = JsonDouble(hw, "gpu_sm_clock", -1),
                        MemClockMhz = JsonDouble(hw, "gpu_mem_clock", -1),
                        ExpertSlots = snap.ExpertSlots,
                        UtilHist = hist != null ? JsonDoubleArray(hist, "gpu_util") : new double[0],
                        PowerHist = hist != null ? JsonDoubleArray(hist, "gpu_power") : new double[0],
                        TempHist = hist != null ? JsonDoubleArray(hist, "gpu_temp") : new double[0]
                    });
                }
            }
            return snap;
        }

        private void ExitLaunchedPreview()
        {
            _launchedPreview = false;
            _lastTokS = 0;
            _launched.SetRunning(false);
            _launched.SetElapsed(-1);
            _launched.SetReadout(0, false);
            if (!IsServerAlive()) SetStatus("Idle", MutedText);
            RefreshGuide();
        }

        private bool IsServerAlive()
        {
            return (_serverProc != null && !_serverProc.HasExited) || _serverLaunchActive;
        }

        private void StartScreenTransition(Control outgoing, int dir)
        {
            if (outgoing == null || !outgoing.Visible || !IsHandleCreated || _smokeUi || _screenHost == null) return;
            if (outgoing.Width < 20 || outgoing.Height < 20) return;
            try
            {
                if (_transitionTimer != null) _transitionTimer.Stop();
                if (_transitionBmp != null) { _transitionBmp.Dispose(); _transitionBmp = null; }
                _transitionBmp = new Bitmap(outgoing.Width, outgoing.Height);
                outgoing.DrawToBitmap(_transitionBmp, new Rectangle(0, 0, outgoing.Width, outgoing.Height));
                _transitionDir = dir >= 0 ? 1 : -1;
                _transitionT = 0f;
                if (_transitionOverlay == null)
                {
                    _transitionOverlay = new Panel { Dock = DockStyle.Fill, Visible = false };
                    typeof(Panel).InvokeMember("DoubleBuffered",
                        System.Reflection.BindingFlags.SetProperty | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic,
                        null, _transitionOverlay, new object[] { true });
                    _transitionOverlay.Paint += delegate(object s, PaintEventArgs pe)
                    {
                        pe.Graphics.Clear(Theme.Bg);
                        if (_transitionBmp == null) return;
                        float ease = 1f - (1f - _transitionT) * (1f - _transitionT) * (1f - _transitionT);
                        float alpha = Math.Max(0f, Math.Min(1f, 1f - ease));
                        float dx = -_transitionDir * 36f * ease;
                        var cm = new System.Drawing.Imaging.ColorMatrix { Matrix33 = alpha };
                        using (var ia = new System.Drawing.Imaging.ImageAttributes())
                        {
                            ia.SetColorMatrix(cm);
                            pe.Graphics.DrawImage(_transitionBmp,
                                new Rectangle((int)dx, 0, _transitionOverlay.Width, _transitionOverlay.Height),
                                0, 0, _transitionBmp.Width, _transitionBmp.Height, GraphicsUnit.Pixel, ia);
                        }
                    };
                    _screenHost.Controls.Add(_transitionOverlay);
                }
                _transitionOverlay.Visible = true;
                _transitionOverlay.BringToFront();
                if (_transitionTimer == null)
                {
                    _transitionTimer = new System.Windows.Forms.Timer { Interval = 16 };
                    _transitionTimer.Tick += delegate
                    {
                        _transitionT += 0.11f;
                        if (_transitionT >= 1f)
                        {
                            _transitionTimer.Stop();
                            if (_transitionOverlay != null) _transitionOverlay.Visible = false;
                            if (_transitionBmp != null) { _transitionBmp.Dispose(); _transitionBmp = null; }
                            return;
                        }
                        if (_transitionOverlay != null) _transitionOverlay.Invalidate();
                    };
                }
                _transitionTimer.Start();
            }
            catch { }
        }

        private void ShowScreen(int screen)
        {
            if (_screenHost == null || _wizard == null || _launched == null || _setupScreen == null) return;
            if (screen < 0) screen = 1;
            if (screen > 3) screen = 3;
            if (screen == 2 && !(IsServerAlive() || _launchedPreview)) screen = 1;
            int prev = _currentScreen;
            Control outgoing = prev == 0 ? (Control)_wizard : (prev == 1 ? (Control)_setupScreen : (prev == 2 ? (Control)_launched : (prev == 3 ? (Control)_presets : null)));
            if (prev != -1 && prev != screen) StartScreenTransition(outgoing, screen - prev);
            _currentScreen = screen;
            _setupScreen.Visible = screen == 1;
            _wizard.Visible = screen == 0;
            _launched.Visible = screen == 2;
            if (_presets != null) _presets.Visible = screen == 3;
            if (_nav != null) _nav.SelectedIndex = screen;
            if (screen == 0)
            {
                RefreshGuide();
            }
            else if (screen == 1)
            {
                _leftStack.PerformLayout();
                _rightStack.PerformLayout();
                LayoutRightPane();
            }
            else if (screen == 3)
            {
                if (_presets != null) _presets.PerformLayout();
            }
            else
            {
                RefreshLaunchedParams();
                _launched.PerformLayout();
                UpdateGraph();
            }
            _screenHost.Invalidate(true);
        }

        private void RefreshLaunchedParams()
        {
            if (_launched == null) return;
            bool running = IsServerAlive() || _launchedPreview;
            string host = _tbHost.Text.Trim();
            if (host.Length == 0) host = "127.0.0.1";
            string preset = _rbCustom.Checked ? "Custom" : (_uiPresetKey == "fast_prefill" ? "Fast Prefill" : (_uiPresetKey == "long_context" ? "Long Context" : (_uiPresetKey == "strict_parity" ? "Strict Parity" : "Balanced")));
            string kv = _cmbKv.Text + "  ·  " + _cmbMaxCtx.Text.Trim() + " ctx";
            string lp = _lpActive ? "2 MiB active" : (_lpGrantedPending ? "granted — sign out" : "4 KB (off)");
            string tune = _rocblasTableStatus == "active" ? "V2 active (lib=" + _rocblasLibSha16 + ")"
                : (_rocblasTableStatus == "bundled" ? "V2 bundled · no TheRock"
                : (_rocblasTableStatus == "mismatch" ? "lib sha16 mismatch"
                : (_rocblasTableStatus == "missing" ? "No V2 table"
                : (_rocblasTableStatus == "no_runtime" ? "No TheRock runtime" : (_rocblasTableStatus ?? "checking")))));
            bool ple = _cbNoPle.Checked ? false : FileOk(_tbPle.Text.Trim());
            bool prof = FileOk(_tbProfile.Text.Trim());
            bool mtp = _cbEnableMtp.Checked && (DirOk(_tbMtp.Text.Trim()) || FileOk(_tbMtp.Text.Trim()));
            var rows = new List<string[]>
            {
                new string[] { "ENDPOINT", "http://" + host + ":" + (int)_nudPort.Value },
                new string[] { "PRESET", preset },
                new string[] { "KV CACHE", kv },
                new string[] { "PREFILL", ((int)_nudPrefill.Value).ToString() + " tokens" },
                new string[] { "THINKING", _cmbEffort.Text },
                new string[] { "PARALLEL SLOTS", ((int)_nudParallel.Value).ToString() },
                new string[] { "ARENA PIN / RAM KEEP", ((int)_nudArenaPin.Value) + " GiB / " + ((int)_nudRamKeep.Value) + " GiB" },
                new string[] { "LARGE PAGES", lp, _lpActive ? "" : "warn" },
                new string[] { "ROCBLAS TUNING", tune, _rocblasTableStatus == "active" ? "" : "warn" },
                new string[] { "MODEL PARTS", (ple ? "PLE" : "no PLE") + "  ·  " + (mtp ? "DFlash2/MTP" : "no drafter") + "  ·  " + (prof ? "profile" : "no profile") }
            };
            if (!running) rows[0][1] = "stopped";
            _launched.SetParams(rows);
            _launched.SetRunning(running);
        }

        private void RefreshServerControls()
        {
            bool alive = IsServerAlive() || _launchedPreview;
            if (_btnStart != null)
            {
                _btnStart.Text = alive ? "View Live" : "Start Server";
                _btnStart.Kind = alive ? ButtonKind.Secondary : ButtonKind.Primary;
                _btnStart.Glyph = alive ? InkButton.GlyphKind.None : InkButton.GlyphKind.Play;
                _btnStart.Enabled = !_launchedPreview;
            }
            if (_btnStop != null) _btnStop.Enabled = alive && !_launchedPreview;
            if (_launched != null) _launched.SetRunning(alive);
            if (_nav != null) _nav.SetItemEnabled(2, alive);
        }

        private static bool FileOk(string path)
        {
            return !string.IsNullOrEmpty(path) && File.Exists(path);
        }

        private static bool DirOk(string path)
        {
            return !string.IsNullOrEmpty(path) && Directory.Exists(path);
        }

        private bool HasUsableModel()
        {
            bool trunkOk = FileOk(_tbTrunk.Text.Trim());
            bool packOk = DirOk(_tbPack.Text.Trim());
            bool pleOk = _cbNoPle.Checked || FileOk(_tbPle.Text.Trim());
            return trunkOk && packOk && pleOk;
        }

        private string CurrentModelName()
        {
            if (_currentModel >= 0 && _currentModel < _models.Count) return _models[_currentModel][0];
            string trunk = _tbTrunk.Text.Trim();
            if (trunk.Length > 0)
            {
                try { return Path.GetFileNameWithoutExtension(trunk); } catch { }
            }
            return "No model selected";
        }

        private WizardSnapshot BuildWizardSnapshot()
        {
            string pack = _tbPack.Text.Trim(), trunk = _tbTrunk.Text.Trim(), ple = _tbPle.Text.Trim();
            string py = _tbPythonExe.Text.Trim();
            bool pyOk = FileOk(py);
            bool venv = false;
            if (pyOk) { try { venv = IsRepoVenvPython(py); } catch { venv = false; } }
            var s = new WizardSnapshot();
            WizardModelInfo m = s.Model;
            m.PackFolder = pack;
            m.TrunkPath = trunk;
            m.PlePath = ple;
            m.NoPle = _cbNoPle.Checked;
            bool usesEngram = FamilyUsesEngram(_activeModelFamily);
            m.ActiveFamily = _activeModelFamily;
            m.FamilyShort = GetCatalogString(_activeModelFamily, "short", string.IsNullOrEmpty(_activeModelFamily) ? "AUTO-DETECT" : _activeModelFamily.ToUpperInvariant());
            m.UsesEngram = usesEngram;
            m.EngramLabel = GetCatalogString(_activeModelFamily, "engram_label", "PLE / Engram shard");
            m.FormatHint = GetCatalogString(_activeModelFamily, "layout_format", "");
            m.Pills = GetCatalogPills(_activeModelFamily);
            m.PackOk = DirOk(pack) || (!usesEngram && IsDirectContainerFile(trunk));
            m.PackDenseOk = m.PackOk && (FileOk(Path.Combine(pack, "dense.bin")) || FileOk(Path.Combine(pack, "pack", "dense.bin")));
            m.PackIndexOk = m.PackOk && (FileOk(Path.Combine(pack, "index.txt")) || FileOk(Path.Combine(pack, "pack", "index.txt")));
            m.TrunkOk = FileOk(trunk);
            m.PleOk = !usesEngram || _cbNoPle.Checked || FileOk(ple);
            m.ProfileOk = FileOk(_tbProfile.Text.Trim());
            string mtp = _tbMtp.Text.Trim();
            m.MtpOk = DirOk(mtp) || FileOk(mtp);
            m.Busy = _prepRunning;
            m.PrepDone = (bool[])_prepDone.Clone();
            m.PrepCurrent = _prepCurrent;
            s.PythonPath = py;
            s.PythonVersion = _detectedPyVersion;
            s.PythonOk = pyOk;
            s.PythonVenv = venv;
            s.PythonBusy = _venvBusy;
            s.PythonNumpyOk = pyOk && venv;
            s.PythonGgufOk = pyOk && venv;
            s.TuneStatus = _rocblasTableStatus ?? "checking";
            s.TuneBusy = _tuneRocblasRunning;
            s.TuneBadge = _tuneBadge ?? "";
            s.TuneLibSha16 = _rocblasLibSha16 ?? "";
            s.TuneTunerVer = _rocblasTunerVer ?? "";
            s.GpuArch = !string.IsNullOrEmpty(_detectedArch) ? _detectedArch : (_rocblasArch ?? "");
            s.LpActive = _lpActive;
            s.LpBusy = _lpBusy;
            s.LpGrantedPending = _lpGrantedPending;
            s.LpPrivilegeAssigned = _lpAssigned;
            s.LpMinKb = _lpMinKb;
            s.LpDetail = _lpDetail ?? "";
            string gpuBase = !string.IsNullOrEmpty(_graph.GpuLabel) ? _graph.GpuLabel.Replace("AMD Radeon ", "") : "Detecting GPU…";
            string gpuArch = !string.IsNullOrEmpty(_detectedArch) ? _detectedArch : _rocblasArch;
            var gpuParts = new List<string> { gpuBase };
            if (!string.IsNullOrEmpty(_detectedVramText)) gpuParts.Add(_detectedVramText);
            if (!string.IsNullOrEmpty(gpuArch)) gpuParts.Add(gpuArch);
            s.GpuSummary = string.Join(" · ", gpuParts.ToArray());

            string cpuBase = !string.IsNullOrEmpty(_graph.CpuLabel) ? _graph.CpuLabel.Replace("AMD ", "").Replace(" with Radeon Graphics", "") : "CPU";
            string ramText = _detectedTotalRamGib > 0 ? string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0:0.0} GiB RAM", _detectedTotalRamGib) : "RAM";
            s.CpuSummary = cpuBase + " · " + ramText;
            s.ArenaPinGib = (int)_nudArenaPin.Value;
            s.RamKeepGib = (int)_nudRamKeep.Value;
            return s;
        }

        // Keep the wizard, the Setup nudge, the nav tabs and the model card in sync.
        private void RefreshGuide()
        {
            if (_wizard == null || _nudge == null) return;
            WizardSnapshot s = BuildWizardSnapshot();
            bool modelDone = s.Model.PackOk && s.Model.TrunkOk && s.Model.PleOk;
            bool pyDone = s.PythonOk;
            bool tuneDone = s.TuneStatus == "active";
            bool lpDone = s.LpActive;
            s.StepDone = new bool[] { modelDone, pyDone, tuneDone, lpDone };
            s.StepBusy = new bool[] { s.Model.Busy, s.PythonBusy, s.TuneBusy, s.LpBusy };
            _wizard.SetState(s);

            int done = (modelDone ? 1 : 0) + (pyDone ? 1 : 0) + (tuneDone ? 1 : 0) + (lpDone ? 1 : 0);
            bool allDone = done >= 4;
            bool anyBusy = s.Model.Busy || s.PythonBusy || s.TuneBusy || s.LpBusy;
            bool started = done > 0;
            var todo = new List<string>();
            if (!modelDone) todo.Add("model");
            if (!pyDone) todo.Add("Python");
            if (!tuneDone) todo.Add("rocBLAS tuning");
            if (!lpDone) todo.Add("Large Pages");
            string summary;
            if (allDone) summary = "All four checks passed — ready to launch.";
            else if (!started) summary = "Four quick checks: model, Python, rocBLAS tuning and Large Pages.";
            else summary = "Still to do: " + string.Join(", ", todo.ToArray()) + ".";
            _nudgeShown = !allDone;
            _nudge.SetState(done, 4, summary, anyBusy);
            _nudge.Visible = _nudgeShown;
            if (allDone && !_wizardDone) { _wizardDone = true; _wizardDoneLoaded = true; }
            if (!_launchedPreview)
            {
                if (_nav != null)
                {
                    _nav.SetItemDot(0, false);
                    _nav.SetItemBadge(0, done + "/4", allDone ? Theme.Mint : Theme.Ember);
                    _nav.SetItemEnabled(2, IsServerAlive());
                }
                if (_btnStart != null) RefreshServerControls();
            }
            else if (_nav != null)
            {
                _nav.SetItemDot(0, false);
                _nav.SetItemBadge(0, done + "/4", allDone ? Theme.Mint : Theme.Ember);
            }
            LayoutRightPane();
        }

        // Folder picked/typed in the wizard: report what is inside and offer the next action.
        private void InspectFolderForWizard(string dir)
        {
            dir = (dir ?? "").Trim();
            if (dir.Length == 0)
            {
                _wizard.SetFolderPreview(false, false, false, false, false, false);
                return;
            }
            if (!Directory.Exists(dir))
            {
                _wizard.SetFolderPreview(true, false, false, false, false, false);
                _wizard.SetFolderVerdict(3, "Folder not found", dir + " does not exist.", "Check again", dir, 3, "");
                return;
            }
            if (ApplyBridgeInspectToWizard(dir)) return;
            string pack = null, trunk = null, ple = null, prof = null, mtp = null, shard1 = null, stockSingle = null;
            bool denseFound = false, indexFound = false;
            long shardBytes = 0;
            try
            {
                var dirs = new List<string> { dir };
                try { dirs.AddRange(Directory.GetDirectories(dir, "*", SearchOption.AllDirectories)); } catch { }
                foreach (string d in dirs)
                {
                    string dl = Path.GetFileName(d).ToLowerInvariant();
                    if (dl.Contains("mtp"))
                    {
                        if (mtp == null && (File.Exists(Path.Combine(d, "experts.bin")) || File.Exists(Path.Combine(d, "dense.bin")))) mtp = d;
                        continue;
                    }
                    bool hasDense = File.Exists(Path.Combine(d, "dense.bin"));
                    bool hasIndex = File.Exists(Path.Combine(d, "index.txt"));
                    if (hasDense) denseFound = true;
                    if (hasIndex) indexFound = true;
                    if (pack == null && hasDense && hasIndex) pack = d;
                }
                try
                {
                    foreach (string g in Directory.GetFiles(dir, "*.gguf", SearchOption.AllDirectories))
                    {
                        string name = Path.GetFileName(g).ToLowerInvariant();
                        if (name.Contains("ngram") || name.Contains("engram") || name.Contains("ple")) { if (ple == null) ple = g; }
                        else if (name.Contains("mmproj")) { }
                        else if (name.Contains("trunk")) { if (trunk == null) trunk = g; }
                        else if (IsStockShardName(name))
                        {
                            if (name.Contains("-00001-of-"))
                            {
                                if (shard1 == null)
                                {
                                    shard1 = g;
                                    try { shardBytes = new FileInfo(g).Length; } catch { }
                                }
                            }
                            else if (stockSingle == null) stockSingle = g;
                        }
                        // A plain single-file GGUF is a stock download to prepare, not a trunk.
                        else if (stockSingle == null) stockSingle = g;
                    }
                }
                catch { }
                try
                {
                    string[] profs = Directory.GetFiles(dir, "*expert-profile*.bin", SearchOption.AllDirectories);
                    if (profs.Length > 0) prof = profs[0];
                }
                catch { }
            }
            catch (Exception ex)
            {
                _wizard.SetFolderPreview(true, false, false, false, false, false);
                _wizard.SetFolderVerdict(3, "Could not inspect folder", ex.Message, "Check again", dir, 3, "");
                return;
            }
            // Check Glimmer FQ4 JSON+BIN and NemoChonk .strata packs before falling back to stock GGUF wording.
            string fq4File = null, strataFile = null;
            try
            {
                string[] fq4s = Directory.GetFiles(dir, "*.fq4.json", SearchOption.AllDirectories);
                if (fq4s.Length > 0) fq4File = fq4s[0];
                string[] strs = Directory.GetFiles(dir, "*.strata", SearchOption.AllDirectories);
                foreach (string sf in strs)
                {
                    string sn = Path.GetFileName(sf).ToLowerInvariant();
                    if (sn.Contains("dmtp") || sn.Contains("vision")) continue;
                    strataFile = sf; break;
                }
            }
            catch { }
            if (fq4File != null)
            {
                _activeModelFamily = "glimmer15";
                ApplyEngramUiState(); RefreshGuide();
                _wizard.SetFolderPreview(true, true, true, true, false, true);
                _wizard.SetFolderVerdict(1, "Glimmer 1.5 FQ4 container found", Path.GetFileName(fq4File) + "  ·  no engram/PLE needed", "Use this folder", dir, 1, "");
                return;
            }
            if (strataFile != null)
            {
                _activeModelFamily = "nemochonk";
                ApplyEngramUiState(); RefreshGuide();
                _wizard.SetFolderPreview(true, true, true, true, false, true);
                _wizard.SetFolderVerdict(1, "NemoChonk .strata pack found", Path.GetFileName(strataFile) + "  ·  no engram/PLE needed", "Use this folder", dir, 1, "");
                return;
            }
            string detFam = DetectModelFamilyFromPath(dir + " " + (trunk ?? "") + " " + (stockSingle ?? ""));
            if (!string.IsNullOrEmpty(detFam))
            {
                _activeModelFamily = detFam;
                ApplyEngramUiState(); RefreshGuide();
            }
            if (!FamilyUsesEngram(_activeModelFamily) && stockSingle != null && pack == null && trunk == null)
            {
                _wizard.SetFolderPreview(true, true, false, true, false, true);
                _wizard.SetFolderVerdict(1, "Direct GGUF model found — ready to load",
                    Path.GetFileName(stockSingle) + "  ·  no pack or engram/PLE needed", "Use this folder", dir, 1, "");
                return;
            }
            // Update the 4 artifact pills independently for what is actually inside this folder.
            _wizard.SetFolderPreview(true, denseFound, indexFound, trunk != null, mtp != null, ple != null);
            if (pack != null || trunk != null)
            {
                bool full = pack != null && trunk != null;
                var parts = new List<string>();
                if (pack != null) parts.Add("pack " + Path.GetFileName(pack));
                else if (denseFound) parts.Add("dense.bin (missing index.txt)");
                else if (indexFound) parts.Add("index.txt (missing dense.bin)");
                if (trunk != null) parts.Add(Path.GetFileName(trunk));
                if (ple != null) parts.Add("PLE " + Path.GetFileName(ple));
                else if (!_cbNoPle.Checked && !FileOk(_tbPle.Text.Trim())) parts.Add("no n-gram/PLE — pick or skip below");
                if (prof != null) parts.Add("expert profile");
                if (mtp != null) parts.Add("MTP draft");
                string joined = string.Join("  ·  ", parts.ToArray());
                if (full)
                {
                    bool alreadySelected =
                        string.Equals((_tbPack.Text ?? "").Trim().TrimEnd('\\', '/'), pack.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase) &&
                        string.Equals((_tbTrunk.Text ?? "").Trim(), trunk, StringComparison.OrdinalIgnoreCase);
                    if (alreadySelected)
                        _wizard.SetFolderVerdict(1, "Prepared Strata pack selected", joined, "", dir, 0, "");
                    else
                        _wizard.SetFolderVerdict(1, "Prepared Strata pack found", joined, "Use this folder", dir, 1, "");
                }
                else if (pack == null)
                    _wizard.SetFolderVerdict(2, "Trunk GGUF found — no complete pack yet",
                        joined, "Use this folder", dir, 1, "");
                else
                    _wizard.SetFolderVerdict(2, "Runtime pack found — no model GGUF yet",
                        joined + "  ·  pick trunk40.gguf below", "Use this folder", dir, 1, "");
                return;
            }
            if (denseFound || indexFound)
            {
                string title = (denseFound && !indexFound)
                    ? "Partial pack — dense.bin found, missing index.txt"
                    : (!denseFound && indexFound)
                        ? "Partial pack — index.txt found, missing dense.bin"
                        : "Partial pack — dense.bin and index.txt are in different folders";
                var parts = new List<string>();
                if (denseFound) parts.Add("dense.bin");
                if (indexFound) parts.Add("index.txt");
                if (mtp != null) parts.Add("MTP draft");
                if (ple != null) parts.Add("PLE " + Path.GetFileName(ple));
                _wizard.SetFolderVerdict(2, title,
                    string.Join("  ·  ", parts.ToArray()) + "  ·  needs both files in pack\\",
                    "Check again", dir, 3, "");
                return;
            }
            string stock = shard1 ?? stockSingle;
            if (stock != null)
            {
                long bytes = shardBytes;
                if (shard1 == null) { try { bytes = new FileInfo(stock).Length; } catch { } }
                string sizeText = bytes >= 1073741824L
                    ? (bytes / 1073741824.0).ToString("0.##") + " GB"
                    : (bytes / 1048576.0).ToString("0.#") + " MB";
                string role = shard1 != null ? "shard 1" : "single file";
                _wizard.SetFolderVerdict(2, "Stock GGUF download — not prepared yet",
                    Path.GetFileName(stock) + "  ·  " + sizeText + "  ·  " + role + "  ·  remake it into a pack",
                    "Prepare this GGUF", dir, 2, stock);
                return;
            }
            if (mtp != null)
            {
                _wizard.SetFolderVerdict(2, "Only MTP draft found here",
                    Path.GetFileName(mtp) + "  ·  missing pack\\ and trunk40.gguf",
                    "Check again", dir, 3, "");
                return;
            }
            if (ple != null)
            {
                _wizard.SetFolderVerdict(4, "n-gram / PLE table found",
                    Path.GetFileName(ple) + "  ·  pick it in N-GRAM / PLE TABLE below",
                    "", dir, 0, "");
                return;
            }
            _wizard.SetFolderVerdict(3, "Nothing usable found here",
                "No pack (dense.bin + index.txt), trunk GGUF or *-00001-of-*.gguf download inside.",
                "Check again", dir, 3, "");
        }

        // Matches HuggingFace-style multi-part names like model-Q4_K_M-00001-of-00002.gguf.
        private static bool IsStockShardName(string lowerName)
        {
            int i = lowerName.LastIndexOf("-of-", StringComparison.Ordinal);
            if (i <= 1) return false;
            int d = i - 1;
            while (d >= 0 && char.IsDigit(lowerName[d])) d--;
            if (d >= i - 1 || d < 0 || lowerName[d] != '-') return false;
            int j = i + 4;
            int start = j;
            while (j < lowerName.Length && char.IsDigit(lowerName[j])) j++;
            return j > start;
        }

        private void UseWizardFolder(string dir)
        {
            if (!Directory.Exists(dir)) return;
            ClassifyFolder(dir);
            AddModelEntry(dir, Path.GetFileName(dir.TrimEnd('\\', '/')));
            RefreshModelCard();
            SaveState();
            InspectFolderForWizard(dir);
            AppendLog("[getting-started] Using prepared folder: " + dir);
        }

        private void UpdateEndpointHint()
        {
            if (_lblEndpoint == null || _tbHost == null || _nudPort == null) return;
            string host = _tbHost.Text.Trim();
            if (host.Length == 0) host = "127.0.0.1";
            string full = string.Format("http://{0}:{1}/v1", host, (int)_nudPort.Value);
            string compact = string.Format("{0}:{1}", host, (int)_nudPort.Value);
            int avail = _lblEndpoint.Width - 4;
            int fullW = TextRenderer.MeasureText(full, _lblEndpoint.Font, new Size(2000, 40), TextFormatFlags.NoPadding).Width;
            int compW = TextRenderer.MeasureText(compact, _lblEndpoint.Font, new Size(2000, 40), TextFormatFlags.NoPadding).Width;
            if (avail >= fullW) { _lblEndpoint.Text = full; _lblEndpoint.Visible = true; }
            else if (avail >= compW) { _lblEndpoint.Text = compact; _lblEndpoint.Visible = true; }
            else { _lblEndpoint.Visible = false; }
        }

        private void SetOptionalExpanded(bool expand)
        {
            _showOptional = expand;
            if (_btnToggleOptional != null)
                _btnToggleOptional.Text = expand
                    ? "OPTIONAL · EXPERT PROFILE, TOKENIZER & VISION    HIDE ▾"
                    : "OPTIONAL · EXPERT PROFILE, TOKENIZER & VISION    SHOW ▸";
            if (_optionalPanel != null) _optionalPanel.Visible = expand;
            if (_setupTabHost != null) _setupTabHost.Height = expand ? 378 : 240;
            if (_modelBody != null) _modelBody.PerformLayout();
            if (_leftStack != null) _leftStack.PerformLayout();
        }

        // Model & Paths card stays mounted inside Setup tab 0.
        private void RefreshModelLayout()
        {
            if (_modelGroupRef != null) _modelGroupRef.Visible = true;
            if (_setupTabHost != null) _setupTabHost.Height = _showOptional ? 446 : 274;
            if (_leftStack != null) _leftStack.PerformLayout();
        }

        private void BuildModelPathRows(ToolTip tips)
        {
            _coreRows = new PathRow[5];
            _optRows = new PathRow[4];

            _coreRows[0] = MakePathRow(_modelBody, tips, "Pack folder", true, null, 208,
                "Pack folder (--pack): prepared model pack (dense.bin, index.txt). Optional when --native is set.");
            _coreRows[1] = MakePathRow(_modelBody, tips, "Model GGUF", false, "GGUF files (*.gguf)|*.gguf|All (*.*)|*.*", 208,
                "Main trunk/model GGUF (--native): prepared trunk40 or direct model GGUF.");
            _coreRows[2] = MakePathRow(_modelBody, tips, "PLE GGUF", false, "GGUF files (*.gguf)|*.gguf|All (*.*)|*.*", 208,
                "Per-layer embedding / engram shard (--ple-gguf): optional for Qwen, unused by Glimmer/NemoChonk/Inkling.");
            _coreRows[3] = MakePathRow(_modelBody, tips, "Drafter", false, "Drafter (*.pack;*.gguf;*.fq4.json;*.strata;*.bin)|*.pack;*.gguf;*.fq4.json;*.strata;*.bin|All (*.*)|*.*", 208,
                "Drafter file or folder (dflash2*.pack, dflash2.bin, mtp-*-rt\\, mtp-*.gguf, dspark*.gguf, drafter*.fq4.json, DMTP5.strata). Toggle built-in to auto-use model drafter.");
            _coreRows[4] = MakePathRow(_modelBody, tips, "Server Python", false, "python.exe|python.exe|All (*.*)|*.*", 208,
                "Python interpreter used to run serve.server (terminal\\.venv or system Python 3.x).");

            _tbPack = _coreRows[0].Field.Inner;
            _tbTrunk = _coreRows[1].Field.Inner;
            _tbPle = _coreRows[2].Field.Inner;
            _tbMtp = _coreRows[3].Field.Inner;
            _tbPythonExe = _coreRows[4].Field.Inner;

            _coreRows[0].Extra.Controls.Add(MakeHintLabel("optional with --native"));

            _cbUseDenseSameAsTrunk = MakeCheck("Also use for dense", true);
            _cbUseDenseSameAsTrunk.Dock = DockStyle.Fill;
            _coreRows[1].Extra.Controls.Add(_cbUseDenseSameAsTrunk);
            tips.SetToolTip(_cbUseDenseSameAsTrunk, "--native-dense-gguf: reuse the model GGUF for the dense trunk as well.");

            _cbNoPle = MakeCheck("no PLE", false);
            _cbNoPle.CheckedChanged += delegate { if (!_updatingPreset) { ApplyEngramUiState(); RefreshModelCard(); } };
            _tbTrunk.TextChanged += delegate
            {
                string tf = DetectModelFamilyFromPath(_tbTrunk.Text);
                if (!string.IsNullOrEmpty(tf) && tf != _activeModelFamily) { _activeModelFamily = tf; ApplyEngramUiState(); UpdateCliPreview(); }
            };
            _cmbPleIo = MakeCombo("direct", "mmap", "ram");
            _coreRows[2].Extra.Controls.Add(_cbNoPle);
            _coreRows[2].Extra.Controls.Add(_cmbPleIo);
            _coreRows[2].Extra.Layout += delegate
            {
                _cbNoPle.SetBounds(0, 0, 84, 28);
                _cmbPleIo.SetBounds(90, 0, 118, 28);
            };
            tips.SetToolTip(_cbNoPle, "--no-ple: skip the PLE embedding path entirely.");
            tips.SetToolTip(_cmbPleIo, "--ple-io: how PLE shards are read (direct / mmap / ram).");

            _btnSetupVenv = MakeButton("Setup .venv", ButtonKind.Secondary, delegate { SetupTerminalVenvAsync(); });
            _btnSetupVenv.Dock = DockStyle.Fill;
            _btnSetupVenv.Font = Fonts.UISemi(11.5f);
            _coreRows[4].Extra.Controls.Add(_btnSetupVenv);
            tips.SetToolTip(_btnSetupVenv, "Create or repair the terminal .venv used to run the server.");

            _optRows[0] = MakePathRow(_optionalPanel, tips, "Expert profile", false, "Profile (*.bin)|*.bin|All (*.*)|*.*", 208,
                "Expert profile (--expert-profile): optional .bin written by Auto-Detect or Prepare.");
            _optRows[1] = MakePathRow(_optionalPanel, tips, "Tokenizer dir", true, null, 208,
                "Tokenizer directory. Defaults to <pack>\\tokenizer when left empty.");
            _optRows[2] = MakePathRow(_optionalPanel, tips, "Vision mmproj", false, "GGUF files (*.gguf)|*.gguf|All (*.*)|*.*", 208,
                "Vision mmproj GGUF: required to enable multimodal --vision.");
            _optRows[3] = MakePathRow(_optionalPanel, tips, "Vision exe", false, "Executable (*.exe)|*.exe|All (*.*)|*.*", 208,
                "Vision executable: auto-filled from bin\\ when a mmproj is set.");

            _tbProfile = _optRows[0].Field.Inner;
            _tbTokenizer = _optRows[1].Field.Inner;
            _tbMmproj = _optRows[2].Field.Inner;
            _tbVisionExe = _optRows[3].Field.Inner;

            _optRows[0].Extra.Controls.Add(MakeHintLabel("optional .bin"));
            _optRows[1].Extra.Controls.Add(MakeHintLabel("default: <pack>\\tokenizer"));
            _optRows[3].Extra.Controls.Add(MakeHintLabel("auto from bin\\ if mmproj set"));

            _cbEnableMtp = MakeCheck("Draft", true);
            _cmbDrafter = MakeCombo("auto", "dflash2", "mtp", "dspark", "off");
            _cmbDrafter.SelectedItem = "auto";
            _cbDraftBuiltin = MakeCheck("built-in", true);
            _nudSpec = MakeNum(0, 8, 6);
            _coreRows[3].Extra.Controls.Add(_cmbDrafter);
            _coreRows[3].Extra.Controls.Add(_cbDraftBuiltin);
            _coreRows[3].Extra.Controls.Add(_nudSpec);
            _coreRows[3].Extra.Layout += delegate
            {
                _cmbDrafter.SetBounds(0, 0, 68, 28);
                _cbDraftBuiltin.SetBounds(72, 0, 88, 28);
                _nudSpec.SetBounds(164, 0, 44, 28);
            };
            _cmbDrafter.SelectedIndexChanged += delegate { ApplyDrafterUiState(); UpdateCliPreview(); };
            _cbDraftBuiltin.CheckedChanged += delegate { ApplyDrafterUiState(); UpdateCliPreview(); };
            tips.SetToolTip(_cmbDrafter, "Drafter mode: auto, dflash2 (.pack/.bin), mtp (built-in blk.40/sidecar), dspark (dspark*.gguf), or off.");
            tips.SetToolTip(_cbDraftBuiltin, "Use built-in / auto-detected drafter (MTP blk.40/sidecar or detected pack). Uncheck to specify a custom path.");
            tips.SetToolTip(_nudSpec, "Speculative draft depth (--spec).");

            _specMinPRow = new Panel { BackColor = BgDark };
            var smpLbl = new Label { Text = "Draft min-p", AutoSize = false, TextAlign = ContentAlignment.MiddleLeft, ForeColor = MutedText, BackColor = BgDark, Font = Fonts.UI(12f, FontStyle.Regular) };
            var specField = new FieldBox(28);
            _tbSpecMinP = specField.Inner;
            _tbSpecMinP.Text = "0.5";
            var smpHint = new Label { Text = "--spec-min-p (0.0 – 1.0 threshold)", AutoSize = false, TextAlign = ContentAlignment.MiddleLeft, ForeColor = Theme.Faint, BackColor = BgDark, Font = Fonts.MonoFont(9.5f) };
            _specMinPRow.Controls.Add(smpLbl);
            _specMinPRow.Controls.Add(specField);
            _specMinPRow.Controls.Add(smpHint);
            _specMinPRow.Layout += delegate
            {
                smpLbl.SetBounds(0, 0, PathLabelW, 28);
                specField.SetBounds(PathLabelW, 0, 88, 28);
                smpHint.SetBounds(PathLabelW + 96, 0, Math.Max(40, _specMinPRow.ClientSize.Width - PathLabelW - 96), 28);
            };
            _optionalPanel.Controls.Add(_specMinPRow);
            tips.SetToolTip(specField, "Speculative min-p threshold (--spec-min-p).");
            tips.SetToolTip(_tbSpecMinP, "Speculative min-p threshold (--spec-min-p).");
            ApplyDrafterUiState();

            _cbVision = MakeCheck("Enable --vision", false);
            _cbVision.Dock = DockStyle.Fill;
            _optRows[2].Extra.Controls.Add(_cbVision);
            tips.SetToolTip(_cbVision, "--vision: enable multimodal vision with the mmproj and vision exe.");

            _tbMmproj.TextChanged += delegate
            {
                if (!_updatingPreset && !string.IsNullOrWhiteSpace(_tbMmproj.Text))
                    AutoFillVisionExe(true);
            };

            _modelBody.Controls.Add(_optionalPanel);
        }

        private PathRow MakePathRow(Panel host, ToolTip tips, string label, bool isFolder, string filter, int extraWidth, string tip)
        {
            var pr = new PathRow();
            pr.ExtraWidth = extraWidth;
            pr.Row = new Panel { BackColor = Theme.Surface };
            pr.Label = new Label
            {
                Text = label,
                AutoSize = false,
                TextAlign = ContentAlignment.MiddleLeft,
                ForeColor = MutedText,
                BackColor = Theme.Surface,
                Font = Fonts.UI(11.5f, FontStyle.Regular),
                UseMnemonic = false
            };
            pr.Field = new FieldBox(28);
            TextBox tb = pr.Field.Inner;
            pr.Extra = new Panel { BackColor = Theme.Surface };
            pr.Browse = new InkButton { Text = "…", Kind = ButtonKind.Secondary, Font = Fonts.UISemi(12f), SurfaceOverride = BgDark };
            pr.Browse.Click += delegate
            {
                if (isFolder)
                {
                    using (var fbd = new FolderBrowserDialog())
                    {
                        if (Directory.Exists(tb.Text)) fbd.SelectedPath = tb.Text;
                        if (fbd.ShowDialog(this) == DialogResult.OK) tb.Text = fbd.SelectedPath;
                    }
                }
                else
                {
                    using (var ofd = new OpenFileDialog { Filter = filter ?? "All files (*.*)|*.*" })
                    {
                        if (File.Exists(tb.Text)) ofd.InitialDirectory = Path.GetDirectoryName(tb.Text);
                        if (ofd.ShowDialog(this) == DialogResult.OK) tb.Text = ofd.FileName;
                    }
                }
            };
            if (tip != null)
            {
                tips.SetToolTip(pr.Label, tip);
                tips.SetToolTip(tb, tip);
                tips.SetToolTip(pr.Field, tip);
            }
            tips.SetToolTip(pr.Browse, "Browse…");
            pr.Row.Controls.Add(pr.Label);
            pr.Row.Controls.Add(pr.Field);
            pr.Row.Controls.Add(pr.Extra);
            pr.Row.Controls.Add(pr.Browse);
            host.Controls.Add(pr.Row);
            return pr;
        }


        private void ApplyDrafterUiState()
        {
            if (_cmbDrafter == null || _coreRows == null || _coreRows.Length < 4 || _coreRows[3] == null) return;
            string mode = (_cmbDrafter.SelectedItem != null ? _cmbDrafter.SelectedItem.ToString() : "auto").ToLowerInvariant();
            bool active = mode != "off";
            if (_cbEnableMtp != null) _cbEnableMtp.Checked = active;
            if (_cbDraftBuiltin != null) _cbDraftBuiltin.Enabled = active;
            if (_nudSpec != null) _nudSpec.Enabled = active;
            bool allowPath = active && (_cbDraftBuiltin == null || !_cbDraftBuiltin.Checked || !string.IsNullOrWhiteSpace(_tbMtp.Text));
            _coreRows[3].Field.Enabled = allowPath;
            _coreRows[3].Browse.Enabled = active;
            _coreRows[3].Label.ForeColor = active ? MutedText : Theme.Faint;
        }

        private void LayoutModelRows()
        {
            int w = _modelBody.ClientSize.Width;
            if (w < 40) return;
            LayoutPathRowList(_coreRows, w, 10);
            if (_btnToggleOptional != null) _btnToggleOptional.SetBounds(0, 186, w, 24);
            _optionalPanel.SetBounds(0, 216, w, 174);
            LayoutPathRowList(_optRows, _optionalPanel.ClientSize.Width, 0);
            if (_specMinPRow != null) { _specMinPRow.SetBounds(0, 138, _optionalPanel.ClientSize.Width, 28); _specMinPRow.PerformLayout(); }
        }

        private static void LayoutPathRowList(PathRow[] rows, int w, int y0)
        {
            if (rows == null || w < 40) return;
            const int bw = 32, gap = 6;
            for (int i = 0; i < rows.Length; i++)
            {
                PathRow r = rows[i];
                if (r == null) continue;
                r.Row.SetBounds(0, y0 + i * 34, w, 28);
                r.Label.SetBounds(0, 0, PathLabelW, 28);
                int right = w;
                if (r.Browse != null) { r.Browse.SetBounds(w - bw, 0, bw, 28); right = w - bw - gap; }
                if (r.Extra != null) { r.Extra.SetBounds(right - r.ExtraWidth, 0, r.ExtraWidth, 28); right -= r.ExtraWidth + gap; }
                r.Field.SetBounds(PathLabelW, 0, Math.Max(40, right - PathLabelW), 28);
            }
        }

        private static Label MakeHintLabel(string text)
        {
            return new Label
            {
                Text = text,
                Dock = DockStyle.Fill,
                AutoSize = false,
                AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft,
                ForeColor = Theme.Faint,
                BackColor = BgDark,
                Font = Fonts.UI(11f, FontStyle.Regular),
                UseMnemonic = false
            };
        }

        private static Label MakeCellLabel(string caption)
        {
            return new Label
            {
                Text = caption,
                AutoSize = false,
                TextAlign = ContentAlignment.BottomLeft,
                ForeColor = MutedText,
                BackColor = Theme.Surface,
                Font = Fonts.UISemi(10f),
                UseMnemonic = false
            };
        }

        private static Control[] MakeCell(string caption, Control ctrl, ToolTip tips, string tip)
        {
            Label lbl = MakeCellLabel(caption);
            if (tips != null)
            {
                tips.SetToolTip(lbl, tip);
                tips.SetToolTip(ctrl, tip);
            }
            return new Control[] { lbl, ctrl };
        }

        private InkButton MakeButton(string text, ButtonKind kind, EventHandler onClick)
        {
            var b = new InkButton { Text = text, Kind = kind, Width = 100, Height = 30, Font = Fonts.UISemi(Theme.FsMd) };
            if (onClick != null) b.Click += onClick;
            return b;
        }

        private InkToggle MakeCheck(string text, bool isChecked)
        {
            return new InkToggle { Text = text, Checked = isChecked, Height = 24, Width = 160 };
        }

        private InkCombo MakeCombo(params string[] items)
        {
            var c = new InkCombo(false);
            c.Items.AddRange(items);
            if (items.Length > 0) c.SelectedIndex = 0;
            return c;
        }

        private InkCombo MakeEditableCombo(params string[] items)
        {
            var c = new InkCombo(true);
            c.Items.AddRange(items);
            if (items.Length > 0) c.Text = items[0];
            return c;
        }

        private InkSpin MakeNum(int min, int max, int val)
        {
            return new InkSpin
            {
                Minimum = min,
                Maximum = max,
                Value = val,
                Height = 28,
                Width = 96
            };
        }

        private void ApplyPresetFast()
        {
            _updatingPreset = true;
            _uiPresetKey = "balanced";
            _rbFast.Checked = true;
            _cmbKv.SelectedItem = "nvfp4";
            _cmbMaxCtx.Text = "262144";
            _cmbKvRes.Text = "32768";
            _cbExperimental.Checked = true;
            _cbPrefillMmq.Checked = true;
            _cbDenseI8.Checked = true;
            _cbExpdec.Checked = true;
            _cbExpdecDown.Checked = true;
            _cbLayerMajor.Checked = true;
            _nudExpdecR.Value = 2;
            _nudExpdecDR.Value = 4;
            _nudExpdecMinB.Value = 2;
            _cbProvenSafe.Checked = true;
            _cbShStreamOff.Checked = true;
            _cbDeterministic.Checked = false;
            _nudArenaPin.Value = 11;
            _nudRamKeep.Value = 4;
            _nudVramRes.Value = 2048;
            _nudConvCache.Value = 2048;
            _nudParallel.Value = 1;
            _updatingPreset = false;
        }

        private void ApplyPresetStrict()
        {
            _updatingPreset = true;
            _uiPresetKey = "strict_parity";
            _rbStrict.Checked = true;
            _cmbKv.SelectedItem = "nvfp4";
            _cmbMaxCtx.Text = "262144";
            _cmbKvRes.Text = "32768";
            _cbExperimental.Checked = false;
            _cbPrefillMmq.Checked = false;
            _cbDenseI8.Checked = false;
            _cbExpdec.Checked = false;
            _cbExpdecDown.Checked = false;
            _cbLayerMajor.Checked = false;
            _nudExpdecR.Value = 2;
            _nudExpdecDR.Value = 4;
            _nudExpdecMinB.Value = 2;
            _cbProvenSafe.Checked = false;
            _cbShStreamOff.Checked = true;
            _cbDeterministic.Checked = false;
            _nudArenaPin.Value = 11;
            _nudRamKeep.Value = 4;
            _nudVramRes.Value = 2048;
            _nudConvCache.Value = 2048;
            _nudParallel.Value = 1;
            _updatingPreset = false;
        }

        private static string SanitizeSlug(string name)
        {
            if (string.IsNullOrWhiteSpace(name)) return "model";
            var sb = new StringBuilder();
            foreach (char ch in name.Trim())
            {
                if (char.IsLetterOrDigit(ch) || ch == '-' || ch == '_') sb.Append(ch);
                else if (ch == ' ' || ch == '.') sb.Append('-');
            }
            string s = sb.ToString().Trim('-');
            return string.IsNullOrEmpty(s) ? "model" : s;
        }

        private string DeriveModelName()
        {
            string raw = "";
            if (!string.IsNullOrWhiteSpace(_tbTrunk.Text))
                raw = Path.GetFileNameWithoutExtension(_tbTrunk.Text.Trim());
            else if (!string.IsNullOrWhiteSpace(_tbPack.Text))
                raw = Path.GetFileName(_tbPack.Text.Trim().TrimEnd('\\', '/'));
            if (string.IsNullOrWhiteSpace(raw)) return "qwen4-35b-a3b";
            if (raw.StartsWith("trunk40-", StringComparison.OrdinalIgnoreCase))
                raw = raw.Substring(8);
            return SanitizeSlug(raw).ToLowerInvariant();
        }

        private static void WriteUniformProfile(string path, int nLayer, int nExpert)
        {
            int count = nLayer * nExpert;
            using (var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(Encoding.ASCII.GetBytes("STRP"));
                bw.Write((uint)1);
                bw.Write((uint)nLayer);
                bw.Write((uint)nExpert);
                bw.Write((uint)count);
                bw.Write((uint)count);
                var table = new int[nLayer * nExpert];
                int slot = 0;
                for (int e = 0; e < nExpert; e++)
                {
                    for (int l = 0; l < nLayer; l++)
                    {
                        bw.Write((ushort)l);
                        bw.Write((ushort)e);
                        table[l * nExpert + e] = slot++;
                    }
                }
                for (int i = 0; i < table.Length; i++)
                    bw.Write(table[i]);
            }
        }

        private void ShowRelayoutCommandsDialog(string family)
        {
            string fam = (family ?? "").Trim().ToLowerInvariant();
            string title, body;
            if (fam == "glimmer15")
            {
                title = "Glimmer 1.5 Relayout Commands (FQ4)";
                body = "The built-in GGUF splitter is Qwen4-only. For Glimmer 1.5, run:\n\n" +
                    "Pure lossless FQ4_256:\n" +
                    "  python tools\\glimmer_lean_quant.py --repack-fq4 <Meta-INT4> <out>\\fq4 --unpermute-rope\n\n" +
                    "16 GiB FQ4-hybrid (cross-checkpoint — see docs/guides/GLIMMER15.md):\n" +
                    "  python tools\\build_glimmer_hybrid.py --src-json <fq4>\\target.fq4.json --src-bin <fq4>\\target.fq4bin --gguf <UD-IQ3_XXS.gguf> --out-dir <out>\\fq4-hybrid";
            }
            else if (fam == "nemochonk")
            {
                title = "NemoChonk MXFP4 Trunk Relayout";
                body = "The built-in GGUF splitter is Qwen4-only. For NemoChonk .strata packs, run:\n\n" +
                    "  python models\\nemochonk\\runtime\\tools\\repack_nemochonk_trunk.py \\\n" +
                    "    --src NemoChonk-Nano-95B-A7B-Ultra.strata \\\n" +
                    "    --out NemoChonk-Nano-95B-A7B-Ultra-trunk-MX.strata --config MX\n\n" +
                    "Note: repacks Section 1 fixed trunk only; GSQ-RCO GGUFs load directly without splitting.";
            }
            else
            {
                title = "Direct GGUF — No Split Needed";
                body = "Inkling-2-Mini loads native single GGUF files directly (UD-IQ1_S, GSQ-RCO-IQ3_S, UD-Q2_K_XL). No split, pack, or engram/PLE shard is required.";
            }
            AlertUser(body, title, MessageBoxIcon.Information);
        }

        private void PrepareRawGgufAsync(string presetShard = null)
        {
            string py = _tbPythonExe.Text.Trim();
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AutoDetectPython();
                py = _tbPythonExe.Text.Trim();
            }
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AlertUser("Select a Python 3.10+ executable first (missing dependencies will be installed automatically).", "Python Missing", MessageBoxIcon.Warning);
                return;
            }
            string splitPy = Path.Combine(_repoRoot, "terminal", "tools", "qwen4_split_gguf.py");
            string packPy = Path.Combine(_repoRoot, "terminal", "tools", "iq_pack.py");
            string mtpPy = Path.Combine(_repoRoot, "terminal", "tools", "qwen4_mtp_rt.py");
            if (!File.Exists(splitPy) || !File.Exists(packPy))
            {
                AlertUser("Preparation tools missing under terminal\\tools\\.", "Tools Missing", MessageBoxIcon.Error);
                return;
            }

            string srcGguf = presetShard;
            if (string.IsNullOrEmpty(srcGguf))
            {
                using (var ofd = new OpenFileDialog
                {
                    Title = "Select Raw HuggingFace Shard-1 GGUF (e.g. *-00001-of-00002.gguf)",
                    Filter = "GGUF files (*.gguf)|*.gguf|All (*.*)|*.*"
                })
                {
                    if (File.Exists(_tbTrunk.Text)) ofd.InitialDirectory = Path.GetDirectoryName(_tbTrunk.Text);
                    if (ofd.ShowDialog(this) != DialogResult.OK) return;
                    srcGguf = ofd.FileName;
                }
            }
            AutoLinkPle(Path.GetDirectoryName(srcGguf));

            string stem = Path.GetFileNameWithoutExtension(srcGguf);
            if (stem.EndsWith("-00001-of-00002", StringComparison.OrdinalIgnoreCase))
                stem = stem.Substring(0, stem.Length - "-00001-of-00002".Length);
            string defaultDest = Path.Combine(Path.GetDirectoryName(srcGguf) ?? _stateDir, SanitizeSlug(stem) + "-prepared");

            string destDir;
            using (var fbd = new FolderBrowserDialog
            {
                Description = "Pick output folder for prepared trunk40 GGUF, pack/, and mtp-rt/",
                SelectedPath = Directory.Exists(defaultDest) ? defaultDest : Path.GetDirectoryName(defaultDest)
            })
            {
                if (fbd.ShowDialog(this) != DialogResult.OK) return;
                destDir = string.Equals(fbd.SelectedPath, Path.GetDirectoryName(defaultDest), StringComparison.OrdinalIgnoreCase)
                    ? defaultDest
                    : fbd.SelectedPath;
            }

            string slug = SanitizeSlug(stem);
            string trunkOut = Path.Combine(destDir, "trunk40-" + slug + ".gguf");
            string packOut = Path.Combine(destDir, "pack");
            string mtpOut = Path.Combine(destDir, "mtp-rt-blk40");
            string profOut = Path.Combine(destDir, "expert-profile-40x256.bin");

            _prepRunning = true;
            _prepDone = new bool[] { false, false, false, false };
            _prepCurrent = 0;
            RefreshGuide();
            AppendLog("[prepare] Checking Python environment...");
            try { _modelCard.SetState(ModelCard.CardState.Steps); _modelCard.SetSteps(null, 0); } catch { }

            Task.Run(delegate
            {
                try
                {
                    try
                    {
                    string depErr;
                    if (!EnsurePythonDependenciesSync(ref py, true, out depErr))
                    {
                        BeginInvoke(new Action(delegate
                        {
                            AlertUser(depErr + "\n\nClick 'Setup .venv' in Section 2 or select a working Python 3.10+.", "Python Dependency Setup Failed", MessageBoxIcon.Warning);
                        }));
                        return;
                    }
                    Directory.CreateDirectory(destDir);

                    AppendLog("[prepare] 1/4 Splitting merged tensors & trunk view -> " + trunkOut);
                    PostPrep(new bool[] { false, false, false, false }, 0);
                    string termDir = Path.Combine(_repoRoot, "terminal");
                    int rc1 = RunCaptured(py, string.Format("\"{0}\" --gguf \"{1}\" --out \"{2}\"", splitPy, srcGguf, trunkOut), termDir);
                    if (rc1 != 0 || !File.Exists(trunkOut))
                    {
                        AppendLog("[prepare] Failed at qwen4_split_gguf.py");
                        return;
                    }

                    AppendLog("[prepare] 2/4 Building runtime pack -> " + packOut);
                    PostPrep(new bool[] { true, false, false, false }, 1);
                    int rc2 = RunCaptured(py, string.Format("\"{0}\" --gguf \"{1}\" --out \"{2}\" --compat-bf16", packPy, trunkOut, packOut), termDir);
                    if (rc2 != 0 || !File.Exists(Path.Combine(packOut, "index.txt")))
                    {
                        AppendLog("[prepare] Failed at iq_pack.py");
                        return;
                    }

                    bool mtpOk = false;
                    if (File.Exists(mtpPy))
                    {
                        AppendLog("[prepare] 3/4 Extracting MTP blk.40 runtime -> " + mtpOut);
                        PostPrep(new bool[] { true, true, false, false }, 2);
                        int rc3 = RunCaptured(py, string.Format("\"{0}\" --gguf \"{1}\" --out \"{2}\" --experts native", mtpPy, srcGguf, mtpOut), termDir);
                        mtpOk = (rc3 == 0 && File.Exists(Path.Combine(mtpOut, "experts.bin")));
                        if (mtpOk && !File.Exists(Path.Combine(mtpOut, ".strata-prepared.json")))
                            WriteJsonUtf8NoBom(Path.Combine(mtpOut, ".strata-prepared.json"), new Dictionary<string, object> { { "tool", "qwen4_mtp_rt" }, { "version", 1 } });
                        if (!mtpOk) AppendLog("[prepare] Note: No in-file MTP block prepared (supply DFlash2 or an external drafter).");
                    }
                    else
                    {
                        AppendLog("[prepare] Step 3/4 skipped: qwen4_mtp_rt.py is not in this checkout (use DFlash2 or an external drafter).");
                    }

                    AppendLog("[prepare] 4/4 Writing 40x256 expert profile -> " + profOut);
                    PostPrep(new bool[] { true, true, mtpOk, false }, 3);
                    WriteUniformProfile(profOut, 40, 256);

                    BeginInvoke(new Action(delegate
                    {
                        _tbPack.Text = packOut;
                        _tbTrunk.Text = trunkOut;
                        _cbUseDenseSameAsTrunk.Checked = true;
                        _tbProfile.Text = profOut;
                        _tbTokenizer.Text = "";
                        if (mtpOk)
                        {
                            _tbMtp.Text = mtpOut;
                            _cbEnableMtp.Checked = true;
                        }
                        else
                        {
                            _tbMtp.Text = "";
                            _cbEnableMtp.Checked = false;
                        }
                        SaveState();
                        AppendLog("[prepare] DONE! Prepared files are filled in. Ensure PLE GGUF (--ple-gguf) points to your Qwen4 ngram-BF16 shard, then click Start Server.");
                        try
                        {
                            _modelCard.SetSteps(new bool[] { true, true, mtpOk, true }, 4);
                            _prepDone = new bool[] { true, true, mtpOk, true };
                            _prepCurrent = 4;
                            AddModelEntry(destDir, slug);
                            ClassifyFolder(destDir);
                            RefreshModelCard();
                        }
                        catch { }
                    }));
                }
                    catch (Exception ex)
                    {
                        AppendLog("[prepare] Error: " + ex.Message);
                    }
                }
                finally
                {
                    try
                    {
                        BeginInvoke(new Action(delegate
                        {
                            _prepRunning = false;
                            _prepCurrent = 0;
                            RefreshGuide();
                        }));
                    }
                    catch { }
                }
            });
        }

        private void PostPrep(bool[] done, int current)
        {
            try
            {
                BeginInvoke(new Action(delegate
                {
                    _prepDone = done;
                    _prepCurrent = current;
                    RefreshGuide();
                }));
            }
            catch { }
        }

        private void AutoDetectModelFolder()
        {
            using (var fbd = new FolderBrowserDialog { Description = "Pick prepared model folder (auto-fills pack, trunk GGUF, profile, PLE, MTP)" })
            {
                if (fbd.ShowDialog(this) != DialogResult.OK) return;
                ClassifyFolder(fbd.SelectedPath);
            }
        }

        private void ClassifyFolder(string dir)
        {
            string foundPack = null;
            var allDirs = new List<string> { dir };
            try { allDirs.AddRange(Directory.GetDirectories(dir, "*", SearchOption.AllDirectories)); } catch { }
            foreach (var d in allDirs)
            {
                string dl = Path.GetFileName(d).ToLowerInvariant();
                if (dl.Contains("mtp")) continue;
                if (File.Exists(Path.Combine(d, "dense.bin")) && File.Exists(Path.Combine(d, "index.txt")))
                {
                    foundPack = d;
                    break;
                }
            }
            if (!string.IsNullOrEmpty(foundPack)) _tbPack.Text = foundPack;

            var ggufs = Directory.GetFiles(dir, "*.gguf", SearchOption.AllDirectories);
            string bestTrunk = null;
            foreach (var g in ggufs)
            {
                string name = Path.GetFileName(g).ToLowerInvariant();
                if (name.Contains("ngram") || name.Contains("engram") || name.Contains("ple"))
                    _tbPle.Text = g;
                else if (name.Contains("mmproj"))
                {
                    _tbMmproj.Text = g;
                    AutoFillVisionExe(true);
                }
                else if (name.Contains("trunk"))
                    bestTrunk = g;
                else if (bestTrunk == null)
                    bestTrunk = g;
            }
            try
            {
                string[] fq4s = Directory.GetFiles(dir, "*.fq4.json", SearchOption.AllDirectories);
                if (fq4s.Length > 0) bestTrunk = fq4s[0];
                else
                {
                    string[] strs = Directory.GetFiles(dir, "*.strata", SearchOption.AllDirectories);
                    foreach (string sf in strs)
                    {
                        string sn = Path.GetFileName(sf).ToLowerInvariant();
                        if (sn.Contains("dmtp") || sn.Contains("vision")) continue;
                        bestTrunk = sf; break;
                    }
                }
            }
            catch { }
            if (!string.IsNullOrEmpty(bestTrunk)) _tbTrunk.Text = bestTrunk;
            string clsFam = DetectModelFamilyFromPath(dir + " " + (bestTrunk ?? ""));
            if (!string.IsNullOrEmpty(clsFam)) _activeModelFamily = clsFam;
            ApplyEngramUiState();

            var profs = Directory.GetFiles(dir, "*expert-profile*.bin", SearchOption.AllDirectories);
            if (profs.Length > 0) _tbProfile.Text = profs[0];

            string foundMtp = null;
            foreach (var d in Directory.GetDirectories(dir, "*mtp*", SearchOption.AllDirectories))
            {
                if (File.Exists(Path.Combine(d, "experts.bin")) || File.Exists(Path.Combine(d, "dense.bin")))
                {
                    foundMtp = d;
                    break;
                }
            }
            if (!string.IsNullOrEmpty(foundMtp))
            {
                _tbMtp.Text = foundMtp;
                _cbEnableMtp.Checked = true;
            }

            // Clear redundant custom tokenizer override when <pack>\tokenizer exists
            if (!string.IsNullOrEmpty(foundPack) && Directory.Exists(Path.Combine(foundPack, "tokenizer")))
                _tbTokenizer.Text = "";

            SaveState();
            AppendLog(string.Format("[auto-detect] Scanned {0} (pack={1}, gguf={2}, mtp={3})",
                dir,
                string.IsNullOrEmpty(foundPack) ? "(none)" : Path.GetFileName(foundPack),
                string.IsNullOrEmpty(bestTrunk) ? "(none)" : Path.GetFileName(bestTrunk),
                string.IsNullOrEmpty(foundMtp) ? "(none)" : Path.GetFileName(foundMtp)));
            RefreshModelCard();
        }
        private void WireModelCard()
        {
            _modelCard.LocateRequested += delegate { AutoDetectModelFolder(); };
            _modelCard.PrepareRequested += delegate { PrepareRawGgufAsync(); };
            _modelCard.GuidanceScanRequested += delegate(string f) { ScanDownloadFolder(f); };
            _modelCard.UseFolderRequested += delegate(string f) { UseDownloadFolder(f); };
            _modelCard.AddModelRequested += delegate { AddModelFromFolder(); };
            _modelCard.RegistryChanged += delegate(int i)
            {
                if (i >= 0 && i < _models.Count)
                {
                    _currentModel = i;
                    ClassifyFolder(_models[i][1]);
                    SaveState();
                }
            };
            _modelCard.RemoveModelRequested += delegate
            {
                if (_currentModel >= 0 && _currentModel < _models.Count)
                {
                    _models.RemoveAt(_currentModel);
                    _currentModel = -1;
                    _modelCard.SetRegistry(ModelNames(), -1);
                    RefreshModelCard();
                    SaveState();
                }
            };
            _modelCard.AdvancedToggled += delegate
            {
                _modelAdvanced = !_modelAdvanced;
                RefreshModelLayout();
            };
            _modelCard.OpenFolderRequested += delegate
            {
                string dir = !string.IsNullOrEmpty(_tbPack.Text) ? _tbPack.Text
                    : (!string.IsNullOrEmpty(_tbTrunk.Text) ? Path.GetDirectoryName(_tbTrunk.Text) : null);
                if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
                    Process.Start(new ProcessStartInfo("explorer.exe", "\"" + dir + "\""));
            };
            _modelCard.ChangeRequested += delegate
            {
                _dlWatchTimer.Stop();
                _modelCard.SetState(ModelCard.CardState.Empty);
                RefreshGuide();
            };
            // Watch the chosen download folder so a landing download shows up without rescan.
            _dlWatchTimer = new System.Windows.Forms.Timer { Interval = 5000 };
            _dlWatchTimer.Tick += delegate
            {
                if (!string.IsNullOrEmpty(_dlWatchFolder) && Directory.Exists(_dlWatchFolder))
                    ScanDownloadFolder(_dlWatchFolder);
            };
        }

        private List<string> ModelNames()
        {
            var names = new List<string>();
            foreach (var m in _models) names.Add(m[0]);
            return names;
        }

        private void AddModelEntry(string folder, string name)
        {
            foreach (var m in _models)
            {
                if (string.Equals(m[1], folder, StringComparison.OrdinalIgnoreCase))
                {
                    _currentModel = _models.IndexOf(m);
                    _modelCard.SetRegistry(ModelNames(), _currentModel);
                    return;
                }
            }
            _models.Add(new string[] { name, folder });
            _currentModel = _models.Count - 1;
            _modelCard.SetRegistry(ModelNames(), _currentModel);
        }

        private void AddModelFromFolder()
        {
            using (var fbd = new FolderBrowserDialog { Description = "Pick a prepared model folder to add to the registry" })
            {
                if (fbd.ShowDialog(this) != DialogResult.OK) return;
                string dir = fbd.SelectedPath;
                ClassifyFolder(dir);
                AddModelEntry(dir, Path.GetFileName(dir));
                RefreshModelCard();
                SaveState();
            }
        }

        // Card reflects current fields: checklist + ready line + pre-flight.
        private void RefreshModelCard()
        {
            if (_modelCard == null) return;
            bool usesEngram = FamilyUsesEngram(_activeModelFamily);
            bool trunkOk = !string.IsNullOrEmpty(_tbTrunk.Text) && File.Exists(_tbTrunk.Text);
            bool packOk = (!string.IsNullOrEmpty(_tbPack.Text) && Directory.Exists(_tbPack.Text)) || (!usesEngram && IsDirectContainerFile(_tbTrunk.Text));
            bool pleOk = !usesEngram || _cbNoPle.Checked || (!string.IsNullOrEmpty(_tbPle.Text) && File.Exists(_tbPle.Text));
            bool pyOk = !string.IsNullOrEmpty(_tbPythonExe.Text) && File.Exists(_tbPythonExe.Text);
            bool optOk = !string.IsNullOrEmpty(_tbProfile.Text) || !string.IsNullOrEmpty(_tbMtp.Text);
            bool hasModel = packOk || trunkOk;
            if (hasModel)
            {
                if (_dlWatchTimer != null) _dlWatchTimer.Stop();
                _modelCard.SetState(ModelCard.CardState.Ready);
                _modelCard.SetParts(new bool[] { packOk, trunkOk, pleOk, pyOk, optOk });
                string nm = (_currentModel >= 0 && _currentModel < _models.Count) ? _models[_currentModel][0]
                    : (!string.IsNullOrEmpty(_tbTrunk.Text) ? Path.GetFileNameWithoutExtension(_tbTrunk.Text) : "model");
                _modelCard.SetReadyLine(nm + "  ·  " + (packOk ? Path.GetFileName(_tbPack.Text.TrimEnd('\\', '/')) : "pack missing"));
                RunPreflight(packOk, trunkOk, pleOk, pyOk);
            }
            else
            {
                _modelCard.SetState(ModelCard.CardState.Empty);
            }
            UpdateGraph();
            RefreshGuide();
        }

        // Inline pre-flight badges: missing pieces are named before Start is attempted.
        private void RunPreflight(bool packOk, bool trunkOk, bool pleOk, bool pyOk)
        {
            var missing = new List<string>();
            bool usesEngram = FamilyUsesEngram(_activeModelFamily);
            if (!trunkOk) missing.Add(usesEngram ? "trunk GGUF" : "model file");
            if (!packOk && usesEngram) missing.Add("pack folder");
            if (!pleOk && usesEngram) missing.Add("PLE / engram");
            if (!pyOk) missing.Add("Python");
            if (missing.Count == 0) _modelCard.SetPreflight("Pre-flight OK — ready to launch", Theme.Ok);
            else _modelCard.SetPreflight("Missing: " + string.Join(", ", missing.ToArray()), Theme.Warn);
        }

        // Guidance: scan a download folder for shard-1, count shards, report sizes.
        private void ScanDownloadFolder(string folder)
        {
            if (string.IsNullOrEmpty(folder) || !Directory.Exists(folder))
            {
                _modelCard.SetGuidanceStatus("Folder not found — pick where your download landed.", Theme.Err);
                return;
            }
            try
            {
                var shards = new List<string>();
                foreach (var f in Directory.GetFiles(folder, "*.gguf", SearchOption.AllDirectories))
                {
                    string n = Path.GetFileName(f).ToLowerInvariant();
                    if (n.Contains("-00001-of-") || n.Contains("-00002-of-") || n.Contains("ngram") || n.Contains("ple"))
                        shards.Add(f);
                }
                if (shards.Count == 0)
                {
                    _modelCard.SetGuidanceStatus("No shard GGUFs found here yet — the scan re-runs when you press Scan again.", Theme.Warn);
                    return;
                }
                long bytes = 0;
                foreach (var s in shards) bytes += new FileInfo(s).Length;
                _modelCard.SetGuidanceStatus(string.Format("Found {0} file(s), {1:0.##} GB — press \"Use this folder\".", shards.Count, bytes / 1073741824.0), Theme.Ok);
                _dlWatchFolder = folder;
                if (_dlWatchTimer != null) _dlWatchTimer.Start();
            }
            catch (Exception ex)
            {
                _modelCard.SetGuidanceStatus("Scan failed: " + ex.Message, Theme.Err);
            }
        }

        // Use the verified folder: prepared (dense.bin) -> classify; raw shard -> prepare.
        private void UseDownloadFolder(string folder)
        {
            if (string.IsNullOrEmpty(folder) || !Directory.Exists(folder)) return;
            try
            {
                foreach (var d in Directory.GetDirectories(folder, "*", SearchOption.AllDirectories))
                {
                    if (File.Exists(Path.Combine(d, "dense.bin")) && File.Exists(Path.Combine(d, "index.txt")))
                    {
                        ClassifyFolder(folder);
                        AddModelEntry(folder, Path.GetFileName(folder));
                        RefreshModelCard();
                        SaveState();
                        return;
                    }
                }
                foreach (var f in Directory.GetFiles(folder, "*-00001-of-*.gguf", SearchOption.AllDirectories))
                {
                    PrepareRawGgufAsync(f);
                    return;
                }
                _modelCard.SetGuidanceStatus("Nothing usable here — need a prepared pack or a *-00001-of-*.gguf shard.", Theme.Warn);
            }
            catch (Exception ex)
            {
                _modelCard.SetGuidanceStatus("Failed: " + ex.Message, Theme.Err);
            }
        }

        private void AutoLinkPle(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return;
            try
            {
                foreach (var f in Directory.GetFiles(dir, "*.gguf", SearchOption.TopDirectoryOnly))
                {
                    string n = Path.GetFileName(f).ToLowerInvariant();
                    if (n.Contains("ngram") || n.Contains("ple"))
                    {
                        _tbPle.Text = f;
                        AppendLog("[ple] Auto-linked " + Path.GetFileName(f));
                        break;
                    }
                }
            }
            catch { }
        }
        private string FindBundledVisionExe()
        {
            string cpu = Path.Combine(_binDir, "strata-vision.exe");
            string hip = Path.Combine(_binDir, "strata-vision-hip.exe");
            if (File.Exists(cpu)) return cpu;
            if (File.Exists(hip)) return hip;
            return null;
        }

        private void AutoFillVisionExe(bool enableCheckbox)
        {
            if (string.IsNullOrWhiteSpace(_tbMmproj.Text)) return;
            if (string.IsNullOrWhiteSpace(_tbVisionExe.Text) || !File.Exists(_tbVisionExe.Text.Trim()))
            {
                string bundled = FindBundledVisionExe();
                if (!string.IsNullOrEmpty(bundled)) _tbVisionExe.Text = bundled;
            }
            if (enableCheckbox && File.Exists(_tbMmproj.Text.Trim()))
                _cbVision.Checked = true;
        }

        private void AutoDetectPython()
        {
            if (!string.IsNullOrWhiteSpace(_tbPythonExe.Text) && File.Exists(_tbPythonExe.Text)) return;
            var candidates = new[]
            {
                Path.Combine(_repoRoot, "terminal", "python", "python.exe"),
                Path.Combine(_repoRoot, "terminal", ".venv", "Scripts", "python.exe"),
                Path.Combine(_repoRoot, ".venv", "Scripts", "python.exe"),
                Path.Combine(_binDir, "python", "python.exe")
            };
            foreach (var c in candidates)
            {
                if (File.Exists(c)) { _tbPythonExe.Text = c; return; }
            }
            string fromWhere = FindOnPath("python.exe");
            if (!string.IsNullOrEmpty(fromWhere)) _tbPythonExe.Text = fromWhere;
        }

        private static string FindOnPath(string exeName)
        {
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (var p in pathEnv.Split(';'))
            {
                try
                {
                    string cand = Path.Combine(p.Trim(), exeName);
                    if (File.Exists(cand) && !cand.ToLowerInvariant().Contains("windowsapps"))
                        return cand;
                }
                catch { }
            }
            return null;
        }

        private Dictionary<string, object> BuildConfigDict()
        {
            return BuildConfigDict(false);
        }

        private Dictionary<string, object> BuildConfigDict(bool allowProfileSpawn)
        {
            var args = new List<string>();
            if (!string.IsNullOrWhiteSpace(_tbPack.Text))
            {
                args.Add("--pack");
                args.Add(_tbPack.Text.Trim());
            }
            if (!string.IsNullOrWhiteSpace(_tbTrunk.Text))
            {
                args.Add("--native");
                args.Add(_tbTrunk.Text.Trim());
                if (_cbUseDenseSameAsTrunk.Checked)
                {
                    args.Add("--native-dense-gguf");
                    args.Add(_tbTrunk.Text.Trim());
                }
            }
            if (_cbNoPle.Checked)
            {
                args.Add("--no-ple");
            }
            else if (!string.IsNullOrWhiteSpace(_tbPle.Text))
            {
                args.Add("--ple-gguf");
                args.Add(_tbPle.Text.Trim());
                args.Add("--ple-io");
                args.Add(_cmbPleIo.Text);
            }
            if (!string.IsNullOrWhiteSpace(_tbProfile.Text))
            {
                args.Add("--expert-profile");
                args.Add(_tbProfile.Text.Trim());
            }
            string maxCtxStr = string.IsNullOrWhiteSpace(_cmbMaxCtx.Text) ? "262144" : _cmbMaxCtx.Text.Trim();
            args.AddRange(new[]
            {
                "--expert-cache", "auto",
                "--prefill", ((int)_nudPrefill.Value).ToString(),
                "--vram-reserve-mib", ((int)_nudVramRes.Value).ToString(),
                "--kv", _cmbKv.Text,
                "--max-context", maxCtxStr,
                "--kv-resident", string.IsNullOrWhiteSpace(_cmbKvRes.Text) ? "32768" : _cmbKvRes.Text.Trim(),
                "--conversation-cache-mib", ((int)_nudConvCache.Value).ToString()
            });
            long maxCtxVal;
            if (long.TryParse(maxCtxStr, out maxCtxVal) && maxCtxVal > 262144)
            {
                double ropeScale = Math.Round((double)maxCtxVal / 262144.0, 2);
                args.AddRange(new[]
                {
                    "--rope-scaling", "yarn",
                    "--rope-scale", ropeScale.ToString(System.Globalization.CultureInfo.InvariantCulture),
                    "--yarn-orig-ctx", "262144"
                });
            }
            if (_cbDeterministic.Checked) args.Add("--deterministic");
            if (_cbVision.Checked) args.Add("--vision");

            string tablesDir = ResolveTheRockTablesDir();
            var profileDoc = QueryModelProfile(_activeModelFamily, _cmbKv.Text, tablesDir, allowProfileSpawn);
            if (profileDoc != null && profileDoc.ContainsKey("pcie_frac") && profileDoc["pcie_frac"] != null)
            {
                string pf = Convert.ToString(profileDoc["pcie_frac"]);
                if (!string.IsNullOrWhiteSpace(pf) && !args.Contains("--pcie-frac"))
                {
                    args.Add("--pcie-frac");
                    args.Add(pf.Trim());
                }
            }

            var env = new Dictionary<string, object>();
            if (profileDoc != null && profileDoc.ContainsKey("env") && profileDoc["env"] is IDictionary)
            {
                var pEnv = (IDictionary)profileDoc["env"];
                foreach (DictionaryEntry de in pEnv)
                    env[Convert.ToString(de.Key)] = Convert.ToString(de.Value);
            }
            // Match runtime/flags.json: L3 lookahead defaults off (prevents +38 ms waitA stalls)
            if (!env.ContainsKey("STRATA_L3_LOOKAHEAD")) env["STRATA_L3_LOOKAHEAD"] = "0";
            bool isQwen = (_activeModelFamily == "q40" || _activeModelFamily == "q38");
            if (isQwen)
            {
                // Discrete RDNA2 master switches (Qwen4 / Qwen3.8 only)
                if (_cbExperimental.Checked)
                {
                    env["STRATA_GFX103_DEFAULTS"] = "1";
                    env["STRATA_GFX103_FAST_DEFAULTS"] = "1";
                }
                else
                {
                    env["STRATA_GFX103_DEFAULTS"] = "0";
                    env["STRATA_GFX103_FAST_DEFAULTS"] = "0";
                    env["STRATA_NO_WAVE32_PATTN"] = "1";
                }
                env["STRATA_PREFILL_MMQ"] = _cbPrefillMmq.Checked ? "1" : "0";
                if (_cbDenseI8.Checked)
                {
                    env["STRATA_DENSE_I8"] = "1";
                    env["STRATA_DENSE_I8_UPMIX"] = "1";
                    env["STRATA_DENSE_I8_F32O"] = "1";
                }
                else
                {
                    env["STRATA_DENSE_I8"] = "0";
                }
                env["STRATA_EXPDEC"] = _cbExpdec.Checked ? "1" : "0";
                env["STRATA_EXPDEC_DOWN"] = _cbExpdecDown.Checked ? "1" : "0";
                env["STRATA_EXPDEC_R"] = ((int)_nudExpdecR.Value).ToString();
                env["STRATA_EXPDEC_DR"] = ((int)_nudExpdecDR.Value).ToString();
                env["STRATA_EXPDEC_MINB"] = ((int)_nudExpdecMinB.Value).ToString();
                if (!env.ContainsKey("STRATA_EXPDEC_MINB_KQ")) env["STRATA_EXPDEC_MINB_KQ"] = ((int)_nudExpdecMinB.Value).ToString();
                if (!env.ContainsKey("STRATA_EXPDEC_GSW_KQ")) env["STRATA_EXPDEC_GSW_KQ"] = "1";
                env["STRATA_PREFILL_LAYER_MAJOR"] = _cbLayerMajor.Checked ? "1" : "0";
                if (_cbProvenSafe.Checked && profileDoc == null)
                {
                    // Fallback verified RDNA2 (gfx103x) flags when model_profiles.py is unavailable
                    env["STRATA_ROUTE_WIN"] = "1";
                    env["STRATA_HC_Q8"] = "1";
                    env["STRATA_TSUM"] = "1";
                    env["STRATA_CVEC_FUSE"] = "1";
                    env["STRATA_DEQUANT_WIDE"] = "1";
                    env["STRATA_PF_NOWIDEN"] = "1";
                    env["STRATA_PF_IQ_TJ"] = "20";
                    env["STRATA_PF_NL_TJ"] = "20";
                    env["STRATA_GR_Q32_G"] = "1";
                    env["STRATA_HC_DOWNSK"] = "8";
                    env["STRATA_HC_UPMIX16"] = "1";
                    env["STRATA_TOPK_AUTO"] = "1";
                    env["STRATA_SELECT_SIMT"] = "1";
                    env["STRATA_VERIFY_DEVICE_HITS"] = "1";
                }
                if (_cbShStreamOff.Checked)
                    env["STRATA_SH_STREAM"] = "0";
                env["STRATA_RAM_KEEP_GIB"] = ((int)_nudRamKeep.Value).ToString();
                env["STRATA_ARENA_PIN_GIB"] = ((int)_nudArenaPin.Value).ToString();
                env["STRATA_ROUTE_TAIL_SKIP"] = "0";
                // Windows WDDM safety guard for RDNA2 (Kickskii/Strata-gfx1031-fork, MIT):
                // STRATA_VERIFY_ASYNC_LAUNCH=1 caused 0x119 BSODs on RX 6800M (gfx1031) WDDM.
                if (!env.ContainsKey("STRATA_VERIFY_ASYNC_LAUNCH")) env["STRATA_VERIFY_ASYNC_LAUNCH"] = "0";
                if (!string.Equals(_cmbKv.Text, "int8", StringComparison.OrdinalIgnoreCase))
                    env["STRATA_ATTN_V3"] = "0";
                if (_cbExperimental.Checked && !env.ContainsKey("STRATA_ROCBLAS_TUNING"))
                    env["STRATA_ROCBLAS_TUNING"] = tablesDir;
            }
            // Mirror runtime/ui_catalog.json preset overrides for all model families.
            string pFam = (_activeModelFamily ?? "").Trim().ToLowerInvariant();
            if (_uiPresetKey == "fast_prefill")
            {
                if (pFam == "q40" || pFam == "q38") env["STRATA_RDNA2_SDOT4_DENSE"] = "256";
                else if (pFam == "glimmer15") env["STRATA_GLIMMER_W8_SDOT4"] = "256";
                else if (pFam == "nemochonk") env["STRATA_NEMOCHONK_R2_SDOT4"] = "3";
            }
            else if (_uiPresetKey == "long_context")
            {
                if (pFam == "q40" || pFam == "q38") env["STRATA_VERIFY_PRECAPTURE"] = "1";
            }
            else if (_uiPresetKey == "strict_parity")
            {
                if (pFam == "q40" || pFam == "q38") { env["STRATA_RDNA2_SDOT4_DENSE"] = "0"; env["STRATA_HIP_PROMPT_F16"] = "0"; }
                else if (pFam == "glimmer15") env["STRATA_GLIMMER_W8_SDOT4"] = "0";
                else if (pFam == "nemochonk") { env["STRATA_NEMOCHONK_R2_SDOT4"] = "0"; env["STRATA_GEMM_HIP_PROMPT_F16"] = "0"; }
                else if (pFam == "inkling2mini") env["STRATA_GEMM_HIP_PROMPT_F16"] = "0";
            }
            env["STRATA_UI_PRESET"] = _uiPresetKey;

            string tokDir = _tbTokenizer.Text.Trim();
            if (string.IsNullOrEmpty(tokDir) && !string.IsNullOrWhiteSpace(_tbPack.Text))
            {
                string guess = Path.Combine(_tbPack.Text.Trim(), "tokenizer");
                if (Directory.Exists(guess)) tokDir = guess;
            }

            string logDir = Path.Combine(_stateDir, "logs");
            Directory.CreateDirectory(logDir);

            // Auto-save learned adaptive expert profile under NOTENSOR_STATE_DIR/profiles/
            string profileDir = Path.Combine(_stateDir, "profiles");
            Directory.CreateDirectory(profileDir);
            string safeModel = DeriveModelName();
            foreach (char c in Path.GetInvalidFileNameChars()) safeModel = safeModel.Replace(c, '_');
            if (string.IsNullOrWhiteSpace(safeModel)) safeModel = "default";
            string learnedProfilePath = Path.Combine(profileDir, safeModel + ".learned.bin");

            string rocmBin = ResolveTheRockBin();
            string engineExe = ResolveEngineExe(_activeModelFamily);
            var cfg = new Dictionary<string, object>
            {
                { "model_family", _activeModelFamily },
                { "state_dir", _stateDir },
                { "arch", (_activeModelFamily == "q38") ? "qwen4exp" : ((_activeModelFamily == "q40") ? "qwen4exp_q4_lite" : _activeModelFamily) },
                { "args", args.ToArray() },
                { "backend", "hip" },
                { "cwd", Path.Combine(_repoRoot, "terminal") },
                { "drafting", "off" },
                { "effort", _cmbEffort.Text },
                { "env", env },
                { "exe", engineExe },
                { "expert_profile_save", learnedProfilePath },
                { "expert_profile_save_every", 1 },
                { "gpu", 0 },
                { "gpus_asked", true },
                { "hip_ordinal", 0 },
                { "host", _tbHost.Text.Trim() },
                { "lib_dirs", new[] { _binDir, rocmBin } },
                { "log", Path.Combine(logDir, "strata_launcher.log") },
                { "model_name", DeriveModelName() },
                { "open_browser", _cbOpenBrowser.Checked },
                { "port", (int)_nudPort.Value },
                { "thinking", string.Equals(_cmbEffort.Text, "off", StringComparison.OrdinalIgnoreCase) ? "off" : "on" }
            };

            if ((int)_nudParallel.Value > 1)
                cfg["parallel"] = (int)_nudParallel.Value;

            if (!string.IsNullOrEmpty(tokDir)) cfg["tokenizer"] = tokDir;
            string dModeCfg = (_cmbDrafter != null && _cmbDrafter.SelectedItem != null) ? _cmbDrafter.SelectedItem.ToString().ToLowerInvariant() : "auto";
            string dPathCfg = _tbMtp.Text.Trim();
            bool dBuiltinCfg = _cbDraftBuiltin != null && _cbDraftBuiltin.Checked;
            cfg["drafting"] = dModeCfg;
            cfg["drafter_builtin"] = dBuiltinCfg;
            if (dModeCfg == "off")
            {
                cfg["qwen4_mtp_mode"] = "off";
            }
            else if (dModeCfg == "dflash2" && dPathCfg.Length > 0)
            {
                cfg["draft_model"] = dPathCfg;
                args.Add("--draft"); args.Add("dflash2");
                args.Add("--draft-model"); args.Add(dPathCfg);
                args.Add("--draft-fallback"); args.Add("none");
                args.Add("--spec"); args.Add(((int)_nudSpec.Value).ToString());
                args.Add("--spec-min-p"); args.Add(string.IsNullOrWhiteSpace(_tbSpecMinP.Text) ? "0.5" : _tbSpecMinP.Text.Trim());
                cfg["args"] = args.ToArray();
            }
            else if (dModeCfg == "dspark" && dPathCfg.Length > 0)
            {
                cfg["draft_model"] = dPathCfg;
                args.Add("--draft"); args.Add("dspark");
                args.Add("--dspark"); args.Add(dPathCfg);
                args.Add("--spec"); args.Add(((int)_nudSpec.Value).ToString());
                args.Add("--spec-min-p"); args.Add(string.IsNullOrWhiteSpace(_tbSpecMinP.Text) ? "0.5" : _tbSpecMinP.Text.Trim());
                cfg["args"] = args.ToArray();
            }
            else if (dModeCfg == "mtp" || (dModeCfg == "auto" && (dPathCfg.Length > 0 || dBuiltinCfg)))
            {
                if (dPathCfg.Length > 0) cfg["qwen4_mtp"] = dPathCfg;
                cfg["qwen4_mtp_mode"] = "on";
                cfg["qwen4_mtp_spec"] = (int)_nudSpec.Value;
                args.Add("--spec"); args.Add(((int)_nudSpec.Value).ToString());
                args.Add("--spec-min-p"); args.Add(string.IsNullOrWhiteSpace(_tbSpecMinP.Text) ? "0.5" : _tbSpecMinP.Text.Trim());
                cfg["args"] = args.ToArray();
            }
            if (_cbVision.Checked && !string.IsNullOrWhiteSpace(_tbMmproj.Text))
            {
                string visExe = _tbVisionExe.Text.Trim();
                if (string.IsNullOrEmpty(visExe) || !File.Exists(visExe))
                    visExe = FindBundledVisionExe() ?? visExe;
                bool useGpu = visExe.IndexOf("-hip", StringComparison.OrdinalIgnoreCase) >= 0;
                cfg["vision"] = new Dictionary<string, object>
                {
                    { "exe", visExe },
                    { "gpu", useGpu },
                    { "max_tokens", 1024 },
                    { "mmproj", _tbMmproj.Text.Trim() },
                    { "model", _tbTrunk.Text.Trim() },
                    { "threads", 8 }
                };
            }
            return cfg;
        }

        private bool EnsureComgrUnpackedSync()
        {
            string dll = Path.Combine(_binDir, "amd_comgr.dll");
            string dllRocm = Path.Combine(_binDir, "rocm", "bin", "amd_comgr.dll");
            string exe = ResolveEngineExe(_activeModelFamily);
            if (File.Exists(dll) && File.Exists(dllRocm) && File.Exists(exe)) return true;
            string bat = Path.Combine(_binDir, "unpack_comgr.bat");
            if (!File.Exists(bat))
            {
                AppendLog("[error] Runtime files missing (amd_comgr.dll / strata.exe) and unpack_comgr.bat not found in " + _binDir);
                return false;
            }
            AppendLog("[unpack] Extracting compressed runtime binaries (amd_comgr.dll.zip / strata.exe.zip)...");
            var p = Process.Start(new ProcessStartInfo("cmd.exe", "/c \"" + bat + "\"")
            {
                WorkingDirectory = _binDir,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            });
            string outStr = p.StandardOutput.ReadToEnd() + p.StandardError.ReadToEnd();
            p.WaitForExit();
            if (!string.IsNullOrWhiteSpace(outStr)) AppendLog(outStr.TrimEnd());
            return p.ExitCode == 0 && File.Exists(dll) && File.Exists(exe);
        }

        private void EnsureComgrUnpackedAsync()
        {
            Task.Run(delegate { EnsureComgrUnpackedSync(); });
        }

        private void SetupTerminalVenvAsync()
        {
            if (_venvBusy) return;
            string py = _tbPythonExe.Text.Trim();
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AutoDetectPython();
                py = _tbPythonExe.Text.Trim();
            }
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                MessageBox.Show(this, "Pick an existing Python 3.10+ executable first in 'Server Python (.exe)'.", "Python Missing", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string req = Path.Combine(_repoRoot, "terminal", "requirements.txt");
            if (!File.Exists(req))
            {
                MessageBox.Show(this, "Could not find terminal\\requirements.txt at:\n" + req, "Not Found", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            _venvBusy = true;
            RefreshGuide();
            Task.Run(delegate
            {
                try
                {
                    SetStatus("Setting up terminal\\.venv...", Color.Gold);
                    string vpy;
                    if (EnsureRepoVenvSync(py, out vpy))
                    {
                        SetPythonExeThreadSafe(vpy);
                        AppendLog("[venv] Ready: " + vpy);
                        SetStatus("Idle", MutedText);
                    }
                    else
                    {
                        AppendLog("[venv] Failed to configure terminal\\.venv.");
                        SetStatus("Setup .venv failed", AccentRed);
                    }
                }
                finally
                {
                    try
                    {
                        BeginInvoke(new Action(delegate
                        {
                            _venvBusy = false;
                            RefreshGuide();
                        }));
                    }
                    catch { }
                }
            });
        }


        private void RunUtilityExe(string exeName, string args, string workDir)
        {
            Task.Run(delegate
            {
                EnsureComgrUnpackedSync();
                string exe = Path.Combine(_binDir, exeName);
                RunCaptured(exe, args, workDir);
            });
        }

        private void RunUtilityBatch(string batPath)
        {
            Task.Run(delegate
            {
                RunCaptured("cmd.exe", "/c \"" + batPath + "\"", Path.GetDirectoryName(batPath));
            });
        }

        private bool IsEndpointLoaded(string host, int port)
        {
            try
            {
                using (var wc = new WebClient())
                {
                    string body = wc.DownloadString(string.Format("http://{0}:{1}/health", host, port));
                    return body.Contains("\"loaded\":true") || body.Contains("\"loaded\": true");
                }
            }
            catch { return false; }
        }

        private void RunBenchmarkAsync()
        {
            if (_benchmarkRunning) return;
            string benchPy = Path.Combine(_binDir, "bench_ab.py");
            if (!File.Exists(benchPy))
                benchPy = Path.Combine(_repoRoot, "docs", "bench-results", "2026-12-13-rx6800m-gfx1031-qwen4-gsq-rco", "bench_ab.py");
            if (!File.Exists(benchPy))
            {
                AlertUser("Benchmark script not found at:\n" + benchPy, "Benchmark Script Missing", MessageBoxIcon.Warning);
                return;
            }
            string py = _tbPythonExe.Text.Trim();
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AutoDetectPython();
                py = _tbPythonExe.Text.Trim();
            }
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AlertUser("Select a Python 3.10+ executable first before running Benchmark.", "Python Missing", MessageBoxIcon.Warning);
                return;
            }

            string host = _tbHost.Text.Trim();
            int port = (int)_nudPort.Value;
            string baseUrl = string.Format("http://{0}:{1}", host, port);
            bool alreadyLoaded = IsEndpointLoaded(host, port);

            if (!alreadyLoaded && (_serverProc == null || _serverProc.HasExited))
            {
                string trunkFile = _tbTrunk.Text.Trim();
                if (string.IsNullOrWhiteSpace(trunkFile) || !File.Exists(trunkFile))
                {
                    AlertUser("Start a server first (or select a valid Model GGUF so Benchmark can start it automatically).", "Server Not Ready", MessageBoxIcon.Warning);
                    return;
                }
                AppendLog("[bench] Server not running; starting server automatically before running 6-prompt benchmark...");
                StartServerAsync();
                if (!_serverLaunchActive && !IsEndpointLoaded(host, port)) return;
            }

            _benchmarkRunning = true;
            _btnBenchmark.Enabled = false;
            SetStatus("Running 6-prompt benchmark...", Color.Gold);

            Task.Run(delegate
            {
                try
                {
                    DateTime deadline = DateTime.UtcNow.AddSeconds(240);
                    while (!IsEndpointLoaded(host, port))
                    {
                        if (DateTime.UtcNow >= deadline)
                        {
                            AppendLog("[bench] Timed out waiting for " + baseUrl + "/health to become ready.");
                            SetStatus("Benchmark wait timed out", AccentRed);
                            return;
                        }
                        if (!_serverLaunchActive && !IsEndpointLoaded(host, port))
                        {
                            AppendLog("[bench] Server stopped before becoming ready.");
                            SetStatus("Benchmark aborted (server stopped)", AccentRed);
                            return;
                        }
                        Thread.Sleep(1000);
                    }

                    string logDir = Path.Combine(_binDir, "logs");
                    Directory.CreateDirectory(logDir);
                    string engLog = Path.Combine(logDir, "strata_launcher.log");
                    string outJson = Path.Combine(logDir, string.Format("bench_{0}.json", DateTime.Now.ToString("yyyyMMdd_HHmmss")));
                    string cliArgs = string.Format("-u \"{0}\" --url \"{1}\" --label launcher_bench --log \"{2}\" --out \"{3}\" --wait-timeout 60",
                        benchPy, baseUrl, engLog, outJson);

                    AppendLog("[bench] Running 6-prompt suite against " + baseUrl + " ...");
                    int rc = RunCaptured(py, cliArgs, Path.GetDirectoryName(benchPy));
                    if (rc == 0)
                    {
                        AppendLog("[bench] Completed! Saved JSON report -> " + outJson);
                        if (IsEndpointLoaded(host, port))
                            SetStatus("READY " + baseUrl + "/v1 (Benchmark complete)", AccentGreen);
                        else
                            SetStatus("Benchmark complete", AccentGreen);
                    }
                    else
                    {
                        AppendLog("[bench] Failed with exit code " + rc);
                        SetStatus("Benchmark failed (exit " + rc + ")", AccentRed);
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[bench] Error: " + ex.Message);
                    SetStatus("Benchmark error", AccentRed);
                }
                finally
                {
                    _benchmarkRunning = false;
                    try { BeginInvoke(new Action(delegate { _btnBenchmark.Enabled = true; })); } catch { }
                }
            });
        }

        private void RefreshLargePagesStatusAsync()
        {
            if (_lpBusy) return;
            _lpDetail = "";
            UpdateLargePagesUi();
            RefreshGuide();
            // Non-elevated probe: enables SeLockMemoryPrivilege in our own token (if the account
            // has the right) and tests a real large-page allocation. Child processes inherit it.
            bool sync = _smokeUi || !string.IsNullOrEmpty(_testConfig) || !string.IsNullOrEmpty(_screenshotPath);
            if (sync)
            {
                ApplyLargePagesProbe(LargePagesProbe.Probe());
                return;
            }
            Task.Run(delegate
            {
                LpProbeResult r = LargePagesProbe.Probe();
                PostToUi(delegate { ApplyLargePagesProbe(r); });
            });
        }

        private void ApplyLargePagesProbe(LpProbeResult r)
        {
            if (r == null) return;
            _lpActive = r.Active;
            _lpAssigned = r.PrivilegeAssigned;
            _lpMinKb = r.MinPageKb > 0 ? r.MinPageKb : 4;
            _lpDetail = r.Detail ?? "";
            if (_lpActive)
            {
                _lpGrantedPending = false;
                _lpGrantRunOk = false;
            }
            else if (_lpGrantRunOk && (r.Win32Error == 1300 || r.Win32Error == 1314))
            {
                // The helper granted the account right, but this logon session cannot use it yet.
                _lpGrantedPending = true;
            }
            if (_lpNotifyAfterProbe)
            {
                _lpNotifyAfterProbe = false;
                if (!_smokeUi && string.IsNullOrEmpty(_testConfig) && string.IsNullOrEmpty(_screenshotPath))
                {
                    string msg = _lpActive
                        ? "Large Pages are active: 2 MiB pages are now enabled for the engine."
                        : (_lpGrantedPending
                            ? "SeLockMemoryPrivilege is granted.\n\nWindows only adds it to new logon sessions: sign out of Windows and sign back in (or reboot) once, then the badge turns green."
                            : "The helper finished, but 2 MiB Large Pages are still not active (" + (_lpDetail.Length > 0 ? _lpDetail : "unknown error") + ").\n\nCheck bin\\logs\\large_pages.log for details.");
                    try { MessageBox.Show(this, msg, "Large Pages", MessageBoxButtons.OK, MessageBoxIcon.Information); } catch { }
                }
            }
            string lpDetailClean = string.IsNullOrEmpty(_lpDetail) ? "" : _lpDetail.Trim().TrimEnd('.');
            AppendLog("[large-pages] status: " + (_lpActive ? "2 MiB active" : (_lpGrantedPending ? "granted, sign-out pending" : "4 KB")) + (lpDetailClean.Length == 0 ? "" : " — " + lpDetailClean));
            UpdateLargePagesUi();
            RefreshGuide();
            RefreshLaunchedParams();
        }

        private void UpdateLargePagesUi()
        {
            if (_lblLargePages != null)
            {
                if (_lpBusy)
                {
                    _lblLargePages.Text = "LP: applying…";
                    _lblLargePages.ForeColor = Color.Gold;
                }
                else if (_lpActive)
                {
                    _lblLargePages.Text = "LP: 2 MiB active";
                    _lblLargePages.ForeColor = Theme.Ok;
                }
                else if (_lpGrantedPending)
                {
                    _lblLargePages.Text = "LP: granted — sign out & back in";
                    _lblLargePages.ForeColor = Theme.Warn;
                }
                else if (_lpDetail.Length > 0)
                {
                    _lblLargePages.Text = "LP: 4 KB (" + (_lpAssigned ? "allocation failed" : "not enabled") + ")";
                    _lblLargePages.ForeColor = Theme.Warn;
                }
                else
                {
                    _lblLargePages.Text = "LP: checking...";
                    _lblLargePages.ForeColor = MutedText;
                }
            }
            if (_btnLargePages != null)
            {
                _btnLargePages.Text = _lpActive ? "Large Pages: Active" : (_lpGrantedPending ? "Large Pages: Re-run…" : "Enable Large Pages…");
                _btnLargePages.Kind = !_lpActive && !_lpGrantedPending && !_lpBusy ? ButtonKind.Primary : ButtonKind.Secondary;
                _btnLargePages.Enabled = !_lpActive && !_lpBusy;
            }
        }

        private static string ExtractProbeValue(string line, string key)
        {
            string marker = key + "=";
            int idx = line.IndexOf(marker, StringComparison.Ordinal);
            if (idx < 0) return "";
            int start = idx + marker.Length;
            if (string.Equals(key, "cache_path", StringComparison.Ordinal))
                return line.Substring(start).Trim();
            int end = line.IndexOf(' ', start);
            return (end < 0 ? line.Substring(start) : line.Substring(start, end - start)).Trim();
        }

        private static string QuoteArg(string a)
        {
            if (string.IsNullOrEmpty(a)) return "\"\"";
            if (a.IndexOf(' ') < 0 && a.IndexOf('\t') < 0 && a.IndexOf('"') < 0) return a;
            return "\"" + a.Replace("\"", "\\\"") + "\"";
        }

        private void RefreshRocblasTuningStatusAsync(bool logWarningIfMissing)
        {
            if (_smokeUi || !string.IsNullOrEmpty(_testConfig) || !string.IsNullOrEmpty(_screenshotPath))
            {
                _rocblasTableStatus = "skipped";
                _tuneBadge = "Tuning probe skipped in this mode";
                if (_lblRocblasTuning != null) _lblRocblasTuning.Text = "Tuning: skipped";
                RefreshGuide();
                RefreshLaunchedParams();
                return;
            }

            string fam = _activeModelFamily ?? "";
            string tblDir = ResolveTheRockTablesDir();
            Task.Run(delegate
            {
                var res = BridgeInspectTuning(fam, tblDir);
                string status = "no_runtime";
                string badgeText = "V2 Tuning: Python bridge unavailable";
                Color badgeColor = MutedText;
                bool highlightBtn = false;

                if (res != null && DictBool(res, "ok", false))
                {
                    status = DictStr(res, "status");
                    if (string.IsNullOrEmpty(status)) status = "no_runtime";
                    _rocblasLibSha16 = DictStr(res, "lib_sha16");
                    _rocblasVersionTag = DictStr(res, "rocblas_version");
                    _rocblasTunerExe = DictStr(res, "tuner_exe");
                    _rocblasTunerVer = DictStr(res, "tuner_version");
                    _rocblasTablesOutDir = DictStr(res, "tables_dir");
                    _rocblasTuneArgs = DictStrArr(res, "recommended_args");
                    _rocblasNeedsCustomCases = DictBool(res, "needs_custom_cases", false);
                    int bundledCount = DictInt(res, "bundled_count", 0);

                    if (status == "active")
                    {
                        badgeText = "Tuning: V2 active (lib=" + _rocblasLibSha16 + ")";
                        badgeColor = Theme.Mint;
                    }
                    else if (status == "bundled")
                    {
                        badgeText = string.Format("Tuning: {0} V2 bundled · no TheRock", bundledCount);
                        badgeColor = Theme.Memory;
                    }
                    else if (status == "mismatch")
                    {
                        badgeText = "Tuning: lib=" + _rocblasLibSha16 + " mismatch — re-tune";
                        badgeColor = Theme.Warn;
                        highlightBtn = true;
                    }
                    else if (status == "missing")
                    {
                        badgeText = "Tuning: no V2 table (lib=" + _rocblasLibSha16 + ")";
                        badgeColor = Theme.Warn;
                        highlightBtn = true;
                    }
                    else
                    {
                        badgeText = "Tuning: no TheRock runtime / V2 tables";
                        badgeColor = MutedText;
                    }
                }

                _tuneBadge = badgeText;
                _rocblasTableStatus = status;
                PostToUi(delegate
                {
                    if (_lblRocblasTuning != null)
                    {
                        _lblRocblasTuning.Text = badgeText;
                        _lblRocblasTuning.ForeColor = badgeColor;
                    }
                    if (_btnTuneRocblas != null)
                        _btnTuneRocblas.Kind = highlightBtn ? ButtonKind.Warn : ButtonKind.Secondary;
                    if (logWarningIfMissing && (status == "missing" || status == "mismatch"))
                    {
                        AppendLog("[rocblas] WARNING: " + badgeText +
                            ". Windows requires STRATA_ROCBLAS_TUNING_V2 matching the loaded rocblas.dll sha16; run tune_rocblas_v2.");
                    }
                    RefreshGuide();
                    RefreshLaunchedParams();
                });
            });
        }

        private void RunTuneRocblasAsync()
        {
            if (_tuneRocblasRunning) return;
            if (_benchmarkRunning)
            {
                AlertUser("Wait for the running Benchmark to finish before running tune_rocblas_v2.", "Benchmark Running", MessageBoxIcon.Information);
                return;
            }
            if (_serverProc != null && !_serverProc.HasExited)
            {
                AlertUser("Stop the running NoTensorStrata server first so tune_rocblas_v2 has exclusive access to the GPU.", "Server Running", MessageBoxIcon.Warning);
                return;
            }
            if (_rocblasNeedsCustomCases)
            {
                string msg = string.Format(
                    "Model '{0}' uses custom GEMM shapes (tune_rocblas_v2 built-in defaults only cover q4_lite and flash_next).\n\n" +
                    "Use its bundled V2 table in models\\*\\tables\\ when matching lib sha16, or pass explicit --case T,N,K,ldy rows via tune_rocblas_v2 / strata_control.tune_hermetic.\n\n" +
                    "Active table status: {1}",
                    _activeModelFamily, string.IsNullOrEmpty(_tuneBadge) ? _rocblasTableStatus : _tuneBadge);
                AlertUser(msg, "Model-Specific V2 Tuning", MessageBoxIcon.Information);
                return;
            }
            if (string.IsNullOrEmpty(_rocblasTunerExe) || !File.Exists(_rocblasTunerExe) || _rocblasTunerVer != "v2")
            {
                string extra = _rocblasTunerVer == "v1-legacy"
                    ? "Only legacy tune_rocblas.exe (v1) was found. The old --qwen4 / --to-cache / --probe flags were removed.\n\n"
                    : "tune_rocblas_v2.exe has not been built yet.\n\n";
                AlertUser(
                    extra +
                    "Build the latest V2 tuner (FP32 ref, outlier check, L2 flush, paired bootstrap CI):\n" +
                    "  cmake --build <build-dir> --target tune_rocblas_v2\n\n" +
                    "Output tables use STRATA_ROCBLAS_TUNING_V2 keyed by os=windows lib=<sha16>.",
                    "tune_rocblas_v2.exe Required",
                    MessageBoxIcon.Information);
                return;
            }
            if (_rocblasTuneArgs == null || _rocblasTuneArgs.Length == 0)
            {
                AlertUser("Select Qwen4 (q4_lite) or Qwen3.8 FN (flash_next) first so tune_rocblas_v2 knows which geometry to sweep.", "Select Model Geometry", MessageBoxIcon.Information);
                return;
            }
            if (_rocblasTableStatus == "active")
            {
                var confirm = MessageBox.Show(this,
                    string.Format("A matching STRATA_ROCBLAS_TUNING_V2 table already exists for lib={0}.\n\nRe-run tune_rocblas_v2 (FP32 ref, L2 flush, paired bootstrap CI)?",
                        string.IsNullOrEmpty(_rocblasLibSha16) ? "active" : _rocblasLibSha16),
                    "Re-run tune_rocblas_v2?",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question);
                if (confirm != DialogResult.Yes) return;
            }

            string tuneExe = _rocblasTunerExe;
            string outDir = _rocblasTablesOutDir;
            var argParts = new List<string>();
            foreach (string a in _rocblasTuneArgs) argParts.Add(QuoteArg(a));
            string argStr = string.Join(" ", argParts.ToArray());

            _tuneRocblasRunning = true;
            _btnTuneRocblas.Enabled = false;
            RefreshGuide();
            SetStatus("Running tune_rocblas_v2 (V2)...", Color.Gold);
            AppendLog("[rocblas] Running " + Path.GetFileName(tuneExe) + " " + argStr);

            Task.Run(delegate
            {
                try
                {
                    if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);
                    int rc = RunCaptured(tuneExe, argStr, Path.GetDirectoryName(tuneExe));
                    if (rc == 0)
                    {
                        AppendLog("[rocblas] tune_rocblas_v2 finished cleanly -> " + outDir);
                        _dismissedMissingTuningPrompt = false;
                        SetStatus("STRATA_ROCBLAS_TUNING_V2 table ready", AccentGreen);
                        RefreshRocblasTuningStatusAsync(false);
                    }
                    else
                    {
                        AppendLog("[rocblas] tune_rocblas_v2 exited with code " + rc);
                        SetStatus("tune_rocblas_v2 failed (exit " + rc + ")", AccentRed);
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[rocblas] Error: " + ex.Message);
                    SetStatus("tune_rocblas_v2 error", AccentRed);
                }
                finally
                {
                    _tuneRocblasRunning = false;
                    PostToUi(delegate { _btnTuneRocblas.Enabled = true; RefreshGuide(); RefreshLaunchedParams(); });
                }
            });
        }

        private void EnableLargePagesAsync()
        {
            if (_lpBusy) return;
            string ps1 = Path.Combine(_binDir, "enable_large_pages.ps1");
            if (!File.Exists(ps1))
            {
                AlertUser("Missing helper script:\n" + ps1, "Helper Missing", MessageBoxIcon.Error);
                return;
            }
            string targetSid = "";
            bool isAdmin = false;
            try
            {
                var id = WindowsIdentity.GetCurrent();
                targetSid = id.User != null ? id.User.Value : "";
                isAdmin = new WindowsPrincipal(id).IsInRole(WindowsBuiltInRole.Administrator);
            }
            catch { }

            string logDir = Path.Combine(_binDir, "logs");
            Directory.CreateDirectory(logDir);
            string lpLog = Path.Combine(logDir, "large_pages.log");
            string psExe = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), @"WindowsPowerShell\v1.0\powershell.exe");
            string args = string.Format("-NoProfile -ExecutionPolicy Bypass -File \"{0}\" -TargetSid \"{1}\" -LogFile \"{2}\"",
                ps1, targetSid, lpLog);

            if (isAdmin)
            {
                _lpBusy = true;
                _lpGrantRunOk = false;
                _lpGrantedPending = false;
                UpdateLargePagesUi();
                RefreshGuide();
                AppendLog("[large-pages] Launcher already elevated (Administrator); applying SeLockMemoryPrivilege...");
                Task.Run(delegate
                {
                    int rc = RunCaptured(psExe, args, _binDir);
                    CompleteLargePagesUpdate(rc, lpLog);
                });
                return;
            }

            _lpBusy = true;
            _lpGrantRunOk = false;
            _lpGrantedPending = false;
            UpdateLargePagesUi();
            RefreshGuide();
            AppendLog("[large-pages] Opening Windows UAC prompt (on UI STA thread)...");
            Process proc = null;
            try
            {
                var psi = new ProcessStartInfo(psExe, args)
                {
                    WorkingDirectory = _binDir,
                    UseShellExecute = true,
                    Verb = "runas",
                    ErrorDialog = true,
                    ErrorDialogParentHandle = Handle
                };
                proc = Process.Start(psi);
            }
            catch (Exception ex)
            {
                _lpBusy = false;
                UpdateLargePagesUi();
                RefreshGuide();
                AppendLog("[large-pages] UAC prompt cancelled or failed: " + ex.Message);
                return;
            }

            if (proc == null)
            {
                _lpBusy = false;
                UpdateLargePagesUi();
                RefreshGuide();
                AppendLog("[large-pages] Elevation process did not start.");
                return;
            }

            Task.Run(delegate
            {
                int rc = -1;
                try
                {
                    proc.WaitForExit();
                    rc = proc.ExitCode;
                }
                finally
                {
                    proc.Dispose();
                }
                CompleteLargePagesUpdate(rc, lpLog);
            });
        }

        private void CompleteLargePagesUpdate(int rc, string lpLog)
        {
            if (File.Exists(lpLog))
            {
                try
                {
                    foreach (string line in File.ReadAllLines(lpLog))
                        if (!string.IsNullOrWhiteSpace(line)) AppendLog("[large-pages] " + line);
                }
                catch { }
            }
            AppendLog("[large-pages] Helper exited with code " + rc);
            _lpGrantRunOk = (rc == 0);
            _lpNotifyAfterProbe = (rc == 0);
            _lpBusy = false;
            try
            {
                BeginInvoke(new Action(delegate
                {
                    RefreshLargePagesStatusAsync();
                }));
            }
            catch { }
        }

        private int RunCaptured(string file, string args, string workDir)
        {
            string unused;
            return RunProcessCore(file, args, workDir, true, out unused);
        }

        private int RunQuiet(string file, string args, string workDir, out string output)
        {
            return RunProcessCore(file, args, workDir, false, out output);
        }

        private int RunProcessCore(string file, string args, string workDir, bool logLive, out string combinedOutput)
        {
            var sb = new StringBuilder();
            object sbLock = new object();
            var psi = new ProcessStartInfo(file, args)
            {
                WorkingDirectory = Directory.Exists(workDir) ? workDir : _binDir,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            psi.EnvironmentVariables["PATH"] = _binDir + ";" + ResolveTheRockBin() + ";" + Environment.GetEnvironmentVariable("PATH");
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            using (var p = new Process { StartInfo = psi })
            {
                p.OutputDataReceived += delegate (object s, DataReceivedEventArgs e)
                {
                    if (e.Data == null) return;
                    lock (sbLock) sb.AppendLine(e.Data);
                    if (logLive) AppendLog(e.Data);
                };
                p.ErrorDataReceived += delegate (object s, DataReceivedEventArgs e)
                {
                    if (e.Data == null) return;
                    lock (sbLock) sb.AppendLine(e.Data);
                    if (logLive) AppendLog(e.Data);
                };
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                lock (sbLock) combinedOutput = sb.ToString();
                if (logLive) AppendLog("[exit] " + Path.GetFileName(file) + " -> " + p.ExitCode);
                return p.ExitCode;
            }
        }

        private void SetPythonExeThreadSafe(string pyPath)
        {
            if (IsDisposed) return;
            Action apply = delegate
            {
                _tbPythonExe.Text = pyPath;
                if (string.IsNullOrEmpty(_testConfig) && !_smokeUi) SaveState();
            };
            if (InvokeRequired) Invoke(apply);
            else apply();
        }

        private bool IsRepoVenvPython(string py)
        {
            string expected = Path.Combine(_repoRoot, "terminal", ".venv", "Scripts", "python.exe");
            return string.Equals(Path.GetFullPath(py), Path.GetFullPath(expected), StringComparison.OrdinalIgnoreCase);
        }

        private bool CheckMissingPythonPackages(string py, bool fullRuntime, out List<string> missing, out string errorOut)
        {
            missing = new List<string>();
            errorOut = "";
            string checks = fullRuntime
                ? "[('jinja2','jinja2'),('numpy','numpy'),('yaml','pyyaml'),('regex','regex'),('PIL','pillow'),('psutil','psutil'),('zstandard','zstandard'),('requests','requests'),('tqdm','tqdm'),('colorama','colorama')]"
                : "[('numpy','numpy')]";
            string script = "import sys; req=" + checks + "; miss=[]; "
                + "exec('for m,p in req:\\n try:__import__(m)\\n except Exception:miss.append(p)'); "
                + "print('MISSING:'+' '.join(miss)) if miss else None; sys.exit(2 if miss else 0)";
            string termDir = Path.Combine(_repoRoot, "terminal");
            string workDir = Directory.Exists(termDir) ? termDir : _repoRoot;
            string outStr;
            int rc = RunQuiet(py, "-c \"" + script + "\"", workDir, out outStr);
            if (rc == 0) return true;
            foreach (string rawLine in outStr.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string line = rawLine.Trim();
                if (line.StartsWith("MISSING:", StringComparison.Ordinal))
                {
                    string rest = line.Substring("MISSING:".Length).Trim();
                    foreach (string pkg in rest.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
                        if (!missing.Contains(pkg)) missing.Add(pkg);
                }
            }
            if (missing.Count == 0)
                errorOut = string.Format("Python import check failed (exit {0}): {1}", rc, outStr.Trim());
            return false;
        }

        private bool PipInstallPackages(string py, IEnumerable<string> packages, bool tryRequirementsFirst, string workDir)
        {
            string pipCheckOut;
            if (RunQuiet(py, "-m pip --version", workDir, out pipCheckOut) != 0)
            {
                AppendLog("[deps] Bootstrapping pip via ensurepip...");
                RunCaptured(py, "-m ensurepip --upgrade", workDir);
            }
            if (tryRequirementsFirst)
            {
                string req = Path.Combine(_repoRoot, "terminal", "requirements.txt");
                if (File.Exists(req))
                {
                    AppendLog("[deps] Installing packages from terminal\\requirements.txt...");
                    if (RunCaptured(py, string.Format("-m pip install --disable-pip-version-check --progress-bar off --no-input -r \"{0}\"", req), workDir) == 0)
                        return true;
                    AppendLog("[deps] Pinned requirements install failed; falling back to unpinned missing packages...");
                }
            }
            var pkgList = new List<string>(packages);
            if (pkgList.Count == 0) return true;
            string pkgArgs = string.Join(" ", pkgList);
            AppendLog("[deps] Running: pip install " + pkgArgs);
            return RunCaptured(py, "-m pip install --disable-pip-version-check --progress-bar off --no-input " + pkgArgs, workDir) == 0;
        }

        private bool EnsureRepoVenvSync(string basePy, out string venvPy)
        {
            string termDir = Path.Combine(_repoRoot, "terminal");
            string venvDir = Path.Combine(termDir, ".venv");
            venvPy = Path.Combine(venvDir, "Scripts", "python.exe");
            if (!File.Exists(venvPy))
            {
                AppendLog("[venv] Creating " + venvDir + " ...");
                if (RunCaptured(basePy, string.Format("-m venv \"{0}\"", venvDir), termDir) != 0 || !File.Exists(venvPy))
                    return false;
            }
            var allRuntime = new[] { "jinja2", "numpy", "pyyaml", "regex", "pillow", "psutil", "zstandard", "requests", "tqdm", "colorama" };
            return PipInstallPackages(venvPy, allRuntime, true, termDir);
        }

        private bool EnsurePythonDependenciesSync(ref string py, bool fullRuntime, out string failReason)
        {
            failReason = "";
            List<string> missing;
            string checkErr;
            if (CheckMissingPythonPackages(py, fullRuntime, out missing, out checkErr))
                return true;

            if (missing.Count == 0)
            {
                failReason = checkErr;
                return false;
            }

            string missSummary = string.Join(", ", missing);
            AppendLog("[deps] Missing Python packages detected (" + missSummary + "). Installing automatically...");
            SetStatus("Installing Python packages (" + missSummary + ")...", Color.Gold);

            string termDir = Path.Combine(_repoRoot, "terminal");
            string workDir = Directory.Exists(termDir) ? termDir : _repoRoot;
            bool isRepoVenv = IsRepoVenvPython(py);

            bool installed = PipInstallPackages(py, missing, isRepoVenv, workDir);
            if (installed && CheckMissingPythonPackages(py, fullRuntime, out missing, out checkErr))
            {
                AppendLog("[deps] All required Python dependencies verified.");
                return true;
            }

            if (!isRepoVenv && Directory.Exists(termDir))
            {
                AppendLog("[deps] Direct install into selected Python failed or stayed incomplete; falling back to repo terminal\\.venv...");
                SetStatus("Creating terminal\\.venv and installing dependencies...", Color.Gold);
                string vpy;
                if (EnsureRepoVenvSync(py, out vpy) && CheckMissingPythonPackages(vpy, fullRuntime, out missing, out checkErr))
                {
                    py = vpy;
                    SetPythonExeThreadSafe(vpy);
                    AppendLog("[deps] Switched Server Python to " + vpy + " with all dependencies installed.");
                    return true;
                }
            }

            failReason = missing.Count > 0
                ? "Auto-install could not install required Python packages (" + string.Join(", ", missing) + "). Check internet access or run Setup .venv manually."
                : (!string.IsNullOrEmpty(checkErr) ? checkErr : "Python dependency verification failed after install.");
            return false;
        }

        private void AlertUser(string text, string caption, MessageBoxIcon icon)
        {
            AppendLog("[alert] " + caption + ": " + text);
            if (!string.IsNullOrEmpty(_testConfig) || _smokeUi)
                throw new InvalidOperationException(caption + ": " + text);
            MessageBox.Show(this, text, caption, MessageBoxButtons.OK, icon);
        }

        private void StartServerAsync()
        {
            if (_serverProc != null && !_serverProc.HasExited) return;
            string py = _tbPythonExe.Text.Trim();
            string serverPy = Path.Combine(_repoRoot, "terminal", "serve", "server.py");
            if (!File.Exists(serverPy))
            {
                AlertUser("terminal\\serve\\server.py not found under:\n" + _repoRoot, "Missing Repo Files", MessageBoxIcon.Error);
                return;
            }
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AutoDetectPython();
                py = _tbPythonExe.Text.Trim();
            }
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AlertUser("Select a Python 3.10+ executable first (missing dependencies will be installed automatically on launch).", "Python Missing", MessageBoxIcon.Warning);
                return;
            }
            string trunkFile = _tbTrunk.Text.Trim();
            if (string.IsNullOrWhiteSpace(trunkFile) || !File.Exists(trunkFile))
            {
                AlertUser("Select a valid native Trunk GGUF model file first.", "Model Missing", MessageBoxIcon.Warning);
                return;
            }
            if (Path.GetFileName(trunkFile).ToLowerInvariant().Contains("-00001-of-") && string.IsNullOrWhiteSpace(_tbPack.Text))
            {
                AlertUser("You selected an unprepared HuggingFace split shard (*-00001-of-*.gguf) without a Pack Folder.\n\nClick 'Split Qwen4…' in Setup first to generate trunk40 GGUF, pack/, mtp-rt-blk40/, and expert-profile.", "Raw Shard Needs Preparation", MessageBoxIcon.Warning);
                return;
            }
            // Pre-flight: refresh badges, verify the port is free before launching.
            RefreshModelCard();
            try
            {
                var probe = new System.Net.Sockets.TcpListener(IPAddress.Parse(_tbHost.Text.Trim()), (int)_nudPort.Value);
                probe.Start();
                probe.Stop();
            }
            catch
            {
                AlertUser(string.Format("Port {0} on {1} is already in use. Stop the other server or change the port.", (int)_nudPort.Value, _tbHost.Text.Trim()), "Port Busy", MessageBoxIcon.Warning);
                return;
            }
            if (_cbExperimental.Checked && (_rocblasTableStatus == "missing" || _rocblasTableStatus == "mismatch") && !_dismissedMissingTuningPrompt && string.IsNullOrEmpty(_testConfig) && !_smokeUi)
            {
                var ans = MessageBox.Show(this,
                    string.Format("No matching STRATA_ROCBLAS_TUNING_V2 table was found for rocblas.dll lib={0}.\n\nWithout a hash-matched V2 table, prefill falls back to rocBLAS default kernels.\n\nRun tune_rocblas_v2 now before starting the server?\n\nYes = Run tune_rocblas_v2 (or view build instructions)\nNo = Start Server anyway",
                        string.IsNullOrEmpty(_rocblasLibSha16) ? "unknown" : _rocblasLibSha16),
                    "Missing V2 rocBLAS Tuning Table",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Warning);
                if (ans == DialogResult.Yes)
                {
                    RunTuneRocblasAsync();
                    return;
                }
                _dismissedMissingTuningPrompt = true;
            }

            if (string.IsNullOrEmpty(_testConfig) && !_smokeUi) SaveState();
            var cfg = BuildConfigDict();
            string cfgPath = Path.Combine(_stateDir, "active_launch_config.json");
            WriteJsonUtf8NoBom(cfgPath, cfg);

            string host = _tbHost.Text.Trim();
            int port = (int)_nudPort.Value;

            _serverLaunchActive = true;
            _launchStartedUtc = DateTime.UtcNow;
            _lastTokS = 0;
            RefreshServerControls();
            SetStatus("Starting engine (loading weights)...", Color.Gold);
            // Jump straight to the Launched dashboard: starting, loading and live all live there.
            _launched.SetSession(CurrentModelName(), string.Format("http://{0}:{1}", host, port), "—");
            _launched.SetElapsed(0);
            _launched.SetReadout(0, false);
            _launched.SetState("STARTING · LOADING WEIGHTS", Color.Gold);
            if (_sessionTimer != null) _sessionTimer.Start();
            RefreshLaunchedParams();
            RefreshGuide();
            ShowScreen(2);

            Task.Run(delegate
            {
                if (!EnsureComgrUnpackedSync())
                {
                    _serverLaunchActive = false;
                    BeginInvoke(new Action(delegate { FinishLaunchFailure("Failed to unpack amd_comgr.dll", null, null); }));
                    return;
                }

                string depErr;
                if (!EnsurePythonDependenciesSync(ref py, true, out depErr))
                {
                    _serverLaunchActive = false;
                    BeginInvoke(new Action(delegate { FinishLaunchFailure("Python package install failed", depErr, "Python Packages Missing"); }));
                    return;
                }
                SetStatus("Starting engine (loading weights)...", Color.Gold);

                string cliArgs = string.Format("\"{0}\" --engine strata --config \"{1}\" --host {2} --port {3} --offline --no-api-key",
                    serverPy, cfgPath, host, port);
                var psi = new ProcessStartInfo(py, cliArgs)
                {
                    WorkingDirectory = Path.Combine(_repoRoot, "terminal"),
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                psi.EnvironmentVariables["STRATA_NO_PRESET"] = "1";
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";

                try
                {
                    _serverProc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                    _serverProc.OutputDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) AppendLog(e.Data); };
                    _serverProc.ErrorDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) AppendLog(e.Data); };
                    _serverProc.Exited += delegate
                    {
                        _serverLaunchActive = false;
                        BeginInvoke(new Action(delegate
                        {
                            if (_sessionTimer != null) _sessionTimer.Stop();
                            int code = 0;
                            try { if (_serverProc != null) code = _serverProc.ExitCode; } catch { }
                            if (IsServerAlive()) return;
                            _lastTokS = 0;
                            RefreshServerControls();
                            if (_launched != null)
                            {
                                _launched.SetRunning(false);
                                _launched.SetReadout(0, false);
                                _launched.SetState("STOPPED", MutedText);
                                _launched.SetElapsed(-1);
                            }
                            SetStatus("Stopped (exit " + code + ")", MutedText);
                            if (!_closing && _currentScreen == 2) ShowScreen(1);
                            RefreshGuide();
                        }));
                    };
                    _serverProc.Start();
                    _serverProc.BeginOutputReadLine();
                    _serverProc.BeginErrorReadLine();
                    AppendLog("[launch] Started PID=" + _serverProc.Id + " config=" + cfgPath);
                    try
                    {
                        _launched.SetSession(CurrentModelName(), string.Format("http://{0}:{1}", host, port), _serverProc.Id.ToString());
                    }
                    catch { }

                    _healthCts = new CancellationTokenSource();
                    PollHealthLoop(host, port, _healthCts.Token);
                    _telemetryCts = new CancellationTokenSource();
                    RunTelemetryLoop(host, port, _telemetryCts.Token);
                }
                catch (Exception ex)
                {
                    _serverLaunchActive = false;
                    AppendLog("[error] " + ex.Message);
                    BeginInvoke(new Action(delegate { FinishLaunchFailure("Launch failed", null, null); }));
                }
            });
        }

        private void FinishLaunchFailure(string status, string alertText, string alertCaption)
        {
            if (_closing) return;
            if (_sessionTimer != null) _sessionTimer.Stop();
            if (!IsServerAlive())
            {
                RefreshServerControls();
                if (_launched != null)
                {
                    _launched.SetRunning(false);
                    _launched.SetState("LAUNCH FAILED", AccentRed);
                }
                SetStatus(status, AccentRed);
                if (_currentScreen == 2) ShowScreen(1);
                if (!string.IsNullOrEmpty(alertText))
                    AlertUser(alertText, alertCaption ?? "Launch Failed", MessageBoxIcon.Warning);
            }
            RefreshGuide();
        }

        private void PollHealthLoop(string host, int port, CancellationToken ct)
        {
            string url = string.Format("http://{0}:{1}/health", host, port);
            while (!ct.IsCancellationRequested && _serverProc != null && !_serverProc.HasExited)
            {
                try
                {
                    using (var wc = new WebClient())
                    {
                        string body = wc.DownloadString(url);
                        if (body.Contains("\"loaded\":true") || body.Contains("\"loaded\": true"))
                        {
                            BeginInvoke(new Action(delegate
                            {
                                SetStatus("READY · port " + port, Theme.Ok);
                                if (!_closing && _serverProc != null && !_serverProc.HasExited)
                                {
                                    string pidText = "—";
                                    try { pidText = _serverProc.Id.ToString(); } catch { }
                                    _launched.SetSession(CurrentModelName(), string.Format("http://{0}:{1}", host, port), pidText);
                                    _launched.SetState("READY", Theme.Ok);
                                }
                                if (_cbOpenBrowser.Checked) OpenWebUi();
                            }));
                            return;
                        }
                    }
                }
                catch { }
                Thread.Sleep(1000);
            }
        }

        // ── Device detection + machine-graph feed + telemetry ─────────────────────────────
        // GPU class via registry DriverDesc (no WMI, no extra refs). Mobile suffix -> Laptop.
        private void DetectDeviceClass()
        {
            string cls = "";
            try
            {
                string[] names = ReadGpuNames();
                foreach (string n in names)
                {
                    string ln = n.ToLowerInvariant();
                    // Mobile hints: "Mob", "Mobile", or a digit followed by trailing M (RX 6800M).
                    if (ln.Contains("mob") || ln.Contains("laptop") || ln.Contains("note")) { cls = "Laptop"; break; }
                    for (int k = 1; k < ln.Length; k++)
                    {
                        if (ln[k] == 'm' && char.IsDigit(ln[k - 1])) { cls = "Laptop"; break; }
                    }
                    if (cls.Length > 0) break;
                }
                if (cls.Length == 0 && names.Length > 0) cls = "Desktop";
            }
            catch { cls = ""; }
            if (_graph != null)
            {
                _graph.DetectedClass = cls;
                try
                {
                    string[] gpus = ReadGpuNames();
                    string pick = "";
                    foreach (string gn in gpus)
                    {
                        string gl = gn.ToLowerInvariant();
                        if (gl.Contains("rx ") || gl.Contains("geforce") || gl.Contains("arc ")) { pick = gn; break; }
                    }
                    if (pick.Length == 0 && gpus.Length > 0) pick = gpus[0];
                    if (pick.Length > 0) _graph.GpuLabel = CleanHwName(pick);
                    _graph.CpuLabel = CleanHwName(ReadCpuName());
                }
                catch { }
            }
            AppendLog("[device] gpu-class=" + (cls.Length == 0 ? "unknown" : cls));
            UpdateGraph();
        }

        private static string CleanHwName(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            s = s.Replace("(R)", "").Replace("(TM)", "").Replace("(tm)", "")
                 .Replace("Processor", "").Replace("8-Core", "").Replace("12-Core", "").Replace("16-Core", "")
                 .Replace("with Radeon Graphics", "").Trim();
            while (s.Contains("  ")) s = s.Replace("  ", " ");
            return s;
        }

        private static string Shorten(string s, int max)
        {
            if (string.IsNullOrEmpty(s)) return "";
            s = s.Trim();
            return s.Length <= max ? s : s.Substring(0, max - 1) + "…";
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
        private struct MEMORYSTATUSEX
        {
            public uint dwLength;
            public uint dwMemoryLoad;
            public ulong ullTotalPhys;
            public ulong ullAvailPhys;
            public ulong ullTotalPageFile;
            public ulong ullAvailPageFile;
            public ulong ullTotalVirtual;
            public ulong ullAvailVirtual;
            public ulong ullAvailExtendedVirtual;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
        private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

        private static double ReadTotalRamGib()
        {
            try
            {
                var ms = new MEMORYSTATUSEX();
                ms.dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
                if (GlobalMemoryStatusEx(ref ms) && ms.ullTotalPhys > 0)
                    return ms.ullTotalPhys / (1024.0 * 1024.0 * 1024.0);
            }
            catch { }
            return 0.0;
        }

        private void ProbeDeviceVramAsync()
        {
            string devExe = Path.Combine(_binDir, "strata-device.exe");
            if (!File.Exists(devExe)) return;
            Task.Run(delegate
            {
                try
                {
                    var psi = new ProcessStartInfo(devExe)
                    {
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        WorkingDirectory = _binDir
                    };
                    string rocmBin = ResolveTheRockBin();
                    psi.EnvironmentVariables["PATH"] = _binDir + ";" + rocmBin + ";" + Environment.GetEnvironmentVariable("PATH");
                    using (var p = Process.Start(psi))
                    {
                        string text = p.StandardOutput.ReadToEnd() + "\n" + p.StandardError.ReadToEnd();
                        p.WaitForExit(10000);
                        string arch = "";
                        string vram = "";
                        foreach (string raw in text.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                        {
                            string line = raw.Trim();
                            if (arch.Length == 0 && line.StartsWith("HIP arch", StringComparison.OrdinalIgnoreCase))
                            {
                                var m = System.Text.RegularExpressions.Regex.Match(line, @"(gfx\d+)");
                                if (m.Success) arch = m.Groups[1].Value;
                            }
                            else if (vram.Length == 0 && line.StartsWith("VRAM total", StringComparison.OrdinalIgnoreCase))
                            {
                                var m = System.Text.RegularExpressions.Regex.Match(line, @"(\d+(?:\.\d+)?)\s*GiB");
                                if (m.Success)
                                {
                                    double vg;
                                    if (double.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out vg))
                                        vram = string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0:0.#} GiB VRAM", Math.Round(vg, 1));
                                    else
                                        vram = m.Groups[1].Value + " GiB VRAM";
                                }
                            }
                        }
                        if (!_closing && IsHandleCreated && (arch.Length > 0 || vram.Length > 0))
                        {
                            BeginInvoke(new Action(delegate
                            {
                                if (arch.Length > 0) _detectedArch = arch;
                                if (vram.Length > 0) _detectedVramText = vram;
                                RefreshGuide();
                            }));
                        }
                    }
                }
                catch { }
            });
        }

        private static string ReadCpuName()
        {
            using (Microsoft.Win32.RegistryKey k = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0"))
            {
                if (k == null) return "";
                object n = k.GetValue("ProcessorNameString");
                return n == null ? "" : n.ToString().Trim();
            }
        }

        private string[] ReadGpuNames()
        {
            var list = new System.Collections.Generic.List<string>();
            string baseKey = @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
            using (Microsoft.Win32.RegistryKey root = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(baseKey))
            {
                if (root == null) return list.ToArray();
                string[] subs;
                try { subs = root.GetSubKeyNames(); }
                catch { return list.ToArray(); }
                foreach (string sub in subs)
                {
                    try
                    {
                        using (Microsoft.Win32.RegistryKey k = root.OpenSubKey(sub))
                        {
                            if (k == null) continue;
                            object d = k.GetValue("DriverDesc");
                            if (d != null) list.Add(d.ToString());
                        }
                    }
                    catch { }
                }
            }
            return list.ToArray();
        }

        // Feed the machine graph from the current on-screen setup values + last telemetry.
        private void UpdateGraph()
        {
            if (_graph == null) return;
            bool ple = !string.IsNullOrEmpty(_tbPle.Text);
            bool pack = !string.IsNullOrEmpty(_tbPack.Text);
            string storageSub = (ple ? "PLE" : "") + (ple && pack ? " + " : "") + (pack ? "GGUF" : "");
            if (storageSub.Length == 0) storageSub = "no model set";
            string memFig = ((int)_nudArenaPin.Value).ToString();
            bool running = IsServerAlive() || _launchedPreview;
            string readout = _lastTokS > 0 ? _lastTokS.ToString("0.#", System.Globalization.CultureInfo.InvariantCulture) : "";
            _graph.SetData("NVMe", storageSub, "Memory", memFig, "GiB pinned", "GPU", "EXPDEC · MMQ", running, readout, "tok/s");
            if (_launched != null)
            {
                _launched.SetReadout(_lastTokS, running && _lastTokS > 0);
            }
        }

        // Poll /metrics for tok/s while the server lives; drive the readout + wire weight.
        private void RunTelemetryLoop(string host, int port, CancellationToken ct)
        {
            string url = string.Format("http://{0}:{1}/metrics", host, port);
            while (!ct.IsCancellationRequested && _serverProc != null && !_serverProc.HasExited)
            {
                try
                {
                    using (WebClient wc = new WebClient())
                    {
                        string body = wc.DownloadString(url);
                        double v = ParseTokS(body);
                        if (v >= 0)
                        {
                            _lastTokS = v;
                            BeginInvoke(new Action(delegate { UpdateGraph(); }));
                        }
                    }
                }
                catch { }
                Thread.Sleep(2000);
            }
        }

        private static double ParseTokS(string body)
        {
            int i = body.IndexOf("\"tok_s\"", StringComparison.Ordinal);
            if (i < 0) return -1;
            int c = body.IndexOf(':', i);
            if (c < 0) return -1;
            int s = c + 1;
            while (s < body.Length && (body[s] == ' ' || body[s] == ',')) s++;
            int e = s;
            while (e < body.Length && (char.IsDigit(body[e]) || body[e] == '.')) e++;
            if (e == s) return -1;
            double d;
            return double.TryParse(body.Substring(s, e - s), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out d) ? d : -1;
        }

        private bool SendGentleCtrlBreak(int pid)
        {
            // server.py runs with CreateNoWindow=true (its own hidden console) while strata.exe
            // is spawned with CREATE_NO_WINDOW (separate console). Sending CTRL_BREAK_EVENT ONLY
            // hits server.py, which catches SIGBREAK, drains HTTP, and sends STOP\nQUIT\n to strata.exe.
            bool sent = false;
            try
            {
                FreeConsole(); // detach if accidentally attached
                if (AttachConsole((uint)pid))
                {
                    try
                    {
                        SetConsoleCtrlHandler(IgnoreCtrlHandler, true);
                        sent = GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, 0);
                        if (!sent) sent = GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0);
                        System.Threading.Thread.Sleep(150);
                    }
                    finally
                    {
                        FreeConsole();
                        SetConsoleCtrlHandler(IgnoreCtrlHandler, false);
                    }
                }
            }
            catch { }
            return sent;
        }

        private void StopServerInternal()
        {
            if (_serverStopping) return;
            Process proc = _serverProc;
            try
            {
                if (_healthCts != null) _healthCts.Cancel();
                if (_telemetryCts != null) _telemetryCts.Cancel();
            }
            catch { }

            if (proc == null || proc.HasExited)
            {
                FinishStopUi("Stopped");
                return;
            }

            _serverStopping = true;
            int pid = proc.Id;
            if (_launched != null)
            {
                _launched.SetState("STOPPING…", Theme.Warn);
                _launched.TriggerStopSweep();
            }
            SetStatus("Stopping gracefully (unloading VRAM)…", Theme.Warn);
            if (_btnStop != null) _btnStop.Enabled = false;
            AppendLog("[stop] Sending graceful shutdown (CTRL_BREAK_EVENT) to server PID=" + pid + "...");

            Action doStop = delegate
            {
                bool exited = false;
                try
                {
                    bool sigOk = SendGentleCtrlBreak(pid);
                    if (sigOk)
                    {
                        // Wait up to 22 s (server.py ENGINE_QUIT_WAIT_S is 20 s) so strata.exe
                        // can finish STOP\nQUIT\n and unpin VRAM/arena cleanly without WDDM crashes.
                        exited = proc.WaitForExit(22000);
                    }
                    else
                    {
                        AppendLog("[stop] Could not attach console to PID=" + pid + "; trying polite taskkill /T (no /F)...");
                        var polite = Process.Start(new ProcessStartInfo("taskkill", "/T /PID " + pid)
                        {
                            CreateNoWindow = true,
                            UseShellExecute = false
                        });
                        if (polite != null) polite.WaitForExit(5000);
                        exited = proc.WaitForExit(8000);
                    }

                    if (!exited && !proc.HasExited)
                    {
                        AppendLog("[stop] Server did not exit after graceful timeout; sending polite taskkill /T...");
                        var polite2 = Process.Start(new ProcessStartInfo("taskkill", "/T /PID " + pid)
                        {
                            CreateNoWindow = true,
                            UseShellExecute = false
                        });
                        if (polite2 != null) polite2.WaitForExit(5000);
                        exited = proc.WaitForExit(5000);
                    }

                    if (!exited && !proc.HasExited)
                    {
                        AppendLog("[stop] WARNING: server still running after gentle shutdown; force-killing PID=" + pid + ".");
                        var force = Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + pid)
                        {
                            CreateNoWindow = true,
                            UseShellExecute = false
                        });
                        if (force != null) force.WaitForExit(5000);
                    }
                    else
                    {
                        int code = 0;
                        try { code = proc.ExitCode; } catch { }
                        AppendLog("[stop] Server exited cleanly (code=" + code + ").");
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[stop] Error during shutdown: " + ex.Message);
                }
                finally
                {
                    _serverStopping = false;
                    if (!_closing && IsHandleCreated)
                    {
                        try { BeginInvoke(new Action(delegate { FinishStopUi("Stopped"); })); } catch { }
                    }
                }
            };

            if (_closing)
            {
                // On window close, wait synchronously so strata.exe finishes unloading cleanly.
                doStop();
            }
            else
            {
                System.Threading.Tasks.Task.Run(doStop);
            }
        }

        private void FinishStopUi(string label)
        {
            _serverLaunchActive = false;
            _lastTokS = 0;
            if (_sessionTimer != null) _sessionTimer.Stop();
            if (_launched != null)
            {
                _launched.SetRunning(false);
                _launched.SetReadout(0, false);
                _launched.SetState("STOPPED", MutedText);
                _launched.SetElapsed(-1);
            }
            SetStatus(label, MutedText);
            RefreshServerControls();
            RefreshGuide();
            if (_currentScreen == 2 && !_launchedPreview)
            {
                // Let the 2-pass die-map wipe animation finish visibly before leaving the Launched screen.
                var waitTimer = new System.Windows.Forms.Timer { Interval = 80 };
                int waitedMs = 0;
                int postEmptyMs = 0;
                waitTimer.Tick += delegate
                {
                    waitedMs += 80;
                    bool wiping = _launched != null && _launched.IsStopSweepActive;
                    if (!wiping) postEmptyMs += 80;
                    if (_closing || _serverLaunchActive || _currentScreen != 2 || postEmptyMs >= 320 || waitedMs >= 2600)
                    {
                        waitTimer.Stop();
                        waitTimer.Dispose();
                        if (!_closing && !_serverLaunchActive && _currentScreen == 2 && !_launchedPreview)
                            ShowScreen(1);
                    }
                };
                waitTimer.Start();
            }
        }

        private void OpenWebUi()
        {
            string u = string.Format("http://{0}:{1}/", _tbHost.Text.Trim(), (int)_nudPort.Value);
            Process.Start(new ProcessStartInfo(u) { UseShellExecute = true });
        }

        private void SaveConfigDialog()
        {
            using (var sfd = new SaveFileDialog { Filter = "JSON (*.json)|*.json", FileName = "strata_config.json" })
            {
                if (sfd.ShowDialog(this) != DialogResult.OK) return;
                WriteJsonUtf8NoBom(sfd.FileName, BuildConfigDict());
                AppendLog("[config] Saved " + sfd.FileName);
            }
        }

        private void LoadConfigDialog()
        {
            using (var ofd = new OpenFileDialog { Filter = "JSON (*.json)|*.json" })
            {
                if (ofd.ShowDialog(this) != DialogResult.OK) return;
                if (!ApplyBridgeConfigDict(BridgeParseConfig(ofd.FileName)))
                    ApplyConfigFromJson(File.ReadAllText(ofd.FileName, Encoding.UTF8));
                AppendLog("[config] Loaded " + ofd.FileName);
            }
        }

        private static void SetNumClamped(InkSpin nud, decimal v)
        {
            nud.Value = v;
        }

        private void ApplyConfigFromJson(string json)
        {
            var ser = new JavaScriptSerializer();
            var d = ser.Deserialize<Dictionary<string, object>>(json);
            if (d == null) return;
            _updatingPreset = true;
            try
            {
                if (d.ContainsKey("args") && d["args"] is IList)
                {
                    var a = (IList)d["args"];
                    _cbDeterministic.Checked = false;
                    _cbVision.Checked = false;
                    _cbNoPle.Checked = false;
                    _cbUseDenseSameAsTrunk.Checked = false;
                    for (int i = 0; i < a.Count; i++)
                    {
                        string k = Convert.ToString(a[i]);
                        string v = (i + 1 < a.Count) ? Convert.ToString(a[i + 1]) : "";
                        if (k == "--pack") { _tbPack.Text = v; i++; }
                        else if (k == "--native") { _tbTrunk.Text = v; i++; }
                        else if (k == "--native-dense-gguf") { _cbUseDenseSameAsTrunk.Checked = true; i++; }
                        else if (k == "--ple-gguf") { _tbPle.Text = v; i++; }
                        else if (k == "--ple-io") { if (_cmbPleIo.Items.Contains(v)) _cmbPleIo.SelectedItem = v; i++; }
                        else if (k == "--no-ple") _cbNoPle.Checked = true;
                        else if (k == "--expert-profile") { _tbProfile.Text = v; i++; }
                        else if (k == "--kv") { if (_cmbKv.Items.Contains(v)) _cmbKv.SelectedItem = v; i++; }
                        else if (k == "--max-context") { _cmbMaxCtx.Text = v; i++; }
                        else if (k == "--kv-resident") { _cmbKvRes.Text = v; i++; }
                        else if (k == "--prefill") { int n; if (int.TryParse(v, out n)) SetNumClamped(_nudPrefill, n); i++; }
                        else if (k == "--vram-reserve-mib") { int n; if (int.TryParse(v, out n)) SetNumClamped(_nudVramRes, n); i++; }
                        else if (k == "--conversation-cache-mib") { int n; if (int.TryParse(v, out n)) SetNumClamped(_nudConvCache, n); i++; }
                        else if (k == "--deterministic") _cbDeterministic.Checked = true;
                        else if (k == "--vision") _cbVision.Checked = true;
                        else if (k == "--spec-min-p") { _tbSpecMinP.Text = v; i++; }
                    }
                }
                if (d.ContainsKey("model_family") && !string.IsNullOrWhiteSpace(Convert.ToString(d["model_family"]))) _activeModelFamily = Convert.ToString(d["model_family"]).Trim().ToLowerInvariant();
                if (d.ContainsKey("tokenizer")) _tbTokenizer.Text = Convert.ToString(d["tokenizer"]);
                if (d.ContainsKey("qwen4_mtp")) { _tbMtp.Text = Convert.ToString(d["qwen4_mtp"]); _cbEnableMtp.Checked = !string.IsNullOrWhiteSpace(_tbMtp.Text); }
                if (d.ContainsKey("qwen4_mtp_spec")) SetNumClamped(_nudSpec, Convert.ToInt32(d["qwen4_mtp_spec"]));
                if (d.ContainsKey("effort")) { string eff = Convert.ToString(d["effort"]); if (_cmbEffort.Items.Contains(eff)) _cmbEffort.SelectedItem = eff; }
                if (d.ContainsKey("port")) SetNumClamped(_nudPort, Convert.ToInt32(d["port"]));
                if (d.ContainsKey("host")) _tbHost.Text = Convert.ToString(d["host"]);
                if (d.ContainsKey("vision") && d["vision"] is IDictionary)
                {
                    var vis = (IDictionary)d["vision"];
                    if (vis.Contains("mmproj")) _tbMmproj.Text = Convert.ToString(vis["mmproj"]);
                    if (vis.Contains("exe")) _tbVisionExe.Text = Convert.ToString(vis["exe"]);
                }
                if (d.ContainsKey("env") && d["env"] is IDictionary)
                {
                    var env = (IDictionary)d["env"];
                    if (env.Contains("STRATA_GFX103_DEFAULTS"))
                        _cbExperimental.Checked = Convert.ToString(env["STRATA_GFX103_DEFAULTS"]) != "0";
                    else
                        _cbExperimental.Checked = !env.Contains("STRATA_GFX103X_EXPERIMENTAL") || Convert.ToString(env["STRATA_GFX103X_EXPERIMENTAL"]) != "0";
                    _cbPrefillMmq.Checked = env.Contains("STRATA_PREFILL_MMQ") && Convert.ToString(env["STRATA_PREFILL_MMQ"]) == "1";
                    _cbDenseI8.Checked = env.Contains("STRATA_DENSE_I8") && Convert.ToString(env["STRATA_DENSE_I8"]) == "1";
                    _cbExpdec.Checked = !env.Contains("STRATA_EXPDEC") || Convert.ToString(env["STRATA_EXPDEC"]) == "1";
                    _cbExpdecDown.Checked = env.Contains("STRATA_EXPDEC_DOWN") && Convert.ToString(env["STRATA_EXPDEC_DOWN"]) == "1";
                    _cbLayerMajor.Checked = !env.Contains("STRATA_PREFILL_LAYER_MAJOR") || Convert.ToString(env["STRATA_PREFILL_LAYER_MAJOR"]) != "0";
                    _cbProvenSafe.Checked = !env.Contains("STRATA_ROUTE_WIN") || Convert.ToString(env["STRATA_ROUTE_WIN"]) == "1";
                    _cbShStreamOff.Checked = !env.Contains("STRATA_SH_STREAM") || Convert.ToString(env["STRATA_SH_STREAM"]) == "0";
                    if (env.Contains("STRATA_EXPDEC_R")) SetNumClamped(_nudExpdecR, Convert.ToInt32(env["STRATA_EXPDEC_R"]));
                    if (env.Contains("STRATA_EXPDEC_DR")) SetNumClamped(_nudExpdecDR, Convert.ToInt32(env["STRATA_EXPDEC_DR"]));
                    if (env.Contains("STRATA_EXPDEC_MINB")) SetNumClamped(_nudExpdecMinB, Convert.ToInt32(env["STRATA_EXPDEC_MINB"]));
                    if (env.Contains("STRATA_ARENA_PIN_GIB")) SetNumClamped(_nudArenaPin, Convert.ToInt32(env["STRATA_ARENA_PIN_GIB"]));
                    if (env.Contains("STRATA_RAM_KEEP_GIB")) SetNumClamped(_nudRamKeep, Convert.ToInt32(env["STRATA_RAM_KEEP_GIB"]));
                }
                _rbCustom.Checked = true;
            }
            finally
            {
                _updatingPreset = false;
            }
        }

        private void RunAutomatedTestAsync(string configPath)
        {
            ExitCode = 1;
            Task.Run(delegate
            {
                try
                {
                    AppendLog("[test-config] Loading " + configPath);
                    string raw = File.ReadAllText(configPath, Encoding.UTF8);
                    Invoke(new Action(delegate
                    {
                        ApplyConfigFromJson(raw);
                        var ser = new JavaScriptSerializer();
                        var d = ser.Deserialize<Dictionary<string, object>>(raw);
                        if (d != null && d.ContainsKey("python")) _tbPythonExe.Text = Convert.ToString(d["python"]);
                        StartServerAsync();
                    }));

                    string host = "127.0.0.1";
                    int port = 23420;
                    var d0 = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(raw);
                    if (d0 != null && d0.ContainsKey("host")) host = Convert.ToString(d0["host"]);
                    if (d0 != null && d0.ContainsKey("port")) port = Convert.ToInt32(d0["port"]);

                    DateTime deadline = DateTime.UtcNow.AddSeconds(150);
                    bool ready = false;
                    while (DateTime.UtcNow < deadline)
                    {
                        try
                        {
                            using (var wc = new WebClient())
                            {
                                string body = wc.DownloadString(string.Format("http://{0}:{1}/health", host, port));
                                if (body.Contains("\"loaded\":true") || body.Contains("\"loaded\": true"))
                                {
                                    AppendLog("[test-config] HEALTH_OK: " + body);
                                    ready = true;
                                    break;
                                }
                            }
                        }
                        catch { }
                        Thread.Sleep(1000);
                    }
                    if (!ready) throw new Exception("Timed out waiting for /health");

                    string reqModel = "qwen4-35b-a3b";
                    if (d0 != null && d0.ContainsKey("model_name")) reqModel = Convert.ToString(d0["model_name"]);
                    using (var wc = new WebClient())
                    {
                        wc.Headers[HttpRequestHeader.ContentType] = "application/json";
                        string req = string.Format("{{\"model\":\"{0}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Reply with exactly: LAUNCHER_TEST_OK\"}}],\"max_tokens\":24,\"temperature\":0,\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}", reqModel.Replace("\"", ""));
                        string resp = wc.UploadString(string.Format("http://{0}:{1}/v1/chat/completions", host, port), req);
                        AppendLog("[test-config] CHAT_OK: " + resp.Substring(0, Math.Min(300, resp.Length)));
                    }

                    StopServerInternal();
                    ExitCode = 0;
                    AppendLog("[test-config] PASSED cleanly.");
                }
                catch (Exception ex)
                {
                    AppendLog("[test-config] FAILED: " + ex);
                    StopServerInternal();
                    ExitCode = 1;
                }
                finally
                {
                    Thread.Sleep(500);
                    BeginInvoke(new Action(Close));
                }
            });
        }

        private void HookAutoPersist()
        {
            EventHandler onChange = delegate { if (!_isLoadingState && !_updatingPreset) SaveState(); };
            foreach (var tb in new[] { _tbPack, _tbTrunk, _tbPle, _tbProfile, _tbMtp, _tbSpecMinP, _tbTokenizer, _tbMmproj, _tbVisionExe, _tbPythonExe, _tbHost })
                tb.TextChanged += onChange;
            foreach (var cb in new[] { _cbUseDenseSameAsTrunk, _cbNoPle, _cbEnableMtp, _cbVision, _cbExperimental, _cbPrefillMmq, _cbDenseI8, _cbProvenSafe, _cbExpdec, _cbExpdecDown, _cbLayerMajor, _cbShStreamOff, _cbDeterministic, _cbOpenBrowser })
                cb.CheckedChanged += onChange;
            foreach (var cmb in new[] { _cmbPleIo, _cmbKv, _cmbMaxCtx, _cmbKvRes, _cmbEffort })
            {
                cmb.SelectedIndexChanged += onChange;
                cmb.TextChanged += onChange;
            }
            foreach (var nud in new[] { _nudSpec, _nudPrefill, _nudVramRes, _nudConvCache, _nudParallel, _nudArenaPin, _nudRamKeep, _nudExpdecR, _nudExpdecDR, _nudExpdecMinB, _nudPort })
                nud.ValueChanged += onChange;
            _rbFast.CheckedChanged += onChange;
            _rbStrict.CheckedChanged += onChange;
            _rbCustom.CheckedChanged += onChange;
        }

        private Dictionary<string, object> CaptureFieldsDict()
        {
            return new Dictionary<string, object>
            {
                { "preset", _rbFast.Checked ? "fast" : (_rbStrict.Checked ? "strict" : "custom") },
                { "show_optional", _showOptional },
                { "pack", _tbPack.Text.Trim() },
                { "trunk", _tbTrunk.Text.Trim() },
                { "use_dense_same", _cbUseDenseSameAsTrunk.Checked },
                { "ple", _tbPle.Text.Trim() },
                { "no_ple", _cbNoPle.Checked },
                { "ple_io", _cmbPleIo.Text },
                { "profile", _tbProfile.Text.Trim() },
                { "mtp", _tbMtp.Text.Trim() },
                { "enable_mtp", _cbEnableMtp.Checked },
                { "spec", (int)_nudSpec.Value },
                { "spec_min_p", _tbSpecMinP.Text.Trim() },
                { "tokenizer", _tbTokenizer.Text.Trim() },
                { "mmproj", _tbMmproj.Text.Trim() },
                { "vision_exe", _tbVisionExe.Text.Trim() },
                { "enable_vision", _cbVision.Checked },
                { "python", _tbPythonExe.Text.Trim() },
                { "kv", _cmbKv.Text },
                { "max_ctx", _cmbMaxCtx.Text.Trim() },
                { "kv_res", _cmbKvRes.Text.Trim() },
                { "prefill", (int)_nudPrefill.Value },
                { "vram_res", (int)_nudVramRes.Value },
                { "conv_cache", (int)_nudConvCache.Value },
                { "parallel", (int)_nudParallel.Value },
                { "effort", _cmbEffort.Text },
                { "arena_pin", (int)_nudArenaPin.Value },
                { "ram_keep", (int)_nudRamKeep.Value },
                { "expdec_r", (int)_nudExpdecR.Value },
                { "expdec_dr", (int)_nudExpdecDR.Value },
                { "expdec_minb", (int)_nudExpdecMinB.Value },
                { "host", _tbHost.Text.Trim() },
                { "port", (int)_nudPort.Value },
                { "open_browser", _cbOpenBrowser.Checked },
                { "experimental", _cbExperimental.Checked },
                { "prefill_mmq", _cbPrefillMmq.Checked },
                { "dense_i8", _cbDenseI8.Checked },
                { "proven_safe", _cbProvenSafe.Checked },
                { "expdec", _cbExpdec.Checked },
                { "expdec_down", _cbExpdecDown.Checked },
                { "layer_major", _cbLayerMajor.Checked },
                { "sh_stream_off", _cbShStreamOff.Checked },
                { "deterministic", _cbDeterministic.Checked }
            };
        }

        private void RestoreFieldsDict(IDictionary f)
        {
            if (f == null) return;
            _updatingPreset = true;
            try
            {
                if (f.Contains("pack")) _tbPack.Text = Convert.ToString(f["pack"]);
                if (f.Contains("trunk")) _tbTrunk.Text = Convert.ToString(f["trunk"]);
                if (f.Contains("use_dense_same")) _cbUseDenseSameAsTrunk.Checked = Convert.ToBoolean(f["use_dense_same"]);
                if (f.Contains("ple")) _tbPle.Text = Convert.ToString(f["ple"]);
                if (f.Contains("no_ple")) _cbNoPle.Checked = Convert.ToBoolean(f["no_ple"]);
                if (f.Contains("ple_io") && _cmbPleIo.Items.Contains(Convert.ToString(f["ple_io"]))) _cmbPleIo.SelectedItem = Convert.ToString(f["ple_io"]);
                if (f.Contains("profile")) _tbProfile.Text = Convert.ToString(f["profile"]);
                if (f.Contains("mtp")) _tbMtp.Text = Convert.ToString(f["mtp"]);
                if (f.Contains("enable_mtp")) _cbEnableMtp.Checked = Convert.ToBoolean(f["enable_mtp"]);
                if (f.Contains("spec")) SetNumClamped(_nudSpec, Convert.ToInt32(f["spec"]));
                if (f.Contains("spec_min_p")) _tbSpecMinP.Text = Convert.ToString(f["spec_min_p"]);
                if (f.Contains("tokenizer")) _tbTokenizer.Text = Convert.ToString(f["tokenizer"]);
                if (f.Contains("mmproj")) _tbMmproj.Text = Convert.ToString(f["mmproj"]);
                if (f.Contains("vision_exe")) _tbVisionExe.Text = Convert.ToString(f["vision_exe"]);
                if (f.Contains("enable_vision")) _cbVision.Checked = Convert.ToBoolean(f["enable_vision"]);
                if (f.Contains("python") && !string.IsNullOrWhiteSpace(Convert.ToString(f["python"]))) _tbPythonExe.Text = Convert.ToString(f["python"]);
                if (f.Contains("kv") && _cmbKv.Items.Contains(Convert.ToString(f["kv"]))) _cmbKv.SelectedItem = Convert.ToString(f["kv"]);
                if (f.Contains("max_ctx")) _cmbMaxCtx.Text = Convert.ToString(f["max_ctx"]);
                if (f.Contains("kv_res")) _cmbKvRes.Text = Convert.ToString(f["kv_res"]);
                if (f.Contains("prefill")) SetNumClamped(_nudPrefill, Convert.ToInt32(f["prefill"]));
                if (f.Contains("vram_res")) SetNumClamped(_nudVramRes, Convert.ToInt32(f["vram_res"]));
                if (f.Contains("conv_cache")) SetNumClamped(_nudConvCache, Convert.ToInt32(f["conv_cache"]));
                if (f.Contains("parallel")) SetNumClamped(_nudParallel, Convert.ToInt32(f["parallel"]));
                if (f.Contains("effort") && _cmbEffort.Items.Contains(Convert.ToString(f["effort"]))) _cmbEffort.SelectedItem = Convert.ToString(f["effort"]);
                if (f.Contains("arena_pin")) SetNumClamped(_nudArenaPin, Convert.ToInt32(f["arena_pin"]));
                if (f.Contains("ram_keep")) SetNumClamped(_nudRamKeep, Convert.ToInt32(f["ram_keep"]));
                if (f.Contains("expdec_r")) SetNumClamped(_nudExpdecR, Convert.ToInt32(f["expdec_r"]));
                if (f.Contains("expdec_dr")) SetNumClamped(_nudExpdecDR, Convert.ToInt32(f["expdec_dr"]));
                if (f.Contains("expdec_minb")) SetNumClamped(_nudExpdecMinB, Convert.ToInt32(f["expdec_minb"]));
                if (f.Contains("host")) _tbHost.Text = Convert.ToString(f["host"]);
                if (f.Contains("port")) SetNumClamped(_nudPort, Convert.ToInt32(f["port"]));
                if (f.Contains("open_browser")) _cbOpenBrowser.Checked = Convert.ToBoolean(f["open_browser"]);
                if (f.Contains("experimental")) _cbExperimental.Checked = Convert.ToBoolean(f["experimental"]);
                if (f.Contains("prefill_mmq")) _cbPrefillMmq.Checked = Convert.ToBoolean(f["prefill_mmq"]);
                if (f.Contains("dense_i8")) _cbDenseI8.Checked = Convert.ToBoolean(f["dense_i8"]);
                if (f.Contains("proven_safe")) _cbProvenSafe.Checked = Convert.ToBoolean(f["proven_safe"]);
                if (f.Contains("expdec")) _cbExpdec.Checked = Convert.ToBoolean(f["expdec"]);
                if (f.Contains("expdec_down")) _cbExpdecDown.Checked = Convert.ToBoolean(f["expdec_down"]);
                if (f.Contains("layer_major")) _cbLayerMajor.Checked = Convert.ToBoolean(f["layer_major"]);
                if (f.Contains("sh_stream_off")) _cbShStreamOff.Checked = Convert.ToBoolean(f["sh_stream_off"]);
                if (f.Contains("deterministic")) _cbDeterministic.Checked = Convert.ToBoolean(f["deterministic"]);
                string preset = f.Contains("preset") ? Convert.ToString(f["preset"]) : "fast";
                if (preset == "fast") ApplyPresetFast();
                else if (preset == "strict") ApplyPresetStrict();
                else _rbCustom.Checked = true;
                if (f.Contains("show_optional")) SetOptionalExpanded(Convert.ToBoolean(f["show_optional"]));
            }
            finally
            {
                _updatingPreset = false;
            }
        }

        private void SaveState()
        {
            if (_isLoadingState || !string.IsNullOrEmpty(_testConfig) || _smokeUi || !string.IsNullOrEmpty(_screenshotPath) || _launchedPreview)
                return;
            try
            {
                var modelsList = new List<Dictionary<string, object>>();
                foreach (var m in _models)
                    modelsList.Add(new Dictionary<string, object> { { "name", m[0] }, { "folder", m[1] } });
                var st = new Dictionary<string, object>
                {
                    { "python", _tbPythonExe.Text.Trim() },
                    { "fields", CaptureFieldsDict() },
                    { "cfg", BuildConfigDict() },
                    { "models", modelsList },
                    { "current_model", _currentModel },
                    { "model_family", _activeModelFamily },
                    { "ui_preset_key", _uiPresetKey },
                    { "device_class", _cmbDeviceClass.SelectedIndex },
                    { "guide_open", _nudgeShown },
                    { "wizard_done", _wizardDone },
                    { "wizard_step", _wizardStep }
                };
                WriteJsonUtf8NoBom(_stateFile, st);
            }
            catch { }
        }

        private void LoadState()
        {
            _isLoadingState = true;
            try
            {
                if (!File.Exists(_stateFile)) return;
                var ser = new JavaScriptSerializer();
                var st = ser.Deserialize<Dictionary<string, object>>(File.ReadAllText(_stateFile, Encoding.UTF8));
                if (st == null) return;
                if (st.ContainsKey("wizard_done"))
                {
                    _wizardDone = Convert.ToBoolean(st["wizard_done"]);
                    _wizardDoneLoaded = true;
                }
                if (st.ContainsKey("wizard_step"))
                {
                    try { _wizardStep = Convert.ToInt32(st["wizard_step"]); } catch { }
                }
                if (st.ContainsKey("ui_preset_key") && !string.IsNullOrWhiteSpace(Convert.ToString(st["ui_preset_key"])))
                {
                    string pkLoad = Convert.ToString(st["ui_preset_key"]).Trim().ToLowerInvariant();
                    if (pkLoad == "balanced" || pkLoad == "fast_prefill" || pkLoad == "long_context" || pkLoad == "strict_parity")
                        _uiPresetKey = pkLoad;
                }
                if (st.ContainsKey("device_class") && _cmbDeviceClass != null)
                {
                    int dc = Convert.ToInt32(st["device_class"]);
                    if (dc >= 0 && dc <= 2) _cmbDeviceClass.SelectedIndex = dc;
                }
                if (st.ContainsKey("models") && st["models"] is IList)
                {
                    foreach (object o in (IList)st["models"])
                    {
                        var d = o as IDictionary;
                        if (d == null) continue;
                        string nm = d.Contains("name") ? Convert.ToString(d["name"]) : "";
                        string fd = d.Contains("folder") ? Convert.ToString(d["folder"]) : "";
                        if (nm.Length > 0 && fd.Length > 0) _models.Add(new string[] { nm, fd });
                    }
                    if (st.ContainsKey("model_family") && !string.IsNullOrWhiteSpace(Convert.ToString(st["model_family"]))) _activeModelFamily = Convert.ToString(st["model_family"]).Trim().ToLowerInvariant();
                if (st.ContainsKey("current_model")) _currentModel = Convert.ToInt32(st["current_model"]);
                    _modelCard.SetRegistry(ModelNames(), _currentModel);
                }
                if (st.ContainsKey("fields") && st["fields"] is IDictionary)
                {
                    RestoreFieldsDict((IDictionary)st["fields"]);
                    return;
                }
                if (st.ContainsKey("python") && !string.IsNullOrWhiteSpace(Convert.ToString(st["python"])))
                    _tbPythonExe.Text = Convert.ToString(st["python"]);
                if (st.ContainsKey("cfg"))
                    ApplyConfigFromJson(ser.Serialize(st["cfg"]));
            }
            catch { }
            finally
            {
                _isLoadingState = false;
            }
        }

        private static void WriteJsonUtf8NoBom(string path, object obj)
        {
            var ser = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
            string raw = ser.Serialize(obj);
            File.WriteAllText(path, PrettyJson(raw), new UTF8Encoding(false));
        }

        private static string PrettyJson(string json)
        {
            var sb = new StringBuilder();
            int indent = 0;
            bool inStr = false;
            for (int i = 0; i < json.Length; i++)
            {
                char ch = json[i];
                if (ch == '"')
                {
                    bool escaped = false;
                    for (int k = i - 1; k >= 0 && json[k] == '\\'; k--) escaped = !escaped;
                    if (!escaped) inStr = !inStr;
                }
                if (!inStr)
                {
                    if (ch == '{' || ch == '[') { sb.Append(ch).Append('\n').Append(new string(' ', ++indent * 2)); continue; }
                    if (ch == '}' || ch == ']') { sb.Append('\n').Append(new string(' ', --indent * 2)).Append(ch); continue; }
                    if (ch == ',') { sb.Append(",\n").Append(new string(' ', indent * 2)); continue; }
                    if (ch == ':') { sb.Append(": "); continue; }
                }
                sb.Append(ch);
            }
            return sb.ToString();
        }

        private void SetStatus(string text, Color color)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                PostToUi(delegate { SetStatus(text, color); });
                return;
            }
            _lblStatus.Text = text;
            _lblStatus.ForeColor = color;
        }

        private void AppendLog(string line)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                PostToUi(delegate { AppendLog(line); });
                return;
            }
            Color c = SeverityColor(line);
            _logBox.Append(line, c);
            if (_consoleBox != null) _consoleBox.SetCount(_logBox.LineCount);
            if (_launched != null) _launched.AppendLog(line, c);
            ParseLiveLogTelemetry(line);
        }

        private void ParseLiveLogTelemetry(string line)
        {
            if (string.IsNullOrEmpty(line) || _launched == null || _launchedPreview) return;
            string s = line.Trim();
            string sl = s.ToLowerInvariant();
            bool changed = false;

            if (sl.StartsWith("[launch] started pid="))
            {
                _liveStage = 1; _liveRamFrac = 0f; _liveRamText = ""; _liveVramFrac = 0f; _liveVramText = "";
                changed = true;
            }
            else if (sl.Contains("starting the engine: reading"))
            {
                if (_liveStage < 1) { _liveStage = 1; changed = true; }
            }
            else if (sl.Contains("loading the experts into ram"))
            {
                if (_liveStage < 2) { _liveStage = 2; _liveRamFrac = 0.15f; _liveRamText = "Loading RAM arena…"; changed = true; }
            }
            else if (sl.Contains("experts loaded:"))
            {
                _liveStage = Math.Max(_liveStage, 2);
                int idx = s.IndexOf("experts loaded:", StringComparison.OrdinalIgnoreCase);
                string tail = idx >= 0 ? s.Substring(idx + 15).Trim() : "";
                int p = tail.IndexOf('(');
                if (p > 0) tail = tail.Substring(0, p).Trim();
                _liveRamText = tail.Replace(" at ", " · ");
                _liveRamFrac = 0.85f;
                changed = true;
            }
            else if (sl.Contains("filling the gpu's expert cache"))
            {
                _liveStage = Math.Max(_liveStage, 3);
                _liveRamFrac = 1f;
                int a = s.IndexOf('('), b = s.IndexOf(')');
                if (a >= 0 && b > a)
                {
                    _liveVramText = s.Substring(a + 1, b - a - 1)
                        .Replace(" experts,", " exp ·")
                        .Replace(" of VRAM", "")
                        .Trim();
                }
                _liveVramFrac = 0.90f;
                changed = true;
            }
            else if (sl.Contains("almost ready"))
            {
                _liveStage = Math.Max(_liveStage, 3);
                _liveVramFrac = 0.96f;
                changed = true;
            }
            else if (sl.StartsWith("ready:"))
            {
                _liveStage = 4; _liveRamFrac = 1f; _liveVramFrac = 1f;
                changed = true;
            }
            else if (sl.StartsWith("[stop]") && sl.Contains("exited cleanly"))
            {
                _liveStage = 0; _liveRamFrac = 0f; _liveVramFrac = 0f;
                changed = true;
            }

            if (changed)
            {
                _launched.SetLiveTelemetry(_liveStage, _liveRamFrac, _liveRamText, _liveVramFrac, _liveVramText);
                if (_graph != null) _graph.SetLiveTelemetry(_liveStage, _liveRamFrac, _liveRamText, _liveVramFrac, _liveVramText);
            }
        }

        private static readonly System.Text.RegularExpressions.Regex SevErrRe =
            new System.Text.RegularExpressions.Regex(
                @"^\[(?:error|err|fatal)\]|\b(?:error:|failed|failure|exception|traceback|fatal|access denied|exited with code [1-9])\b",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex SevWarnRe =
            new System.Text.RegularExpressions.Regex(
                @"^\[(?:warn|warning)\]|\b(?:warning|missing|not granted|error 1314|unavailable|untuned|mismatch|fallback|deprecated|skipped)\b",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex SevNoticeRe =
            new System.Text.RegularExpressions.Regex(
                @"^\[(?:notice|info)\]",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex SevOkRe =
            new System.Text.RegularExpressions.Regex(
                @"\b(?:done|ready|ok|active|passed|saved|complete|completed)\b",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);

        private static Color SeverityColor(string line)
        {
            if (string.IsNullOrWhiteSpace(line)) return Theme.LogLevelInfo;
            string s = line.TrimStart();
            if (SevErrRe.IsMatch(s)) return Theme.LogLevelErr;
            if (SevWarnRe.IsMatch(s)) return Theme.LogLevelWarn;
            if (SevNoticeRe.IsMatch(s)) return Theme.Memory;
            if (SevOkRe.IsMatch(s) && s.IndexOf("not ready", StringComparison.OrdinalIgnoreCase) < 0)
                return Theme.LogLevelOk;
            return Theme.LogLevelInfo;
        }
    }
}
