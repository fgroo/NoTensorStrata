using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Unified Strata x Basalt Console palette constants.
    internal static class Basalt
    {
        public static readonly Color Bg = Theme.Bg;                                  // #0A0B0B obsidian canvas
        public static readonly Color Surface = Theme.Surface;                        // #111313 subtle card ground
        public static readonly Color CellRamFill = Color.FromArgb(0x14, 0x16, 0x16); // recessed CPU·RAM tile fill
        public static readonly Color Raised = Theme.Surface3;                        // #222626
        public static readonly Color Line = Theme.LineSoft;                          // #262A2A hairline card border
        public static readonly Color LineSoft = Color.FromArgb(0x1b, 0x1e, 0x1e);    // subtle inner divider
        public static readonly Color RamStroke = Color.FromArgb(0x3a, 0x42, 0x40);   // recessed tile outline

        public static readonly Color Fg = Theme.Text;                                // #F0F1ED
        public static readonly Color Fg2 = Theme.Muted;                              // #9DA3A0
        public static readonly Color Fg3 = Theme.Faint;                              // #676E6B

        public static readonly Color Accent = Theme.Ember;                           // #EB6B34 Basalt Ember
        public static readonly Color AccentBright = Theme.EmberBright;               // #FF8652
        public static readonly Color AccentLine = Color.FromArgb(132, 0xEB, 0x6B, 0x34);
        public static readonly Color Mint = Theme.Mint;                              // #35D494 Strata Emerald
        public static readonly Color Thermal = Theme.Warn;                           // #E6B34B Thermal Amber
        public static readonly Color Ok = Theme.Ok;
        public static readonly Color Warn = Theme.Warn;
        public static readonly Color Err = Theme.Err;

        public static readonly Color TierVram = Color.FromArgb(0x4c, 0x57, 0x54);    // calm litho VRAM block
        public static readonly Color TierPeer = Color.FromArgb(0x9a, 0x86, 0xe0);
        public static readonly Color TierCpu = Color.FromArgb(0x5a, 0x62, 0x60);

        // Volcanic Basalt Ember ramp (used for CPU·RAM host fetches & ember accents)
        private static readonly float[] HeatStops = { 0f, 0.28f, 0.48f, 0.66f, 0.84f, 1f };
        private static readonly int[][] HeatRgb = {
            new[] { 38, 34, 32 },    // charcoal
            new[] { 104, 42, 22 },   // deep rust
            new[] { 186, 68, 28 },   // burnt ember
            new[] { 235, 107, 52 },  // Basalt Ember #EB6B34
            new[] { 255, 148, 86 },  // molten orange
            new[] { 255, 240, 219 }  // incandescent cream
        };

        // Strata Emerald Mint ramp (restrained, zero white-out confetti)
        private static readonly int[][] MintRgb = {
            new[] { 23, 42, 35 },    // #172A23 calm idle VRAM slate
            new[] { 28, 68, 53 },    // deep emerald
            new[] { 38, 126, 92 },   // mid emerald
            new[] { 53, 212, 148 },  // Strata Mint #35D494
            new[] { 86, 228, 172 },  // crisp active mint
            new[] { 126, 240, 196 }  // peak highlight (never washed white)
        };

        public static Color HeatAt(float t, int alpha = 255)
        {
            return SampleRamp(HeatRgb, t, alpha);
        }

        public static Color MintHeatAt(float t, int alpha = 255)
        {
            return SampleRamp(MintRgb, t, alpha);
        }

        private static Color SampleRamp(int[][] rgb, float t, int alpha)
        {
            if (t < 0f) t = 0f;
            if (t > 1f) t = 1f;
            int hi = HeatStops.Length - 1;
            for (int i = 0; i < HeatStops.Length; i++)
            {
                if (HeatStops[i] >= t) { hi = Math.Max(1, i); break; }
            }
            int lo = Math.Max(0, hi - 1);
            float span = HeatStops[hi] - HeatStops[lo];
            float f = span <= 0f ? 0f : (t - HeatStops[lo]) / span;
            int r = (int)Math.Round(rgb[lo][0] + (rgb[hi][0] - rgb[lo][0]) * f);
            int g = (int)Math.Round(rgb[lo][1] + (rgb[hi][1] - rgb[lo][1]) * f);
            int b = (int)Math.Round(rgb[lo][2] + (rgb[hi][2] - rgb[lo][2]) * f);
            return Color.FromArgb(ClampByte(alpha), ClampByte(r), ClampByte(g), ClampByte(b));
        }

        public static float HeatTop(double best, double val)
        {
            double mx = Math.Max(best, val) * 1.1;
            return (float)Math.Max(400.0, Math.Ceiling(mx / 100.0) * 100.0);
        }

        private static int ClampByte(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

        // Draws a crisp Strata die-tile legend swatch (preserves method name for callers).
        public static void DrawHexSwatch(Graphics g, float x, float y, float w, float h, bool ramHollow, Color fill)
        {
            float sh = Math.Max(5f, h * 0.68f);
            float sy = y + (h - sh) * 0.5f;
            RectangleF r = new RectangleF(x, sy, w + 1f, sh);
            if (ramHollow)
            {
                using (var br = new SolidBrush(CellRamFill)) g.FillRectangle(br, r);
                using (var pen = new Pen(RamStroke, 1f)) g.DrawRectangle(pen, r.X, r.Y, r.Width, r.Height);
            }
            else
            {
                using (var br = new SolidBrush(fill)) g.FillRectangle(br, r);
                using (var hi = new SolidBrush(Color.FromArgb(140, Mint)))
                    g.FillRectangle(hi, r.X, r.Y, r.Width, 1.2f);
            }
        }
    }

    // Original 576-block Strata Die-Map (16 horizontal layer strata x 36 expert clusters).
    // Preserves ExpertHexMap class name & public API for drop-in NoTensorStrataLauncher.cs compatibility.
    // Tracks per-block VRAM vs CPU·RAM residency directly from /api/expert-heat ranks,
    // animates promotion/eviction border rings when experts migrate, and distinguishes
    // VRAM GPU hits (Strata Mint) from CPU·RAM host fetches (Basalt Ember).
    internal sealed class ExpertHexMap : Control
    {
        public enum SweepKind { None, Decode, Prefill }

        private const int CellCount = 576;
        private const int Cols = 36;
        private const int Rows = 16;

        private readonly RectangleF[] _slotRect = new RectangleF[CellCount];
        private readonly int[] _displayOrder = new int[CellCount];
        private readonly byte[] _tier = new byte[CellCount];       // 0=VRAM, 1=peer, 2=CPU/RAM, 3=SSD
        private readonly float[] _stoneAlpha = new float[CellCount];
        private readonly float[] _heat = new float[CellCount];
        private readonly float[] _spark = new float[CellCount];
        private readonly float[] _migrationFlash = new float[CellCount]; // +1 promoted to VRAM, -1 evicted to RAM
        private readonly float[] _synthRate = new float[CellCount];
        private float _synthSum;
        private float _driftTimer;
        private float[] _rate;
        private float _rateBase;
        private float _rateScale = 1f;
        private float _rateSum;

        private int _layoutW, _layoutH;
        private float _vramShare = 0.366f;
        private float _ssdShare;
        private int _expertTotal;
        private int _expertVram;
        private SweepKind _sweep = SweepKind.None;
        private double _sweepTps = 93.0;
        private bool _hasHeatData;
        private bool _groupByTier;
        private float _organicSeed = 7.7f;
        private int _sweepMode; // 0=idle, 1=launch fill, 2=stop flash, 3=stop empty
        private bool _stoppedEmpty;
        private float _transSweepPos;

        private readonly Random _rng = new Random();
        private readonly Timer _timer;
        private readonly ToolTip _tip;
        private long _lastTick;
        private int _hoverSlot = -1;

        public bool GroupByTier
        {
            get { return _groupByTier; }
            set
            {
                if (_groupByTier == value) return;
                _groupByTier = value;
                RebuildDisplayOrder();
                Invalidate();
            }
        }

        public ExpertHexMap()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint |
                     ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = Basalt.Surface;
            _tip = new ToolTip { InitialDelay = 220, ReshowDelay = 90 };

            for (int i = 0; i < CellCount; i++)
            {
                float n = (float)(Math.Sin(i * 12.9898 + 4.1414) * 43758.5453);
                n = n - (float)Math.Floor(n);
                _stoneAlpha[i] = 0.72f + 0.24f * n;
            }
            ApplyOrganicResidency(false);
            RebuildDisplayOrder();
            RebuildSynthActivity(0.1f);

            _timer = new Timer { Interval = 28 };
            _timer.Tick += OnAnimTick;
        }

        public void SetTierSplit(float vramShare, float ssdShare, int vramSlots, int totalExperts)
        {
            if (float.IsNaN(vramShare) || float.IsInfinity(vramShare)) vramShare = 0f;
            if (float.IsNaN(ssdShare) || float.IsInfinity(ssdShare)) ssdShare = 0f;
            vramShare = Math.Max(0f, Math.Min(1f, vramShare));
            ssdShare = Math.Max(0f, Math.Min(1f - vramShare, ssdShare));
            bool changed = Math.Abs(vramShare - _vramShare) > 0.002f || Math.Abs(ssdShare - _ssdShare) > 0.002f
                || _expertTotal != totalExperts || _expertVram != vramSlots;
            _vramShare = vramShare;
            _ssdShare = ssdShare;
            _expertVram = vramSlots;
            _expertTotal = totalExperts;
            if (changed)
            {
                if (_hasHeatData && _rate != null) ApplyRankedResidency(true);
                else ApplyOrganicResidency(true);
                RebuildDisplayOrder();
                Invalidate();
            }
        }

        public void SetSweep(SweepKind kind, double tokS)
        {
            _sweep = kind;
            if (tokS > 0) _sweepTps = tokS;
            SyncTimer();
        }

        // Visual migration pulse across VRAM/RAM boundary blocks (called by "Shift ⇄" button).
        public void TriggerShiftPulse()
        {
            int flipped = 0;
            for (int i = 0; i < CellCount; i++)
            {
                if (_rng.NextDouble() < 0.085)
                {
                    if (_tier[i] == 0) { _migrationFlash[i] = -1f; _spark[i] = 0.8f; }
                    else if (_tier[i] == 2) { _migrationFlash[i] = 1f; _spark[i] = 0.9f; }
                    flipped++;
                }
            }
            if (flipped == 0 && CellCount > 0) _migrationFlash[0] = 1f;
            SyncTimer();
            Invalidate();
        }

        // Real per-cell routing rank feed from /api/expert-heat (expert_profile_save).
        // Places VRAM blocks at the actual coordinates of the hottest expert clusters and
        // flashes any block that migrated between VRAM and CPU·RAM.
        public void SetExpertRanks(int[] rank, int rankedCount)
        {
            if (rank == null || rank.Length == 0)
            {
                _hasHeatData = false;
                _rate = null;
                _rateSum = 0f;
                return;
            }
            if (_rate == null || _rate.Length != CellCount) _rate = new float[CellCount];
            double perCell = (double)rank.Length / CellCount;
            float maxVal = 0f;
            float[] tmp = new float[CellCount];
            for (int c = 0; c < CellCount; c++)
            {
                int a = (int)Math.Floor(c * perCell);
                int b = Math.Min(rank.Length, Math.Max(a + 1, (int)Math.Ceiling((c + 1) * perCell)));
                double acc = 0;
                int hits = 0;
                for (int i = a; i < b; i++)
                {
                    if (rank[i] >= 0 && rankedCount > 0)
                    {
                        double norm = 1.0 - (double)rank[i] / rankedCount;
                        acc += norm * norm;
                        hits++;
                    }
                }
                float v = hits > 0 ? (float)(acc / Math.Max(1, b - a)) : 0f;
                tmp[c] = v;
                if (v > maxVal) maxVal = v;
            }
            Array.Copy(tmp, _rate, CellCount);
            float[] sorted = (float[])_rate.Clone();
            Array.Sort(sorted);
            _rateBase = sorted[(int)(CellCount * 0.72f)];
            _rateScale = Math.Max(0.05f, sorted[Math.Min(CellCount - 1, (int)(CellCount * 0.985f))] - _rateBase);
            float sum = 0f;
            for (int i = 0; i < CellCount; i++) sum += _rate[i];
            _rateSum = sum;
            _hasHeatData = maxVal > 0f;
            if (_hasHeatData)
            {
                ApplyRankedResidency(true);
                RebuildDisplayOrder();
            }
            SyncTimer();
        }

        // Shifts VRAM residency to the highest-ranked expert blocks and flags promotions/evictions.
        private void ApplyRankedResidency(bool animateDiff)
        {
            int vramCells = (int)Math.Round(_vramShare * CellCount);
            int ssdCells = (int)Math.Round(_ssdShare * CellCount);
            if (vramCells + ssdCells > CellCount) ssdCells = CellCount - vramCells;

            int[] idx = new int[CellCount];
            for (int i = 0; i < CellCount; i++) idx[i] = i;
            Array.Sort(idx, delegate(int a, int b) { return _rate[b].CompareTo(_rate[a]); });

            byte[] nextTier = new byte[CellCount];
            for (int k = 0; k < CellCount; k++)
            {
                int cell = idx[k];
                if (k < vramCells) nextTier[cell] = 0;
                else if (k >= CellCount - ssdCells) nextTier[cell] = 3;
                else nextTier[cell] = 2;
            }
            CommitTierMap(nextTier, animateDiff);
        }

        // Deterministic organic per-layer residency when /api/expert-heat has not yet reported.
        private void ApplyOrganicResidency(bool animateDiff)
        {
            int vramCells = (int)Math.Round(_vramShare * CellCount);
            int ssdCells = (int)Math.Round(_ssdShare * CellCount);
            if (vramCells + ssdCells > CellCount) ssdCells = CellCount - vramCells;

            float[] score = new float[CellCount];
            int[] idx = new int[CellCount];
            for (int i = 0; i < CellCount; i++)
            {
                int row = i / Cols;
                int col = i % Cols;
                float bandBias = row < 5 ? 0.34f : (row < 11 ? 0.16f : 0.04f);
                float wave = (float)(Math.Sin(col * 0.42 + row * 0.9) * 0.18 + Math.Cos(col * 0.19 - row * 0.6) * 0.14);
                float h = (float)(Math.Sin(i * 41.31 + _organicSeed) * 43758.5453);
                h = h - (float)Math.Floor(h);
                score[i] = bandBias + wave + h * 0.48f;
                idx[i] = i;
            }
            Array.Sort(idx, delegate(int a, int b) { return score[b].CompareTo(score[a]); });

            byte[] nextTier = new byte[CellCount];
            for (int k = 0; k < CellCount; k++)
            {
                int cell = idx[k];
                if (k < vramCells) nextTier[cell] = 0;
                else if (k >= CellCount - ssdCells) nextTier[cell] = 3;
                else nextTier[cell] = 2;
            }
            CommitTierMap(nextTier, animateDiff);
        }

        private void CommitTierMap(byte[] nextTier, bool animateDiff)
        {
            int diffs = 0;
            for (int i = 0; i < CellCount; i++)
                if (_tier[i] != nextTier[i]) diffs++;
            bool flashDiffs = animateDiff && diffs > 0 && diffs <= 24;
            for (int i = 0; i < CellCount; i++)
            {
                if (flashDiffs && _tier[i] != nextTier[i])
                {
                    if (nextTier[i] == 0) _migrationFlash[i] = 1f;       // promoted into VRAM
                    else if (_tier[i] == 0) _migrationFlash[i] = -1f;    // evicted to CPU·RAM
                }
                _tier[i] = nextTier[i];
            }
        }

        private void RebuildDisplayOrder()
        {
            if (!_groupByTier)
            {
                for (int i = 0; i < CellCount; i++) _displayOrder[i] = i;
                return;
            }
            int p = 0;
            for (int i = 0; i < CellCount; i++) if (_tier[i] == 0) _displayOrder[p++] = i;
            for (int i = 0; i < CellCount; i++) if (_tier[i] == 2 || _tier[i] == 1) _displayOrder[p++] = i;
            for (int i = 0; i < CellCount; i++) if (_tier[i] == 3) _displayOrder[p++] = i;
        }

        private void RebuildSynthActivity(float seedShift)
        {
            float sum = 0f;
            for (int i = 0; i < CellCount; i++)
            {
                float tierBias = _tier[i] == 0 ? 1.0f : (_tier[i] == 3 ? 0.12f : 0.24f);
                float n = (float)(Math.Sin(i * 19.13 + seedShift * 11.7) * 43758.5453);
                n = n - (float)Math.Floor(n);
                float v = Math.Max(0.02f, tierBias * (0.20f + 0.80f * n * n));
                _synthRate[i] = v;
                sum += v;
            }
            _synthSum = sum;
        }

        public void SeedActiveGlow(float phase01)
        {
            _sweep = SweepKind.Decode;
            RebuildSynthActivity(phase01);
            for (int i = 0; i < CellCount; i++)
            {
                float n = (float)(Math.Sin(i * 23.71 + phase01 * 41.3) * 43758.5453);
                n = n - (float)Math.Floor(n);
                float n2 = (float)(Math.Sin(i * 7.19 + phase01 * 19.7) * 19341.231);
                n2 = n2 - (float)Math.Floor(n2);
                bool inVram = _tier[i] == 0;
                if (inVram)
                {
                    if (n > 0.84f) { _heat[i] = 0.30f + 0.45f * n2; _spark[i] = n > 0.94f ? 0.65f : 0.22f; }
                    else { _heat[i] = 0f; _spark[i] = 0f; }
                }
                else
                {
                    if (n > 0.96f) { _heat[i] = 0.36f + 0.42f * n2; _spark[i] = n > 0.985f ? 0.65f : 0.22f; }
                    else { _heat[i] = 0f; _spark[i] = 0f; }
                }
            }
            Invalidate();
        }

        protected override void OnVisibleChanged(EventArgs e) { base.OnVisibleChanged(e); SyncTimer(); }
        protected override void OnSizeChanged(EventArgs e) { base.OnSizeChanged(e); EnsureLayout(); }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _timer.Stop();
                _timer.Dispose();
                _tip.Dispose();
            }
            base.Dispose(disposing);
        }

        public bool IsStopSweepActive { get { return _sweepMode == 2 || _sweepMode == 3; } }

        // Launch: starts all-empty, Strata Mint wave sweeps L->R leaving only VRAM-resident tiles filled.
        // Stop:   Pass 1 Basalt Ember sweep R->L, then Pass 2 follow-up sweep L->R emptying every cell.
        public void TriggerTransitionSweep(bool launching)
        {
            if (launching)
            {
                if (!_hasHeatData)
                {
                    _organicSeed = (float)(_rng.NextDouble() * 500.0 + 1.0);
                    ApplyOrganicResidency(false);
                    RebuildDisplayOrder();
                }
                _stoppedEmpty = false;
                _sweepMode = 1;
                _transSweepPos = -0.18f;
                for (int i = 0; i < CellCount; i++) { _heat[i] = 0f; _spark[i] = 0f; _migrationFlash[i] = 0f; }
            }
            else
            {
                if (_sweepMode == 2 || _sweepMode == 3 || _stoppedEmpty) return;
                _sweep = SweepKind.None;
                _stoppedEmpty = false;
                _sweepMode = 2;
                _transSweepPos = 1.22f;
            }
            SyncTimer();
            Invalidate();
        }

        private void SyncTimer()
        {
            bool shouldRun = Visible && (_sweep != SweepKind.None || _sweepMode != 0 || HasResidualHeat());
            if (shouldRun && !_timer.Enabled)
            {
                _lastTick = Environment.TickCount;
                _timer.Start();
            }
            else if (!shouldRun && _timer.Enabled)
            {
                _timer.Stop();
            }
        }

        private bool HasResidualHeat()
        {
            for (int i = 0; i < CellCount; i++)
                if (_heat[i] > 0.02f || _spark[i] > 0.02f || Math.Abs(_migrationFlash[i]) > 0.04f) return true;
            return false;
        }

        private void EnsureLayout()
        {
            int W = Width, H = Height;
            if (W < 40 || H < 40) return;
            if (W == _layoutW && H == _layoutH) return;
            _layoutW = W; _layoutH = H;

            const float padX = 2f, padY = 2f, gapX = 2.5f, gapY = 2.5f, bandGap = 8f;
            float totalBandGaps = 3f * bandGap;
            float tileW = Math.Max(2f, (W - padX * 2f - (Cols - 1) * gapX) / Cols);
            float tileH = Math.Max(2f, (H - padY * 2f - (Rows - 1) * gapY - totalBandGaps) / Rows);

            for (int slot = 0; slot < CellCount; slot++)
            {
                int row = slot / Cols;
                int col = slot % Cols;
                int band = row / 4;
                float x = (float)Math.Round(padX + col * (tileW + gapX));
                float y = (float)Math.Round(padY + row * (tileH + gapY) + band * bandGap);
                _slotRect[slot] = new RectangleF(x, y, (float)Math.Max(2.0, Math.Round(tileW)), (float)Math.Max(2.0, Math.Round(tileH)));
            }
        }

        private void OnAnimTick(object sender, EventArgs e)
        {
            if (!Visible) { _timer.Stop(); return; }
            long now = Environment.TickCount;
            float dt = (now - _lastTick) / 1000f;
            _lastTick = now;
            if (dt < 0.005f) dt = 0.028f;
            if (dt > 0.1f) dt = 0.1f;

            bool busy = false;
            float flashDecay = (float)Math.Exp(-dt / 0.45);
            if (_sweep != SweepKind.None)
            {
                float up = 1f - (float)Math.Exp(-dt / 0.22);
                float down = 1f - (float)Math.Exp(-dt / 1.05);
                float fade = (float)Math.Exp(-dt / 0.26);

                if (!_hasHeatData)
                {
                    _driftTimer += dt;
                    if (_driftTimer >= 2.4f)
                    {
                        _driftTimer = 0f;
                        RebuildSynthActivity((float)_rng.NextDouble() * 100f);
                    }
                }

                float[] activeRates = _hasHeatData ? _rate : _synthRate;
                float sumRates = _hasHeatData ? _rateSum : _synthSum;
                float tpsFactor = Math.Max(0.55f, Math.Min(1.45f, (float)(_sweepTps / 95.0)));
                float targetSparksPerSec = (_sweep == SweepKind.Prefill ? 28f : 16f) * tpsFactor;
                float k = sumRates > 0f ? Math.Min(1f, targetSparksPerSec / sumRates) : 0f;

                for (int i = 0; i < CellCount; i++)
                {
                    float rVal = activeRates[i];
                    float t = _hasHeatData
                        ? Math.Max(0f, Math.Min(0.82f, (rVal - _rateBase) / _rateScale))
                        : Math.Max(0f, Math.Min(0.52f, (rVal - 0.78f) * 1.4f));
                    float h = _heat[i];
                    h += (t - h) * (t > h ? up : down);
                    _heat[i] = h;

                    float sp = _spark[i] * (float)Math.Exp(-dt / 0.40);
                    if (rVal > 0f && _rng.NextDouble() < rVal * k * dt)
                    {
                        sp = 0.72f + 0.18f * (float)_rng.NextDouble();
                        _heat[i] = Math.Max(_heat[i], 0.48f);
                    }
                    _spark[i] = sp;
                    _migrationFlash[i] *= flashDecay;
                    if (Math.Abs(_migrationFlash[i]) < 0.03f) _migrationFlash[i] = 0f;
                    if (h > 0.02f || sp > 0.02f || _migrationFlash[i] != 0f) busy = true;
                }
                busy = true;
            }
            else
            {
                float down = 1f - (float)Math.Exp(-dt / 0.50);
                float fade = (float)Math.Exp(-dt / 0.25);
                for (int i = 0; i < CellCount; i++)
                {
                    _heat[i] *= (1f - down);
                    _spark[i] *= fade;
                    _migrationFlash[i] *= flashDecay;
                    if (Math.Abs(_migrationFlash[i]) < 0.03f) _migrationFlash[i] = 0f;
                    if (_heat[i] > 0.02f || _spark[i] > 0.02f || _migrationFlash[i] != 0f) busy = true;
                }
            }

            if (_sweepMode == 1) // Launch fill: all empty -> Mint wave L->R -> only VRAM % stays filled
            {
                _transSweepPos += 1.35f * dt;
                if (_transSweepPos > 1.24f)
                {
                    _sweepMode = 0;
                }
                busy = true;
            }
            else if (_sweepMode == 2) // Stop pass 1: Ember flash sweep R->L
            {
                _transSweepPos -= 1.65f * dt;
                if (_transSweepPos < -0.20f)
                {
                    _sweepMode = 3;
                    _transSweepPos = -0.18f;
                }
                busy = true;
            }
            else if (_sweepMode == 3) // Stop pass 2: follow-up sweep L->R emptying every cell
            {
                _transSweepPos += 1.55f * dt;
                if (_transSweepPos > 1.24f)
                {
                    _sweepMode = 0;
                    _stoppedEmpty = true;
                    for (int i = 0; i < CellCount; i++) { _heat[i] = 0f; _spark[i] = 0f; _migrationFlash[i] = 0f; }
                }
                busy = true;
            }

            Invalidate();
            if (!busy && _sweep == SweepKind.None && _sweepMode == 0) _timer.Stop();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.None;
            g.Clear(BackColor);
            EnsureLayout();
            if (_layoutW < 40 || _layoutH < 40) return;

            // Subtle horizontal stratum rails separating the 4 silicon bands (4 rows per band)
            using (var railPen = new Pen(Color.FromArgb(0x20, 0x25, 0x24), 1f))
            {
                for (int b = 1; b < 4; b++)
                {
                    float prevBot = _slotRect[(b * 4 - 1) * Cols].Bottom;
                    float nextTop = _slotRect[(b * 4) * Cols].Top;
                    float ry = (float)Math.Round((prevBot + nextTop) * 0.5f);
                    g.DrawLine(railPen, 2f, ry, _layoutW - 3f, ry);
                }
            }

            using (var ramFill = new SolidBrush(Color.FromArgb(0x11, 0x13, 0x13)))
            using (var ramPen = new Pen(Color.FromArgb(0x1E, 0x22, 0x22), 1f))
            using (var vramIdle = new SolidBrush(Color.FromArgb(0x17, 0x2A, 0x23)))
            using (var vramHi = new SolidBrush(Color.FromArgb(34, Basalt.Mint)))
            using (var ssdBrush = new SolidBrush(Color.FromArgb(135, Basalt.Thermal)))
            {
                for (int slot = 0; slot < CellCount; slot++)
                {
                    int idx = _displayOrder[slot];
                    RectangleF r = _slotRect[slot];
                    byte t = _tier[idx];
                    float v = Math.Max(_heat[idx], _spark[idx] * 0.9f);

                    if (_sweepMode != 0 || _stoppedEmpty)
                    {
                        int sRow = slot / Cols;
                        int sCol = slot % Cols;
                        float coord = (sCol / (float)(Cols - 1)) * 0.80f + (sRow / (float)(Rows - 1)) * 0.20f;
                        if (_stoppedEmpty)
                        {
                            g.FillRectangle(ramFill, r);
                            g.DrawRectangle(ramPen, r.X, r.Y, r.Width - 1f, r.Height - 1f);
                            continue;
                        }
                        if (_sweepMode == 1) // Launch fill wave (L->R)
                        {
                            float d = Math.Abs(coord - _transSweepPos);
                            if (d <= 0.10f)
                            {
                                float str = 1f - d / 0.10f;
                                using (var fb = new SolidBrush(Basalt.MintHeatAt(0.32f + 0.65f * str)))
                                    g.FillRectangle(fb, r);
                                continue;
                            }
                            if (coord > _transSweepPos) // ahead of wave: empty
                            {
                                g.FillRectangle(ramFill, r);
                                g.DrawRectangle(ramPen, r.X, r.Y, r.Width - 1f, r.Height - 1f);
                                continue;
                            }
                            // behind wave: fall through to draw ONLY filled VRAM % (RAM stays hollow)
                            v = 0f;
                        }
                        else if (_sweepMode == 2) // Stop pass 1: Ember flash sweep (R->L)
                        {
                            float d = Math.Abs(coord - _transSweepPos);
                            if (d <= 0.11f)
                            {
                                float str = 1f - d / 0.11f;
                                Color c = t == 0 ? Basalt.HeatAt(0.36f + 0.60f * str) : Basalt.HeatAt(0.18f + 0.38f * str);
                                using (var fb = new SolidBrush(c))
                                    g.FillRectangle(fb, r);
                                continue;
                            }
                            if (coord > _transSweepPos && t == 0) // already flashed behind R->L crest, dim ember waiting to drain
                            {
                                using (var fb = new SolidBrush(Basalt.HeatAt(0.28f)))
                                    g.FillRectangle(fb, r);
                                continue;
                            }
                            v = 0f;
                        }
                        else if (_sweepMode == 3) // Stop pass 2: Drain sweep (L->R), empties EVERY block
                        {
                            float d = Math.Abs(coord - _transSweepPos);
                            if (d <= 0.09f)
                            {
                                float str = 1f - d / 0.09f;
                                using (var fb = new SolidBrush(Basalt.HeatAt(0.22f + 0.58f * str)))
                                    g.FillRectangle(fb, r);
                                continue;
                            }
                            if (coord < _transSweepPos) // behind drain crest: completely empty
                            {
                                g.FillRectangle(ramFill, r);
                                g.DrawRectangle(ramPen, r.X, r.Y, r.Width - 1f, r.Height - 1f);
                                continue;
                            }
                            if (t == 0) // still waiting to be emptied
                            {
                                using (var fb = new SolidBrush(Basalt.HeatAt(0.28f)))
                                    g.FillRectangle(fb, r);
                                continue;
                            }
                            g.FillRectangle(ramFill, r);
                            g.DrawRectangle(ramPen, r.X, r.Y, r.Width - 1f, r.Height - 1f);
                            continue;
                        }
                    }

                    if (v > 0.14f)
                    {
                        float pos = 0.22f + 0.62f * Math.Min(1f, _heat[idx] + _spark[idx] * 0.42f);
                        // VRAM GPU hit -> calm Strata Mint; CPU·RAM host fetch -> restrained Basalt Ember
                        Color col = t == 0 ? Basalt.MintHeatAt(pos) : Basalt.HeatAt(pos);
                        using (var fb = new SolidBrush(col))
                            g.FillRectangle(fb, r);
                        if (t == 0 && pos > 0.48f)
                            g.FillRectangle(vramHi, r.X, r.Y, r.Width, 1f);
                    }
                    else if (t == 0)
                    {
                        g.FillRectangle(vramIdle, r);
                        g.FillRectangle(vramHi, r.X, r.Y, r.Width, 1f);
                    }
                    else if (t == 3)
                    {
                        g.FillRectangle(ssdBrush, r);
                    }
                    else
                    {
                        g.FillRectangle(ramFill, r);
                        g.DrawRectangle(ramPen, r.X, r.Y, r.Width - 1f, r.Height - 1f);
                    }

                    // Dynamic migration ring (+1 promoted -> Mint, -1 evicted -> Ember)
                    float fl = _migrationFlash[idx];
                    if (fl > 0.06f)
                    {
                        using (var mp = new Pen(Color.FromArgb((int)(fl * 175f), Basalt.Mint), 1f))
                            g.DrawRectangle(mp, r.X - 0.5f, r.Y - 0.5f, r.Width + 0.5f, r.Height + 0.5f);
                    }
                    else if (fl < -0.06f)
                    {
                        using (var ep = new Pen(Color.FromArgb((int)(-fl * 165f), Basalt.Accent), 1f))
                            g.DrawRectangle(ep, r.X - 0.5f, r.Y - 0.5f, r.Width + 0.5f, r.Height + 0.5f);
                    }
                }
            }

            if (_hoverSlot >= 0 && _hoverSlot < CellCount)
            {
                RectangleF hr = _slotRect[_hoverSlot];
                using (var hp = new Pen(Color.FromArgb(215, Basalt.Fg), 1.2f))
                    g.DrawRectangle(hp, hr.X - 0.5f, hr.Y - 0.5f, hr.Width + 0.5f, hr.Height + 0.5f);
            }
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int found = -1;
            for (int slot = 0; slot < CellCount; slot++)
            {
                RectangleF r = _slotRect[slot];
                if (e.X >= r.X - 1f && e.X <= r.Right + 1f && e.Y >= r.Y - 1f && e.Y <= r.Bottom + 1f)
                {
                    found = slot;
                    break;
                }
            }
            if (found != _hoverSlot)
            {
                _hoverSlot = found;
                if (found >= 0)
                {
                    int idx = _displayOrder[found];
                    int row = idx / Cols;
                    string tierName = _tier[idx] == 0 ? "VRAM Resident (GPU hit)" : (_tier[idx] == 3 ? "SSD spill" : "CPU · RAM (Host fetch)");
                    int per = _expertTotal > 0 ? Math.Max(1, (int)Math.Round((double)_expertTotal / CellCount)) : 25;
                    int expStart = idx * per;
                    string text = string.Format("Stratum L{0:00}-L{1:00} · Block #{2}\n{3} · Experts {4}-{5}",
                        row * 2, row * 2 + 1, idx + 1, tierName, expStart, expStart + per - 1);
                    _tip.SetToolTip(this, text);
                }
                else
                {
                    _tip.SetToolTip(this, null);
                }
                Invalidate();
            }
        }

        protected override void OnMouseLeave(EventArgs e)
        {
            base.OnMouseLeave(e);
            if (_hoverSlot != -1) { _hoverSlot = -1; Invalidate(); }
        }
    }
}
