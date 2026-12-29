using System.Drawing;

namespace NoTensorStrataLauncher
{
    // Unified Strata x Basalt palette (dark) as C# 5 constants:
    //   Obsidian/charcoal surfaces (#0A0B0B / #111313)
    //   Basalt Ember (#EB6B34) for active nav/tabs, primary CTAs, generated bars, host fetches
    //   Strata Mint (#35D494) for live decode telemetry, ready/verified states, GPU hits & VRAM bars
    //   Strata Thermal Amber (#E6B34B) for GPU temperature and pending checklist warnings
    internal static class Theme
    {
        // Surfaces
        public static readonly Color Bg = Color.FromArgb(0x0a, 0x0b, 0x0b);
        public static readonly Color Surface = Color.FromArgb(0x11, 0x13, 0x13);
        public static readonly Color Surface2 = Color.FromArgb(0x18, 0x1b, 0x1b);
        public static readonly Color Surface3 = Color.FromArgb(0x22, 0x26, 0x26);
        public static readonly Color Hover = Color.FromArgb(0x1f, 0x23, 0x23);
        public static readonly Color Line = Color.FromArgb(0x34, 0x39, 0x39);
        public static readonly Color LineSoft = Color.FromArgb(0x26, 0x2a, 0x2a);
        public static readonly Color LineStrong = Color.FromArgb(0x74, 0x7c, 0x79);

        // Text
        public static readonly Color Text = Color.FromArgb(0xf0, 0xf1, 0xed);
        public static readonly Color Ps1Gray = Color.FromArgb(0xc0, 0xc2, 0xc4);
        public static readonly Color Muted = Color.FromArgb(0x9d, 0xa3, 0xa0);
        public static readonly Color Faint = Color.FromArgb(0x67, 0x6e, 0x6b);

        // Accent (Basalt Ember + neutral accent text)
        public static readonly Color Accent = Color.FromArgb(0xf0, 0xf1, 0xed);
        public static readonly Color AccentFill = Color.FromArgb(0xf0, 0xf1, 0xed);
        public static readonly Color AccentFillHover = Color.White;
        public static readonly Color OnAccent = Color.FromArgb(0x0a, 0x0b, 0x0b);
        public static readonly Color AccentTint = Color.FromArgb(0x22, 0x26, 0x26);

        // Signature Strata x Basalt accents
        public static readonly Color Ember = Color.FromArgb(0xeb, 0x6b, 0x34);
        public static readonly Color EmberBright = Color.FromArgb(0xff, 0x86, 0x52);
        public static readonly Color EmberTint = Color.FromArgb(0x24, 0x15, 0x0f);
        public static readonly Color Mint = Color.FromArgb(0x35, 0xd4, 0x94);
        public static readonly Color MintTint = Color.FromArgb(0x0e, 0x24, 0x1c);

        // Status
        public static readonly Color Ok = Mint;
        public static readonly Color OkTint = MintTint;
        public static readonly Color Warn = Color.FromArgb(0xe6, 0xb3, 0x4b);
        public static readonly Color WarnTint = Color.FromArgb(0x29, 0x20, 0x10);
        public static readonly Color Err = Color.FromArgb(0xf1, 0x78, 0x73);
        public static readonly Color ErrTint = Color.FromArgb(0x2c, 0x15, 0x17);

        // Series / flow colours (the graph wires & live compute)
        public static readonly Color Storage = Color.FromArgb(0x5b, 0x8b, 0xff); // blue
        public static readonly Color Memory = Color.FromArgb(0x3f, 0xd0, 0xe6);  // cyan (KV cache)
        public static readonly Color Compute = Mint;                              // Strata emerald live compute
        public static readonly Color Casing = Color.FromArgb(0x05, 0x05, 0x05);  // dark wire casing
        public static readonly Color Copper = Color.FromArgb(0xb8, 0x74, 0x3c);  // laptop board line art

        // Log console
        public static readonly Color LogBg = Color.FromArgb(0x07, 0x08, 0x08);
        public static readonly Color LogText = Color.FromArgb(0xd7, 0xe0, 0xea);
        public static readonly Color LogLevelInfo = Color.FromArgb(0x9d, 0xa3, 0xa0);
        public static readonly Color LogLevelOk = Ok;
        public static readonly Color LogLevelWarn = Warn;
        public static readonly Color LogLevelErr = Err;

        // Scale helpers (px)
        public static int S1 { get { return 4; } }
        public static int S2 { get { return 8; } }
        public static int S3 { get { return 12; } }
        public static int S4 { get { return 16; } }
        public static int S5 { get { return 24; } }
        public static int S6 { get { return 32; } }
        public static int Radius = 5;

        // Font sizes (px)
        public static float FsXs = 10f;
        public static float FsSm = 11f;
        public static float FsMd = 12f;
        public static float FsBody = 13f;
        public static float FsMd2 = 14f;
        public static float FsLg = 15f;
        public static float FsXl = 18f;
        public static float Fs2xl = 24f;
        public static float Fs3xl = 28f;
    }
}
