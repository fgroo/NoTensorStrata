using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Text;
using System.IO;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Loads the OFL faces (Onest UI, JetBrains Mono log, Doto ExtraBold readout) once, from a
    // fonts\ folder beside the exe. Everything is CPU-rasterised; the collection holds no VRAM.
    // Sizes are in pixels (96-dpi logical px) so layout constants and font sizes share one unit.
    // Source: references/BigMoeOnEdge/ui/public/fonts (OFL — licenses copied alongside).
    internal static class Fonts
    {
        private static PrivateFontCollection _collection;
        private static bool _loaded;

        private static FontFamily _uiRegular, _uiSemiBold, _uiBold;
        private static FontFamily _mono;
        private static FontFamily _readout;
        private static readonly Dictionary<string, Font> _cache = new Dictionary<string, Font>();

        public static void EnsureLoaded()
        {
            if (_loaded) return;
            _loaded = true;
            _collection = new PrivateFontCollection();
            string uiFont = (Environment.GetEnvironmentVariable("NOTENSOR_UI_FONT") ?? "onest").Trim().ToLowerInvariant();
            if (uiFont == "manjari")
            {
                AddFamily("Manjari-Regular.ttf", ref _uiRegular);
                AddFamily("Manjari-Bold.ttf", ref _uiSemiBold);
                AddFamily("Manjari-Bold.ttf", ref _uiBold);
            }
            if (_uiRegular == null) AddFamily("Onest-Regular.ttf", ref _uiRegular);
            if (_uiSemiBold == null) AddFamily("Onest-SemiBold.ttf", ref _uiSemiBold);
            if (_uiBold == null) AddFamily("Onest-Bold.ttf", ref _uiBold);
            AddFamily("JetBrainsMono-Regular.ttf", ref _mono);
            AddFamily("Doto-ExtraBold.ttf", ref _readout);
        }

        private static void AddFamily(string file, ref FontFamily target)
        {
            try
            {
                string path = Path.Combine(FontsDir(), file);
                if (!File.Exists(path)) return;
                _collection.AddFontFile(path);
                target = _collection.Families[_collection.Families.Length - 1];
            }
            catch { }
        }

        private static string FontsDir()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            return Path.Combine(exeDir, "fonts");
        }

        private static FontFamily Fallback()
        {
            return (FontFamily)FontFamily.GenericSansSerif;
        }

        // Public accessors — fall back to a safe system family when a TTF is missing.
        public static FontFamily UiRegular { get { EnsureLoaded(); return _uiRegular ?? Fallback(); } }
        public static FontFamily UiSemiBold { get { EnsureLoaded(); return _uiSemiBold ?? _uiRegular ?? Fallback(); } }
        public static FontFamily UiBold { get { EnsureLoaded(); return _uiBold ?? _uiSemiBold ?? Fallback(); } }
        public static FontFamily Mono { get { EnsureLoaded(); return _mono ?? Fallback(); } }
        public static FontFamily Readout { get { EnsureLoaded(); return _readout ?? Mono; } }

        private static Font Get(FontFamily family, float px, FontStyle style)
        {
            string key = family.Name + "|" + px.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture) + "|" + (int)style;
            Font f;
            if (_cache.TryGetValue(key, out f)) return f;
            f = new Font(family, px, style, GraphicsUnit.Pixel);
            _cache[key] = f;
            return f;
        }

        public static Font UI(float size, FontStyle style) { return Get(UiRegular, size, style); }
        public static Font UISemi(float size) { return Get(UiSemiBold, size, FontStyle.Regular); }
        public static Font UIBold(float size) { return Get(UiBold, size, FontStyle.Bold); }
        public static Font MonoFont(float size) { return Get(Mono, size, FontStyle.Regular); }
        public static Font ReadoutFont(float size) { return Get(Readout, size, FontStyle.Bold); }
    }
}
