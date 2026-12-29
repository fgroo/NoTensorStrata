# Windows Launcher Maintainer Guide (`terminal/tools/windows/launcher/`)

Developer and maintainer reference for **`bin\NoTensorStrataLauncher.exe`** (branded **`NoTensorStrata`**, PS1-gray wordmark `#C0C2C4`), the native Windows WinForms GUI launcher for AMD RDNA1/2 with hermetic TheRock.

Adapted with MIT permission from [Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork) (`main @ a7eb9b7cc`). See `fgroo/NoTensorStrata` issue #1.

For NoTensorStrata Windows setup, see [`../README.md`](../README.md) and `setup.cmd`.

> **Build status note:** `csc.exe` compilation and `--smoke-ui` / `--screenshot` checks require Windows (.NET Framework 4.x) and have not been executed on Linux.

---

## 1. Building

The launcher compiles directly with the stock **.NET Framework 4.x** C# compiler (`%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`). No Visual Studio, MSBuild, SDK install, or NuGet packages are required.

```bat
tools\win_launcher\build_launcher.bat
```

What `build_launcher.bat` does:
1. Creates `bin\`, `bin\fonts\`, and `bin\assets\` if missing.
2. Copies `tools\win_launcher\fonts\*.ttf` into `bin\fonts\` and `tools\win_launcher\assets\*.*` into `bin\assets\`.
3. Passes `/win32icon:"assets\notensorstrata.ico"` when present.
4. Compiles `NoTensorStrataLauncher.cs` and every listed file in `src\*.cs` with:
   - `/optimize+ /codepage:65001 /target:winexe`
   - References: `System.dll`, `System.Drawing.dll`, `System.Windows.Forms.dll`, `System.Web.Extensions.dll`
   - Output: `bin\NoTensorStrataLauncher.exe`

**Standard:** Keep builds at **0 warnings, 0 errors**. Whenever you add or remove a `.cs` file under `src\`, update the file list in `build_launcher.bat`.

---

## 2. File Map

| Path | Responsibility |
|---|---|
| `build_launcher.bat` | Stock `csc.exe` build script; copies fonts and assets into `bin\` |
| `NoTensorStrataLauncher.cs` | `Program.Main` CLI parser, `LauncherForm` shell, Setup screen, process lifecycle, graceful `CTRL_BREAK_EVENT` shutdown, `/metrics` polling, JSON state/config I/O, presets, Python/`.venv` auto-check, `Prepare GGUF`, rocBLAS probe |
| `src\Theme.cs` | Shared `Theme` dark palette (obsidian `#0A0B0B` / `#111313`, Basalt Ember `#EB6B34`, Strata Mint `#35D494`, Thermal Amber `#E6B34B`), spacing, and font-size constants |
| `src\Fonts.cs` | Runtime `PrivateFontCollection` loader for `bin\fonts\*.ttf` (`Onest`, `JetBrains Mono`, `Doto`) with cached pixel-sized `Font` accessors |
| `src\Ui.cs` | Custom GDI+ control library (`Ink`, `InkCard`, `InkStack`, `NavTabs`, `HeaderBar`, `StatusPill`, `InkButton`, `InkToggle`, `InkSegment`, `InkChip`, `FieldBox`, `InkCombo`, `ItemList`, `InkSpin`) plus shared logo rendering (`Ink.DrawLogoMark`, `Ink.MakeAppIcon`) |
| `src\GettingStartedScreen.cs` | Screen 0 onboarding workflow state, actions, and layout |
| `src\GettingStartedScreenPaint.cs` | Custom GDI+ painting and onboarding copy for Getting Started |
| `src\WizardPaint.cs` | Shared wizard painting helpers and tracked-text measurement (`WizardModelInfo`, `WizardSnapshot`, `WizardPaint`) |
| `src\ModelCard.cs` | Setup screen model-profile selector card (`ModelCard`, `CardState`) and 5 pre-flight status pills |
| `src\GuideCard.cs` | Setup screen compact checklist banner (`SetupNudge`) |
| `src\HardwareArt.cs` | Vector board-map artwork, signal buses, DIMMs/SO-DIMMs, GPU/CPU chips, and `DrawBlueprintStage` background grid used by `MachineGraph` on Setup |
| `src\MachineGraph.cs` | Setup screen hardware topology diagram (`MachineGraph`, `DeviceClass`: `Auto` / `Desktop` / `Laptop`) |
| `src\LogPanel.cs` | Bounded 5,000-line colored log viewer (`LogPanel`) wrapping a native Win32 `RichTextBox` |
| `src\LargePages.cs` | Windows `SeLockMemoryPrivilege` / 2 MiB Large Pages probe (`LargePagesProbe`) |
| `src\LaunchedScreen.cs` | Screen 2 dashboard (`LaunchedScreen`): 3 hero cards (`DECODE`, `PREFILL`, `EXPERTS · STRATA DIE-MAP`), action bar (`Bench`, `Share`, `Setup`, `Stop`, `↗ Open Chat`), bottom tabs (`Requests`, `Hardware`, `Logs`, `Params`), and `ConsoleTickerBar` |
| `src\ConsoleWidgets.cs` | Telemetry models (`ConsoleRequestRow`, `ConsoleTelemetrySnapshot`), `ConsoleAreaChart`, `ConsoleBarChart`, `ConsoleTabBar`, and `ConsoleBtn` (including `MintAccent` + vector `ShareIcon`) |
| `src\ConsoleHardwarePane.cs` | Launched screen `Hardware` tab (GPU/CPU/RAM/disk live gauges, history, engine metadata) |
| `src\ExpertHexMap.cs` | `Basalt` palette ramps (`HeatAt`, `MintHeatAt`) and the 16×36 (576-tile) `ExpertHexMap` residency grid, hover tooltip, shift pulse, and launch/stop sweep animations |
| `src\ShareCardAndBench.cs` | `BenchDialog` built-in benchmark runner, `ShareCardDialog`, and `1200×630` procedural `ShareCardRenderer` (Session Peak, Bench Editorial, and 6-edition Collector Silicon Die Spec Card) |
| `src\PresetsScreen.cs` | Games-launcher model library & presets page with GDI+ mascot art for all 5 models (`q40` Ember-hoodie Capybara, `q38` Mint-varsity + glasses Capybara, `glimmer15` Muse Jolly plush, `nemochonk` Mistral sunset cat, `ink` Thinking Machines CEO portrait) matching `assets\mascots\*.svg` |
| `assets\notensorstrata-logo.png` | Standalone `512×512` 4-band logo mark |
| `assets\notensorstrata.ico` | Multi-size PNG-in-ICO app icon (`16–256 px`) embedded via `/win32icon` |
| `fonts\*.ttf` & `fonts\OFL-*.txt` | Bundled SIL OFL fonts (`Onest`, `JetBrains Mono`, `Doto`) and license texts |

---

## 3. Screens & Navigation

`LauncherForm` manages three screens via `ShowScreen(int screen)`:

- **`0` — Getting Started:** One-time setup checklist (model prep, Python, rocBLAS tuning, Large Pages).
- **`1` — Setup:** Mode presets (`Fast`, `Strict`, `Custom`), model profile switcher, core/optional paths, KV/kernel toggles, `MachineGraph` hardware board diagram, and live CLI preview/console.
- **`2` — Launched:** Single Console dashboard (the former shelved `Blueprint` theme and `--launched-theme` flag have been removed). Top hero cards show live decode, prefill, and `ExpertHexMap` residency; action strip hosts `Bench`, `Share`, `Setup`, `Stop`, and `↗ Open Chat`; bottom tabs show `Requests`, `Hardware`, `Logs`, and `Params`.

`HardwareArt.DrawBlueprintStage` and `MachineGraph` are still actively used on the **Setup** screen — do not delete them thinking they belonged only to the removed Blueprint theme.

---

## 4. CLI Flags (Smoke Testing & Screenshots)

`Program.Main` supports these switches for headless checks and UI verification:

| Flag | Argument | Purpose |
|---|---|---|
| `--smoke-ui` | *(none)* | Initializes the form without saving state, exercises presets, and exits cleanly |
| `--screen` | `wizard` / `setup` / `launched` | Opens directly on a specific screen |
| `--launched-tab` | `0`–`3` or `requests` / `hardware` / `logs` / `params` | Selects a tab on the Launched screen |
| `--hex-active` | *(none)* | Seeds active preview glow/traffic on `ExpertHexMap` and Requests preview |
| `--setup-tab` | `int` | Selects a tab on the Setup screen |
| `--expand-optional` | *(none)* | Expands the optional model paths drawer on Setup |
| `--wizard-folder` | `<path>` | Pre-fills the Getting Started model folder |
| `--wizard-step` | `int` | Jumps to a specific Getting Started step |
| `--device` | `laptop` / `desktop` | Forces `MachineGraph` form factor |
| `--test-config` | `<path>` | Loads a config file without modifying `launcher_state.json` |
| `--screenshot` | `<path.png>` | Captures the window to a PNG and exits (disables `SaveState()`) |

Because `NoTensorStrataLauncher.exe` uses `/target:winexe`, PowerShell returns immediately unless you wait explicitly:

```powershell
$p = Start-Process -FilePath "bin\NoTensorStrataLauncher.exe" `
  -ArgumentList @("--smoke-ui","--screen","launched","--hex-active","--screenshot","launched.png") `
  -Wait -PassThru
$p.ExitCode
```

> **Note:** `DrawToBitmap` does not capture native Win32 child windows, so `LogPanel`'s inner `RichTextBox` renders blank in `--screenshot` output even when log lines are present.

---

## 5. Branding, Design System & Assets

- **Brand name:** Always render **`NoTensorStrata`** in CamelCase in classic PS1 gray (`#C0C2C4` on dark) with subtitle **`RDNA1/2 · hermetic TheRock`** (no `(fork)` label). Share cards link **`fgroo/NoTensorStrata`**. Keep engine flags, `STRATA_*` env vars, executable names, and architectural references to *strata* unchanged.
- **Logo mark:** Drawn programmatically from one shared helper, **`Ink.DrawLogoMark(Graphics g, float ox, float oy, float size)`** in `src\Ui.cs`. It drives the header bar, `Ink.MakeAppIcon()` (`64×64` runtime window icon), and all three Share Card styles. Keep `assets\notensorstrata-logo.png` and `assets\notensorstrata.ico` in sync if the mark changes.
- **Palette:** Edit `Theme` (`src\Theme.cs`) and `Basalt` (`src\ExpertHexMap.cs`) together with `ShareCardRenderer`'s `Pal*` constants (`src\ShareCardAndBench.cs`) so the UI and exported cards stay cohesive.
- **Share Card background override:** If a user drops `bin\assets\share-bg.png` or `bin\assets\share-bg.jpg` beside the exe, `ShareCardRenderer` uses it in place of the procedural terrain background on the Editorial / Best cards.
- **Share Card modes (`1200×630` PNG):**
  1. **Best This Session** (`SESSION PEAK` pill, `New Seed` button)
  2. **Bench · Editorial** (`BENCHMARK` pill, `Switch Style` button)
  3. **Bench · Collector Silicon Die Spec Card** (6 `DiePose` editions: `die_lock`, `fault_crest`, `zero_spill`, `bus_surge`, `prefill_burst`, `strata_sync`; 240-cell 4-stratum die core)
  - Default save filename: `notensorstrata-<model>[-<pose>].png`.
- **Credits:** Retain attribution for `Niko1221/Strata`, `Basalt` (UI reference), `Caldera` (UI/card reference), and the OFL fonts (`Onest`, `JetBrains Mono`, `Doto`) in the root/release `README.md`.

---

## 6. Runtime State & Presets

### Files Created Under `NOTENSOR_STATE_DIR` (default `%USERPROFILE%\.notensor`)
- **`%NOTENSOR_STATE_DIR%\launcher_state.json`** — persisted UI state (`python`, `fields`, `cfg`, `models`, `current_model`, `device_class`, `guide_open`, `wizard_done`, `wizard_step`). Written in `SaveState()`, skipped during `--smoke-ui`, `--test-config`, `--screenshot`, and launched preview mode.
- **`%NOTENSOR_STATE_DIR%\active_launch_config.json`** — active flat runtime serve config (with `model_family` and `model_profiles`-derived `env`) written on Start.
- **`%NOTENSOR_STATE_DIR%\profiles\<model>.learned.bin`** — learned adaptive expert heat saved by `--expert-profile-save`.
- **`bin\active_launch_config.json`** — generated engine config passed to `terminal\serve\server.py` on launch.
- **`bin\logs\`** — runtime logs, learned expert profiles (`*.learned.bin`), and saved benchmark reports.

> **Never commit or package** `launcher_state.json`, `active_launch_config.json`, `bin\logs\`, `terminal\.venv\`, `__pycache__\`, or `*.pyc` into Git or public release zips.

### Presets (`ApplyPresetFast` / `ApplyPresetStrict`)
Both presets currently share the verified WDDM RDNA2 baseline:
- `--kv nvfp4`, `Max Ctx = 262144`, `KV VRAM Cells = 20480`
- `VRAM Res MiB = 1024`, `Conv Cache = 2048`, `Arena Pin = 11 GiB`, `RAM Keep = 4 GiB`, `Parallel = 1`
- `EXPDEC = on`, `EXPDEC_DOWN = on`, `LayerMajor = on`, `R = 1`, `DR = 4`, `MINB = 4`
- `SH_STREAM=0` (on), `--deterministic` (off)

`Fast` additionally enables `Experimental RDNA2`, `PREFILL_MMQ`, `DENSE_I8`, and `Proven Flags`; `Strict` turns those four off.

---

## 7. Known Gotchas

- **C# 5 language ceiling:** Stock .NET Framework 4.x `csc.exe` does not support C# 6+ features (`$""` string interpolation, `?.`, `nameof`, expression-bodied members, auto-property initializers, tuples). Use `string.Format`, explicit null checks, and getter properties.
- **UTF-8 source encoding:** Keep `/codepage:65001` in `build_launcher.bat` so Unicode UI glyphs (`—`, `·`, `⇄`, `↗`, `×`) don't mojibake under Windows legacy codepages.
- **Never dispose cached fonts:** `Fonts.UI(...)`, `Fonts.UISemi(...)`, `Fonts.UIBold(...)`, `Fonts.MonoFont(...)`, and `Fonts.ReadoutFont(...)` return shared cached `Font` instances. Wrapping one in `using (...)` crashes later repaints with `ArgumentException: Parameter is not valid`.
- **`JavaScriptSerializer` quirks:** Use the `JsonList()` helper when reading JSON arrays rather than assuming a concrete `ArrayList` type.
- **2-pass Stop wipe timing:** `StopServerInternal()` triggers `_launched.TriggerStopSweep()` immediately on click (before waiting for `strata.exe` to exit), and `FinishStopUi()` holds the `Launched` screen with an `80ms` WinForms timer until `IsStopSweepActive` turns `false` (+ `320ms` beat on the empty grid, capped at `2600ms`) before returning to Setup. Do not call `ShowScreen(1)` directly before the sweep finishes, or `ExpertHexMap.OnAnimTick` stops its timer because `!Visible`.
- **`ExpertHexMap` visual restraint:** Idle VRAM tiles use calm `#172A23`, stratum band gap is `8px`, and live migration wireframe rings are suppressed when `diffs > 24` so initial residency jumps don't flash across the whole grid.
- **`DrawKv` right-edge alignment:** Short values (`0`, `1`) in `ConsoleRequestsPane.DrawKv` are right-anchored from `x + w - 4 - valDrawW` so they never clip off the right edge.

---

## 8. Release Packaging Checklist (Launcher Changes)

1. Run `tools\win_launcher\build_launcher.bat` and confirm **0 warnings, 0 errors**.
2. Run smoke checks (`--smoke-ui --screen setup`, `--screen launched --hex-active`, `--screen launched --launched-tab logs`) with `Start-Process -Wait -PassThru` and inspect screenshots.
3. Copy `bin\NoTensorStrataLauncher.exe`, `bin\assets\*` (excluding any local reference images), and `bin\fonts\*` into the staged release folder's `bin\`.
4. Update `sha256["NoTensorStrataLauncher.exe"]` in the release folder's `bin\BUILD.json`.
5. When rebuilding the release `.zip`, exclude `bin\launcher_state.json`, `bin\active_launch_config.json`, `bin\logs\`, `logs\`, `terminal\.venv\`, `__pycache__\`, `*.pyc`, and personal reference images — and scan the zip contents for personal paths before uploading.
6. Regenerate `SHA256SUMS.txt` after re-zipping.
