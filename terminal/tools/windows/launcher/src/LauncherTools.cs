using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace NoTensorStrataLauncher
{
    // Extracted from NoTensorStrataLauncher.cs: shared runtime/ui_catalog.json loader,
    // multi-engine resolution, model_profiles bridge, and Doctor/Migrate/Tune/Diagnostics runners.
    internal sealed partial class LauncherForm
    {
        private static Color ParseHexColor(string hex, Color fallback)
        {
            if (string.IsNullOrWhiteSpace(hex)) return fallback;
            string s = hex.Trim().TrimStart('#');
            if (s.Length != 6) return fallback;
            try
            {
                int r = Convert.ToInt32(s.Substring(0, 2), 16);
                int g = Convert.ToInt32(s.Substring(2, 2), 16);
                int b = Convert.ToInt32(s.Substring(4, 2), 16);
                return Color.FromArgb(r, g, b);
            }
            catch { return fallback; }
        }

        private string ResolveUiCatalogPath()
        {
            string[] cands = new[]
            {
                Path.Combine(_repoRoot, "runtime", "ui_catalog.json"),
                Path.Combine(_binDir, "assets", "ui_catalog.json")
            };
            foreach (string c in cands)
                if (File.Exists(c)) return c;
            return null;
        }

        private readonly Dictionary<string, Dictionary<string, object>> _catalogModels = new Dictionary<string, Dictionary<string, object>>(StringComparer.OrdinalIgnoreCase);

        private List<PresetCardItem> LoadCatalogCards()
        {
            var list = new List<PresetCardItem>();
            string path = ResolveUiCatalogPath();
            if (!string.IsNullOrEmpty(path))
            {
                try
                {
                    var ser = new JavaScriptSerializer();
                    var doc = ser.Deserialize<Dictionary<string, object>>(File.ReadAllText(path, Encoding.UTF8));
                    if (doc != null && doc.ContainsKey("models") && doc["models"] is IList)
                    {
                        foreach (object itemObj in (IList)doc["models"])
                        {
                            var m = itemObj as IDictionary;
                            if (m == null) continue;
                            string id = Convert.ToString(m["id"]);
                            var dict = new Dictionary<string, object>(StringComparer.OrdinalIgnoreCase);
                            foreach (DictionaryEntry de in m) dict[Convert.ToString(de.Key)] = de.Value;
                            _catalogModels[id] = dict;
                            list.Add(new PresetCardItem
                            {
                                Id = id,
                                Title = Convert.ToString(m["name"]),
                                Subtitle = Convert.ToString(m["vendor"]),
                                Meta = Convert.ToString(m["notes"]),
                                Speed = Convert.ToString(m["speed_hint"]),
                                Accent = ParseHexColor(Convert.ToString(m["accent"]), Theme.Ember),
                                Ready = File.Exists(ResolveEngineExe(id))
                            });
                        }
                    }
                }
                catch { }
            }
            if (list.Count == 0)
            {
                list.Add(new PresetCardItem { Id = "q40", Title = "Qwen4-35B-A3B", Subtitle = "Qwen", Meta = "GSQ3XXS · DFlash2 · nvfp4 KV", Speed = "2,131-2,602 PP · 103-127 dec", Accent = Theme.Ember, Ready = File.Exists(ResolveEngineExe("q40")) });
            }
            return list;
        }

        private string ResolveTheRockTablesDir()
        {
            string envTune = Environment.GetEnvironmentVariable("STRATA_ROCBLAS_TUNING");
            if (!string.IsNullOrWhiteSpace(envTune) && Directory.Exists(envTune.Trim()))
                return envTune.Trim();
            string tablesRoot = Path.Combine(_repoRoot, "therock", "tables");
            if (Directory.Exists(tablesRoot))
            {
                try
                {
                    string curTbl = Path.Combine(tablesRoot, "current");
                    if (Directory.Exists(curTbl) && Directory.GetFiles(curTbl, "*.txt").Length > 0)
                        return curTbl;
                    foreach (string sub in Directory.GetDirectories(tablesRoot))
                    {
                        if (Directory.GetFiles(sub, "*.txt").Length > 0) return sub;
                    }
                }
                catch { }
            }
            return _binDir;
        }

        private string ResolveEngineExe()
        {
            return ResolveEngineExe(_activeModelFamily);
        }

        private string ResolveEngineExe(string family)
        {
            string fam = string.IsNullOrWhiteSpace(family) ? "q40" : family.Trim().ToLowerInvariant();
            string[] cands;
            if (fam == "q38" || fam == "q38fn")
            {
                cands = new[]
                {
                    Path.Combine(_binDir, "strata-qwen38fn.exe"),
                    Path.Combine(_repoRoot, "terminal", "flash_next_windows_build", "strata-qwen38fn.exe"),
                    Path.Combine(_repoRoot, "terminal", "qwen38-flash-next", "strata-qwen38fn.exe")
                };
            }
            else if (fam == "glimmer15")
            {
                cands = new[]
                {
                    Path.Combine(_binDir, "strata-glimmer15.exe"),
                    Path.Combine(_repoRoot, "terminal", "glimmer_windows_build", "strata-glimmer15.exe"),
                    Path.Combine(_repoRoot, "terminal", "glimmer", "strata-glimmer15.exe")
                };
            }
            else if (fam == "nemochonk")
            {
                cands = new[]
                {
                    Path.Combine(_binDir, "strata-nemochonk.exe"),
                    Path.Combine(_repoRoot, "terminal", "nemochonk_windows_build", "strata-nemochonk.exe"),
                    Path.Combine(_repoRoot, "terminal", "nemochonk", "strata-nemochonk.exe")
                };
            }
            else if (fam == "inkling2mini")
            {
                cands = new[]
                {
                    Path.Combine(_binDir, "strata-inkling2mini.exe"),
                    Path.Combine(_repoRoot, "terminal", "flash_next_windows_build", "src", "inkling2mini", "strata-inkling2mini.exe"),
                    Path.Combine(_repoRoot, "terminal", "qwen38-flash-next", "src", "inkling2mini", "strata-inkling2mini.exe")
                };
            }
            else
            {
                cands = new[]
                {
                    Path.Combine(_binDir, "strata-qwen4.exe"),
                    Path.Combine(_repoRoot, "terminal", "qwen4_lite_windows_build", "strata-qwen4.exe"),
                    Path.Combine(_repoRoot, "terminal", "qwen4_lite", "strata-qwen4.exe"),
                    Path.Combine(_binDir, "strata.exe")
                };
            }
            foreach (string c in cands)
                if (File.Exists(c)) return c;
            return cands[0];
        }

        private Dictionary<string, object> QueryModelProfile(string family, string kv, string tablesDir, bool allowSpawn)
        {
            string fam = string.IsNullOrWhiteSpace(family) ? "q40" : family.Trim().ToLowerInvariant();
            string kvKey = string.IsNullOrWhiteSpace(kv) ? "" : kv.Trim().ToLowerInvariant();
            string py = (_tbPythonExe != null) ? _tbPythonExe.Text.Trim() : "";
            string cacheKey = fam + "|" + kvKey + "|" + (tablesDir ?? "") + "|" + py;
            Dictionary<string, object> cached;
            if (_profileCache.TryGetValue(cacheKey, out cached))
                return cached;
            if (!allowSpawn || string.IsNullOrEmpty(py) || !File.Exists(py))
                return null;
            try
            {
                string termDir = Path.Combine(_repoRoot, "terminal");
                string argStr = "-m strata_control.model_profiles --family \"" + fam + "\" --os windows";
                if (!string.IsNullOrEmpty(kvKey))
                    argStr += " --kv \"" + kvKey + "\"";
                if (!string.IsNullOrEmpty(tablesDir) && Directory.Exists(tablesDir))
                    argStr += " --tools-hip-dir \"" + tablesDir + "\"";
                var psi = new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = argStr,
                    WorkingDirectory = _repoRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                psi.EnvironmentVariables["PYTHONPATH"] = termDir;
                using (var proc = Process.Start(psi))
                {
                    if (proc == null) return null;
                    string stdout = proc.StandardOutput.ReadToEnd();
                    if (!proc.WaitForExit(4000)) { try { proc.Kill(); } catch { } return null; }
                    if (proc.ExitCode != 0 || string.IsNullOrWhiteSpace(stdout)) return null;
                    var ser = new JavaScriptSerializer();
                    var parsed = ser.Deserialize<Dictionary<string, object>>(stdout.Trim());
                    if (parsed != null) _profileCache[cacheKey] = parsed;
                    return parsed;
                }
            }
            catch
            {
                return null;
            }
        }

        private void SelectModelFamily(string modelId)
        {
            string fam = string.IsNullOrWhiteSpace(modelId) ? "q40" : modelId.Trim().ToLowerInvariant();
            _activeModelFamily = fam;
            _updatingPreset = true;
            try
            {
                if (fam == "q40" || fam == "q38")
                {
                    if (_cmbKv.Items.Contains("nvfp4")) _cmbKv.SelectedItem = "nvfp4";
                    _cmbMaxCtx.Text = "262144";
                    _cmbKvRes.Text = "32768";
                    _nudVramRes.Value = Math.Max(_nudVramRes.Minimum, Math.Min(_nudVramRes.Maximum, 2048));
                }
                else if (fam == "glimmer15")
                {
                    if (_cmbKv.Items.Contains("q4_0")) _cmbKv.SelectedItem = "q4_0";
                    _cmbMaxCtx.Text = "32768";
                    _nudVramRes.Value = Math.Max(_nudVramRes.Minimum, Math.Min(_nudVramRes.Maximum, 2048));
                }
                else if (fam == "nemochonk")
                {
                    if (_cmbKv.Items.Contains("q8_0")) _cmbKv.SelectedItem = "q8_0";
                    _cmbMaxCtx.Text = "131072";
                    _nudVramRes.Value = Math.Max(_nudVramRes.Minimum, Math.Min(_nudVramRes.Maximum, 2048));
                }
                else if (fam == "inkling2mini")
                {
                    if (_cmbKv.Items.Contains("fp16")) _cmbKv.SelectedItem = "fp16";
                    _cmbMaxCtx.Text = "32768";
                    _nudVramRes.Value = Math.Max(_nudVramRes.Minimum, Math.Min(_nudVramRes.Maximum, 2048));
                }
            }
            catch { }
            finally
            {
                _updatingPreset = false;
            }
            ApplyEngramUiState();
            UpdateCliPreview();
        }

        private string GetCatalogString(string family, string key, string fallback)
        {
            if (string.IsNullOrWhiteSpace(family)) return fallback;
            string fam = family.Trim().ToLowerInvariant();
            Dictionary<string, object> m;
            object val;
            if (_catalogModels.TryGetValue(fam, out m) && m.TryGetValue(key, out val) && val != null)
            {
                string s = Convert.ToString(val);
                if (!string.IsNullOrWhiteSpace(s)) return s;
            }
            return fallback;
        }

        private string[] GetCatalogPills(string family)
        {
            if (string.IsNullOrWhiteSpace(family))
                return new string[] { "pack\\dense.bin (Qwen)", "*.fq4.json (Glimmer)", "*.strata (NemoChonk)", "direct .gguf (Inkling)" };
            string fam = family.Trim().ToLowerInvariant();
            Dictionary<string, object> m;
            object val;
            if (_catalogModels.TryGetValue(fam, out m) && m.TryGetValue("pills", out val) && val is IList)
            {
                IList arr = (IList)val;
                if (arr.Count >= 4)
                    return new string[] { Convert.ToString(arr[0]), Convert.ToString(arr[1]), Convert.ToString(arr[2]), Convert.ToString(arr[3]) };
            }
            return new string[] { "pack\\dense.bin (Qwen)", "*.fq4.json (Glimmer)", "*.strata (NemoChonk)", "direct .gguf (Inkling)" };
        }

        private bool FamilyUsesEngram(string family)
        {
            if (string.IsNullOrWhiteSpace(family)) return false;
            string fam = family.Trim().ToLowerInvariant();
            Dictionary<string, object> m;
            object val;
            if (_catalogModels.TryGetValue(fam, out m) && m.TryGetValue("uses_engram", out val) && val != null)
            {
                try { return Convert.ToBoolean(val); } catch { }
            }
            return fam == "q40" || fam == "q38" || fam == "q38fn";
        }

        private static string DetectModelFamilyFromPath(string pathOrName)
        {
            if (string.IsNullOrWhiteSpace(pathOrName)) return "";
            string s = pathOrName.ToLowerInvariant();
            if (s.Contains("glimmer") || s.Contains(".fq4.json") || s.Contains(".fq4bin")) return "glimmer15";
            if (s.Contains("nemochonk") || s.Contains("ultra-trunk") || s.Contains("dmtp5") || s.Contains(".strata")) return "nemochonk";
            if (s.Contains("inkling") || s.Contains("ink-2-mini")) return "inkling2mini";
            if (s.Contains("qwen3.8") || s.Contains("qwen38") || s.Contains("flash-next") || s.Contains("q38fn") || s.Contains("q38")) return "q38";
            if (s.Contains("qwen4") || s.Contains("trunk40") || s.Contains("q40")) return "q40";
            return "";
        }

        private static bool IsDirectContainerFile(string path)
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return false;
            string low = path.ToLowerInvariant();
            return low.EndsWith(".fq4.json") || low.EndsWith(".strata") || DetectModelFamilyFromPath(low) == "inkling2mini" || (low.EndsWith(".gguf") && (low.Contains("glimmer") || low.Contains("nemochonk")));
        }

        private void ApplyEngramUiState()
        {
            bool hasFam = !string.IsNullOrWhiteSpace(_activeModelFamily);
            bool uses = FamilyUsesEngram(_activeModelFamily);
            if (_cbNoPle != null)
            {
                _cbNoPle.Enabled = uses;
                _cbNoPle.Text = uses ? "no PLE" : (hasFam ? "not used" : "auto");
                if (!uses && !_cbNoPle.Checked)
                {
                    bool prev = _updatingPreset;
                    _updatingPreset = true;
                    try { _cbNoPle.Checked = true; } finally { _updatingPreset = prev; }
                }
            }
            bool allowFile = uses && (_cbNoPle == null || !_cbNoPle.Checked);
            if (_coreRows != null && _coreRows.Length > 2 && _coreRows[2] != null)
            {
                _coreRows[2].Field.Enabled = allowFile;
                _coreRows[2].Browse.Enabled = allowFile;
                _coreRows[2].Label.ForeColor = uses ? MutedText : Theme.Faint;
                _coreRows[2].Label.Text = uses ? "PLE / Engram" : (hasFam ? "PLE (off)" : "PLE (auto)");
            }
            if (_cmbPleIo != null) _cmbPleIo.Enabled = allowFile;
        }

        private string ResolveModelsDirForTools()
        {
            string trunk = (_tbTrunk != null) ? _tbTrunk.Text.Trim() : "";
            if (!string.IsNullOrEmpty(trunk))
            {
                try
                {
                    string d = Path.GetDirectoryName(trunk);
                    if (!string.IsNullOrEmpty(d) && Directory.Exists(d))
                    {
                        var di = new DirectoryInfo(d);
                        if (string.Equals(di.Name, "strata", StringComparison.OrdinalIgnoreCase) && di.Parent != null && di.Parent.Parent != null)
                            return di.Parent.Parent.FullName;
                        if (di.Parent != null) return di.Parent.FullName;
                        return d;
                    }
                }
                catch { }
            }
            string envM = Environment.GetEnvironmentVariable("NOTENSOR_MODELS");
            if (!string.IsNullOrWhiteSpace(envM) && Directory.Exists(envM.Trim())) return envM.Trim();
            string defM = Path.Combine(_repoRoot, "models");
            return Directory.Exists(defM) ? defM : _repoRoot;
        }

        private void RunPythonToolAsync(string label, string moduleArgs, Action<int, string> onDone)
        {
            AutoDetectPython();
            string py = (_tbPythonExe != null) ? _tbPythonExe.Text.Trim() : "";
            if (string.IsNullOrEmpty(py) || !File.Exists(py))
            {
                AlertUser("Python 3.10+ not found. Select Python in Setup first.", label, MessageBoxIcon.Warning);
                return;
            }
            AppendLog("[" + label + "] python " + moduleArgs);
            SetStatus("Running " + label + "...", Color.Gold);
            string termDir = Path.Combine(_repoRoot, "terminal");
            Task.Run(delegate
            {
                var sb = new StringBuilder();
                int rc = -1;
                try
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = py,
                        Arguments = moduleArgs,
                        WorkingDirectory = _repoRoot,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true
                    };
                    psi.EnvironmentVariables["PYTHONPATH"] = termDir;
                    psi.EnvironmentVariables["NOTENSOR_STATE_DIR"] = _stateDir;
                    using (var proc = Process.Start(psi))
                    {
                        if (proc != null)
                        {
                            string so = proc.StandardOutput.ReadToEnd();
                            string se = proc.StandardError.ReadToEnd();
                            proc.WaitForExit(60000);
                            rc = proc.HasExited ? proc.ExitCode : -1;
                            if (!string.IsNullOrEmpty(so)) sb.AppendLine(so.TrimEnd());
                            if (!string.IsNullOrEmpty(se)) sb.AppendLine(se.TrimEnd());
                        }
                    }
                }
                catch (Exception ex)
                {
                    sb.AppendLine("[error] " + ex.Message);
                }
                string output = sb.ToString().Trim();
                BeginInvoke(new Action(delegate
                {
                    if (!string.IsNullOrEmpty(output))
                    {
                        foreach (string line in output.Split(new[] { "\r\n", "\n" }, StringSplitOptions.None))
                            AppendLog("[" + label + "] " + line);
                    }
                    AppendLog("[" + label + "] exit=" + rc);
                    SetStatus(label + (rc == 0 ? " OK" : " finished (exit " + rc + ")"), rc == 0 ? Theme.Mint : Color.FromArgb(245, 196, 81));
                    if (onDone != null) onDone(rc, output);
                }));
            });
        }

        private void RunDoctorAsync()
        {
            string mdir = ResolveModelsDirForTools();
            string args = "-m strata_control.doctor_cli --models \"" + mdir + "\" --model \"" + _activeModelFamily + "\" --repo-root \"" + _repoRoot + "\" --windows-scheduler";
            RunPythonToolAsync("doctor", args, null);
        }

        private void RunMigrateCheckAsync()
        {
            string args = "-m strata_control.config_migrate --check --state-dir \"" + _stateDir + "\"";
            RunPythonToolAsync("migrate", args, delegate(int rc, string output)
            {
                if (rc == 1)
                {
                    var ans = MessageBox.Show(this,
                        "Pending config migrations were found in:\n" + _stateDir + "\n\nApply migrations with timestamped .bak backups now?",
                        "Config Migration",
                        MessageBoxButtons.YesNo,
                        MessageBoxIcon.Question);
                    if (ans == DialogResult.Yes)
                    {
                        RunPythonToolAsync("migrate-apply", "-m strata_control.config_migrate --apply --state-dir \"" + _stateDir + "\"", null);
                    }
                }
            });
        }

        private void ShowProfileEnvDialog()
        {
            AutoDetectPython();
            string tbl = ResolveTheRockTablesDir();
            var doc = QueryModelProfile(_activeModelFamily, _cmbKv.Text, tbl, true);
            if (doc == null)
            {
                AlertUser("Could not query strata_control.model_profiles (check Python path).", "Profile Env", MessageBoxIcon.Warning);
                return;
            }
            var ser = new JavaScriptSerializer();
            string raw = ser.Serialize(doc);
            string formatted = raw.Replace(",", ",\r\n  ").Replace("{\"env\":{", "\r\n  \"env\":{\r\n  ");
            AppendLog("[profile:" + _activeModelFamily + "] " + raw);
            MessageBox.Show(this, formatted.Length > 3500 ? formatted.Substring(0, 3500) + "\r\n...(full JSON in log)" : formatted,
                "Resolved model_profiles Env (" + _activeModelFamily + ")",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }

        private void RunTunePlanAsync()
        {
            string mode = (_activeModelFamily == "q40") ? "qwen4" : ((_activeModelFamily == "q38") ? "qwen38fn" : _activeModelFamily);
            string cacheDir = Path.Combine(_stateDir, "autotune");
            string args = "-m strata_control.autotune_flags --plan --mode \"" + mode + "\" --cache-dir \"" + cacheDir + "\"";
            RunPythonToolAsync("tune-plan", args, null);
        }

        private void RunDiagnosticsBundleAsync()
        {
            string logDir = Path.Combine(_stateDir, "logs");
            Directory.CreateDirectory(logDir);
            string ts = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss");
            string outPath = Path.Combine(logDir, "strata-diagnostics-" + ts + ".json");
            string serveLog = Path.Combine(logDir, "strata_launcher.log");
            string mdir = ResolveModelsDirForTools();
            string args = "-m strata_control.diagnostics_bundle --models \"" + mdir + "\" --model \"" + _activeModelFamily + "\" --repo-root \"" + _repoRoot + "\" --out \"" + outPath + "\"";
            if (File.Exists(serveLog)) args += " --serve-log \"" + serveLog + "\"";
            RunPythonToolAsync("diagnostics", args, delegate(int rc, string output)
            {
                if (rc == 0 && File.Exists(outPath))
                    MessageBox.Show(this, "Diagnostics bundle saved to:\n" + outPath, "Diagnostics Bundle", MessageBoxButtons.OK, MessageBoxIcon.Information);
            });
        }

    }
}
