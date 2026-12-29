using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;

namespace NoTensorStrataLauncher
{
    // Thin C# adapter delegating folder/GGUF-header inspection and v2/v1 serve-config parsing
    // to the single shared Python UI bridge (`python -m strata_control.ui_bridge`).
    // Never duplicates GGUF header parsing or serve_config_schema logic inside WinForms.
    internal sealed partial class LauncherForm
    {
        private readonly Dictionary<string, Dictionary<string, object>> _inspectCache =
            new Dictionary<string, Dictionary<string, object>>(StringComparer.OrdinalIgnoreCase);

        private Dictionary<string, object> RunUiBridge(string args)
        {
            string py = (_tbPythonExe != null) ? _tbPythonExe.Text.Trim() : "";
            if (string.IsNullOrEmpty(py) || !File.Exists(py)) return null;
            try
            {
                string termDir = Path.Combine(_repoRoot, "terminal");
                var psi = new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = "-m strata_control.ui_bridge " + args,
                    WorkingDirectory = _repoRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                psi.EnvironmentVariables["PYTHONPATH"] = termDir;
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                using (var proc = Process.Start(psi))
                {
                    if (proc == null) return null;
                    string stdout = proc.StandardOutput.ReadToEnd();
                    if (!proc.WaitForExit(8000)) { try { proc.Kill(); } catch { } return null; }
                    if (proc.ExitCode != 0 || string.IsNullOrWhiteSpace(stdout)) return null;
                    var ser = new JavaScriptSerializer();
                    return ser.Deserialize<Dictionary<string, object>>(stdout.Trim());
                }
            }
            catch
            {
                return null;
            }
        }

        private Dictionary<string, object> BridgeInspectFolder(string dir)
        {
            string key = (dir ?? "").Trim().TrimEnd('\\', '/');
            if (key.Length == 0) return null;
            Dictionary<string, object> cached;
            if (_inspectCache.TryGetValue(key, out cached)) return cached;
            Dictionary<string, object> res = RunUiBridge("inspect-folder --path \"" + key.Replace("\"", "") + "\"");
            if (res != null) _inspectCache[key] = res;
            return res;
        }

        private Dictionary<string, object> BridgeParseConfig(string filePath)
        {
            string clean = (filePath ?? "").Trim();
            if (clean.Length == 0 || !File.Exists(clean)) return null;
            return RunUiBridge("parse-config --path \"" + clean.Replace("\"", "") + "\"");
        }

        private Dictionary<string, object> BridgeInspectTuning(string family, string tablesDir)
        {
            string fam = (family ?? "").Trim().Replace("\"", "");
            string tbl = (tablesDir ?? "").Trim().Replace("\"", "");
            string args = "inspect-tuning";
            if (fam.Length > 0) args += " --family \"" + fam + "\"";
            if (tbl.Length > 0) args += " --tables-dir \"" + tbl + "\"";
            return RunUiBridge(args);
        }

        private static string[] DictStrArr(Dictionary<string, object> d, string key)
        {
            object v;
            if (d != null && d.TryGetValue(key, out v) && v is IList)
            {
                IList arr = (IList)v;
                var list = new List<string>(arr.Count);
                foreach (object item in arr)
                    list.Add(item == null ? "" : Convert.ToString(item));
                return list.ToArray();
            }
            return new string[0];
        }

        private static string DictStr(Dictionary<string, object> d, string key)
        {
            object v;
            return (d != null && d.TryGetValue(key, out v) && v != null) ? Convert.ToString(v) : "";
        }

        private static bool DictBool(Dictionary<string, object> d, string key, bool fallback)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return fallback;
            try { return Convert.ToBoolean(v); } catch { return fallback; }
        }

        private static int DictInt(Dictionary<string, object> d, string key, int fallback)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return fallback;
            try { return Convert.ToInt32(v); } catch { return fallback; }
        }

        private static bool[] DictBoolArr4(Dictionary<string, object> d, string key, bool[] fallback)
        {
            object v;
            if (d != null && d.TryGetValue(key, out v) && v is IList)
            {
                IList arr = (IList)v;
                if (arr.Count >= 4)
                    return new bool[] { Convert.ToBoolean(arr[0]), Convert.ToBoolean(arr[1]), Convert.ToBoolean(arr[2]), Convert.ToBoolean(arr[3]) };
            }
            return fallback;
        }

        private bool ApplyBridgeInspectToWizard(string dir)
        {
            Dictionary<string, object> res = BridgeInspectFolder(dir);
            if (res == null) return false;
            string fam = DictStr(res, "family");
            if (!string.IsNullOrEmpty(fam)) _activeModelFamily = fam;
            string dPath = DictStr(res, "drafter_path");
            string dKind = DictStr(res, "drafter_kind");
            if (!string.IsNullOrEmpty(dPath) && _tbMtp != null && string.IsNullOrWhiteSpace(_tbMtp.Text))
            {
                _tbMtp.Text = dPath;
                if (_cmbDrafter != null && (dKind == "dflash2" || dKind == "mtp" || dKind == "dspark"))
                    _cmbDrafter.SelectedItem = dKind;
                if (_cbDraftBuiltin != null && dKind == "mtp") _cbDraftBuiltin.Checked = true;
            }
            ApplyEngramUiState();
            RefreshGuide();
            bool[] st = DictBoolArr4(res, "pill_states", new bool[] { false, false, false, false });
            bool[] req = DictBoolArr4(res, "pill_required", new bool[] { true, true, true, true });
            _wizard.SetFolderPreview(true, st[0], st[1], st[2], st[3], req[0], req[1], req[2], req[3]);
            _wizard.SetFolderVerdict(
                DictInt(res, "verdict_kind", 3),
                DictStr(res, "verdict_title"),
                DictStr(res, "verdict_detail"),
                DictStr(res, "verdict_action"),
                dir,
                DictInt(res, "verdict_mode", 0),
                DictStr(res, "stock_shard"));
            return true;
        }

        private bool ApplyBridgeConfigDict(Dictionary<string, object> d)
        {
            if (d == null || !DictBool(d, "ok", false)) return false;
            _updatingPreset = true;
            try
            {
                string fam = DictStr(d, "family");
                if (!string.IsNullOrEmpty(fam)) _activeModelFamily = fam;
                _tbPack.Text = DictStr(d, "pack_dir");
                _tbTrunk.Text = DictStr(d, "model_file");
                _cbUseDenseSameAsTrunk.Checked = DictBool(d, "dense_same_as_trunk", false);
                _tbPle.Text = DictStr(d, "ple_path");
                _cbNoPle.Checked = DictBool(d, "no_ple", false);
                string pleIo = DictStr(d, "ple_io");
                if (!string.IsNullOrEmpty(pleIo) && _cmbPleIo.Items.Contains(pleIo)) _cmbPleIo.SelectedItem = pleIo;
                _tbProfile.Text = DictStr(d, "expert_profile");
                string kv = DictStr(d, "kv_format");
                if (!string.IsNullOrEmpty(kv) && _cmbKv.Items.Contains(kv)) _cmbKv.SelectedItem = kv;
                int maxCtx = DictInt(d, "max_context", 0);
                if (maxCtx > 0) _cmbMaxCtx.Text = maxCtx.ToString();
                int kvRes = DictInt(d, "kv_resident", -1);
                if (kvRes >= 0) _cmbKvRes.Text = kvRes.ToString();
                int vramRes = DictInt(d, "vram_reserve_mib", -1);
                if (vramRes >= 0) _nudVramRes.Value = Math.Max(_nudVramRes.Minimum, Math.Min(_nudVramRes.Maximum, vramRes));
                int pf = DictInt(d, "prefill_tokens", -1);
                if (pf >= 0) _nudPrefill.Value = Math.Max(_nudPrefill.Minimum, Math.Min(_nudPrefill.Maximum, pf));
                int port = DictInt(d, "port", 0);
                if (port >= 1024 && port <= 65535) _nudPort.Value = port;
                string mtp = DictStr(d, "mtp_dir");
                if (!string.IsNullOrEmpty(mtp)) _tbMtp.Text = mtp;
                string dMode = DictStr(d, "drafting");
                if (!string.IsNullOrEmpty(dMode) && _cmbDrafter != null && _cmbDrafter.Items.Contains(dMode))
                    _cmbDrafter.SelectedItem = dMode;
                if (_cbDraftBuiltin != null) _cbDraftBuiltin.Checked = DictBool(d, "drafter_builtin", true);
                ApplyDrafterUiState();
                string mm = DictStr(d, "vision_mmproj");
                if (!string.IsNullOrEmpty(mm)) _tbMmproj.Text = mm;
                string vexe = DictStr(d, "vision_exe");
                if (!string.IsNullOrEmpty(vexe)) _tbVisionExe.Text = vexe;
                _cbVision.Checked = DictBool(d, "vision_on", false);
                _cbDeterministic.Checked = DictBool(d, "deterministic", false);
                object warnsObj;
                if (d.TryGetValue("warnings", out warnsObj) && warnsObj is IList)
                {
                    foreach (object w in (IList)warnsObj)
                        AppendLog("[config] notice: " + Convert.ToString(w));
                }
            }
            finally
            {
                _updatingPreset = false;
            }
            ApplyEngramUiState();
            RefreshModelCard();
            UpdateCliPreview();
            return true;
        }
    }
}
