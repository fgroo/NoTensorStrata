using System;
using System.Runtime.InteropServices;

namespace NoTensorStrataLauncher
{
    // Read-only/resident probe for 2 MiB Large Pages. Works WITHOUT elevation: the launcher asks
    // its own token to enable SeLockMemoryPrivilege (allowed when the account has been granted the
    // right, even if it is disabled by default) and then tests a real large-page allocation.
    // The privilege stays enabled in the launcher token, and child processes (the server) inherit it.
    internal sealed class LpProbeResult
    {
        public bool Active;             // large-page VirtualAlloc succeeded
        public bool PrivilegeAssigned;  // AdjustTokenPrivileges did not return ERROR_NOT_ALL_ASSIGNED
        public int MinPageKb;           // GetLargePageMinimum() in KiB
        public int Win32Error;          // last failing step's error (0 when active)
        public string Detail = "";
    }

    internal static class LargePagesProbe
    {
        private const uint TOKEN_ADJUST_PRIVILEGES = 0x0020;
        private const uint TOKEN_QUERY = 0x0008;
        private const uint SE_PRIVILEGE_ENABLED = 0x00000002;
        private const int ERROR_SUCCESS = 0;
        private const int ERROR_NOT_ALL_ASSIGNED = 1300;
        private const uint MEM_COMMIT = 0x00001000;
        private const uint MEM_RESERVE = 0x00002000;
        private const uint MEM_LARGE_PAGES = 0x20000000;
        private const uint PAGE_READWRITE = 0x04;
        private const uint MEM_RELEASE = 0x00008000;

        // LUID is two DWORDs and LUID_AND_ATTRIBUTES is 12 bytes: Pack=4 matches the native layout
        // (default Pack=8 would pad the LUID to offset 8 and the call would silently fail).
        [StructLayout(LayoutKind.Sequential, Pack = 4)]
        private struct TOKEN_PRIVILEGES
        {
            public int Count;
            public long Luid;
            public int Attr;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern UIntPtr GetLargePageMinimum();

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr VirtualAlloc(IntPtr lpAddress, UIntPtr dwSize, uint flAllocationType, uint flProtect);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool VirtualFree(IntPtr lpAddress, UIntPtr dwSize, uint dwFreeType);

        [DllImport("kernel32.dll")]
        private static extern IntPtr GetCurrentProcess();

        [DllImport("advapi32.dll", SetLastError = true)]
        private static extern bool OpenProcessToken(IntPtr h, uint access, out IntPtr tok);

        [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool LookupPrivilegeValue(string sys, string name, out long luid);

        [DllImport("advapi32.dll", SetLastError = true)]
        private static extern bool AdjustTokenPrivileges(IntPtr tok, bool disableAll, ref TOKEN_PRIVILEGES tp, int len, IntPtr prev, IntPtr retLen);

        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr h);

        public static LpProbeResult Probe()
        {
            var r = new LpProbeResult();
            UIntPtr min = UIntPtr.Zero;
            try { min = GetLargePageMinimum(); } catch { }
            r.MinPageKb = (int)(min.ToUInt64() / 1024UL);
            if (min == UIntPtr.Zero)
            {
                r.Detail = "This Windows build does not expose large pages (GetLargePageMinimum = 0).";
                return r;
            }

            IntPtr tok = IntPtr.Zero;
            bool enabled = false;
            try
            {
                if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, out tok))
                {
                    r.Win32Error = Marshal.GetLastWin32Error();
                    r.Detail = "Could not open the launcher token (error " + r.Win32Error + ").";
                    return r;
                }
                long luid;
                if (!LookupPrivilegeValue(null, "SeLockMemoryPrivilege", out luid))
                {
                    r.Win32Error = Marshal.GetLastWin32Error();
                    r.Detail = "SeLockMemoryPrivilege is not known to this Windows install (error " + r.Win32Error + ").";
                    return r;
                }
                var tp = new TOKEN_PRIVILEGES();
                tp.Count = 1;
                tp.Luid = luid;
                tp.Attr = (int)SE_PRIVILEGE_ENABLED;
                enabled = AdjustTokenPrivileges(tok, false, ref tp, 0, IntPtr.Zero, IntPtr.Zero);
                int adjErr = Marshal.GetLastWin32Error();
                if (adjErr == ERROR_SUCCESS)
                {
                    r.PrivilegeAssigned = true;
                }
                else if (adjErr == ERROR_NOT_ALL_ASSIGNED)
                {
                    r.PrivilegeAssigned = false;
                    r.Win32Error = adjErr;
                }
                else
                {
                    r.PrivilegeAssigned = false;
                    r.Win32Error = adjErr;
                }
            }
            catch (Exception ex)
            {
                r.Win32Error = Marshal.GetLastWin32Error();
                r.Detail = "Privilege probe failed: " + ex.Message;
                return r;
            }
            finally
            {
                if (tok != IntPtr.Zero) { try { CloseHandle(tok); } catch { } }
            }

            // The real test: allocate one large page. This is the only reliable non-admin signal.
            IntPtr p = IntPtr.Zero;
            try
            {
                p = VirtualAlloc(IntPtr.Zero, min, MEM_LARGE_PAGES | MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                int vaErr = Marshal.GetLastWin32Error();
                if (p != IntPtr.Zero)
                {
                    r.Active = true;
                    r.Win32Error = 0;
                    r.Detail = "Large-page allocation succeeded (" + r.MinPageKb + " KiB pages).";
                }
                else
                {
                    r.Win32Error = vaErr;
                    if (!r.PrivilegeAssigned)
                        r.Detail = "SeLockMemoryPrivilege is not granted to this account (error " + vaErr + ").";
                    else
                        r.Detail = "Privilege is held but the large-page allocation failed (error " + vaErr + ").";
                }
            }
            catch (Exception ex)
            {
                r.Win32Error = Marshal.GetLastWin32Error();
                r.Detail = "Large-page allocation failed: " + ex.Message;
            }
            finally
            {
                if (p != IntPtr.Zero) { try { VirtualFree(p, UIntPtr.Zero, MEM_RELEASE); } catch { } }
            }
            return r;
        }
    }
}
