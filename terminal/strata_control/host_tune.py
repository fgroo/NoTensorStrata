"""Dynamic AMDGPU/TTM, VM, and THP host tuner for Strata (`notstrata ram tune` / `notstrata doctor`)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

MANAGED_MODPROBE_NAME = "90-strata-amdgpu.conf"
MANAGED_SYSCTL_NAME = "99-strata-llm.conf"
MANAGED_TMPFILES_NAME = "99-strata-thp.conf"
MANAGED_UDEV_SWAPPINESS_NAME = "99-strata-swappiness.rules"

_PAGES_PER_GIB = 262144  # 4 KiB pages per GiB
_MIB_PER_GIB = 1024
_STALE_CMDLINE_RE = re.compile(r"^(?:ttm\.pages_limit|amdgpu\.gttsize|transparent_hugepage)=")
_MODPROBE_TTM_RE = re.compile(r"\boptions\s+ttm\b.*\bpages_limit=(\d+)\b")
_MODPROBE_GTT_RE = re.compile(r"\boptions\s+amdgpu\b.*\bgttsize=(\d+)\b")
_PURE_TTM_LINE_RE = re.compile(r"^options\s+ttm\s+pages_limit=\d+\s*$")
_PURE_GTT_LINE_RE = re.compile(r"^options\s+amdgpu\s+gttsize=\d+\s*$")
_LIMINE_CMDLINE_RE = re.compile(r"^(\s*cmdline:\s*)(.*)$")
_LIMINE_PATH_RE = re.compile(r"^(\s*(?:path|module_path):\s*boot\(\):/+([^#\s]+)#)([0-9a-fA-F]{128})(.*)$")
_ROOT_UUID_RE = re.compile(r"\broot=UUID=([^\s]+)")


@dataclass(frozen=True)
class HostTunePlan:
    ram_total_gib: float
    os_reserve_gib: int
    gtt_gib: int
    ttm_pages_limit: int
    amdgpu_gttsize_mib: int
    swappiness: int = 10
    compaction_proactiveness: int = 0
    vfs_cache_pressure: int = 50
    thp_enabled: str = "madvise"
    thp_defrag: str = "defer+madvise"

    def cmdline_tokens(self) -> list[str]:
        return [
            f"ttm.pages_limit={self.ttm_pages_limit}",
            f"amdgpu.gttsize={self.amdgpu_gttsize_mib}",
            f"transparent_hugepage={self.thp_enabled}",
        ]

    def modprobe_text(self) -> str:
        return (
            f"# Strata LLM host tuning ({self.ram_total_gib:.1f} GiB MemTotal, "
            f"{self.os_reserve_gib} GiB OS reserve):\n"
            f"# {self.gtt_gib} GiB pinned GTT ({self.ttm_pages_limit} x 4 KiB pages = "
            f"{self.amdgpu_gttsize_mib} MiB) for NemoChonk / Qwen4-1M / Qwen3.8 / Glimmer 1.5.\n"
            f"options ttm pages_limit={self.ttm_pages_limit}\n"
            f"options amdgpu gttsize={self.amdgpu_gttsize_mib}\n"
        )

    def sysctl_text(self) -> str:
        return (
            "# Prevent aggressive swapping of active LLM/KV/expert pages "
            "and disable proactive kcompactd compaction that triggers AMD KFD GPU eviction stalls.\n"
            f"vm.swappiness = {self.swappiness}\n"
            f"vm.compaction_proactiveness = {self.compaction_proactiveness}\n"
            f"vm.vfs_cache_pressure = {self.vfs_cache_pressure}\n"
        )

    def tmpfiles_text(self) -> str:
        return (
            "# Avoid THP=always order-9 compaction pauses that trigger AMD KFD GPU evictions.\n"
            f"w! /sys/kernel/mm/transparent_hugepage/enabled - - - - {self.thp_enabled}\n"
            f"w! /sys/kernel/mm/transparent_hugepage/defrag - - - - {self.thp_defrag}\n"
        )

    def udev_swappiness_text(self) -> str:
        return (
            f'ACTION=="change", KERNEL=="zram0", ATTR{{initstate}}=="1", '
            f'SYSCTL{{vm.swappiness}}="{self.swappiness}"\n'
        )


def compute_host_plan(
    ram_total_gib: float,
    target_gtt_gib: int | None = None,
    reserve_os_gib: int | None = None,
) -> HostTunePlan:
    floor_ram = max(1, math.floor(ram_total_gib))
    if target_gtt_gib is not None:
        max_gtt = max(4, floor_ram - 4)
        gtt_gib = max(4, min(int(target_gtt_gib), max_gtt))
        os_reserve_gib = max(4, floor_ram - gtt_gib)
    else:
        if reserve_os_gib is not None:
            os_reserve_gib = max(4, int(reserve_os_gib))
        else:
            os_reserve_gib = max(8, min(20, round(ram_total_gib * 0.28)))
        raw_gtt = floor_ram - os_reserve_gib
        max_gtt = max(4, floor_ram - 6)
        gtt_gib = max(4, min(raw_gtt, max_gtt))
        os_reserve_gib = max(4, floor_ram - gtt_gib)
    return HostTunePlan(
        ram_total_gib=ram_total_gib,
        os_reserve_gib=os_reserve_gib,
        gtt_gib=gtt_gib,
        ttm_pages_limit=gtt_gib * _PAGES_PER_GIB,
        amdgpu_gttsize_mib=gtt_gib * _MIB_PER_GIB,
    )


def read_mem_total_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        pass
    return 0.0


def has_amd_gpu(drm_root: Path = Path("/sys/class/drm")) -> bool:
    if not drm_root.is_dir():
        return False
    for vendor in sorted(drm_root.glob("card*/device/vendor")):
        try:
            if vendor.read_text(encoding="utf-8").strip().lower() == "0x1002":
                return True
        except OSError:
            continue
    return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _is_pure_ttm_gtt_file(path: Path) -> bool:
    found = False
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if _PURE_TTM_LINE_RE.match(line) or _PURE_GTT_LINE_RE.match(line):
            found = True
        else:
            return False
    return found


def find_modprobe_conflicts(
    modprobe_dir: Path,
    expected_pages: int,
    expected_gtt_mib: int,
) -> list[tuple[Path, str]]:
    if not modprobe_dir.is_dir():
        return []
    conflicts: list[tuple[Path, str]] = []
    for path in sorted(modprobe_dir.glob("*.conf")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            mt = _MODPROBE_TTM_RE.search(line)
            if mt:
                val = int(mt.group(1))
                if val != expected_pages or path.name != MANAGED_MODPROBE_NAME:
                    conflicts.append((path, f"ttm pages_limit={val} (expected {expected_pages} in {MANAGED_MODPROBE_NAME})"))
            mg = _MODPROBE_GTT_RE.search(line)
            if mg:
                val = int(mg.group(1))
                if val != expected_gtt_mib or path.name != MANAGED_MODPROBE_NAME:
                    conflicts.append((path, f"amdgpu gttsize={val} (expected {expected_gtt_mib} in {MANAGED_MODPROBE_NAME})"))
    return conflicts


def update_cmdline_text(text: str, plan: HostTunePlan) -> str:
    tokens = [t for t in text.split() if not _STALE_CMDLINE_RE.match(t)]
    tokens.extend(plan.cmdline_tokens())
    return " ".join(tokens) + "\n"


def _blake2b_hex(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        h = hashlib.blake2b(digest_size=64)
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        cache[path] = h.hexdigest()
    return cache[path]


def update_limine_conf_text(
    text: str,
    root_uuid: str,
    plan: HostTunePlan,
    boot_root: Path = Path("/boot"),
) -> tuple[str, int, int]:
    cache: dict[Path, str] = {}
    new_params = plan.cmdline_tokens()
    needle = f"root=UUID={root_uuid}" if root_uuid else "root="
    cmd_updated = 0
    hash_updated = 0
    out_lines: list[str] = []

    for line in text.splitlines(keepends=True):
        nl = "\n" if line.endswith("\n") else ""
        body = line[:-1] if nl else line

        mc = _LIMINE_CMDLINE_RE.match(body)
        if mc and needle in mc.group(2):
            toks = [t for t in mc.group(2).split() if not _STALE_CMDLINE_RE.match(t)]
            toks.extend(new_params)
            body = mc.group(1) + " ".join(toks)
            cmd_updated += 1
            out_lines.append(body + nl)
            continue

        mp = _LIMINE_PATH_RE.match(body)
        if mp:
            target = boot_root / mp.group(2)
            if target.is_file():
                digest = _blake2b_hex(target, cache)
                if digest != mp.group(3).lower():
                    body = mp.group(1) + digest + mp.group(4)
                    hash_updated += 1
            out_lines.append(body + nl)
            continue

        out_lines.append(line)

    return "".join(out_lines), cmd_updated, hash_updated


def _detect_root_uuid(cmdline_file: Path = Path("/etc/kernel/cmdline"), proc_cmdline: Path = Path("/proc/cmdline")) -> str:
    for p in (cmdline_file, proc_cmdline):
        try:
            m = _ROOT_UUID_RE.search(p.read_text(encoding="utf-8"))
            if m:
                return m.group(1)
        except OSError:
            continue
    return ""


def _check_cmdline_stale(cmdline_file: Path, plan: HostTunePlan) -> list[str]:
    if not cmdline_file.is_file():
        return []
    try:
        toks = cmdline_file.read_text(encoding="utf-8").split()
    except OSError:
        return []
    issues: list[str] = []
    min_pages = int(plan.ttm_pages_limit * 0.90)
    min_gtt = int(plan.amdgpu_gttsize_mib * 0.90)
    for tok in toks:
        if tok.startswith("ttm.pages_limit="):
            try:
                val = int(tok.split("=", 1)[1])
                if val < min_pages:
                    issues.append(f"{cmdline_file}: ttm.pages_limit={val} (< recommended {plan.ttm_pages_limit})")
            except ValueError:
                issues.append(f"{cmdline_file}: invalid {tok}")
        elif tok.startswith("amdgpu.gttsize="):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0 and val < min_gtt:
                    issues.append(f"{cmdline_file}: amdgpu.gttsize={val} (< recommended {plan.amdgpu_gttsize_mib})")
            except ValueError:
                issues.append(f"{cmdline_file}: invalid {tok}")
    return issues


def audit_host(
    *,
    drm_root: Path = Path("/sys/class/drm"),
    meminfo_path: Path = Path("/proc/meminfo"),
    ttm_pages_path: Path = Path("/sys/module/ttm/parameters/pages_limit"),
    gttsize_path: Path = Path("/sys/module/amdgpu/parameters/gttsize"),
    thp_enabled_path: Path = Path("/sys/kernel/mm/transparent_hugepage/enabled"),
    swappiness_path: Path = Path("/proc/sys/vm/swappiness"),
    zram_udev_rule: Path = Path("/usr/lib/udev/rules.d/30-zram.rules"),
    udev_rules_dir: Path = Path("/etc/udev/rules.d"),
    modprobe_dir: Path = Path("/etc/modprobe.d"),
    cmdline_file: Path = Path("/etc/kernel/cmdline"),
    platform_override: str | None = None,
) -> tuple[list[str], list[str]]:
    plat = platform_override if platform_override is not None else sys.platform
    if plat != "linux" or not has_amd_gpu(drm_root):
        return [], []
    ram_gib = read_mem_total_gib(meminfo_path)
    if ram_gib <= 0:
        return [], []

    plan = compute_host_plan(ram_gib)
    lines: list[str] = []
    warned = False

    pages = _read_int_file(ttm_pages_path)
    if pages is not None:
        pages_gib = pages * 4096.0 / (1024.0 ** 3)
        if pages >= int(plan.ttm_pages_limit * 0.90):
            lines.append(f"  [ok] ttm.pages_limit={pages} ({pages_gib:.1f} GiB pinned GTT; target {plan.gtt_gib} GiB)")
        else:
            warned = True
            lines.append(
                f"  [warn] ttm.pages_limit={pages} ({pages_gib:.1f} GiB pinned GTT; "
                f"recommended {plan.gtt_gib} GiB = {plan.ttm_pages_limit} pages — run: sudo notstrata ram tune)"
            )

    gtt = _read_int_file(gttsize_path)
    if gtt is not None and gtt > 0:
        if gtt >= int(plan.amdgpu_gttsize_mib * 0.90):
            lines.append(f"  [ok] amdgpu.gttsize={gtt} MiB ({gtt / 1024.0:.1f} GiB)")
        else:
            warned = True
            lines.append(
                f"  [warn] amdgpu.gttsize={gtt} MiB (caps GTT below recommended {plan.amdgpu_gttsize_mib} MiB)"
            )

    try:
        thp = thp_enabled_path.read_text(encoding="utf-8").strip()
        if "[always]" in thp:
            warned = True
            lines.append("  [warn] transparent_hugepage=always (risks KFD compaction pauses; madvise recommended)")
        elif "[madvise]" in thp or "[never]" in thp:
            lines.append(f"  [ok] transparent_hugepage={thp}")
    except OSError:
        pass

    conflicts = find_modprobe_conflicts(modprobe_dir, plan.ttm_pages_limit, plan.amdgpu_gttsize_mib)
    for path, reason in conflicts:
        warned = True
        lines.append(f"  [warn] modprobe conflict {path}: {reason}")

    for issue in _check_cmdline_stale(cmdline_file, plan):
        warned = True
        lines.append(f"  [warn] {issue}")

    sw = _read_int_file(swappiness_path)
    if sw is not None and sw > 60 and _safe_is_file(zram_udev_rule) and not _safe_is_file(udev_rules_dir / MANAGED_UDEV_SWAPPINESS_NAME):
        warned = True
        lines.append(
            f"  [warn] vm.swappiness={sw} overridden by {zram_udev_rule} "
            f"(missing {udev_rules_dir / MANAGED_UDEV_SWAPPINESS_NAME} — run: sudo notstrata ram tune --apply)"
        )

    next_cmds = ["sudo notstrata ram tune"] if warned else []
    return lines, next_cmds


def _limine_enroll_active() -> bool:
    pat = re.compile(r'^\s*ENABLE_ENROLL_LIMINE_CONFIG\s*=\s*"?yes"?')
    for p in (Path("/etc/default/limine"), Path("/etc/limine-entry-tool.conf")):
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if pat.match(line):
                    return True
        except OSError:
            continue
    return False


def _detect_initramfs_cmd() -> list[str] | None:
    if shutil.which("mkinitcpio"):
        return ["mkinitcpio", "-P"]
    if shutil.which("dracut"):
        return ["dracut", "--regenerate-all", "--force"]
    if shutil.which("update-initramfs"):
        return ["update-initramfs", "-u"]
    return None


def apply_host_tune(
    plan: HostTunePlan,
    *,
    dry_run: bool = False,
    rebuild_initramfs: bool = True,
) -> int:
    modprobe_dir = Path("/etc/modprobe.d")
    sysctl_dir = Path("/etc/sysctl.d")
    tmpfiles_dir = Path("/etc/tmpfiles.d")
    udev_rules_dir = Path("/etc/udev/rules.d")
    cmdline_file = Path("/etc/kernel/cmdline")
    limine_conf = Path("/boot/limine.conf")
    sdboot_dir = Path("/boot/loader/entries")
    root_uuid = _detect_root_uuid(cmdline_file)
    conflicts = find_modprobe_conflicts(modprobe_dir, plan.ttm_pages_limit, plan.amdgpu_gttsize_mib)
    removable = sorted({p for p, _ in conflicts if p.name != MANAGED_MODPROBE_NAME and _is_pure_ttm_gtt_file(p)})
    skipped = sorted({p for p, _ in conflicts if p not in removable and p.name != MANAGED_MODPROBE_NAME})
    initramfs_cmd = _detect_initramfs_cmd() if rebuild_initramfs else None
    enroll_active = _limine_enroll_active()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_dir = Path(f"/var/backups/strata-host-tune-{stamp}")

    print(
        f"[host-tune] Plan: MemTotal {plan.ram_total_gib:.1f} GiB -> "
        f"GTT {plan.gtt_gib} GiB (ttm.pages_limit={plan.ttm_pages_limit}, "
        f"amdgpu.gttsize={plan.amdgpu_gttsize_mib} MiB, OS reserve {plan.os_reserve_gib} GiB), "
        f"THP={plan.thp_enabled}, swappiness={plan.swappiness}, compaction_proactiveness={plan.compaction_proactiveness}"
    )

    if dry_run:
        print("[host-tune] DRY RUN — no files will be modified.")
        print(f"[host-tune] Would back up boot/modprobe/sysctl/tmpfiles configs -> {backup_dir}")
        for p in removable:
            print(f"[host-tune] Would remove conflicting pure TTM/GTT file: {p}")
        for p in skipped:
            print(f"[host-tune] Would WARN (multi-option file left untouched): {p}")
        print(f"[host-tune] Would write: {modprobe_dir / MANAGED_MODPROBE_NAME}")
        print(f"[host-tune] Would write: {sysctl_dir / MANAGED_SYSCTL_NAME}")
        print(f"[host-tune] Would write: {tmpfiles_dir / MANAGED_TMPFILES_NAME}")
        print(f"[host-tune] Would write: {udev_rules_dir / MANAGED_UDEV_SWAPPINESS_NAME} (udevadm control --reload-rules)")
        if cmdline_file.is_file():
            print(f"[host-tune] {cmdline_file} -> {update_cmdline_text(cmdline_file.read_text(encoding='utf-8'), plan).strip()}")
        print(f"[host-tune] Would run initramfs rebuild: {' '.join(initramfs_cmd) if initramfs_cmd else 'skipped'}")
        if _safe_is_file(limine_conf):
            print(f"[host-tune] Would update {limine_conf} (root_uuid={root_uuid or 'any'}) + BLAKE2b-512 hashes (enroll={int(enroll_active)})")
        elif _safe_is_dir(sdboot_dir):
            print(f"[host-tune] Would update systemd-boot entries in {sdboot_dir}")
        else:
            print(f"[host-tune] Cannot inspect {limine_conf} / {sdboot_dir} (run with sudo to update bootloader entries).")
        return 0

    if os.geteuid() != 0:
        print("Root privileges required to apply host tuning. Preview with --dry-run or run: sudo notstrata ram tune --apply", file=sys.stderr)
        return 1

    print(f"[host-tune] Backing up configs -> {backup_dir}")
    backup_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    if cmdline_file.is_file():
        shutil.copy2(cmdline_file, backup_dir / "cmdline")
    if limine_conf.is_file():
        shutil.copy2(limine_conf, backup_dir / "limine.conf")
    for name, src in (("modprobe.d", modprobe_dir), ("sysctl.d", sysctl_dir), ("tmpfiles.d", tmpfiles_dir), ("udev-rules.d", udev_rules_dir)):
        if src.is_dir():
            shutil.copytree(src, backup_dir / name, dirs_exist_ok=True)

    for p in removable:
        print(f"[host-tune] Removing conflicting file: {p}")
        p.unlink(missing_ok=True)
    for p in skipped:
        print(f"[host-tune] WARNING: multi-option conflict left untouched (edit manually): {p}")

    (modprobe_dir / MANAGED_MODPROBE_NAME).write_text(plan.modprobe_text(), encoding="utf-8")
    os.chmod(modprobe_dir / MANAGED_MODPROBE_NAME, 0o644)
    (sysctl_dir / MANAGED_SYSCTL_NAME).write_text(plan.sysctl_text(), encoding="utf-8")
    os.chmod(sysctl_dir / MANAGED_SYSCTL_NAME, 0o644)
    (tmpfiles_dir / MANAGED_TMPFILES_NAME).write_text(plan.tmpfiles_text(), encoding="utf-8")
    os.chmod(tmpfiles_dir / MANAGED_TMPFILES_NAME, 0o644)
    udev_rules_dir.mkdir(parents=True, exist_ok=True)
    (udev_rules_dir / MANAGED_UDEV_SWAPPINESS_NAME).write_text(plan.udev_swappiness_text(), encoding="utf-8")
    os.chmod(udev_rules_dir / MANAGED_UDEV_SWAPPINESS_NAME, 0o644)

    subprocess.run(["sysctl", "--system"], stdout=subprocess.DEVNULL, check=True)
    if shutil.which("udevadm"):
        subprocess.run(["udevadm", "control", "--reload-rules"], check=True)
    if shutil.which("systemd-tmpfiles"):
        subprocess.run(["systemd-tmpfiles", "--create", str(tmpfiles_dir / MANAGED_TMPFILES_NAME)], check=True)

    if cmdline_file.is_file():
        updated = update_cmdline_text(cmdline_file.read_text(encoding="utf-8"), plan)
        cmdline_file.write_text(updated, encoding="utf-8")
        print(f"[host-tune] Updated {cmdline_file} = {updated.strip()}")

    if initramfs_cmd:
        print(f"[host-tune] Running {' '.join(initramfs_cmd)} ...")
        subprocess.run(initramfs_cmd, check=True)

    if _safe_is_file(limine_conf):
        if enroll_active and Path("/usr/bin/limine-reset-enroll").is_file():
            subprocess.run(["/usr/bin/limine-reset-enroll"], check=True)
        new_conf, n_cmd, n_hash = update_limine_conf_text(limine_conf.read_text(encoding="utf-8"), root_uuid, plan)
        limine_conf.write_text(new_conf, encoding="utf-8")
        print(f"[host-tune] Updated {limine_conf}: {n_cmd} cmdline line(s), {n_hash} BLAKE2b hash(es)")
        if enroll_active and Path("/usr/bin/limine-enroll-config").is_file():
            subprocess.run(["/usr/bin/limine-enroll-config"], check=True)
    elif _safe_is_dir(sdboot_dir):
        n_entries = 0
        for entry in sorted(sdboot_dir.glob("*.conf")):
            text = entry.read_text(encoding="utf-8")
            out = []
            changed = False
            for line in text.splitlines(keepends=True):
                if line.lstrip().startswith("options "):
                    prefix = line[: len(line) - len(line.lstrip())] + "options "
                    rest = line.lstrip()[len("options "):]
                    out.append(prefix + update_cmdline_text(rest, plan))
                    changed = True
                else:
                    out.append(line)
            if changed:
                shutil.copy2(entry, backup_dir / entry.name)
                entry.write_text("".join(out), encoding="utf-8")
                n_entries += 1
        print(f"[host-tune] Updated {n_entries} systemd-boot entry file(s) in {sdboot_dir}")
    else:
        print(
            "[host-tune] NOTE: Add these flags to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub "
            f"and run grub-mkconfig: {' '.join(plan.cmdline_tokens())}"
        )

    print(f"\n[host-tune] DONE. Backup saved at: {backup_dir}")
    print("[host-tune] After reboot, verify:")
    print(f"  cat /sys/module/ttm/parameters/pages_limit       # expect: {plan.ttm_pages_limit}")
    print(f"  cat /sys/module/amdgpu/parameters/gttsize        # expect: {plan.amdgpu_gttsize_mib}")
    print(f"  cat /sys/kernel/mm/transparent_hugepage/enabled  # expect: [{plan.thp_enabled}]")
    print(f"  cat /proc/sys/vm/swappiness                      # expect: {plan.swappiness}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="notstrata ram tune",
        description="Calculate and apply AMDGPU/TTM, VM, and THP tuning for all Strata models.",
    )
    ap.add_argument("--status", action="store_true", help="Inspect current host tuning (default when non-root).")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without writing any files.")
    ap.add_argument("--apply", action="store_true", help="Apply tuning (requires root/sudo).")
    ap.add_argument("--gtt-gib", type=int, default=None, help="Explicit pinned GTT size in GiB.")
    ap.add_argument("--reserve-os-gib", type=int, default=None, help="Explicit OS RAM reserve in GiB.")
    ap.add_argument("--no-initramfs", action="store_true", help="Skip initramfs rebuild when applying.")
    args = ap.parse_args(argv)

    ram_gib = read_mem_total_gib()
    if ram_gib <= 0:
        print("[host-tune] Could not read MemTotal from /proc/meminfo.", file=sys.stderr)
        return 1
    plan = compute_host_plan(ram_gib, target_gtt_gib=args.gtt_gib, reserve_os_gib=args.reserve_os_gib)

    if args.dry_run:
        return apply_host_tune(plan, dry_run=True, rebuild_initramfs=not args.no_initramfs)
    if args.apply:
        return apply_host_tune(plan, dry_run=False, rebuild_initramfs=not args.no_initramfs)

    lines, next_cmds = audit_host()
    print(
        f"host tune recommendation: MemTotal {plan.ram_total_gib:.1f} GiB -> "
        f"GTT {plan.gtt_gib} GiB (ttm.pages_limit={plan.ttm_pages_limit}, "
        f"amdgpu.gttsize={plan.amdgpu_gttsize_mib} MiB, OS reserve {plan.os_reserve_gib} GiB)"
    )
    if lines:
        for line in lines:
            print(line)
    else:
        print("  [ok] non-Linux or no AMD GPU detected (no AMDGPU/TTM tuning required)")
    if next_cmds:
        print("next: " + " | ".join(next_cmds) + " --apply   (preview: notstrata ram tune --dry-run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
