"""The simple world of a family folder (the owner, 08.12.: "every shard in a single unnested folder ... folders with naming for
pipelines or dev branch").

    <models root>/qwen4-35b-a3b/
        <every download by its own name>   the shards, the n-gram tables, the MTP sidecar, the mmproj - flat, each under the
                                           name it was published under
        DFlash2-HF/                         a repository download keeps its folder (two files that are one thing)
        strata/                             only what the setup builds: pack-<quant>/, trunk40-<quant>.gguf, mtp-q4-rt/,
                                            dflash2-*.pack, expert-profile-q4.bin, mtp-from-shard.gguf
        README.md                           the family's own notes
    ~/.notensor/runs/qwen4-35b-a3b/         the pipelines' output: a gate's serve configs

`notstrata models tidy` prints the plan and touches nothing (a dry run by default); `notstrata models sort` (or tidy --apply)
does the moves.  Nothing is deleted: a folder the plan empties is removed, and what is neither a download nor a build nor a
pipeline's config - a staging folder, a backup (a drafter's .bak, a config's .bak-pre-stack-*), a helper script - is listed
for its owner with its size, to remove when no longer wanted.  A file is classed
by its content first (the GGUF header: shard, n-gram table, MTP block, picture reader - bin/shard_scan.py's reader) and by
the pinned names of the manifest (strata_control.manifests.q40) second; its name decides only where it goes.  A `.done`
mark beside a download moves with it.  Moves never overwrite: a name already taken at the target by a different file leaves
the file where it is and says so.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_FILES = ("trunk40-", "mtp-from-shard.gguf", "expert-profile-", "dflash2-")
BUILD_DIR_NAMES = ("mtp-q4-rt",)
BUILD_DIR_PREFIXES = ("pack-",)
REPO_DIRS = ("DFlash2-HF",)
def default_runs() -> Path:
    """Where the pipelines' output goes: under the state dir (model_state.state_dir honors NOTENSOR_STATE_DIR -
    the dev box's own config folder, the 10.12. split), so a dev run's configs never land in the live install."""
    try:
        from strata_control import model_state
        return model_state.state_dir() / "runs"
    except ImportError:                       # layout.py used as a plain script: honor NOTENSOR_STATE_DIR
        env = os.environ.get("NOTENSOR_STATE_DIR")
        return Path(env).expanduser() / "runs" if env else Path("~/.notensor/runs")

_scan = None


def _scanner():
    """bin/shard_scan.py's header reader and classifier (the roles the launcher's own scan uses)."""
    global _scan
    if _scan is None:
        spec = importlib.util.spec_from_file_location("notstrata_shard_scan", HERE.parent / "bin" / "shard_scan.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _scan = mod
    return _scan


def gguf_role(path: Path) -> str | None:
    """The role a GGUF's own header gives it (shard_scan.classify: experts / metadata / engram / mtp / connector / lora / unknown),
    None when the file is not a GGUF or its header does not open."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
        kvs, tensors = _scanner().read_header(path)
    except (OSError, ValueError, struct.error):
        return None
    return _scanner().classify(kvs, tensors)


def _q40_pinned_names() -> set[str]:
    names: set[str] = set()
    try:
        from strata_control.manifests import q40
        for spec in q40.QWEN4_FILES.values():
            if spec.remote_path:
                names.add(Path(spec.remote_path).name)
            if spec.local_rel:
                names.add(Path(spec.local_rel).name)
    except Exception:  # noqa: BLE001 - a tree without the manifest classifies by header alone
        pass
    return names


def _inkling_pinned_names() -> set[str]:
    names: set[str] = set()
    try:
        from strata_control import inkling_family as ink
        for tbl in (ink.ALL_FILES, ink.DRAFTER_FILES, ink.TOKENIZER_FILES):
            names.update(tbl.keys())
        names.update((ink.DFLASH2_FILE, ink.MTP_FILE, ink.MMPROJ_BF16_FILE, ink.MMPROJ_F16_FILE))
    except Exception:  # noqa: BLE001
        pass
    return names


def pinned_names(family: str | None = None) -> frozenset[str]:
    """The published download names scoped to `family` (or the union across manifests when omitted)."""
    q40_dir = "qwen4-35b-a3b"
    ink_dir = "inkling-2-mini"
    try:
        from strata_control.manifests import q40
        q40_dir = q40.QWEN4_MANIFEST.family_dir_name
    except Exception:  # noqa: BLE001
        pass
    try:
        from strata_control import inkling_family as ink
        ink_dir = ink.FAMILY
    except Exception:  # noqa: BLE001
        pass
    if family is None:
        return frozenset(_q40_pinned_names() | _inkling_pinned_names())
    if family == q40_dir:
        return frozenset(_q40_pinned_names())
    if family.lower() == ink_dir.lower():
        return frozenset(_inkling_pinned_names())
    return frozenset()


def is_download(path: Path, pinned: frozenset[str]) -> str | None:
    """Why `path` is a download (a GGUF by its header, a pinned name), or None when it is not one."""
    if path.name in pinned:
        return "a pinned download"
    role = gguf_role(path)
    if role in ("experts", "metadata", "engram", "mtp", "connector"):
        return f"a GGUF by its header ({role})"
    return None


def _size(path: Path) -> int:
    try:
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        return path.stat().st_size
    except OSError:
        return 0


@dataclass(frozen=True)
class Move:
    src: Path
    dst: Path
    bytes: int
    why: str


@dataclass(frozen=True)
class Keep:
    path: Path
    bytes: int
    why: str


@dataclass
class FamilyPlan:
    family: Path
    moves: list[Move] = field(default_factory=list)
    keeps: list[Keep] = field(default_factory=list)
    emptied: list[Path] = field(default_factory=list)   # the folders the moves leave empty


@dataclass
class Plan:
    root: Path
    runs_dir: Path
    families: list[FamilyPlan] = field(default_factory=list)

    def moves(self) -> list[Move]:
        return [m for f in self.families for m in f.moves]


def family_dirs(root: Path) -> list[Path]:
    """The family folders under a models root: known manifest families, and any folder that holds a strata/ build folder."""
    out: list[Path] = []
    known: list[str] = []
    try:
        from strata_control.manifests import q40
        known.append(q40.QWEN4_MANIFEST.family_dir_name)
    except Exception:  # noqa: BLE001
        pass
    try:
        from strata_control import inkling_family as ink
        known.append(ink.FAMILY)
    except Exception:  # noqa: BLE001
        pass
    for name in known:
        f = root / name
        if f.is_dir() and f not in out:
            out.append(f)
    if root.is_dir():
        known_lower = {k.lower() for k in known}
        for d in sorted(root.iterdir()):
            if d.is_dir() and d not in out and ((d / "strata").is_dir() or d.name.lower() in known_lower):
                out.append(d)
    return out


def _unique(dst: Path) -> Path:
    """`dst`, or `dst.1`, `dst.2` ... while a DIFFERENT file holds the name (the same file - size and bytes - is left to the caller)."""
    if not dst.exists():
        return dst
    n = 1
    while True:
        alt = dst.with_name(f"{dst.name}.{n}")
        if not alt.exists():
            return alt
        n += 1


def _same_file(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        if os.path.samefile(a, b):
            return True
    except OSError:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read() == fb.read()


def plan_family(family: Path, runs_dir: Path, pinned: frozenset[str]) -> FamilyPlan:
    fp = FamilyPlan(family=family.resolve())
    runs = runs_dir / family.name
    strata = family / "strata"

    # strata/: only what the setup builds stays; a pipeline's configs and backups go to the runs folder; the rest is its owner's
    if strata.is_dir():
        for p in sorted(strata.iterdir()):
            n = p.name
            if (p.is_dir() and (n in BUILD_DIR_NAMES or n.startswith(BUILD_DIR_PREFIXES))) or \
                    (p.is_file() and n.startswith(BUILD_FILES)):
                fp.keeps.append(Keep(p, _size(p), "what the setup builds"))
            elif ".bak" in n:
                fp.keeps.append(Keep(p, _size(p), "a backup: not touched (remove it when its files are no longer wanted)"))
            elif n.endswith((".json", ".jsonc")):
                fp.moves.append(Move(p, _unique(runs / n), _size(p), "a pipeline's config -> the runs folder"))
            else:
                fp.keeps.append(Keep(p, _size(p), "not a build of the setup: yours (a pipeline's, a backup's, a hand's)"))

    # the family root: downloads by name are at their place; notes and backups stay; the rest is listed
    for p in sorted(family.iterdir()):
        if p.is_dir():
            continue
        if ".bak" in p.name:
            fp.keeps.append(Keep(p, _size(p), "a backup: not touched (remove it when its files are no longer wanted)"))
            continue
        if p.suffix.lower() in (".md", ".txt") and not p.name.startswith("trunk40-"):
            fp.keeps.append(Keep(p, _size(p), "the family's notes"))
            continue
        if is_download(p, pinned):
            fp.keeps.append(Keep(p, _size(p), "a download at its place"))
        else:
            fp.keeps.append(Keep(p, _size(p), "not a download the setup knows: yours"))

    # subfolders: a repository download keeps its folder; staging/backups are left untouched; any other is un-nested
    for d in sorted(family.iterdir()):
        if not d.is_dir() or d.name == "strata":
            continue
        if d.name in REPO_DIRS:
            fp.keeps.append(Keep(d, _size(d), "a repository download: keeps its folder"))
            continue
        if ".bak" in d.name:
            fp.keeps.append(Keep(d, _size(d), "a backup: not touched (remove it when its files are no longer wanted)"))
            continue
        if d.name.startswith("staging-"):
            fp.keeps.append(Keep(d, _size(d), "a staging folder of yours: not touched (remove it when its files are no longer wanted)"))
            continue
        files = sorted(p for p in d.rglob("*") if p.is_file())
        if not files:
            fp.keeps.append(Keep(d, 0, "an empty folder: yours"))
            continue
        moved_all = True
        for p in files:
            if ".bak" in p.name or any(".bak" in part for part in p.relative_to(family).parts):
                fp.keeps.append(Keep(p, _size(p), "a backup: not touched (remove it when its files are no longer wanted)"))
                moved_all = False
                continue
            if p.name.endswith(".done") or p.name.endswith(".done.tmp") or p.name.endswith(".part"):
                continue   # a mark or a partial follows its file below, or is listed with the folder
            why = is_download(p, pinned)
            if why is None:
                fp.keeps.append(Keep(p, _size(p), "not a download the setup knows: yours"))
                moved_all = False
                continue
            dst = family / p.name
            if dst.exists() and not _same_file(p, dst):
                fp.keeps.append(Keep(p, _size(p), f"its name is taken at the family root by a different file ({dst.name}): left here"))
                moved_all = False
                continue
            fp.moves.append(Move(p, dst, _size(p), f"{why}: to the family folder by its own name"))
            mark = p.with_name(p.name + ".done")
            if mark.is_file():
                fp.moves.append(Move(mark, dst.with_name(dst.name + ".done"), mark.stat().st_size, "the download's done mark: with its file"))
        leftovers = [p for p in d.rglob("*") if p.is_file() and not any(m.src == p for m in fp.moves)]
        if moved_all and not leftovers:
            fp.emptied.append(d)
    return fp


def plan(root: Path, runs_dir: Path | None = None) -> Plan:
    runs_dir = (runs_dir or default_runs()).expanduser()
    root = root.resolve()
    pl = Plan(root=root, runs_dir=runs_dir)
    for fam in family_dirs(root):
        pl.families.append(plan_family(fam, runs_dir, pinned_names(fam.name)))
    return pl


def _gb(n: int) -> str:
    return f"{n / 2**30:.1f} GiB" if n >= 1 << 30 else f"{n / 2**20:.0f} MiB"


def report(pl: Plan, out=sys.stdout) -> None:
    print(f"models root: {pl.root}", file=out)
    print(f"runs folder: {pl.runs_dir}", file=out)
    if not pl.families:
        print("  (no family folder found: the q40 family, or a folder with a strata/ inside)", file=out)
    for fp in pl.families:
        print(f"\n{fp.family.name}:", file=out)
        if not fp.moves:
            print("  already in the simple layout: nothing to move", file=out)
        for m in fp.moves:
            kind = "to the runs folder" if m.dst.is_relative_to(pl.runs_dir) else "flat"
            print(f"  move  {m.src.relative_to(fp.family) if m.src.is_relative_to(fp.family) else m.src}  ->  "
                  f"{m.dst if kind == 'to the runs folder' else m.dst.name}   [{kind}; {m.why}; {_gb(m.bytes)}]", file=out)
        for d in fp.emptied:
            print(f"  rmdir {d.relative_to(fp.family)}/   (left empty by the moves)", file=out)
        kept = [k for k in fp.keeps if not k.why.startswith(("a download at its place", "what the setup builds"))]
        if kept:
            print(f"  listed, never touched (yours):", file=out)
            for k in kept:
                print(f"    {k.path.relative_to(fp.family) if k.path.is_relative_to(fp.family) else k.path}   [{k.why}; {_gb(k.bytes)}]", file=out)
    total = sum(m.bytes for m in pl.moves())
    print(f"\n{len(pl.moves())} move(s), {total / 2**30:.1f} GiB in all; nothing is deleted.", file=out)


def apply(pl: Plan, out=sys.stdout) -> int:
    """The moves of the plan (a rename on one filesystem, a copy and an unlink across two), the emptied folders removed."""
    done = 0
    for m in pl.moves():
        m.dst.parent.mkdir(parents=True, exist_ok=True)
        if m.dst.exists():
            same = "the same file" if _same_file(m.src, m.dst) else "a different file"
            print(f"  ! {m.dst} exists ({same}): {m.src} left where it is (nothing is deleted)", file=out)
            continue
        try:
            try:
                os.replace(m.src, m.dst)                     # one filesystem: a rename, nothing is copied
            except OSError:                                   # two filesystems: a copy, checked by size, then the source goes
                if m.src.is_dir():
                    shutil.copytree(m.src, m.dst, symlinks=True)
                else:
                    shutil.copy2(m.src, m.dst)
                if _size(m.dst) != m.bytes:
                    raise OSError(f"the copy at {m.dst} is {_size(m.dst)} bytes, the source {m.bytes}")
                if m.src.is_dir():
                    shutil.rmtree(m.src)
                else:
                    m.src.unlink()
        except OSError as e:
            print(f"  ! could not move {m.src}: {e}", file=out)
            continue
        print(f"  moved {m.src}  ->  {m.dst}", file=out)
        done += 1
    for fp in pl.families:
        for d in fp.emptied:
            try:
                for sub in sorted((p for p in d.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
                    if not any(sub.iterdir()):
                        sub.rmdir()
                if not any(d.iterdir()):
                    d.rmdir()
                    print(f"  removed the empty folder {d}", file=out)
                else:
                    print(f"  ! {d} is not empty after the moves: left", file=out)
            except OSError as e:
                print(f"  ! could not remove {d}: {e}", file=out)
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="notstrata models tidy", description="the simple layout of a family folder: a dry run by default")
    ap.add_argument("--root", default=os.environ.get("MODELS_ROOT") or os.environ.get("NOTENSOR_MODELS") or "./models")
    ap.add_argument("--runs", default=None, help="where the pipelines' output goes (default: the state dir's runs/, ~/.notensor by NOTENSOR_STATE_DIR)")
    ap.add_argument("--apply", action="store_true", help="do the moves (nothing is deleted; 'notstrata models sort')")
    a = ap.parse_args(argv)
    pl = plan(Path(a.root), Path(a.runs) if a.runs else None)
    report(pl)
    if a.apply:
        print("\nsorting ...")
        n = apply(pl)
        print(f"done: {n} move(s)")
    else:
        print("\n(dry run: 'notstrata models sort' or tidy --apply does the moves)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
