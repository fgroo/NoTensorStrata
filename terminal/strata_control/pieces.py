"""What a model shard holds besides the trunk: the in-file MTP block and the per-layer n-gram table ("engram", llama.cpp's
per-layer embedding / PLE), and whether a drafter built for the base model fits a quant of that model.

A Qwen4-35B-A3B quant is two GGUF files.  Shard 1 holds the trunk (40 blocks) and, when `<arch>.nextn_predict_layers` >= 1, the
MTP block `blk.40` with its `blk.40.nextn.*` tensors as well; shard 2 holds only `per_layer_token_embd.weight`, the
128 x 160,003,584 n-gram table (tools/qwen4_split_gguf.py, tools/iq_pack.py NOT_IN_PACK, the archive's engram/README.md).  A
drafter - the MTP runtime dir tools/mtp_qwen4_rt.py writes, or the DFlash2 pack tools/dflash2_pack.py writes from
DFlash2-HF/config.json - is built for the BASE model, so it fits every quant of it, whoever quantized the experts.  Everything
here reads headers and text indexes only (tools/gguf_reader.py: no tensor data is read), so the doctor and setup can check the
pieces of a quant and of its drafters without loading anything.
"""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from tools.gguf_reader import GGUFFile

# The per-layer n-gram table's tensor name, as llama.cpp, Unsloth (the -00002-of-00002 shards, engram/*.gguf_file) and
# ISTA-DASLab write it: verified in the archive's UD-IQ3_XXS shard 2 and engram/Qwen4-35B-A3B-engram-Q8_0.pdl.gguf_file,
# tools/qwen4_split_gguf.py, tools/iq_pack.py (NOT_IN_PACK), tools/nvfp4_verify_gguf.py (check_ple) and
# tools/ple_fp8_pack.py.  The model's own PLE projections are other tensors (`blk.<n>.ple_key.weight` etc.).
ENGRAM_TABLE_TENSORS = ("per_layer_token_embd.weight",)

# The table encodings the engine's n-gram kernel reads (tools/nvfp4_verify_gguf.py PLE_TYPES), plus I8 = FP8 e4m3 bytes
# when `strata.ple.format` says so (tools/ple_fp8_pack.py).
ENGRAM_TABLE_TYPES = ("IQ4_NL", "Q4_0", "Q5_0", "Q5_1", "Q8_0", "BF16", "I8")
ENGRAM_FP8_FORMAT = "f8_e4m3"

_BLK = re.compile(r"^blk\.(\d+)\.")


@dataclass
class GGUFMeta:
    """One GGUF v3 file's header: its metadata, its tensor directory and the block geometry the pieces are named by."""
    path: Path
    size: int
    kv: dict[str, object]
    tensors: dict[str, tuple[tuple[int, ...], str]]      # in file order: name -> (GGUF ne dims, ggml type)
    arch: str | None
    block_count: int
    nextn_predict_layers: int
    trunk_layers: int
    data_start: int
    reader: GGUFFile = field(repr=False, compare=False)   # the directory with offsets, for byte-range checks


def read_gguf_meta(path: Path | str) -> GGUFMeta:
    """The header of one GGUF v3 file (a ValueError naming the file when it is not one).  The header only, never tensor data."""
    g = GGUFFile(Path(path))
    kv = g.metadata
    arch = kv.get("general.architecture")
    p = f"{arch}." if arch else ""
    block_count = int(kv.get(p + "block_count") or 0)
    nextn = int(kv.get(p + "nextn_predict_layers") or 0)
    return GGUFMeta(path=g.path, size=g.path.stat().st_size, kv=kv,
                    tensors={t.name: (tuple(t.shape), t.type_name) for t in g.tensors},
                    arch=arch, block_count=block_count, nextn_predict_layers=nextn,
                    trunk_layers=block_count - nextn, data_start=g.data_start, reader=g)


def _trunk_block_indices(tensors: dict, trunk_layers: int) -> set[int]:
    out = set()
    for name in tensors:
        mo = _BLK.match(name)
        if mo and int(mo.group(1)) < trunk_layers:
            out.add(int(mo.group(1)))
    return out


@dataclass
class ShardPieces:
    path: Path
    arch: str | None
    block_count: int
    nextn_predict_layers: int
    trunk_layers: int
    trunk_blocks: int                  # distinct blk.<n> with n < trunk_layers in this file
    has_infile_mtp: bool               # nextn >= 1 and blk.<trunk_layers>.* tensors are here
    mtp_block_tensors: int             # tensors of blk.<trunk_layers> (the MTP block's index)
    mtp_nextn_tensors: int             # of them, the blk.<trunk_layers>.nextn.* tensors
    uses_engram: bool                  # the arch's metadata declares a PLE (<arch>.ple.* keys)
    has_engram_table: bool
    engram_tensors: list[str]
    hidden_size: int | None
    vocab_size: int | None
    vocab_source: str | None
    embedding_dims: tuple[int, ...] | None
    output_dims: tuple[int, ...] | None
    expert_count: int | None
    expert_count_source: str | None
    dtypes: list[str]
    size: int
    meta: GGUFMeta = field(repr=False, compare=False)

    def summary_lines(self) -> list[str]:
        out = [f"{self.path.name}: {self.arch or 'no architecture key (a table-only shard?)'}, "
               f"{self.size:,} bytes ({self.size / 1e9:.2f} GB)"]
        if self.arch:
            out.append(f"  block_count {self.block_count} = {self.trunk_layers} trunk layers + {self.nextn_predict_layers} MTP "
                       f"(nextn_predict_layers)")
            where = "" if self.trunk_blocks or not self.has_infile_mtp else " - the file holds only the MTP block (a drafter, not a trunk)"
            out.append(f"  trunk blocks here: {self.trunk_blocks} of {self.trunk_layers}{where}")
        b = self.trunk_layers
        if self.has_infile_mtp:
            n = (f"{self.mtp_nextn_tensors} of them blk.{b}.nextn.*" if self.mtp_nextn_tensors
                 else f"none of them blk.{b}.nextn.* (a plain last block, not an MTP head)")
            out.append(f"  in-file MTP block: yes - blk.{b} has {self.mtp_block_tensors} tensors, {n}")
        elif self.nextn_predict_layers:
            out.append(f"  in-file MTP block: no - nextn_predict_layers is {self.nextn_predict_layers} but blk.{b} has no "
                       "tensors here (cut out, or in another shard)")
        else:
            out.append("  in-file MTP block: no (nextn_predict_layers 0)")
        if self.has_engram_table:
            out.append("  engram (per-layer n-gram / PLE) table: yes - " + ", ".join(
                f"{n} {list(self.meta.tensors[n][0])} {self.meta.tensors[n][1]}" for n in self.engram_tensors))
        else:
            uses = f" (the model uses one: {self.arch}.ple.* keys)" if self.uses_engram else ""
            out.append(f"  engram (per-layer n-gram / PLE) table: not in this file{uses}")
        vocab = "none" if self.vocab_size is None else f"{self.vocab_size}" + (f" ({self.vocab_source})" if self.vocab_source else "")
        experts = "none" if self.expert_count is None else f"{self.expert_count}" + (f" ({self.expert_count_source})" if self.expert_count_source else "")
        out.append(f"  hidden {self.hidden_size}, vocab {vocab}, experts {experts}")
        mats = [f"{n} ({', '.join(map(str, d))}) {self.meta.tensors[n][1]}"
                for n, d in (("token_embd.weight", self.embedding_dims), ("output.weight", self.output_dims)) if d]
        if mats:
            out.append("  " + ", ".join(mats))
        out.append("  dtypes: " + ", ".join(self.dtypes))
        return out


def inspect_shard(path: Path | str) -> ShardPieces:
    """The pieces of one GGUF shard: its geometry, whether the in-file MTP block and the engram table are in it."""
    m = read_gguf_meta(path)
    p = f"{m.arch}." if m.arch else ""
    tensors = m.tensors
    mtp_prefix = f"blk.{m.trunk_layers}."
    mtp_names = [n for n in tensors if n.startswith(mtp_prefix)]
    engram = [n for n in tensors if n in ENGRAM_TABLE_TENSORS]
    tokens = m.kv.get("tokenizer.ggml.tokens")
    if tokens is not None:
        vocab, vocab_source = len(tokens), "tokenizer.ggml.tokens"
    else:
        vocab = m.kv.get(p + "vocab_size")
        vocab_source = f"{m.arch}.vocab_size" if vocab is not None else None
    experts = m.kv.get(p + "expert_count")
    expert_source = f"{m.arch}.expert_count" if experts is not None else None
    if experts is None:
        # ffn_gate_exps is ne = [hidden, ff, experts] (tools/mtp_qwen4_rt.py reads ne = shape[2])
        for n, (dims, _) in tensors.items():
            if n.endswith(".ffn_gate_exps.weight") and len(dims) == 3:
                experts, expert_source = dims[2], n
                break
    emb = tensors.get("token_embd.weight")
    out = tensors.get("output.weight")
    return ShardPieces(
        path=m.path, arch=m.arch, block_count=m.block_count, nextn_predict_layers=m.nextn_predict_layers,
        trunk_layers=m.trunk_layers, trunk_blocks=len(_trunk_block_indices(tensors, m.trunk_layers)),
        has_infile_mtp=m.nextn_predict_layers >= 1 and bool(mtp_names),
        mtp_block_tensors=len(mtp_names),
        mtp_nextn_tensors=sum(1 for n in mtp_names if ".nextn." in n),
        uses_engram=any(k.startswith(p + "ple.") for k in m.kv),
        has_engram_table=bool(engram), engram_tensors=engram,
        hidden_size=m.kv.get(p + "embedding_length"), vocab_size=vocab, vocab_source=vocab_source,
        embedding_dims=emb[0] if emb else None, output_dims=out[0] if out else None,
        expert_count=experts, expert_count_source=expert_source,
        dtypes=sorted({t for _, t in tensors.values()}), size=m.size, meta=m)


@dataclass
class QuantPieces:
    """The pieces of one quant over all its shards: where the trunk, the in-file MTP block and the engram table are."""
    arch: str | None
    block_count: int
    nextn_predict_layers: int
    trunk_layers: int
    hidden_size: int | None
    vocab_size: int | None
    expert_count: int | None
    uses_engram: bool
    shards: list[ShardPieces]
    trunk_blocks: int                                 # distinct trunk blocks over all shards
    mtp_shard: Path | None
    engram_shard: Path | None
    engram_table: tuple[str, tuple[int, ...], str] | None
    problems: list[str]

    def summary_lines(self) -> list[str]:
        out = [f"{self.arch or 'unknown architecture'} quant, {len(self.shards)} shard(s): block_count {self.block_count} = "
               f"{self.trunk_layers} trunk + {self.nextn_predict_layers} MTP, hidden {self.hidden_size}, vocab {self.vocab_size}, "
               f"experts {self.expert_count}"]
        holders = [s.path.name for s in self.shards if s.trunk_blocks]
        out.append(f"  trunk: {'present' if self.trunk_blocks else 'absent'} - {self.trunk_blocks} of {self.trunk_layers} blocks"
                   + (f" in {', '.join(holders)}" if holders else ""))
        if self.mtp_shard:
            s = next(s for s in self.shards if s.path == self.mtp_shard)
            out.append(f"  in-file MTP block: {self.mtp_shard.name} (blk.{self.trunk_layers}: {s.mtp_block_tensors} tensors, "
                       f"{s.mtp_nextn_tensors} nextn)")
        else:
            why = "" if self.nextn_predict_layers else " (nextn_predict_layers 0)"
            out.append(f"  in-file MTP block: none{why}")
        if self.engram_shard:
            n, dims, dtype = self.engram_table
            out.append(f"  engram table: {self.engram_shard.name} ({n} {list(dims)} {dtype})")
        else:
            uses = " (the model uses one)" if self.uses_engram else ""
            out.append(f"  engram table: not among these shards{uses}")
        out.append("  dtypes: " + ", ".join(sorted({d for s in self.shards for d in s.dtypes})))
        out += [f"  problem: {x}" for x in self.problems] if self.problems else ["  problems: none"]
        return out


def inspect_quant(shard_paths) -> QuantPieces:
    """The merged view over a quant's shards.  A shard that cannot be read is a problem, not a crash."""
    shards: list[ShardPieces] = []
    problems: list[str] = []
    for path in shard_paths:
        try:
            shards.append(inspect_shard(path))
        except ValueError as e:
            problems.append(str(e))                   # the reader's message already names the file
        except OSError as e:
            problems.append(f"{Path(path).name}: {e}")
    declared = [s for s in shards if s.arch]
    base = declared[0] if declared else None
    for s in declared[1:]:
        for label, a, b in (("architecture", base.arch, s.arch), ("block_count", base.block_count, s.block_count),
                            ("hidden size", base.hidden_size, s.hidden_size), ("vocab", base.vocab_size, s.vocab_size)):
            if a != b:
                problems.append(f"{s.path.name}: {label} {b} differs from {base.path.name} ({a})")
    blocks: set[int] = set()
    for s in shards:
        blocks |= _trunk_block_indices(s.meta.tensors, s.trunk_layers)
    mtp = [s for s in shards if s.has_infile_mtp]
    engram = [s for s in shards if s.has_engram_table]
    if len(mtp) > 1:
        problems.append("in-file MTP block in more than one shard: " + ", ".join(s.path.name for s in mtp))
    if len(engram) > 1:
        problems.append("engram table in more than one shard: " + ", ".join(s.path.name for s in engram))
    table = None
    if base:
        if len(blocks) < base.trunk_layers:
            problems.append(f"trunk layers missing: {len(blocks)} of {base.trunk_layers} blocks are among these shards")
        if base.uses_engram and not engram:
            problems.append(f"the model uses a per-layer n-gram table ({base.arch}.ple.*) but no shard holds "
                            f"{ENGRAM_TABLE_TENSORS[0]}: add the quant's last shard or point at an engram table "
                            "(engram_table_ok says whether a file is one)")
        if engram:
            s = engram[0]
            n = s.engram_tensors[0]
            table = (n, *s.meta.tensors[n])
            want = base.meta.kv.get(f"{base.arch}.embedding_length_per_layer_input")
            if want is not None and table[1][0] != want:
                problems.append(f"{s.path.name}: the table is {table[1][0]} wide, {base.arch}.embedding_length_per_layer_input is {want}")
    geometry = dict(arch=None, block_count=0, nextn_predict_layers=0, trunk_layers=0, hidden_size=None, vocab_size=None,
                    expert_count=None, uses_engram=False)
    if base:
        geometry.update({k: getattr(base, k) for k in geometry})
    return QuantPieces(**geometry, shards=shards, trunk_blocks=len(blocks), mtp_shard=mtp[0].path if mtp else None,
                       engram_shard=engram[0].path if engram else None, engram_table=table, problems=problems)


# ---------------------------------------------------------------- drafters

@dataclass
class _Geometry:
    hidden: int | None
    vocab: int | None
    extra: list[tuple[bool, str]]           # further checks: (ok, what is wrong when not)
    notes: list[str]
    source: str                             # where this was read


def _fits(trunk: ShardPieces, geo: _Geometry) -> tuple[bool | None, str]:
    """Compare a drafter's geometry with the trunk's: base-model geometry only (hidden, vocab, the layers it taps)."""
    missing = [k for k in ("hidden", "vocab") if getattr(geo, k) is None]
    if missing:
        return None, f"unknown: {geo.source} records no {' or '.join(missing)}"
    missing = [n for n, v in (("hidden size", trunk.hidden_size), ("vocab", trunk.vocab_size)) if v is None]
    if missing:
        return None, f"unknown: {trunk.path.name} records no {' or '.join(missing)}"
    bad = []
    if geo.hidden != trunk.hidden_size:
        bad.append(f"hidden {geo.hidden} vs {trunk.hidden_size}")
    if geo.vocab != trunk.vocab_size:
        bad.append(f"vocab {geo.vocab} vs {trunk.vocab_size}")
    bad += [what for ok, what in geo.extra if not ok]
    if bad:
        return False, f"does not fit {trunk.path.name}: " + "; ".join(bad)
    return True, (f"fits: same base model (hidden {geo.hidden}, vocab {geo.vocab} as the {trunk.arch or 'model'} trunk with "
                  f"{trunk.trunk_layers} trunk layers" + "".join(f"; {n}" for n in geo.notes) + ")")


def _mtp_rt_fits(trunk: ShardPieces, d: Path) -> tuple[bool | None, str]:
    """tools/mtp_qwen4_rt.py's runtime dir: dense.txt lines are `name kind rows cols offset bytes` (a matrix is rows x cols,
    [out][in], so token_embd's rows are the vocab and fc_embedding's cols the hidden size); experts.txt is `key value` lines."""
    dense = d / "dense.txt"
    if not dense.is_file():
        return None, f"unknown: {d} is not an mtp_qwen4_rt.py runtime dir (no dense.txt)"
    rows: dict[str, tuple[int, int]] = {}
    for line in dense.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) == 6:
            rows[f[0]] = (int(f[2]), int(f[3]))
    fc = rows.get("fc_embedding.weight")
    emb = rows.get("token_embd.weight") or rows.get("output.weight")
    extra = []
    experts = d / "experts.txt"
    if fc and experts.is_file():
        kv = dict(line.split(" ", 1) for line in experts.read_text(encoding="utf-8").splitlines() if " " in line)
        if kv.get("n_embd") and int(kv["n_embd"]) != fc[1]:
            extra.append((False, f"the runtime dir is inconsistent: experts.txt n_embd {kv['n_embd']} vs dense.txt hidden {fc[1]}"))
    geo = _Geometry(hidden=fc[1] if fc else None, vocab=emb[0] if emb else None, extra=extra,
                    notes=["1 MTP block", "architecture not recorded in the runtime dir"], source=f"{dense.name} in {d.name or d}")
    return _fits(trunk, geo)


def _dflash2_fits(trunk: ShardPieces, path: Path) -> tuple[bool | None, str]:
    """A DFlash2 drafter: the DF2P pack tools/dflash2_pack.py writes (its index carries `cfg hidden/layers/vocab/taps` lines)
    or the config.json it was built from (hidden_size, vocab_size, dflash_config.target_layer_ids)."""
    notes: list[str] = []
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
            if head[:4] == b"DF2P":
                (n,) = struct.unpack("<I", head[8:12])
                cfg = {}
                for line in fh.read(n).decode("utf-8", "replace").splitlines():
                    if line.startswith("cfg "):
                        _, k, v = line.split(" ", 2)
                        cfg[k] = v
                hidden, vocab, taps = cfg.get("hidden"), cfg.get("vocab"), cfg.get("taps")
                hidden, vocab = int(hidden) if hidden else None, int(vocab) if vocab else None
                taps = [int(x) for x in taps.split(",")] if taps else None
                notes.append(f"a DFlash2 pack ({cfg.get('source', 'no source label')})")
            else:
                cfg = json.loads(path.read_text(encoding="utf-8"))
                dc = cfg.get("dflash_config") or {}
                hidden, vocab, taps = cfg.get("hidden_size"), cfg.get("vocab_size"), dc.get("target_layer_ids")
                notes.append("a DFlash2 config.json")
    except (ValueError, OSError) as e:
        return None, f"unknown: {path.name} is neither a DF2P pack nor a JSON config ({e})"
    extra = []
    if taps is None:
        notes.append("target layers not recorded")
    elif taps and (min(taps) < 0 or max(taps) >= trunk.trunk_layers):
        extra.append((False, f"target layers {','.join(map(str, taps))} reach layer {max(taps)}, the trunk has "
                             f"{trunk.trunk_layers} layers"))
    else:
        notes.append(f"taps trunk layers {','.join(map(str, taps))}")
    return _fits(trunk, _Geometry(hidden, vocab, extra, notes, path.name))


def drafter_fits(trunk: ShardPieces, mtp_rt_dir: Path | None = None, dflash2_cfg: Path | None = None,
                 mtp_file: ShardPieces | None = None) -> list[tuple[str, bool | None, str]]:
    """One row per given drafter - (kind, fits, reason) - against the trunk shard `trunk`: does a drafter built for the base
    model fit this quant?  `mtp_rt_dir` is a tools/mtp_qwen4_rt.py runtime dir, `dflash2_cfg` a DFlash2 config.json or .pack,
    `mtp_file` a raw mtp-*.gguf's inspected pieces (a repo's pure MTP block, not a built runtime).  fits is None when the
    drafter's geometry is not recorded (unknown, not a mismatch)."""
    rows = []
    if mtp_rt_dir is not None:
        rows.append(("mtp", *_mtp_rt_fits(trunk, Path(mtp_rt_dir))))
    if dflash2_cfg is not None:
        rows.append(("dflash2", *_dflash2_fits(trunk, Path(dflash2_cfg))))
    if mtp_file is not None:
        rows.append(("mtp (raw)", *raw_mtp_fits(trunk, mtp_file)))
    return rows


def raw_mtp_fits(trunk: ShardPieces, mtp: ShardPieces) -> tuple[bool | None, str]:
    """A raw mtp-*.gguf (a repo's pure MTP block, e.g. an unsloth sidecar) against this trunk: the geometry has to
    match, and when the trunk's own in-file MTP is on disk, its nextn depth has to match too - the staleness check
    the built runtimes get from source.txt, for the loose files.  Not a pure MTP block: unknown (the row says so)."""
    if mtp.trunk_blocks or not mtp.has_infile_mtp:
        return None, f"not a pure MTP block ({mtp.trunk_blocks} trunk blocks in it)"
    if mtp.hidden_size != trunk.hidden_size or (mtp.vocab_size and trunk.vocab_size
                                                and mtp.vocab_size != trunk.vocab_size):
        return False, (f"geometry does not fit this trunk (hidden {mtp.hidden_size} vs {trunk.hidden_size}, "
                       f"vocab {mtp.vocab_size} vs {trunk.vocab_size})")
    if trunk.has_infile_mtp and mtp.nextn_predict_layers != trunk.nextn_predict_layers:
        return False, (f"nextn depth {mtp.nextn_predict_layers} vs the trunk's own block "
                       f"{trunk.nextn_predict_layers}: an older or newer MTP than this trunk carries - stale")
    return True, (f"pure MTP block, nextn {mtp.nextn_predict_layers}, geometry fits"
                  + ("; matches the trunk's own block" if trunk.has_infile_mtp else ""))


def engram_table_ok(path: Path | str) -> tuple[bool | None, str]:
    """Whether `path` is a complete, usable per-layer n-gram (engram / PLE) table, judged by content - the table tensor, a sane
    shape, an encoding the engine reads, a byte size that holds all of it - never by name (people rename these files)."""
    path = Path(path)
    try:
        m = read_gguf_meta(path)
    except ValueError as e:
        return False, f"{e} - not an engram table"
    except OSError as e:
        return None, f"could not read {path.name}: {e}"
    table = [n for n in m.tensors if n in ENGRAM_TABLE_TENSORS]
    if not table:
        held = f" ({len(m.tensors)} other tensors, {m.arch or 'no architecture key'})" if m.tensors else " (no tensors at all)"
        return False, f"{path.name}: no {ENGRAM_TABLE_TENSORS[0]} tensor{held}"
    name = table[0]
    dims, dtype = m.tensors[name]
    t = next(x for x in m.reader.tensors if x.name == name)
    what = f"{name} {list(dims)} {dtype}"
    if dtype == "I8":
        fmt = m.kv.get("strata.ple.format")
        if fmt != ENGRAM_FP8_FORMAT:
            return False, f"{path.name}: {what} is I8 without strata.ple.format {ENGRAM_FP8_FORMAT} ({fmt!r}): the engine cannot read it"
        what += f" (strata.ple.format {fmt})"
    elif dtype not in ENGRAM_TABLE_TYPES:
        return False, f"{path.name}: {what} - {dtype} is not a table encoding the engine reads ({', '.join(ENGRAM_TABLE_TYPES)})"
    if len(dims) != 2 or min(dims) <= 0:
        return False, f"{path.name}: {what} is not a 2-D table"
    want = m.kv.get(f"{m.arch}.embedding_length_per_layer_input") if m.arch else None
    if want is not None and dims[0] != want:
        return False, f"{path.name}: the table is {dims[0]} wide, {m.arch}.embedding_length_per_layer_input is {want}"
    need = t.expected_bytes()
    if need is None:
        return None, f"{path.name}: {what} - its byte size does not follow from the block geometry, completeness unknown"
    end = m.data_start + t.offset + need
    split = f"split.no {m.kv.get('split.no')}, split.count {m.kv.get('split.count')}"
    others = len(m.tensors) - 1
    head = f"{path.name}: {what}, {need:,} bytes of table"
    if m.size < end:
        return False, f"{head} but the file is {m.size:,} bytes - truncated, {end - m.size:,} bytes short ({split})"
    tail = f"; {m.size - end:,} trailing bytes beyond the table" if m.size > end else ""
    more = f"; {others} other tensors" if others else ""
    return True, f"{head}, the {m.size:,}-byte file holds all of it ({split}{more}{tail})"
