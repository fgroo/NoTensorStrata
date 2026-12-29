"""tools/test_pieces.py - the pieces of a model's shards (strata_control/pieces.py): the in-file MTP block, the per-layer n-gram
("engram" / PLE) table, whether a drafter fits a quant, and what an engram file is.

    cd terminal && python3 tools/test_pieces.py [-v] [--real]

Tiny synthetic GGUFs are written here with the standard library alone (header, metadata of every GGUF type, a tensor directory,
zero payloads): (a) a shard with an in-file MTP block, (b) one without, (c) one carrying an engram table, (d) every metadata
scalar and array type round-tripping through the reader.  With --real, the read-only Qwen4-35B-A3B archive under
the models root (STRATA_MODELS_ROOT) is inspected (headers only, nothing is copied) and the pieces of its files and drafters are printed.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from strata_control import pieces as P  # noqa: E402
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402

REAL = "--real" in sys.argv
ARCHIVE = Path(os.environ.get("STRATA_MODELS_ROOT", "models")) / "qwen4-35b-a3b"

MAGIC = 0x46554747
F32, Q8_0, IQ4_NL, I8, BF16 = 0, 8, 20, 24, 30
U8, I8_, U16, I16_, U32, I32_, F32T, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALARS = {U8: ("B", 7), I8_: ("b", -3), U16: ("H", 0xBEEF), I16_: ("h", -1234), U32: ("I", 10000019), I32_: ("i", -5),
           F32T: ("f", 1.5), BOOL: ("?", True), U64: ("Q", 2 ** 40 + 1), I64: ("q", -(2 ** 40)), F64: ("d", 2.5)}


# ------------------------------------------------------------------ a minimal GGUF v3 writer (stdlib)
def gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key: str, tid: int, payload: bytes) -> bytes:
    return gstr(key) + struct.pack("<I", tid) + payload


def arr(elem_tid: int, elems: bytes, n: int) -> bytes:
    return struct.pack("<IQ", elem_tid, n) + elems


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def nbytes(dims, tid: int) -> int:
    elems = 1
    for d in dims:
        elems *= d
    per, block = BLOCK_GEOMETRY[GGML_TYPES[tid]]
    return elems // per * block


def header_bytes(kvs, tensors, align: int = 32) -> int:
    """The byte length of what write_gguf writes before the payloads: the header, the directory, the alignment padding."""
    n = 24 + sum(len(k) for k in kvs)
    for name, dims, _ in tensors:
        n += 8 + len(name.encode()) + 4 + 8 * len(dims) + 4 + 8
    return (n + align - 1) // align * align


def write_gguf(path: Path, kvs, tensors, align: int = 32) -> int:
    """`tensors`: (name, dims, ggml type id) entries; each gets its aligned offset and a zero payload of the type's size.
    Returns the file size."""
    directory, body, off = b"", b"", 0
    for name, dims, tid in tensors:
        pad = (-off) % align
        body += b"\0" * pad
        off += pad
        directory += gstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tid, off)
        n = nbytes(dims, tid)
        body += b"\0" * n
        off += n
    head = struct.pack("<IIQQ", MAGIC, 3, len(tensors), len(kvs)) + b"".join(kvs) + directory
    head += b"\0" * ((-len(head)) % align)
    data = head + body
    path.write_bytes(data)
    return len(data)


def model_kvs(arch: str = "qwen4exp", block_count: int = 3, nextn: int | None = 1, tokens: int = 100, expert_count: bool = True):
    kvs = [kv("general.architecture", STRING, gstr(arch)), kv(f"{arch}.block_count", U32, u32(block_count))]
    if nextn is not None:
        kvs.append(kv(f"{arch}.nextn_predict_layers", U32, u32(nextn)))
    if expert_count:
        kvs.append(kv(f"{arch}.expert_count", U32, u32(8)))
    kvs += [kv(f"{arch}.embedding_length", U32, u32(16)), kv(f"{arch}.embedding_length_per_layer_input", U32, u32(128)),
            kv(f"{arch}.ple.layers", ARRAY, arr(U32, u32(1), 1)),
            kv("tokenizer.ggml.tokens", ARRAY, arr(STRING, b"".join(gstr(f"t{i}") for i in range(tokens)), tokens))]
    return kvs


def model_tensors(block_count: int, nextn: int, mtp_block: bool = True, engram_width: int | None = None, exps: bool = False):
    trunk = block_count - nextn
    t = [(f"blk.{l}.attn_q.weight", [16, 16], F32) for l in range(trunk)]
    if exps:
        t.append(("blk.0.ffn_gate_exps.weight", [16, 8, 8], F32))      # ne = [hidden, ff, experts]
    if nextn and mtp_block:
        t += [(f"blk.{trunk}.attn_q.weight", [16, 16], F32), (f"blk.{trunk}.nextn.eh_proj.weight", [32, 16], F32)]
    t += [("token_embd.weight", [16, 100], F32), ("output.weight", [16, 100], F32)]
    if engram_width:
        t.append(("per_layer_token_embd.weight", [engram_width, 64], Q8_0))
    return t


def write_model(path: Path, block_count: int = 3, nextn: int | None = 1, mtp_block: bool = True, engram_width: int | None = None,
                expert_count: bool = True, exps: bool = False) -> int:
    return write_gguf(path, model_kvs(block_count=block_count, nextn=nextn, expert_count=expert_count),
                      model_tensors(block_count, nextn or 0, mtp_block, engram_width, exps))


def write_table_shard(path: Path, width: int = 128, rows: int = 64, tid: int = Q8_0, extra_kvs=()) -> int:
    """A table-only shard in the publishers' layout: no architecture key, the split.* keys, the one tensor."""
    kvs = [kv("split.no", U32, u32(1)), kv("split.count", U32, u32(2)), kv("split.tensors.count", U32, u32(12)), *extra_kvs]
    return write_gguf(path, kvs, [("per_layer_token_embd.weight", [width, rows], tid)])


def write_mtp_rt(d: Path, hidden: int = 16, vocab: int = 100, n_embd: int | None = None, with_experts: bool = True) -> None:
    """tools/mtp_qwen4_rt.py's runtime dir: dense.txt lines `name kind rows cols offset bytes`, experts.txt `key value` lines."""
    d.mkdir()
    n = nbytes([hidden, hidden], Q8_0)
    v = nbytes([vocab, hidden], Q8_0)
    rows = [("fc_embedding.weight", "q8_0", hidden, hidden, 0, n), ("pre_fc_norm_embedding.weight", "f32", 1, hidden, n, 4 * hidden),
            ("token_embd.weight", "q8_0", vocab, hidden, n + 4 * hidden, v), ("output.weight", "q8_0", vocab, hidden, 2 * n, v)]
    (d / "dense.txt").write_text("".join("%s %s %d %d %d %d\n" % r for r in rows), encoding="utf-8")
    if with_experts:
        (d / "experts.txt").write_text(f"format native\ngu_type 8\nd_type 8\nn_expert 8\nn_embd {n_embd or hidden}\nn_ff 8\nblob_bytes 0\n",
                                       encoding="utf-8")


def write_dflash2_config(path: Path, hidden: int = 16, vocab: int = 100, taps=(0, 1), layers: int = 5) -> None:
    path.write_text(json.dumps({"hidden_size": hidden, "vocab_size": vocab, "num_hidden_layers": layers, "model_type": "qwen3",
                                "architectures": ["DFlash2DraftModel"], "dflash_config": {"target_layer_ids": list(taps)}}), encoding="utf-8")


def write_dflash2_pack(path: Path, hidden: int = 16, vocab: int = 100, taps=(0, 1), layers: int = 5, source: str = "test/DFlash2") -> None:
    """tools/dflash2_pack.py's DF2P layout: magic, u32 version, u32 index length, a text index padded so the data starts on a 4096 multiple."""
    lines = [f"cfg hidden {hidden}", f"cfg layers {layers}", f"cfg vocab {vocab}", f"cfg taps {','.join(map(str, taps))}",
             f"cfg source {source}", "t fc.weight q8_0 16 16 0 1088", "end"]
    idx = ("\n".join(lines) + "\n").encode()
    idx += b" " * ((-(len(idx) + 12)) % 4096)
    path.write_bytes(b"DF2P" + struct.pack("<II", 1, len(idx)) + idx)


# ------------------------------------------------------------------ tests
class Reader(unittest.TestCase):
    def test_every_metadata_type_round_trips(self):                        # (d)
        kvs = [kv(f"scalar.{t}", t, struct.pack(fmt, v)) for t, (fmt, v) in SCALARS.items()]
        kvs += [kv(f"array.{t}", ARRAY, arr(t, struct.pack(f"<3{fmt}", v, v, v), 3)) for t, (fmt, v) in SCALARS.items()]
        kvs += [kv("scalar.string", STRING, gstr("qwen4exp")), kv("array.string", ARRAY, arr(STRING, gstr("a") + gstr("bb"), 2))]
        kvs += [kv("general.architecture", STRING, gstr("qwen4exp")), kv("qwen4exp.block_count", U32, u32(2)),
                kv("qwen4exp.embedding_length", U32, u32(16)), kv("tokenizer.ggml.tokens", ARRAY, arr(STRING, gstr("x") * 7, 7))]
        tensors = [("blk.0.attn_q.weight", [16, 16], F32), ("blk.0.attn_v.weight", [16, 32], Q8_0)]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "types.gguf"
            size = write_gguf(path, kvs, tensors)
            m = P.read_gguf_meta(path)
        for t, (fmt, v) in SCALARS.items():
            self.assertEqual(m.kv[f"scalar.{t}"], v, f"scalar type {t}")
            self.assertIs(type(m.kv[f"scalar.{t}"]), type(v), f"scalar type {t} keeps its Python type")
            self.assertEqual(m.kv[f"array.{t}"], [v] * 3, f"array of type {t}")
        self.assertEqual(m.kv["scalar.string"], "qwen4exp")
        self.assertEqual(m.kv["array.string"], ["a", "bb"])
        self.assertEqual(m.kv["tokenizer.ggml.tokens"], ["x"] * 7)
        self.assertEqual(list(m.tensors), ["blk.0.attn_q.weight", "blk.0.attn_v.weight"])         # file order kept
        self.assertEqual(m.tensors["blk.0.attn_v.weight"], ((16, 32), "Q8_0"))
        self.assertEqual((m.arch, m.block_count, m.nextn_predict_layers, m.trunk_layers), ("qwen4exp", 2, 0, 2))
        self.assertEqual((m.size, m.data_start), (size, header_bytes(kvs, tensors)))
        self.assertEqual(m.path, path)


class Shard(unittest.TestCase):
    def test_shard_with_infile_mtp(self):                                   # (a)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.gguf"
            size = write_model(path)
            s = P.inspect_shard(path)
        self.assertEqual((s.arch, s.block_count, s.nextn_predict_layers, s.trunk_layers), ("qwen4exp", 3, 1, 2))
        self.assertTrue(s.has_infile_mtp)
        self.assertEqual((s.mtp_block_tensors, s.mtp_nextn_tensors), (2, 1))
        self.assertEqual(s.trunk_blocks, 2)
        self.assertFalse(s.has_engram_table)
        self.assertEqual(s.engram_tensors, [])
        self.assertTrue(s.uses_engram)
        self.assertEqual((s.hidden_size, s.vocab_size, s.vocab_source), (16, 100, "tokenizer.ggml.tokens"))
        self.assertEqual((s.embedding_dims, s.output_dims), ((16, 100), (16, 100)))
        self.assertEqual((s.expert_count, s.expert_count_source), (8, "qwen4exp.expert_count"))
        self.assertEqual(s.dtypes, ["F32"])
        self.assertEqual((s.size, s.path), (size, path))
        text = "\n".join(s.summary_lines())
        self.assertIn("block_count 3 = 2 trunk layers + 1 MTP (nextn_predict_layers)", text)
        self.assertIn("in-file MTP block: yes - blk.2 has 2 tensors, 1 of them blk.2.nextn.*", text)
        self.assertIn("not in this file (the model uses one: qwen4exp.ple.* keys)", text)
        self.assertIn("hidden 16, vocab 100 (tokenizer.ggml.tokens), experts 8 (qwen4exp.expert_count)", text)

    def test_shard_without_mtp(self):                                       # (b)
        with tempfile.TemporaryDirectory() as td:
            plain_path, cut_path = Path(td) / "plain.gguf", Path(td) / "cut.gguf"
            write_model(plain_path, nextn=0, block_count=2)
            write_model(cut_path, nextn=1, mtp_block=False)
            plain, cut = P.inspect_shard(plain_path), P.inspect_shard(cut_path)
        self.assertEqual((plain.block_count, plain.nextn_predict_layers, plain.trunk_layers), (2, 0, 2))
        self.assertFalse(plain.has_infile_mtp)
        self.assertEqual((cut.block_count, cut.nextn_predict_layers, cut.trunk_layers), (3, 1, 2))
        self.assertFalse(cut.has_infile_mtp)                                # nextn says 1, but blk.2 is not there
        self.assertEqual(cut.mtp_block_tensors, 0)
        self.assertIn("in-file MTP block: no (nextn_predict_layers 0)", "\n".join(plain.summary_lines()))
        self.assertIn("nextn_predict_layers is 1 but blk.2 has no tensors here", "\n".join(cut.summary_lines()))

    def test_expert_count_from_the_ffn_tensor_shape(self):
        with tempfile.TemporaryDirectory() as td:
            write_model(Path(td) / "e.gguf", expert_count=False, exps=True)
            s = P.inspect_shard(Path(td) / "e.gguf")
        self.assertEqual((s.expert_count, s.expert_count_source), (8, "blk.0.ffn_gate_exps.weight"))

    def test_vocab_from_arch_vocab_size_when_there_is_no_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            kvs = [kv("general.architecture", STRING, gstr("qwen4exp")), kv("qwen4exp.block_count", U32, u32(1)),
                   kv("qwen4exp.vocab_size", U32, u32(321))]
            write_gguf(Path(td) / "v.gguf", kvs, [("blk.0.attn_q.weight", [16, 16], F32)])
            s = P.inspect_shard(Path(td) / "v.gguf")
        self.assertEqual((s.vocab_size, s.vocab_source), (321, "qwen4exp.vocab_size"))

    def test_shard_with_engram_table(self):                                 # (c)
        with tempfile.TemporaryDirectory() as td:
            table, both = Path(td) / "table.gguf", Path(td) / "both.gguf"
            size = write_table_shard(table)
            write_model(both, engram_width=128)
            s, inline = P.inspect_shard(table), P.inspect_shard(both)
        self.assertEqual((s.arch, s.block_count, s.nextn_predict_layers, s.trunk_layers), (None, 0, 0, 0))
        self.assertTrue(s.has_engram_table)
        self.assertEqual(s.engram_tensors, ["per_layer_token_embd.weight"])
        self.assertEqual(s.meta.tensors["per_layer_token_embd.weight"], ((128, 64), "Q8_0"))
        self.assertEqual((s.hidden_size, s.vocab_size, s.vocab_source), (None, None, None))
        self.assertEqual(s.dtypes, ["Q8_0"])
        self.assertEqual(s.size, size)
        text = "\n".join(s.summary_lines())
        self.assertIn("table.gguf: no architecture key (a table-only shard?)", text)
        self.assertIn("engram (per-layer n-gram / PLE) table: yes - per_layer_token_embd.weight [128, 64] Q8_0", text)
        self.assertIn("hidden None, vocab none, experts none", text)
        self.assertTrue(inline.has_engram_table)
        self.assertTrue(inline.has_infile_mtp)                              # a trunk and the table in one file

    def test_not_a_gguf_is_a_value_error_naming_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "junk.gguf"
            path.write_bytes(b"not a gguf at all")
            with self.assertRaises(ValueError) as cm:
                P.read_gguf_meta(path)
            self.assertIn("junk.gguf", str(cm.exception))


class Quant(unittest.TestCase):
    def test_two_shard_quant(self):
        with tempfile.TemporaryDirectory() as td:
            a, c = Path(td) / "m-00001-of-00002.gguf", Path(td) / "m-00002-of-00002.gguf"
            write_model(a)
            write_table_shard(c)
            q = P.inspect_quant([a, c])
        self.assertEqual((q.arch, q.block_count, q.trunk_layers, q.hidden_size, q.vocab_size), ("qwen4exp", 3, 2, 16, 100))
        self.assertEqual(q.trunk_blocks, 2)
        self.assertEqual(q.mtp_shard, a)
        self.assertEqual(q.engram_shard, c)
        self.assertEqual(q.engram_table, ("per_layer_token_embd.weight", (128, 64), "Q8_0"))
        self.assertEqual(q.problems, [])
        text = "\n".join(q.summary_lines())
        self.assertIn("qwen4exp quant, 2 shard(s): block_count 3 = 2 trunk + 1 MTP, hidden 16, vocab 100, experts 8", text)
        self.assertIn("trunk: present - 2 of 2 blocks in m-00001-of-00002.gguf", text)
        self.assertIn("in-file MTP block: m-00001-of-00002.gguf (blk.2: 2 tensors, 1 nextn)", text)
        self.assertIn("engram table: m-00002-of-00002.gguf (per_layer_token_embd.weight [128, 64] Q8_0)", text)
        self.assertIn("dtypes: F32, Q8_0", text)
        self.assertIn("problems: none", text)

    def test_missing_table_and_wrong_width_are_problems(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "m-00001-of-00002.gguf"
            write_model(a)
            alone = P.inspect_quant([a])
            narrow = Path(td) / "narrow.gguf"
            write_table_shard(narrow, width=64)
            wide = P.inspect_quant([a, narrow])
            other = Path(td) / "m-00003.gguf"
            write_model(other, nextn=0, block_count=4)
            mixed = P.inspect_quant([a, other])
            broken = Path(td) / "broken.gguf"
            broken.write_bytes(struct.pack("<IIQQ", MAGIC, 3, 1, 0))    # a v3 header whose tensor directory is cut off
            unreadable = P.inspect_quant([a, broken])
        self.assertEqual(alone.problems, ["the model uses a per-layer n-gram table (qwen4exp.ple.*) but no shard holds "
                                          "per_layer_token_embd.weight: add the quant's last shard or point at an engram table "
                                          "(engram_table_ok says whether a file is one)"])
        self.assertEqual(wide.problems, ["narrow.gguf: the table is 64 wide, qwen4exp.embedding_length_per_layer_input is 128"])
        self.assertEqual(mixed.problems, ["m-00003.gguf: block_count 4 differs from m-00001-of-00002.gguf (3)",
                                          "the model uses a per-layer n-gram table (qwen4exp.ple.*) but no shard holds "
                                          "per_layer_token_embd.weight: add the quant's last shard or point at an engram table "
                                          "(engram_table_ok says whether a file is one)"])
        self.assertEqual(len(unreadable.problems), 2)                      # the unreadable shard, and the table still missing
        self.assertEqual(unreadable.problems[0], "broken.gguf: 1 tensors cannot fit in the 0 bytes left")
        self.assertEqual(len(unreadable.shards), 1)                        # the good shard is still described

    def test_trunk_view_without_mtp_or_table(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "trunk.gguf"
            write_model(a, nextn=0, block_count=2)
            q = P.inspect_quant([a])
        self.assertEqual((q.nextn_predict_layers, q.mtp_shard, q.engram_shard), (0, None, None))
        self.assertIn("in-file MTP block: none (nextn_predict_layers 0)", "\n".join(q.summary_lines()))
        self.assertEqual(len(q.problems), 1)                                # the model still needs its table elsewhere


class Drafters(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.trunk_path = self.d / "m-00001-of-00002.gguf"
        write_model(self.trunk_path)                                        # hidden 16, vocab 100, 2 trunk layers
        self.trunk = P.inspect_shard(self.trunk_path)

    def test_mtp_runtime_fits_mismatches_and_unknown(self):
        write_mtp_rt(self.d / "rt")
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "rt")[0]
        self.assertEqual(fits, True)
        self.assertEqual(why, "fits: same base model (hidden 16, vocab 100 as the qwen4exp trunk with 2 trunk layers; "
                              "1 MTP block; architecture not recorded in the runtime dir)")
        write_mtp_rt(self.d / "rt-vocab", vocab=152064)
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "rt-vocab")[0]
        self.assertEqual((fits, why), (False, "does not fit m-00001-of-00002.gguf: vocab 152064 vs 100"))
        write_mtp_rt(self.d / "rt-hidden", hidden=32)
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "rt-hidden")[0]
        self.assertEqual(why, "does not fit m-00001-of-00002.gguf: hidden 32 vs 16")
        write_mtp_rt(self.d / "rt-inconsistent", n_embd=64)
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "rt-inconsistent")[0]
        self.assertEqual((fits, why), (False, "does not fit m-00001-of-00002.gguf: the runtime dir is inconsistent: "
                                              "experts.txt n_embd 64 vs dense.txt hidden 16"))
        write_mtp_rt(self.d / "rt-noexperts", with_experts=False)
        self.assertTrue(P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "rt-noexperts")[0][1])
        (self.d / "empty").mkdir()
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "empty")[0]
        self.assertIsNone(fits)
        self.assertEqual(why, f"unknown: {self.d / 'empty'} is not an mtp_qwen4_rt.py runtime dir (no dense.txt)")
        (self.d / "novocab").mkdir()
        (self.d / "novocab" / "dense.txt").write_text("fc_embedding.weight q8_0 16 16 0 1088\n", encoding="utf-8")
        _, fits, why = P.drafter_fits(self.trunk, mtp_rt_dir=self.d / "novocab")[0]
        self.assertIsNone(fits)
        self.assertEqual(why, "unknown: dense.txt in novocab records no vocab")

    def test_dflash2_config_and_pack(self):
        write_dflash2_config(self.d / "config.json", taps=[0, 1])
        rows = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "config.json")
        self.assertEqual(rows, [("dflash2", True, "fits: same base model (hidden 16, vocab 100 as the qwen4exp trunk with 2 trunk "
                                                 "layers; a DFlash2 config.json; taps trunk layers 0,1)")])
        write_dflash2_config(self.d / "config-taps.json", taps=[0, 5])
        _, fits, why = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "config-taps.json")[0]
        self.assertEqual((fits, why), (False, "does not fit m-00001-of-00002.gguf: target layers 0,5 reach layer 5, the trunk has 2 layers"))
        write_dflash2_pack(self.d / "q4.pack", taps=[1])
        _, fits, why = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "q4.pack")[0]
        self.assertEqual((fits, why), (True, "fits: same base model (hidden 16, vocab 100 as the qwen4exp trunk with 2 trunk layers; "
                                             "a DFlash2 pack (test/DFlash2); taps trunk layers 1)"))
        write_dflash2_pack(self.d / "q8.pack", vocab=152064, taps=[0])
        _, fits, why = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "q8.pack")[0]
        self.assertEqual(why, "does not fit m-00001-of-00002.gguf: vocab 152064 vs 100")
        (self.d / "no-taps.json").write_text(json.dumps({"hidden_size": 16, "vocab_size": 100}), encoding="utf-8")
        _, fits, why = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "no-taps.json")[0]
        self.assertEqual((fits, why), (True, "fits: same base model (hidden 16, vocab 100 as the qwen4exp trunk with 2 trunk layers; "
                                             "a DFlash2 config.json; target layers not recorded)"))
        (self.d / "neither").write_bytes(b"PK\x03\x04 not a pack, not json")
        _, fits, why = P.drafter_fits(self.trunk, dflash2_cfg=self.d / "neither")[0]
        self.assertIsNone(fits)
        self.assertIn("unknown: neither is neither a DF2P pack nor a JSON config", why)

    def test_one_row_per_drafter_and_unknown_trunk(self):
        write_mtp_rt(self.d / "rt")
        write_dflash2_config(self.d / "config.json")
        rows = P.drafter_fits(self.trunk, self.d / "rt", self.d / "config.json")
        self.assertEqual([r[0] for r in rows], ["mtp", "dflash2"])
        self.assertTrue(all(r[1] for r in rows))
        bare = Path(self.d) / "bare.gguf"
        write_gguf(bare, [kv("general.architecture", STRING, gstr("qwen4exp")), kv("qwen4exp.block_count", U32, u32(2))],
                   [("blk.0.attn_q.weight", [16, 16], F32)])
        _, fits, why = P.drafter_fits(P.inspect_shard(bare), dflash2_cfg=self.d / "config.json")[0]
        self.assertIsNone(fits)
        self.assertEqual(why, "unknown: bare.gguf records no hidden size or vocab")


class EngramTable(unittest.TestCase):
    def test_complete_truncated_and_not_a_table(self):
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "renamed-by-a-user.gguf"                 # the name is not consulted
            size = write_table_shard(good)
            self.assertEqual(size, 192 + 8704)                        # a 32-aligned header, then 128 x 64 Q8_0 = 256 blocks x 34 B
            ok, why = P.engram_table_ok(good)
            self.assertEqual(ok, True)
            self.assertEqual(why, "renamed-by-a-user.gguf: per_layer_token_embd.weight [128, 64] Q8_0, 8,704 bytes of table, "
                                  "the 8,896-byte file holds all of it (split.no 1, split.count 2)")
            short = Path(td) / "short.gguf"
            short.write_bytes(good.read_bytes()[:-256])
            ok, why = P.engram_table_ok(short)
            self.assertEqual(ok, False)
            self.assertEqual(why, "short.gguf: per_layer_token_embd.weight [128, 64] Q8_0, 8,704 bytes of table but the file is "
                                  "8,640 bytes - truncated, 256 bytes short (split.no 1, split.count 2)")
            long_ = Path(td) / "long.gguf"
            long_.write_bytes(good.read_bytes() + b"\0" * 16)
            ok, why = P.engram_table_ok(long_)
            self.assertEqual(ok, True)
            self.assertTrue(why.endswith("(split.no 1, split.count 2; 16 trailing bytes beyond the table)"), why)
            trunk = Path(td) / "trunk.gguf"
            write_model(trunk)
            ok, why = P.engram_table_ok(trunk)
            self.assertEqual(ok, False)
            self.assertEqual(why, "trunk.gguf: no per_layer_token_embd.weight tensor (6 other tensors, qwen4exp)")
            junk = Path(td) / "junk.gguf"
            junk.write_bytes(struct.pack("<IIQQ", MAGIC, 3, 0, 0))      # a valid v3 header with nothing in it
            ok, why = P.engram_table_ok(junk)
            self.assertEqual(ok, False)
            self.assertEqual(why, "junk.gguf: no per_layer_token_embd.weight tensor (no tensors at all)")
            notgguf = Path(td) / "notgguf.bin"
            notgguf.write_bytes(b"PK\x03\x04")
            ok, why = P.engram_table_ok(notgguf)
            self.assertEqual(ok, False)
            self.assertEqual(why, "notgguf.bin: not a GGUF file (magic 0x4034b50) - not an engram table")

    def test_types_and_shapes_the_engine_reads(self):
        with tempfile.TemporaryDirectory() as td:
            plain_i8 = Path(td) / "i8.gguf"
            write_table_shard(plain_i8, tid=I8)
            ok, why = P.engram_table_ok(plain_i8)
            self.assertEqual(ok, False)
            self.assertEqual(why, "i8.gguf: per_layer_token_embd.weight [128, 64] I8 is I8 without strata.ple.format f8_e4m3 (None): "
                                  "the engine cannot read it")
            fp8 = Path(td) / "ple-fp8.gguf"                             # tools/ple_fp8_pack.py's one-tensor file
            write_gguf(fp8, [kv("general.architecture", STRING, gstr("strata-ple")), kv("strata.ple.format", STRING, gstr("f8_e4m3")),
                             kv("strata.ple.scale", F32T, struct.pack("<f", 0.5))],
                       [("per_layer_token_embd.weight", [160, 32], I8)])
            ok, why = P.engram_table_ok(fp8)
            self.assertEqual(ok, True)
            self.assertEqual(why, "ple-fp8.gguf: per_layer_token_embd.weight [160, 32] I8 (strata.ple.format f8_e4m3), 5,120 bytes "
                                  "of table, the 5,344-byte file holds all of it (split.no None, split.count None)")
            narrow = Path(td) / "narrow.gguf"
            write_gguf(narrow, model_kvs(block_count=0, nextn=0), [("per_layer_token_embd.weight", [64, 8], Q8_0)])
            ok, why = P.engram_table_ok(narrow)
            self.assertEqual(ok, False)
            self.assertEqual(why, "narrow.gguf: the table is 64 wide, qwen4exp.embedding_length_per_layer_input is 128")
            f32 = Path(td) / "f32.gguf"
            write_table_shard(f32, tid=F32)
            ok, why = P.engram_table_ok(f32)
            self.assertEqual(ok, False)
            self.assertEqual(why, "f32.gguf: per_layer_token_embd.weight [128, 64] F32 - F32 is not a table encoding the engine "
                                  "reads (IQ4_NL, Q4_0, Q5_0, Q5_1, Q8_0, BF16, I8)")
            flat = Path(td) / "flat.gguf"
            write_table_shard(flat, tid=I8, extra_kvs=[kv("strata.ple.format", STRING, gstr("f8_e4m3"))])
            self.assertTrue(P.engram_table_ok(flat)[0])
            ragged = Path(td) / "ragged.gguf"                  # 130 x 7 = 910 values: not whole Q8_0 blocks
            write_table_shard(ragged, width=130, rows=7)
            ok, why = P.engram_table_ok(ragged)
            self.assertIsNone(ok)
            self.assertEqual(why, "ragged.gguf: per_layer_token_embd.weight [130, 7] Q8_0 - its byte size does not follow from "
                                  "the block geometry, completeness unknown")


# ------------------------------------------------------------------ the real archive (headers only)
class RealArchive(unittest.TestCase):
    @unittest.skipUnless(REAL and ARCHIVE.is_dir(), "pass --real with STRATA_MODELS_ROOT pointing at the mounted archive")
    def test_real_files(self):
        ud = sorted((ARCHIVE / "UD-IQ3_XXS").glob("*.gguf"))
        gsq = sorted((ARCHIVE / "GSQ-RCO").glob("*.gguf"))
        mtp = ARCHIVE / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
        pdl = ARCHIVE / "engram" / "Qwen4-35B-A3B-engram-Q8_0.pdl.gguf_file"
        trunk40 = sorted((ARCHIVE / "strata").glob("trunk40-*.gguf"))
        print("\n== shards")
        for p in [*ud, *gsq, mtp, *trunk40]:
            print("\n".join(P.inspect_shard(p).summary_lines()))
        print("\n== engram files (engram_table_ok)")
        for p in (pdl, ud[1], ud[0]):
            ok, why = P.engram_table_ok(p)
            print(f"  {ok!s:5s} {why}")
        print("\n== quants (inspect_quant)")
        for q in (ud, gsq, [gsq[0], pdl], trunk40):
            print("\n".join(P.inspect_quant(q).summary_lines()))
        print("\n== drafters (drafter_fits)")
        for trunk_path in (ud[0], gsq[0], trunk40[0]):
            print(f"  against {trunk_path.name}:")
            rows = P.drafter_fits(P.inspect_shard(trunk_path), ARCHIVE / "strata" / "mtp-q4-rt", ARCHIVE / "DFlash2-HF" / "config.json")
            for pack in sorted((ARCHIVE / "strata").glob("dflash2-*.pack")):
                rows += P.drafter_fits(P.inspect_shard(trunk_path), dflash2_cfg=pack)
            bak = ARCHIVE / "strata" / "mtp-q4-rt.bak-20261207"
            if bak.is_dir():
                rows += P.drafter_fits(P.inspect_shard(trunk_path), mtp_rt_dir=bak)
            for kind, fits, why in rows:
                print(f"    {kind:8s} fits={fits!s:5s} {why}")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *[a for a in sys.argv[1:] if a != "--real"]])
