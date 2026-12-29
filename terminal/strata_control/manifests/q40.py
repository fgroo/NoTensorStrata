"""Pinned Qwen4-35B-A3B (`q40`) manifest, artifact DAG, and preparation helper."""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path
from typing import Callable

from strata_control import artifact_runner, hf_fetch
from strata_control.manifests.schema import ArtifactStep, ModelManifest, QuantSpec, RemoteFileSpec

UNSLOTH_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
UNSLOTH_COMMIT = "400b9113d44de8dfb8541a690aebbeaf8f597d3b"

GSQ_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
GSQ_COMMIT = "44ffdcf79f095f919c39039aec829d7591813fe9"

DFLASH2_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH2_COMMIT = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"

# Exact engine kernel coverage from engine/src/kernels/cuda/iq_kernels.cu (~288-306, 4401-4461):
# Base GPU FMTS cover IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ4_NL(20), IQ3_S(21),
# IQ2_S(22), IQ4_XS(23), IQ1_M(29), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), Q4/Q5/Q8.
# EXPDEC (gate/up XB=64 + down16 HB=16 for q4_lite 2048x512) covers types 16, 17, 18, 21, 22, 23.
QWEN4_FILES: dict[str, RemoteFileSpec] = {
    # Unsloth Dynamic shard 1 (blk.0..39 + in-file blk.40 MTP)
    "ud_iq3_xxs_s1": RemoteFileSpec(
        id="ud_iq3_xxs_s1",
        role="shard1",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        bytes=17_214_963_808,
        sha256="baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30",
    ),
    "ud35_iq3_xxs_s1": RemoteFileSpec(
        id="ud35_iq3_xxs_s1",
        role="shard1",
        repo="",
        commit="",
        remote_path="",
        local_rel="Qwen4-35B-A3B-UD3.5-IQ3_XXS-00001-of-00002.gguf",
        bytes=17_301_864_544,
        sha256="0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4",
        local_only=True,
    ),
    "ud_iq2_s_s1": RemoteFileSpec(
        id="ud_iq2_s_s1",
        role="shard1",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        bytes=14_020_075_616,
        sha256="b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4",
    ),
    "ud_q2_k_xl_s1": RemoteFileSpec(
        id="ud_q2_k_xl_s1",
        role="shard1",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        bytes=16_161_538_144,
        sha256="f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406",
    ),
    "ud_iq3_s_s1": RemoteFileSpec(
        id="ud_iq3_s_s1",
        role="shard1",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        bytes=18_288_935_008,
        sha256="f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b",
    ),
    "ud_iq4_xs_s1": RemoteFileSpec(
        id="ud_iq4_xs_s1",
        role="shard1",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        bytes=20_516_282_464,
        sha256="9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
    ),
    # Unsloth shared shard 2 (identical 11.52 GB IQ4_NL PLE across UD-* builds)
    "ud_shard2_ple": RemoteFileSpec(
        id="ud_shard2_ple",
        role="shard2_ple",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
        bytes=11_520_258_240,
        sha256="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    # Unsloth standalone engram tables
    "engram_q8": RemoteFileSpec(
        id="engram_q8",
        role="engram",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        local_rel="Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        bytes=21_760_487_616,
        sha256="0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec",
    ),
    "engram_iq4_nl": RemoteFileSpec(
        id="engram_iq4_nl",
        role="engram",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        local_rel="Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        bytes=11_520_258_240,
        sha256="da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b",
    ),
    "engram_bf16": RemoteFileSpec(
        id="engram_bf16",
        role="engram",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
        local_rel="Qwen4-35B-A3B-engram-BF16.gguf_file",
        bytes=40_960_917_696,
        sha256="a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f",
    ),
    # ISTA-DASLab GSQ-RCO shard 1 builds (part 2 of 2 is stored separately under ngram/)
    "gsq_iq3_xxs_s1": RemoteFileSpec(
        id="gsq_iq3_xxs_s1",
        role="shard1",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        bytes=15_537_914_144,
        sha256="6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
    ),
    "gsq_iq2_s_s1": RemoteFileSpec(
        id="gsq_iq2_s_s1",
        role="shard1",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        bytes=13_386_391_840,
        sha256="d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    ),
    "gsq_q2_k_xl_s1": RemoteFileSpec(
        id="gsq_q2_k_xl_s1",
        role="shard1",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        bytes=14_462_927_136,
        sha256="a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8",
    ),
    "gsq_iq3_s_s1": RemoteFileSpec(
        id="gsq_iq3_s_s1",
        role="shard1",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        local_rel="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        bytes=16_613_949_728,
        sha256="4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6",
    ),
    "gsq_engram_q8": RemoteFileSpec(
        id="gsq_engram_q8",
        role="engram",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        local_rel="Qwen4-35B-A3B-ngram-Q8_0.gguf",
        bytes=21_760_487_616,
        sha256="537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    ),
    "gsq_engram_bf16": RemoteFileSpec(
        id="gsq_engram_bf16",
        role="engram",
        repo=GSQ_REPO,
        commit=GSQ_COMMIT,
        remote_path="ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        local_rel="Qwen4-35B-A3B-ngram-BF16.gguf",
        bytes=40_960_917_696,
        sha256="7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    ),
    # Shared drafters & vision projector
    "mtp_q8": RemoteFileSpec(
        id="mtp_q8",
        role="mtp",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        local_rel="mtp-Qwen4-35B-A3B-Q8_0.gguf",
        bytes=2_006_805_984,
        sha256="09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
    ),
    "dflash2_cfg": RemoteFileSpec(
        id="dflash2_cfg",
        role="dflash2_cfg",
        repo=DFLASH2_REPO,
        commit=DFLASH2_COMMIT,
        remote_path="config.json",
        local_rel="DFlash2-HF/config.json",
        bytes=2_072,
        sha256="62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    ),
    "dflash2_weights": RemoteFileSpec(
        id="dflash2_weights",
        role="dflash2_weights",
        repo=DFLASH2_REPO,
        commit=DFLASH2_COMMIT,
        remote_path="model.safetensors",
        local_rel="DFlash2-HF/model.safetensors",
        bytes=790_326_352,
        sha256="50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    ),
    "mmproj_f16": RemoteFileSpec(
        id="mmproj_f16",
        role="vision",
        repo=UNSLOTH_REPO,
        commit=UNSLOTH_COMMIT,
        remote_path="mmproj-F16.gguf",
        local_rel="mmproj-F16.gguf",
        bytes=899_283_200,
        sha256="3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
    ),
}

QWEN4_QUANTS: dict[str, QuantSpec] = {
    "iq3_xxs": QuantSpec(
        tag="iq3_xxs",
        display_name="Unsloth UD-IQ3_XXS",
        vendor="unsloth",
        file_ids=("ud_iq3_xxs_s1",),
        bundled_ple_id="ud_shard2_ple",
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-iq3_xxs",
        trunk_rel="strata/trunk40-iq3_xxs.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=28.74,
        experts_gib=13.20,
        status="recommended",
        status_reason="Gate-verified reference quant (stack-r1..r3); best quality/speed balance on 16 GiB RDNA2.",
        kernel_coverage="EXPDEC (IQ3_XXS/IQ4_XS) + base GPU kernels",
        expdec_covered=True,
        all_resident_16g=False,
        measured_gate="2026-12-06 stack-r1..r3 (b28a656c5): 2K-32K 1613-2129 tok/s; short 113.3-114.7, 16K 94.7-106.5, 72K 81.4-89.9 tok/s; VRAM peak 15.57 GiB",
        plain_state="the tested default: the best quality for its size on a 16 GB card",
    ),
    "gsq3xxs": QuantSpec(
        tag="gsq3xxs",
        display_name="ISTA-DASLab GSQ-RCO IQ3_XXS",
        vendor="ista-daslab",
        file_ids=("gsq_iq3_xxs_s1",),
        bundled_ple_id=None,
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-gsq3xxs",
        trunk_rel="strata/trunk40-gsq3xxs.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=37.30,
        experts_gib=11.29,
        status="tested",
        status_reason="Converted, loaded & served in dev (7,249 auto / 8,536 w/ KV streaming); no quality/gate run yet. Part 2 lives in ngram/.",
        kernel_coverage="EXPDEC (IQ2_S/IQ2_XXS/IQ2_XS) + base GPU kernels (IQ1_M)",
        expdec_covered=True,
        all_resident_16g=False,
        measured_gate="not gated (dev load check 2026-12-06)",
        plain_state="loads and serves; its quality is not scored here yet",
    ),
    "ud35_iq3_xxs": QuantSpec(
        tag="ud35_iq3_xxs",
        display_name="Unsloth UD3.5-IQ3_XXS",
        vendor="unsloth",
        file_ids=("ud35_iq3_xxs_s1",),
        bundled_ple_id=None,
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-ud35_iq3_xxs",
        trunk_rel="strata/trunk40-ud35_iq3_xxs.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=58.26,
        experts_gib=13.80,
        status="tested",
        status_reason="Local-only shard 1 packed (772 MiB dense) and smoke-served on 16 GiB RDNA2 (86.5 tok/s cold, 88.8% hit, 57/120 DFlash2); RDNA2 Q4_K down16 row-streaming (167->77 VGPR) pending engine rebuild + gate.",
        kernel_coverage="EXPDEC (IQ3_XXS/IQ3_S/IQ4_XS) + RDNA2 Q4_K down16 row-streaming",
        expdec_covered=True,
        all_resident_16g=False,
        measured_gate="smoke-served 2026-12-29 (Dec 28 engine, pre-fa899c5a5); full gate pending rebuild",
        plain_state="packed and smoke-served; full benchmark gate pending engine rebuild",
    ),
    "iq2_s": QuantSpec(
        tag="iq2_s",
        display_name="Unsloth UD-IQ2_S",
        vendor="unsloth",
        file_ids=("ud_iq2_s_s1",),
        bundled_ple_id="ud_shard2_ple",
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-iq2_s",
        trunk_rel="strata/trunk40-iq2_s.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=25.54,
        experts_gib=10.0,
        status="parity-only",
        status_reason="Kernel formats covered by GPU kernels; pack not loaded/gated end-to-end.",
        kernel_coverage="EXPDEC + base GPU kernels",
        expdec_covered=True,
        all_resident_16g=True,
        measured_gate="not gated",
        plain_state="experimental: not tested end to end here",
    ),
    "gsq2s": QuantSpec(
        tag="gsq2s",
        display_name="ISTA-DASLab GSQ-RCO IQ2_S",
        vendor="ista-daslab",
        file_ids=("gsq_iq2_s_s1",),
        bundled_ple_id=None,
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-gsq2s",
        trunk_rel="strata/trunk40-gsq2s.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=35.15,
        experts_gib=9.36,
        status="parity-only",
        status_reason="Kernel & 5-layer tensor parity passed (incl. IQ1_S type 19); full pack not served or gated yet. Part 2 lives in ngram/.",
        kernel_coverage="EXPDEC (IQ2_S/IQ2_XXS/IQ2_XS) + base GPU IQ1_S(19)/IQ1_M(29)",
        expdec_covered=False,
        all_resident_16g=True,
        measured_gate="layer parity 0 failures (2026-12-06); end-to-end not gated",
        plain_state="experimental: not tested end to end here",
    ),
    "iq4_xs": QuantSpec(
        tag="iq4_xs",
        display_name="Unsloth UD-IQ4_XS",
        vendor="unsloth",
        file_ids=("ud_iq4_xs_s1",),
        bundled_ple_id="ud_shard2_ple",
        default_ple_id="gsq_engram_bf16",
        pack_subdir="strata/pack-iq4_xs",
        trunk_rel="strata/trunk40-iq4_xs.gguf",
        pack_args=("--compat-bf16",),
        approx_download_gb=32.04,
        experts_gib=16.5,
        status="tested",
        status_reason="EXPDEC XB=64 parameterized for IQ4_XS + Qwen4 stand-in refset; heavy RAM streaming on 16 GiB.",
        kernel_coverage="EXPDEC (IQ4_XS) + base GPU kernels",
        expdec_covered=True,
        all_resident_16g=False,
        measured_gate="reference calibration only",
        plain_state="tested setup; on a 16 GB card much of it streams from RAM",
    ),
}

QWEN4_MANIFEST = ModelManifest(
    family="q40",
    title="Qwen4-35B-A3B",
    arch="qwen4exp",
    family_dir_name="qwen4-35b-a3b",
    mode_names=("q40", "q40-512k", "q40-1m", "q40mid"),
    state_file="~/.notensor/q4-setup.json",
    engine_bin="terminal/qwen4_lite/strata",
    vision_bin="terminal/build-vision/bin/strata-vision",
    config_template="terminal/serve/strata-qwen4.json",
    default_quant="iq3_xxs",
    files=QWEN4_FILES,
    quants=QWEN4_QUANTS,
)


#: Standing rule: the BF16 engram is the default for ALL Qwen4-35B-A3B quants regardless of lab/publisher
#: (the Q8_0 engram is for ALL Qwen3.8-Flash-Next quants).  Explicit --engram q8|iq4|bundled remains opt-in.
#: The n-gram table (the "engram"): one table per precision, whoever filed it.  Unsloth's engram/ and ISTA-DASLab's ngram/ carry the
#: same tensors (Q8_0: 21,760,487,616 bytes from both; BF16: 40,960,917,696), and Unsloth's second shard is the IQ4_NL table itself
#: (the same 11,520,258,240 bytes as engram/...IQ4_NL).  So a separate table is chosen by precision, and an existing one anywhere
#: under the models root is used before anything is downloaded (the owner, 08.12.: "it should work because it doesnt matter where
#: the engram comes from").  A file is recognised by its byte count and opened as a GGUF (strata_control.pieces reads its table
#: tensors where it is there); the name only guides the search.
ENGRAM_PRECISION: dict[str, str] = {
    "ud_shard2_ple": "IQ4_NL",
    "engram_iq4_nl": "IQ4_NL",
    "engram_q8": "Q8_0",
    "gsq_engram_q8": "Q8_0",
    "engram_bf16": "BF16",
    "gsq_engram_bf16": "BF16",
}
TABLE_ROLES = ("engram", "shard2_ple")


def table_ok(path: Path) -> bool:
    """Does this file hold a complete n-gram table: the GGUF's table tensors are all there (pieces.engram_table_ok), and where that
    module is not in the tree, its magic alone.  The byte count was matched before this is asked."""
    try:
        from strata_control import pieces
    except ImportError:
        pieces = None
    if pieces is not None:
        ok, _why = pieces.engram_table_ok(path)
        return bool(ok)
    with open(path, "rb") as f:
        return f.read(4) == b"GGUF"


def find_table(models_root: Path, family_dir: Path, spec: RemoteFileSpec, *, log: Callable[[str], None] = print) -> Path | None:
    """An existing table of `spec`'s precision, so that nothing is downloaded: the layout's own place first
    (family_dir / spec.local_rel), then anywhere under the models root - by the pinned file's name, then by any name that carries
    the precision ("ngram", which "engram" contains too: the reference tree has Qwen4-35B-A3B-engram-Q8_0.pdl.gguf_file).
    Complete files only: the table's byte count and a GGUF that opens.  None when there is none: the caller fetches the pinned file.
    The walk does not follow symlinked folders and steps over the build folders (strata/, DFlash2-HF/, mmproj-vision/, MTP/) at
    any depth; a file it cannot stat is skipped, never fatal."""
    precision = ENGRAM_PRECISION[spec.id]
    canonical = (family_dir / spec.local_rel).resolve()
    candidates: list[Path] = []
    pinned_name = Path(spec.remote_path).name
    seen: set[Path] = set()
    if canonical.is_file():
        candidates.append(family_dir / spec.local_rel)
        seen.add(canonical)
    for root, dirs, files in os.walk(models_root):
        dirs[:] = sorted(d for d in dirs if d not in ("strata", "DFlash2-HF", "mmproj-vision", "MTP"))
        for name in sorted(files):
            # the name only guides the search (the docstring's own rule): the pinned name, an "ngram"/precision
            # name, or ANY split shard - the UD second shard IS the table under a quant-specific name
            # (...-00002-of-00002.gguf), and the byte count + header below decide, never the name
            is_split = bool(re.search(r"-000\d+-of-", name.lower()))
            if name != pinned_name and not ("ngram" in name.lower() and precision.lower() in name.lower()) and not is_split:
                continue
            p = Path(root) / name
            try:
                key = p.resolve()
            except OSError:
                continue
            if key in seen:
                continue
            seen.add(key)
            candidates.append(p)
    where = family_dir / spec.local_rel
    for p in candidates:
        try:
            size = p.stat().st_size
        except OSError as e:                           # a link the setup recorded whose target is gone
            log(f"  [skip] {p}: {e}")
            continue
        if size == spec.bytes and table_ok(p):
            if p.resolve().parent != where.resolve().parent:
                log(f"  [warn] the {precision} n-gram table is at {p}, outside the layout: keep it at {where} (move it, or link it"
                    " there) so that every install looks the same; the setup state links to where it is")
            else:
                log(f"  [ok] {where.name}: the {precision} n-gram table, found and linked")
            return p
        log(f"  [skip] {p}: {'not a complete table' if size == spec.bytes else f'{size:,} bytes, the table is {spec.bytes:,}'}")
    return None


#: Where the MTP block written out of shard 1 sits (the runtime builder reads it there)
MTP_FROM_SHARD = "strata/mtp-from-shard.gguf"


def _pieces_of(path: Path) -> tuple[object | None, str]:
    try:
        from strata_control import pieces
    except ImportError:
        return None, "this tree has no strata_control.pieces"
    try:
        return pieces.inspect_shard(path), ""
    except (ValueError, OSError) as e:
        return None, f"not a GGUF file that opens: {e}"


def plan_from_shard(models_root: Path, *, offline: bool, local_dirs: list[Path] | None = None) -> bool:
    """What `notstrata setup q40 --plan` shows for the MTP drafter: from the shard's own block when the sidecar cannot be had
    (offline, neither at its place nor in a source folder); prepare_q40 decides for real, with the download's outcome."""
    if not offline:
        return False
    sidecar = QWEN4_FILES["mtp_q8"]
    family_dir = Path(models_root) / QWEN4_MANIFEST.family_dir_name
    if (family_dir / sidecar.local_rel).is_file():
        return False
    names = (sidecar.local_rel, sidecar.remote_path, Path(sidecar.remote_path).name)
    return not any((Path(d) / n).is_file() for d in (local_dirs or []) for n in names)


def shard_ok(path: Path) -> tuple[bool, str]:
    """Is this file the shard the steps need, whatever upload it is: a whole qwen4exp file of the 40 trunk layers - its
    header says so, where the pin only says which upload (a later Unsloth upload of the same model has the pinned size and
    another hash: the reference tree's own)."""
    p, why = _pieces_of(Path(path))
    if p is None:
        return False, why
    if (p.arch == "qwen4exp" and p.trunk_layers == 40 and p.trunk_blocks == 40
            and p.hidden_size == 2048 and p.expert_count == 256 and p.vocab_size in (None, 248320)):
        return True, (f"a whole {p.arch} file: 40 trunk layers, hidden {p.hidden_size}, experts {p.expert_count}"
                      + (", the MTP block in-file" if p.has_infile_mtp else "")
                      + (", the n-gram table in-file" if p.has_engram_table else ""))
    return False, (f"not this model's 40-layer trunk: {p.arch}, {p.trunk_layers} trunk layers, {p.trunk_blocks} blocks here, "
                   f"hidden {p.hidden_size}, vocab {p.vocab_size}, experts {p.expert_count}")


def sidecar_ok(path: Path) -> tuple[bool, str]:
    """The published MTP sidecar, whatever upload: the 41-block qwen4exp file whose last block is the MTP block."""
    p, why = _pieces_of(Path(path))
    if p is None:
        return False, why
    if p.arch == "qwen4exp" and p.block_count == 41 and p.has_infile_mtp and p.mtp_nextn_tensors >= 1 and p.trunk_blocks == 0:
        return True, f"the MTP sidecar: blk.40 with its {p.mtp_nextn_tensors} nextn tensors and no trunk"
    return False, (f"not the MTP sidecar: {p.arch}, block_count {p.block_count}, in-file MTP {p.has_infile_mtp}, "
                   f"{p.mtp_nextn_tensors} nextn tensors, {p.trunk_blocks} trunk blocks here")


def table_accepted(path: Path, spec: RemoteFileSpec) -> tuple[bool, str]:
    """The content word for a table at the layout's place whose hash is not the pin's: a complete table of this precision
    (pieces reads it), else no."""
    try:
        from strata_control import pieces
    except ImportError:
        return False, "this tree has no strata_control.pieces"
    ok, why = pieces.engram_table_ok(path)
    return bool(ok), f"the {ENGRAM_PRECISION[spec.id]} n-gram table: {why}"


#: What a file of the pinned size and another hash must be, by role, to be taken on its content
CONTENT_OK = {"shard1": shard_ok, "mtp": sidecar_ok}


@dataclasses.dataclass(frozen=True)
class Q40Plan:
    quant: QuantSpec
    ple_choice: str
    drafter: str
    vision: str
    download_mode: str
    file_specs: tuple[RemoteFileSpec, ...]
    artifact_steps: tuple[ArtifactStep, ...]
    total_download_bytes: int


@dataclasses.dataclass(frozen=True)
class Q40Result:
    family_dir: Path
    quant_tag: str
    trunk_path: Path
    pack_dir: Path
    ple_path: Path
    expert_profile: Path
    dflash2_pack: Path | None
    mtp_dir: Path | None
    draft_vocab: Path
    mmproj_path: Path | None
    executed_artifacts: tuple[str, ...]


def resolve_q40_selection(
    quant_tag: str = "iq3_xxs",
    *,
    ple: str = "auto",
    drafter: str = "dflash2",
    vision: str = "cpu",
    download_mode: str = "online",
    mtp_from_shard: bool = False,
) -> Q40Plan:
    """Resolve independent shard, n-gram/PLE, drafter, and vision choices into files + artifact steps.

    `mtp_from_shard`: the MTP drafter is built from the block inside the model's own shard 1 (every Qwen4 quant here carries
    it: tools/qwen4_split_gguf.py --mtp-out, then tools/mtp_qwen4_rt.py) instead of the published Q8_0 sidecar - what an
    offline setup does when the sidecar is not on disk.  The sidecar is the more precise drafter (the block carries the
    quant's own types; the runtime builder converts them to Q8_0)."""
    key = quant_tag.lower().strip()
    if key.startswith("ud-"):
        key = key[3:]
    if key not in QWEN4_QUANTS:
        raise ValueError(f"Unknown Qwen4 quant {quant_tag!r}; choices: {', '.join(QWEN4_QUANTS)}")
    qspec = QWEN4_QUANTS[key]

    if download_mode not in ("online", "offline"):
        raise ValueError(f"download_mode must be 'online' or 'offline', got {download_mode!r}")

    ple_norm = ple.lower().strip()
    ple_map = {
        "auto": qspec.default_ple_id,  # standing rule: BF16 engram for every Qwen4 quant regardless of lab
        "bundled": qspec.bundled_ple_id or qspec.default_ple_id,      # in-model: Unsloth's second shard; GSQ-RCO's own ngram file
        # a separate table, by precision - whoever filed it (ENGRAM_PRECISION)
        "q8": "engram_q8",
        "bf16": "engram_bf16",
        "iq4": "engram_iq4_nl",
        "engram-q8": "engram_q8",
        "engram-bf16": "engram_bf16",
        "engram-iq4": "engram_iq4_nl",
        "ngram-q8": "gsq_engram_q8",
        "ngram-bf16": "gsq_engram_bf16",
        "gsq-q8": "gsq_engram_q8",
        "gsq-bf16": "gsq_engram_bf16",
        "gsq_ngram_q8": "gsq_engram_q8",       # the legacy id spellings (pre engram rename) still resolve
        "gsq_ngram_bf16": "gsq_engram_bf16",
    }
    ple_id = ple_map.get(ple_norm)
    if not ple_id or ple_id not in QWEN4_FILES:
        raise ValueError(f"Invalid engram choice {ple!r} for {key}; choices: auto, bundled, q8, bf16, iq4")

    file_ids: list[str] = list(qspec.file_ids)
    if ple_id not in file_ids:
        file_ids.append(ple_id)

    drafter_norm = drafter.lower().strip()
    # "none" is the wizard's word (setup_cli's menu); "off" is the manifest's - the same: no drafter files, no drafter steps
    if drafter_norm == "none":
        drafter_norm = "off"
    if drafter_norm not in ("dflash2", "dflash2-q8", "mtp", "both", "off"):
        raise ValueError(f"drafter must be one of dflash2, dflash2-q8, mtp, both, none; got {drafter!r}")
    if drafter_norm in ("dflash2", "dflash2-q8", "both"):
        file_ids.extend(["dflash2_cfg", "dflash2_weights"])
    if drafter_norm in ("mtp", "both") and not mtp_from_shard:
        file_ids.append("mtp_q8")

    vis_norm = vision.lower().strip()
    if vis_norm not in ("cpu", "gpu", "on", "yes", "off", "no", "none"):
        raise ValueError(f"Invalid vision choice {vision!r}")
    if vis_norm not in ("off", "no", "none"):
        file_ids.append("mmproj_f16")

    specs = tuple(QWEN4_FILES[fid] for fid in file_ids)

    steps: list[ArtifactStep] = [
        ArtifactStep(
            id="trunk40",
            kind="script",
            inputs=(qspec.file_ids[0],),
            outputs=(qspec.trunk_rel,),
            runner="tools/qwen4_split_gguf.py",
            args=("--gguf", f"{{{qspec.file_ids[0]}}}", "--out", f"{{family_dir}}/{qspec.trunk_rel}"),
        ),
        ArtifactStep(
            id="pack",
            kind="script",
            inputs=(qspec.file_ids[0],),
            outputs=(qspec.pack_subdir,),
            runner="tools/iq_pack.py",
            args=("--gguf", f"{{family_dir}}/{qspec.trunk_rel}", "--out", f"{{family_dir}}/{qspec.pack_subdir}", *qspec.pack_args),
            check_paths=(f"{qspec.pack_subdir}/native_experts.txt", f"{qspec.pack_subdir}/tokenizer/vocab.json"),
        ),
        ArtifactStep(
            id="expert_profile",
            kind="script",
            inputs=(),
            outputs=("strata/expert-profile-q4.bin",),
            runner="tools/make_profile.py",
            args=("--no-base", "--n-layer", "40", "--n-expert", "256", "--out", "{family_dir}/strata/expert-profile-q4.bin"),
        ),
        ArtifactStep(
            id="draft_vocab",
            kind="copy_file",
            inputs=(),
            outputs=("strata/mtp-q4-rt/draft_vocab.bin",),
            runner="{terminal_dir}/data/draft_vocab.bin",
        ),
    ]
    if drafter_norm in ("dflash2", "both"):
        steps.append(
            ArtifactStep(
                id="dflash2_pack",
                kind="script",
                inputs=("dflash2_weights", "dflash2_cfg"),
                outputs=("strata/dflash2-q4-q4.pack",),
                runner="tools/dflash2_pack.py",
                args=("{dflash2_weights}", "{dflash2_cfg}", "{family_dir}/strata/dflash2-q4-q4.pack", "--q4_0"),
            )
        )
    elif drafter_norm == "dflash2-q8":
        steps.append(
            ArtifactStep(
                id="dflash2_pack_q8",
                kind="script",
                inputs=("dflash2_weights", "dflash2_cfg"),
                outputs=("strata/dflash2-q4-q8.pack",),
                runner="tools/dflash2_pack.py",
                args=("{dflash2_weights}", "{dflash2_cfg}", "{family_dir}/strata/dflash2-q4-q8.pack"),
            )
        )
    if drafter_norm in ("mtp", "both"):
        if mtp_from_shard:
            # the block is already inside shard 1: written out beside the trunk, then the runtime is built from it
            sidecar = f"{{family_dir}}/{MTP_FROM_SHARD}"
            steps.append(
                ArtifactStep(
                    id="mtp_sidecar",
                    kind="script",
                    inputs=(qspec.file_ids[0],),
                    outputs=(MTP_FROM_SHARD,),
                    runner="tools/qwen4_split_gguf.py",
                    args=("--gguf", f"{{{qspec.file_ids[0]}}}", "--mtp-out", sidecar),
                )
            )
        else:
            sidecar = "{mtp_q8}"
        steps.append(
            ArtifactStep(
                id="mtp_rt",
                kind="script",
                inputs=("mtp_from_shard",) if mtp_from_shard else ("mtp_q8",),
                outputs=("strata/mtp-q4-rt/dense.txt",),
                runner="tools/mtp_qwen4_rt.py",
                args=("--gguf", sidecar, "--out", "{family_dir}/strata/mtp-q4-rt"),
                check_paths=("strata/mtp-q4-rt/experts.bin",),
            )
        )

    total_bytes = sum(s.bytes for s in specs)
    return Q40Plan(
        quant=qspec,
        ple_choice=ple_id,
        drafter=drafter_norm,
        vision="off" if vis_norm in ("off", "no", "none") else vis_norm,
        download_mode=download_mode,
        file_specs=specs,
        artifact_steps=tuple(steps),
        total_download_bytes=total_bytes,
    )


def format_q40_matrix() -> str:
    """Render manifest-backed quant support and optimization matrix."""
    QWEN4_MANIFEST.validate()
    lines = ["Qwen4-35B-A3B supported quants (from manifests/q40.py):"]
    for q in QWEN4_QUANTS.values():
        fit = "yes" if q.all_resident_16g else "KV+experts streamed"
        lines.append(
            f"  - {q.tag:<10} [{q.status}] experts {q.experts_gib:.2f} GiB | 16GiB fit: {fit} | "
            f"{q.kernel_coverage} | gate: {q.measured_gate}"
        )
        lines.append(f"      {q.status_reason}")
    return "\n".join(lines)


def prepare_q40(
    models_root: Path,
    terminal_dir: Path,
    *,
    quant_tag: str = "iq3_xxs",
    ple: str = "auto",
    drafter: str = "dflash2",
    vision: str = "cpu",
    download_mode: str = "online",
    local_dirs: list[Path] | None = None,
    base_override: str | None = None,
    dry_run: bool = False,
    force_artifacts: bool = False,
    log: Callable[[str], None] = print,
) -> Q40Result:
    """Download/verify pinned inputs and build all required Qwen4 artifacts into `models_root/qwen4-35b-a3b`."""
    QWEN4_MANIFEST.validate()
    plan = resolve_q40_selection(
        quant_tag,
        ple=ple,
        drafter=drafter,
        vision=vision,
        download_mode=download_mode,
    )
    family_dir = Path(models_root) / QWEN4_MANIFEST.family_dir_name
    offline = download_mode == "offline"
    mtp_from_shard = False
    resolved: dict[str, Path] = {}

    def resolve(spec: RemoteFileSpec) -> Path:
        if spec.role in TABLE_ROLES:
            # the table: never a second download of what the disk already holds.  At the layout's place the pin's hash is
            # still matched (a done mark) or the file is taken on its content (an accepted mark); found elsewhere it is
            # hashed once - said to be the pinned file, or taken on its header alone - and linked where it is
            found = find_table(models_root, family_dir, spec, log=log)
            if found is not None and found.resolve() != (family_dir / spec.local_rel).resolve():
                try:
                    gb = found.stat().st_size / 1e9
                except OSError:
                    gb = 0.0
                # a found-elsewhere table is hashed once: 20-41 GiB takes a minute or two on NVMe - said,
                # or the wizard looks dead (the 10.12. review: a silent 2-minute D-state read)
                log(f"  [check] hashing {found.name} ({gb:.1f} GB, once) ...")
                got = hf_fetch.sha256_file(found)
                if got == spec.sha256:
                    log(f"  [ok] {found}: it is the pinned file, linked where it is")
                else:
                    log(f"  [warn] {found}: taken on its header alone - its hash {got[:12]}... is not the pinned "
                        f"{spec.sha256[:12]}...; linked where it is")
                return found
        return hf_fetch.fetch_file(
            spec,
            family_dir,
            offline=offline,
            local_dirs=local_dirs,
            base_override=base_override,
            dry_run=dry_run,
            log=log,
            accept_unpinned=(lambda path, spec=spec: table_accepted(path, spec)) if spec.role in TABLE_ROLES
            else CONTENT_OK.get(spec.role),
        )

    def run(these: list, *, force: bool = False) -> list[str]:
        return artifact_runner.run_artifact_steps(
            these, family_dir, terminal_dir, {"quant_tag": plan.quant.tag}, resolved,
            force=force or force_artifacts, dry_run=dry_run, log=log,
        )

    steps = list(plan.artifact_steps)

    # 11.12. outputs-first (the owner's order-flip: the disk is asked before anything is demanded).  A pinned
    # input is only fetched when a step that consumes it still has work to do: the pack, the trunk and the
    # drafters already on disk are the proof the work happened - the setup verifies the files the launch reads
    # (the n-gram table, the vision reader) and never asks for the shard the pack came from (the 10.12. wound:
    # an offline verify on a finished install died on a consumed input).
    def outputs_present(step: ArtifactStep) -> bool:
        outs = [family_dir / p for p in (*step.outputs, *step.check_paths)]
        return bool(outs) and all(p.exists() and (p.is_dir() or p.stat().st_size > 0) for p in outs)

    needed: set[str] = set()
    for step in steps:
        if force_artifacts or not outputs_present(step):
            needed.update(step.inputs)

    # the MTP runtime names the file it was built from (source.txt): a plan that builds from another file rebuilds it - the
    # one step forced, so the builder's staging keeps the old runtime until the new one is whole (the vocabulary stays)
    force_rt = False
    if plan.drafter in ("mtp", "both") and not dry_run:
        source_txt = family_dir / "strata" / "mtp-q4-rt" / "source.txt"
        want = (family_dir / MTP_FROM_SHARD) if mtp_from_shard else (family_dir / QWEN4_FILES["mtp_q8"].local_rel)
        if source_txt.is_file():
            built_from = source_txt.read_text(encoding="utf-8").splitlines()[0] if source_txt.stat().st_size else ""
            if built_from and Path(built_from).resolve() != want.resolve():
                log(f"  [mtp] the drafter runtime was built from {built_from}; rebuilding it from {want}")
                force_rt = True
        elif (family_dir / "strata" / "mtp-q4-rt").is_dir():
            # a runtime built before provenance was recorded: its source is unknown - rebuild from the plan's
            # file instead of silently keeping it (08.12.: the outdated unsloth MTP passed the geometry check silently)
            log(f"  [mtp] the drafter runtime has no source.txt: its source is unknown - rebuilding it from {want}")
            force_rt = True
    if force_rt:
        # the rebuild really runs: its source file is an input the disk must provide
        rt_step = next((s for s in steps if s.id == "mtp_rt"), None)
        if rt_step is not None:
            needed.update(rt_step.inputs)

    # the shard first: when a step still eats it, it is fetched/verified; the MTP decision reads its header.
    shard_spec = next(s for s in plan.file_specs if s.role == "shard1")
    if shard_spec.id in needed:
        resolved[shard_spec.id] = resolve(shard_spec)

    if plan.drafter in ("mtp", "both") and needed & {"mtp_q8"}:
        # The published Q8_0 sidecar is the first choice (the more precise drafter); when it cannot be had -
        # offline and not on disk, nowhere to adopt it from, or a download that failed - the block inside the
        # model's own shard is the drafter (every Qwen4 quant here carries one).  The shard is resolved on
        # demand here even when no step eats it: its header decides the fallback.
        try:
            resolved["mtp_q8"] = resolve(QWEN4_FILES["mtp_q8"])
        except hf_fetch.FetchError as e:
            if shard_spec.id not in resolved:
                resolved[shard_spec.id] = resolve(shard_spec)
            shard, _why = _pieces_of(resolved[shard_spec.id])
            if shard is None or not (shard.has_infile_mtp and shard.mtp_nextn_tensors >= 1):
                raise                              # an upload without the block: the sidecar is what is needed, said by the error
            mtp_from_shard = True
            plan = resolve_q40_selection(quant_tag, ple=ple, drafter=drafter, vision=vision, download_mode=download_mode,
                                         mtp_from_shard=True)
            steps = list(plan.artifact_steps)
            needed.update(i for s in steps for i in s.inputs)
            log("  [mtp] the MTP drafter is built from the block inside the model's own shard: the Q8_0 sidecar cannot be had"
                f" ({e}); an online setup takes the sidecar, the more precise drafter")
    for spec in plan.file_specs:
        if spec.id in resolved:
            continue
        if spec.role in TABLE_ROLES or spec.role == "vision" or spec.id in needed:
            # runtime files the launch reads itself, and inputs a pending step still eats
            resolved[spec.id] = resolve(spec)
        elif spec.id == shard_spec.id:
            log("  [ok] the model shard: not fetched - the pack and the trunk on disk already carry the work")
        else:
            log(f"  [ok] {Path(spec.local_rel).name}: not fetched - everything built from it is already on disk")

    executed: list[str] = []
    if steps:
        executed.extend(run([steps[0]]))                                   # the trunk view
        if plan.quant.trunk_rel:
            resolved["trunk40"] = family_dir / plan.quant.trunk_rel
        rest = steps[1:]
        sidecar_step = next((s for s in rest if s.id == "mtp_sidecar"), None)
        if sidecar_step is not None:                                       # the block written out of shard 1 ...
            executed.extend(run([sidecar_step]))
            resolved["mtp_from_shard"] = family_dir / MTP_FROM_SHARD
        rt_step = next((s for s in rest if s.id == "mtp_rt"), None)
        executed.extend(run([s for s in rest if s.id not in ("mtp_sidecar", "mtp_rt")]))
        if rt_step is not None:                                            # ... then the runtime from it
            executed.extend(run([rt_step], force=force_rt))

    dflash2_path: Path | None = None
    if plan.drafter in ("dflash2", "both"):
        dflash2_path = family_dir / "strata" / "dflash2-q4-q4.pack"
    elif plan.drafter == "dflash2-q8":
        dflash2_path = family_dir / "strata" / "dflash2-q4-q8.pack"

    mtp_path = (family_dir / "strata" / "mtp-q4-rt") if plan.drafter in ("mtp", "both") else None
    mmproj_path = resolved.get("mmproj_f16")

    return Q40Result(
        family_dir=family_dir,
        quant_tag=plan.quant.tag,
        trunk_path=family_dir / (plan.quant.trunk_rel or ""),
        pack_dir=family_dir / plan.quant.pack_subdir,
        ple_path=resolved[plan.ple_choice],
        expert_profile=family_dir / "strata" / "expert-profile-q4.bin",
        dflash2_pack=dflash2_path,
        mtp_dir=mtp_path,
        draft_vocab=family_dir / "strata" / "mtp-q4-rt" / "draft_vocab.bin",
        mmproj_path=mmproj_path,
        executed_artifacts=tuple(executed),
    )

