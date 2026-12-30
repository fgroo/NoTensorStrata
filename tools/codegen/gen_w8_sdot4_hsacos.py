#!/usr/bin/env python3
"""Generate per-architecture padded W8 sdot4 HSACO headers.

The gfx1030 assembly is the source of truth.  The generator retargets a scratch
copy, assembles and links it with Clang's AMDGPU backend, and emits the same
header-only byte-array format used by the existing gfx1030 payload.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ASM_DIR = ROOT / "quant/kernels/arch/gfx1030/asm"
KERNELS = (
    ("w8_sdot4_q8_32_128x128_pad_hsaco", "w8_sdot4_q8_32_128x128_pad_gfx1030.s"),
    ("w8_sdot4_q8_64_128x128_pad_hsaco", "w8_sdot4_q8_64_128x128_pad_gfx1030.s"),
    ("w8_sdot4_q8_128_128x128_pad_hsaco", "w8_sdot4_q8_128_128x128_pad_gfx1030.s"),
    ("w8_sdot4_q8_256_128x128_pad_hsaco", "w8_sdot4_q8_256_128x128_pad_gfx1030.s"),
    ("w8_sdot4_q8_32_128t_pad_hsaco", "w8_sdot4_q8_32_128x64_128t_pad_gfx1030.s"),
    ("w8_sdot4_q8_64_128t_pad_hsaco", "w8_sdot4_q8_64_128x64_128t_pad_gfx1030.s"),
    ("w8_sdot4_q8_128_128t_pad_hsaco", "w8_sdot4_q8_128_128x64_128t_pad_gfx1030.s"),
    ("w8_sdot4_q8_256_128t_pad_hsaco", "w8_sdot4_q8_256_128x64_128t_pad_gfx1030.s"),
)
EXPECTED_FLAGS = {"gfx1031": 0x37, "gfx1032": 0x38}


def emit_header(arch: str, images: list[tuple[str, bytes]], compiler: str) -> str:
    lines = [
        f"// Canonical padded W8 sdot4 {arch} Wave32 HSACOs (8 unique kernels).",
        "// Generated from quant/kernels/arch/gfx1030/asm by tools/codegen/gen_w8_sdot4_hsacos.py.",
        f"// Compiler: {compiler}; target: amdgcn-amd-amdhsa--{arch}.",
        "// Header-only, zero STL/heap dependencies, zero -fgpu-rdc.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"namespace strata::quant::arch::{arch} {{",
        "",
    ]
    for name, data in images:
        lines.append(f"alignas(64) inline constexpr uint8_t k_{name}[] = {{")
        for offset in range(0, len(data), 16):
            chunk = data[offset:offset + 16]
            lines.append("    " + ", ".join(f"0x{byte:02x}" for byte in chunk) + ",")
        lines.extend((
            "};",
            f"inline constexpr std::size_t k_{name}_size = sizeof(k_{name});",
            "",
        ))
    lines.append(f"}}  // namespace strata::quant::arch::{arch}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=tuple(EXPECTED_FLAGS), required=True)
    parser.add_argument("--compiler", default=shutil.which("clang++") or shutil.which("amdclang++"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "quant/kernels/arch")
    parser.add_argument("--force", action="store_true", help="overwrite an existing generated header")
    args = parser.parse_args()
    compiler = args.compiler
    if not compiler:
        parser.error("no Clang compiler found; pass --compiler")
    if not Path(compiler).is_file() and shutil.which(compiler) is None:
        parser.error(f"compiler not found: {compiler}")

    arch = args.arch
    out = args.out_dir / arch / "w8_sdot4_hsaco.hpp"
    if out.exists() and not args.force:
        parser.error(f"refusing to overwrite {out}; pass --force to regenerate")

    images: list[tuple[str, bytes]] = []
    with tempfile.TemporaryDirectory(prefix=f"w8-sdot4-{arch}-") as tmp:
        scratch = Path(tmp)
        for name, asm_name in KERNELS:
            source = (ASM_DIR / asm_name).read_text(encoding="utf-8")
            asm_path = scratch / f"{name}.{arch}.s"
            hsaco_path = scratch / f"{name}.{arch}.hsaco"
            asm_path.write_text(source.replace("gfx1030", arch), encoding="utf-8")
            proc = subprocess.run([
                compiler,
                "--target=amdgcn-amd-amdhsa",
                f"-mcpu={arch}",
                "-x", "assembler",
                "-shared",
                str(asm_path),
                "-o", str(hsaco_path),
            ], capture_output=True, text=True, timeout=120, check=False)
            if proc.returncode:
                raise RuntimeError(f"{name}/{arch} compilation failed:\n{proc.stderr}")
            data = hsaco_path.read_bytes()
            if data[:4] != b"\x7fELF" or len(data) < 52:
                raise RuntimeError(f"{name}/{arch} did not produce an ELF image")
            flags = struct.unpack_from("<I", data, 48)[0]
            if flags != EXPECTED_FLAGS[arch]:
                raise RuntimeError(f"{name}/{arch} has ELF flags 0x{flags:x}, expected 0x{EXPECTED_FLAGS[arch]:x}")
            if f"amdgcn-amd-amdhsa--{arch}".encode() not in data:
                raise RuntimeError(f"{name}/{arch} metadata does not name {arch}")
            images.append((name, data))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(emit_header(arch, images, Path(compiler).name), encoding="utf-8")
    print(f"generated {out} ({len(images)} kernels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
