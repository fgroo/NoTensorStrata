"""Manifest schema defining pinned Hugging Face assets and idempotent local artifact steps."""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclasses.dataclass(frozen=True)
class RemoteFileSpec:
    """Single pinned file hosted on Hugging Face (or a local mirror)."""

    id: str
    role: str
    repo: str
    commit: str
    remote_path: str
    local_rel: str
    bytes: int
    sha256: str
    optional: bool = False
    local_only: bool = False

    def validate(self) -> None:
        if not self.id or not self.role or (not self.local_only and not self.repo):
            raise ValueError(f"RemoteFileSpec missing required id/role/repo: {self}")
        if not self.local_only and not _HEX40_RE.fullmatch(self.commit):
            raise ValueError(f"{self.id}: commit must be a 40-char lowercase hex SHA, got {self.commit!r}")
        if self.bytes <= 0:
            raise ValueError(f"{self.id}: bytes must be > 0, got {self.bytes}")
        if not _HEX64_RE.fullmatch(self.sha256):
            raise ValueError(f"{self.id}: sha256 must be a 64-char lowercase hex digest, got {self.sha256!r}")
        if Path(self.local_rel).is_absolute():
            raise ValueError(f"{self.id}: local_rel must be relative, got {self.local_rel!r}")

    def hf_url(self, endpoint: str | None = None) -> str:
        if self.local_only:
            raise ValueError(f"{self.id}: local_only file has no Hugging Face URL")
        host = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").strip().rstrip("/")
        rel = self.remote_path.lstrip("/")
        return f"{host}/{self.repo}/resolve/{self.commit}/{rel}"

    def target_path(self, family_dir: Path) -> Path:
        return family_dir / self.local_rel


@dataclasses.dataclass(frozen=True)
class ArtifactStep:
    """Deterministic local conversion/packing step derived from downloaded files."""

    id: str
    kind: str  # "script" | "copy_file"
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    runner: str
    args: tuple[str, ...] = ()
    check_paths: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class QuantSpec:
    """One selectable quantization variant within a model family."""

    tag: str
    display_name: str
    vendor: str
    file_ids: tuple[str, ...]
    bundled_ple_id: str | None
    default_ple_id: str | None
    pack_subdir: str
    trunk_rel: str | None = None
    pack_args: tuple[str, ...] = ("--compat-bf16",)
    approx_download_gb: float = 0.0
    experts_gib: float = 0.0
    status: str = "tested"              # "recommended" | "tested" | "parity-only" | "unsupported"
    status_reason: str = ""
    kernel_coverage: str = ""
    expdec_covered: bool = False
    all_resident_16g: bool = False
    measured_gate: str = ""
    notes: str = ""
    plain_state: str = ""             # its state here in plain words, for the setup's quant list (no kernel or gate names)


@dataclasses.dataclass(frozen=True)
class ModelManifest:
    """Complete isolated manifest for one supported model family."""

    family: str
    title: str
    arch: str
    family_dir_name: str
    mode_names: tuple[str, ...]
    state_file: str
    engine_bin: str
    vision_bin: str | None
    config_template: str
    default_quant: str
    files: dict[str, RemoteFileSpec]
    quants: dict[str, QuantSpec]

    def validate(self) -> None:
        if not self.family or not self.quants or self.default_quant not in self.quants:
            raise ValueError(f"ModelManifest {self.family!r} has invalid quants/default_quant")
        for spec in self.files.values():
            spec.validate()
        for q in self.quants.values():
            for fid in q.file_ids:
                if fid not in self.files:
                    raise ValueError(f"Quant {q.tag!r} references unknown file id {fid!r}")
            for ple_id in (q.bundled_ple_id, q.default_ple_id):
                if ple_id and ple_id not in self.files:
                    raise ValueError(f"Quant {q.tag!r} references unknown PLE id {ple_id!r}")
