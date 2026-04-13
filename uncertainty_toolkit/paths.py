from __future__ import annotations

import os
from pathlib import Path


DEFAULT_SCRATCH_OUTPUT_ROOT = Path("/scratch/antwerpen/211/vsc21105/output/uncertainty-toolkit")


def get_output_base() -> Path:
    env_override = os.getenv("UNCERTAINTY_TOOLKIT_OUTPUT_ROOT")
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_SCRATCH_OUTPUT_ROOT


def resolve_named_output(root_name: str | None) -> Path:
    base = get_output_base()
    if root_name is None or root_name == "visualizations":
        return base / "visualizations"

    root_path = Path(root_name)
    if root_path.is_absolute():
        return root_path
    return base / root_path


def get_slurm_output_dir() -> Path:
    return get_output_base() / "outputs" / "slurm"
