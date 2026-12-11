#!/usr/bin/env python3
"""Thin launcher for the vendored OpenCD training entry point."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPENCD_TRAIN = (
    PROJECT_ROOT / "else" / "vendor" / "env_code" / "opencd" / "tools" / "train.py"
)
DEFAULT_WORK_DIR = PROJECT_ROOT / "workspace" / "train"


def _parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name,
        usage="%(prog)s CONFIG [OpenCD train options]",
        description=(
            "Run the vendored OpenCD training command from the project root. "
            f"The default work directory is {DEFAULT_WORK_DIR}."
        ),
        epilog=(
            "Arguments are forwarded unchanged to OpenCD tools/train.py. "
            "Common options include --work-dir, --resume, --amp, "
            "--cfg-options and --launcher."
        ),
    )


def _has_option(arguments: Sequence[str], option: str) -> bool:
    return any(arg == option or arg.startswith(f"{option}=") for arg in arguments)


def _child_environment() -> dict[str, str]:
    """Expose repository-local packages without depending on the caller's cwd."""
    environment = os.environ.copy()
    local_paths = (
        PROJECT_ROOT / "project_code",
        PROJECT_ROOT / "else" / "vendor" / "python",
        PROJECT_ROOT / "else" / "vendor" / "env_code" / "mm_segmentation",
        PROJECT_ROOT / "else" / "vendor" / "env_code" / "opencd",
    )
    current = environment.get("PYTHONPATH")
    entries = [str(path) for path in local_paths if path.is_dir()]
    if current:
        entries.append(current)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    return environment


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(argument in {"-h", "--help"} for argument in arguments):
        _parser().print_help()
        return 0
    if not arguments:
        _parser().print_usage(sys.stderr)
        print("error: CONFIG is required", file=sys.stderr)
        return 2
    if not OPENCD_TRAIN.is_file():
        print(f"error: OpenCD training entry point not found: {OPENCD_TRAIN}", file=sys.stderr)
        return 2

    forwarded = arguments
    if not _has_option(forwarded, "--work-dir"):
        forwarded = ["--work-dir", str(DEFAULT_WORK_DIR), *forwarded]
    command = [sys.executable, "-B", str(OPENCD_TRAIN), *forwarded]
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=_child_environment(),
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
