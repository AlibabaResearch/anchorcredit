#!/usr/bin/env python3
"""Prepare or package the pinned public ROLL tree with AnchorCredit applied."""

import argparse
import ast
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
URL = "https://github.com/alibaba/ROLL.git"
TAG = "v0.4.0"
COMMIT = "581046abce143e643221f8e292895c46a3b20112"
PATCH = PROJECT / "roll_patch" / "anchorcredit.patch"
REWARD_EXPORT = Path("roll/pipeline/rlvr/utils.py")


def git(directory, *arguments, capture=False):
    return subprocess.run(
        ["git", "-C", str(directory), *map(str, arguments)],
        check=True,
        stdout=subprocess.PIPE if capture else None,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
    ).stdout


def patched_checkout(directory, upstream):
    git(directory.parent, "clone", "--depth=1", "--single-branch", "--no-local",
        "--branch", TAG, "--", upstream, directory)
    actual = git(directory, "rev-parse", "HEAD", capture=True).decode().strip()
    if actual != COMMIT:
        raise ValueError(f"Expected public ROLL {TAG} at {COMMIT}, received {actual}")
    git(directory, "apply", "--check", "--index", PATCH)
    git(directory, "apply", "--index", PATCH)
    require_explicit_reward_export_config(directory)
    git(directory, "add", REWARD_EXPORT)


def require_explicit_reward_export_config(directory):
    """Keep the optional upstream exporter configurable without embedded defaults."""
    path = directory / REWARD_EXPORT
    text = path.read_text(encoding="utf-8")
    exporter = next(
        node for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name == "dump_batch_to_reward_system"
    )
    keys = {"write_log_url", "xrl_authorization"}
    replacements = {}
    for call in ast.walk(exporter):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "get"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "reward_system_config"
            and len(call.args) == 2
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value in keys
        ):
            key = call.args[0].value
            original = ast.get_source_segment(text, call)
            if original is None or key in replacements or text.count(original) != 1:
                raise ValueError("Unexpected upstream reward exporter configuration")
            replacements[key] = original
    if replacements.keys() != keys:
        raise ValueError("Expected two upstream legacy reward exporter defaults")
    for key, original in replacements.items():
        text = text.replace(original, f"reward_system_config[{key!r}]", 1)
    ast.parse(text)
    path.write_text(text, encoding="utf-8")


def checkout(destination, upstream):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new ROLL directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".anchorcredit-", dir=destination.parent) as staging:
        directory = Path(staging) / "ROLL"
        patched_checkout(directory, upstream)
        directory.rename(destination)


def add_archive(destination, repository, ref, prefix, staging):
    staging.seek(0)
    staging.truncate()
    subprocess.run(
        ["git", "-C", str(repository), "archive", "--format=tar", f"--prefix={prefix}", ref],
        stdout=staging,
        check=True,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
    )
    staging.seek(0)
    with tarfile.open(fileobj=staging, mode="r:") as source:
        for entry in source:
            if entry.name.startswith("ROLL-AnchorCredit/ROLL/data/"):
                continue
            entry.mtime = 0
            entry.pax_headers = {}
            data = source.extractfile(entry) if entry.isfile() else None
            destination.addfile(entry, data)


def package(destination, upstream):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new output file: {destination}")
    repo_root = git(PROJECT, "rev-parse", "--show-toplevel", capture=True).decode().strip()
    if Path(repo_root).resolve() != PROJECT or git(
        PROJECT, "status", "--porcelain", "--untracked-files=normal", capture=True
    ):
        raise ValueError("Package from a clean, committed AnchorCredit source checkout")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".anchorcredit-", dir=destination.parent) as staging:
        staging = Path(staging)
        roll = staging / "ROLL"
        patched_checkout(roll, upstream)
        patched_tree = git(roll, "write-tree", capture=True).decode().strip()
        bundle = staging / "source.tar.gz"
        with bundle.open("wb") as output, gzip.GzipFile(
            filename="", mode="wb", fileobj=output, compresslevel=6, mtime=0
        ) as compressed, tarfile.open(
            fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT
        ) as archive, tempfile.TemporaryFile(dir=staging) as archive_buffer:
            add_archive(archive, roll, patched_tree, "ROLL-AnchorCredit/ROLL/", archive_buffer)
            add_archive(archive, PROJECT, "HEAD", "ROLL-AnchorCredit/anchorcredit/", archive_buffer)
        os.link(bundle, destination)
    digest = hashlib.sha256()
    with destination.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    print(f"{digest.hexdigest()}  {destination.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("checkout", "package"):
        command = commands.add_parser(action)
        command.add_argument("destination", type=Path)
        command.add_argument("--upstream", default=URL, help="public ROLL URL or a mirror with the pinned tag")
    args = parser.parse_args()
    destination = args.destination.expanduser().absolute()
    if args.action == "checkout":
        checkout(destination, args.upstream)
        print(destination)
    else:
        package(destination, args.upstream)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
