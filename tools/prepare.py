#!/usr/bin/env python3
"""Materialize Wave15A in a new import root. Never modifies the upstream worktree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "wave15a"
BASE = "eb8b991ff692c3c304472044ef18772c65bc7eee"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular file at {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(key):
    p = Path(key)
    require(not p.is_absolute() and ".." not in p.parts and str(p) == key, key)
    return p


def inventory():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["files"]
    require(manifest["upstream"] == BASE, "Incorrect upstream revision")
    for key in ("source", "target"):
        require(len(items) == len({e[key] for e in items}) == 39, f"Bad {key} inventory")
    for item in items:
        target = relative(item["target"])
        source = ROOT / relative(item["source"])
        require(target.parts[0] == "vllm_omni", str(target))
        require(digest(source) == item["source_sha256"], f"Source mismatch at {source}")
        require((source.suffix == ".patch") == (item["base_sha256"] is not None), str(source))
    return items


def check_output(root, items):
    for item in items:
        f = root / item["target"]
        require(digest(f) == item["result_sha256"], f"Unexpected file at {f}")
        if f.suffix == ".py":
            compile(f.read_bytes(), str(f), "exec")


def export_package(repo, root):
    # Use only the committed import package. No local edits, VCS metadata or submodules.
    with tempfile.TemporaryFile() as buf:
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", BASE, "vllm_omni"], stdout=buf, check=True
        )
        buf.seek(0)
        with tarfile.open(fileobj=buf, mode="r:") as tar:
            for member in tar:
                p = relative(member.name.rstrip("/"))
                require(p.parts[0] == "vllm_omni", member.name)
                if member.isdir():
                    continue
                require(member.isfile(), f"Unexpected archive member {member.name}")
                out = root / p
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as inp, out.open("xb") as dest:
                    shutil.copyfileobj(inp, dest)


def materialize(repo, root, items):
    export_package(repo, root)
    patches = []
    for item in items:
        dst = root / item["target"]
        src = ROOT / item["source"]
        if item["base_sha256"] is not None:
            require(digest(dst) == item["base_sha256"], f"Unexpected base at {dst}")
            patches.append(str(src))
        else:
            require(not dst.exists(), f"Target already exists at {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    # Keep git apply outside any parent repository's path prefix.
    subprocess.run(["git", "init", "--quiet", "--template=", "."], cwd=root, check=True)
    try:
        subprocess.run(["git", "apply", "--whitespace=nowarn", *patches], cwd=root, check=True)
    finally:
        shutil.rmtree(root / ".git")
    check_output(root, items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help=f"vLLM-Omni git checkout containing {BASE}")
    parser.add_argument("--output", type=Path, help="new import directory with an existing parent")
    parser.add_argument("--verify", type=Path, help="check an already prepared import root")
    opt = parser.parse_args()
    if bool(opt.upstream) != bool(opt.output) or (opt.verify and opt.output):
        parser.error("Use --upstream and --output together, or just --verify DIR")
    items = inventory()
    if opt.verify:
        check_output(opt.verify, items)
        print("Verified all 39 Wave15A distribution files.")
    elif opt.output:
        dest = opt.output.absolute()
        if dest.exists() or dest.is_symlink():
            parser.error(f"Refusing to replace {dest}")
        # Exclusive creation prevents collisions with another run.
        dest.mkdir(mode=0o700)
        try:
            materialize(opt.upstream.resolve(strict=True), dest, items)
        except BaseException:
            shutil.rmtree(dest)
            raise
        print(f"Verified 39 files in {dest}. Upstream is unchanged.")
    else:
        print(f"Checked {len(items)} source files and patches. Use --upstream and --output to assemble.")


if __name__ == "__main__":
    main()
