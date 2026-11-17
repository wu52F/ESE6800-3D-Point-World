#!/usr/bin/env python3
"""Create or verify pinned upstream sources without changing existing work."""

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def git(path, *args, capture=True):
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else ""


def local_path(parent, relative):
    path = parent / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Expected a relative path inside {parent}: {relative}")
    if path.is_symlink() or not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError(f"Refusing a checkout path outside its parent: {path}")
    return path


def verify_repo(path, revision, url=None, ignore_submodules=False):
    if not (path / ".git").exists():
        raise ValueError(f"Existing path is not a standalone Git checkout: {path}")
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
        raise ValueError(f"Unexpected Git root: {path}")
    actual = git(path, "rev-parse", "HEAD")
    if actual != revision:
        raise ValueError(f"Revision mismatch at {path}: expected {revision}, found {actual}")
    if url and git(path, "remote", "get-url", "origin").removesuffix(".git") != url.removesuffix(".git"):
        raise ValueError(f"Unexpected origin URL at {path}")
    args = ["status", "--porcelain", "--untracked-files=normal",
            "--ignore-submodules=all" if ignore_submodules else "--ignore-submodules=none"]
    if git(path, *args):
        raise ValueError(f"Local changes or untracked files at {path}; leaving them untouched")


def common_git_dir(path):
    return (path / git(path, "rev-parse", "--git-common-dir")).resolve()


def bootstrap(root=ROOT):
    lock = json.loads((root / "configs/upstream.lock.json").read_text())
    if lock["schema_version"] != 1:
        raise ValueError("Unsupported upstream lock schema")
    model_spec, data_spec = lock["model"], lock["data"]
    model = local_path(root, model_spec["path"])
    data = local_path(root, data_spec["path"])

    # Check existing content before cloning, checking out, or initializing anything.
    if model.exists():
        verify_repo(model, model_spec["revision"], model_spec["url"], ignore_submodules=True)
    elif data.exists():
        raise ValueError(f"Data path exists without its model checkout: {data}")
    if data.exists():
        verify_repo(data, data_spec["revision"])
        if common_git_dir(model) != common_git_dir(data):
            raise ValueError(f"Data checkout is not a worktree of {model}: {data}")
    for spec in lock["submodules"]:
        submodule = local_path(model, spec["path"])
        if (submodule / ".git").exists():
            verify_repo(submodule, spec["revision"], spec["url"])
        elif submodule.exists() and (not submodule.is_dir() or any(submodule.iterdir())):
            raise ValueError(f"Uninitialized submodule path contains existing content: {submodule}")

    if not model.exists():
        git(root, "clone", "--no-checkout", model_spec["url"], str(model), capture=False)
        git(model, "checkout", "--detach", model_spec["revision"], capture=False)
    for spec in lock["submodules"]:
        submodule = local_path(model, spec["path"])
        recorded = git(model, "rev-parse", f"HEAD:{spec['path']}")
        if recorded != spec["revision"]:
            raise ValueError(f"Lock disagrees with the upstream gitlink for {spec['path']}")
        if not (submodule / ".git").exists():
            git(model, "submodule", "update", "--init", "--recursive", "--", spec["path"], capture=False)
        verify_repo(submodule, spec["revision"], spec["url"])
    if not data.exists():
        git(model, "worktree", "add", "--detach", str(data), data_spec["revision"], capture=False)

    verify_repo(model, model_spec["revision"], model_spec["url"])
    verify_repo(data, data_spec["revision"])
    if common_git_dir(model) != common_git_dir(data):
        raise ValueError("Data worktree ownership verification failed")
    print(f"Verified model {model_spec['revision']}")
    print(f"Verified data worktree {data_spec['revision']}")
    for spec in lock["submodules"]:
        print(f"Verified {spec['path']} {spec['revision']}")


if __name__ == "__main__":
    try:
        bootstrap()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Source bootstrap stopped: {exc}", file=sys.stderr)
        sys.exit(1)
