"""Pack or restore InspectAI's saved workspace without invoking the pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".workspace-restore"
REPO = "24071a6641Likhit/NNDLcbp"
TAG = "workspace-v1"
MAX_PART = 1536 * 1024**2
GROUPS = {
    "desktop": ["work/v1_exp/results", "work/v1/uploads/known19", "work/v1/manifests"],
    "train-features": ["work/v1/local/features"],
    "eval-features": ["work/v1_exp/eval_features"],
    "work": ["work"],
    "weights": ["weights"],
    "visa": ["datasets_raw/visa"],
    "mvtec-ad": ["datasets_raw/mvtec_ad"],
    "mpdd": ["datasets_raw/MPDD"],
    "ksdd2": ["datasets_raw/ksdd2"],
    "openvino": ["ov_cache"],
}
EXCLUDED_SUFFIXES = {".tmp", ".log", ".db", ".sqlite", ".sqlite3", ".pem", ".key"}
SNAPSHOT_ROOTS = {"work", "weights", "datasets_raw", "ov_cache"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*args):
    subprocess.run(args, check=True)


def group_files(roots, seen):
    for root in roots:
        for path in sorted((ROOT / root).rglob("*")):
            if (path in seen or not path.is_file() or path.is_symlink()
                    or path.suffix.lower() in EXCLUDED_SUFFIXES
                    or path.name.startswith(".env") or "__pycache__" in path.parts):
                continue
            seen.add(path)
            yield path


def pack(upload):
    output = STATE / "publish"
    output.mkdir(parents=True, exist_ok=True)
    assets = []
    seen = set()

    def write_part(group, part, paths):
        name = f"{group}-{part:03}.tar.gz"
        archive = output / name
        with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
            for path in paths:
                bundle.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        assets.append(dict(name=name, group=group, sha256=digest(archive), size=archive.stat().st_size))
        print(f"Packed {name} ({archive.stat().st_size:,} bytes)", flush=True)
        if upload:
            run("gh", "release", "upload", TAG, str(archive), "--repo", REPO, "--clobber")

    for group, roots in GROUPS.items():
        part, size, paths = 1, 0, []
        for path in group_files(roots, seen):
            item_size = path.stat().st_size + 4096
            if item_size > MAX_PART:
                raise ValueError(f"File exceeds archive part limit: {path}")
            if paths and size + item_size > MAX_PART:
                write_part(group, part, paths)
                part, size, paths = part + 1, 0, []
            paths.append(path)
            size += item_size
        if paths:
            write_part(group, part, paths)
    manifest = output / "workspace-manifest.json"
    manifest.write_text(json.dumps({"tag": TAG, "assets": assets}, indent=2) + "\n", encoding="utf-8")
    if upload:
        run("gh", "release", "upload", TAG, str(manifest), "--repo", REPO, "--clobber")


def download(name, target, resume=False):
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(f"Invalid release asset name: {name}")
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    options = ["--continue-at", "-"] if resume else []
    run("curl.exe", "--fail", "--location", "--retry", "3", *options, "--output", str(target), url)


def install_archive(archive):
    # Stage on the same filesystem, then preserve any locally edited files.
    with tempfile.TemporaryDirectory(dir=STATE) as temp:
        staging = Path(temp)
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                if not member.isfile() or Path(member.name).parts[0] not in {"work", "weights", "datasets_raw", "ov_cache"}:
                    raise ValueError(f"Unexpected archive entry: {member.name}")
            bundle.extractall(staging, filter="data")
        for source in staging.rglob("*"):
            if not source.is_file():
                continue
            destination = ROOT / source.relative_to(staging)
            if destination.exists() and digest(destination) != digest(source):
                raise FileExistsError(f"Existing file differs from snapshot: {destination}")
        for source in list(staging.rglob("*")):
            if source.is_file():
                destination = ROOT / source.relative_to(staging)
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source.replace(destination)


def restore(desktop_only, openvino, source):
    STATE.mkdir(exist_ok=True)
    manifest = STATE / "workspace-manifest.json"
    if source:
        manifest = source / manifest.name
    else:
        download(manifest.name, manifest)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata["tag"] != TAG or not metadata["assets"]:
        raise ValueError("Workspace manifest does not match this checkout")
    for asset in metadata["assets"]:
        group, name = asset["group"], asset["name"]
        if group == "openvino" and not openvino:
            continue
        if desktop_only and group not in {"desktop", "mvtec-ad", "openvino"}:
            continue
        archive = (source or STATE) / name
        if not source and (not archive.exists() or archive.stat().st_size != asset["size"]):
            if archive.exists() and archive.stat().st_size > asset["size"]:
                archive.unlink()
            download(name, archive, resume=True)
        if archive.stat().st_size != asset["size"] or digest(archive) != asset["sha256"]:
            raise ValueError(f"Invalid archive checksum: {archive}. Remove the download and retry.")
        print(f"Restoring {name}", flush=True)
        install_archive(archive)


def revision():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def prepare_folder(destination):
    if destination.exists() or ROOT in destination.parents and STATE not in destination.parents:
        raise ValueError(f"Use a new folder outside the project or under {STATE}: {destination}")
    commit = revision()
    destination.mkdir(parents=True)
    entries = []
    seen = set()
    for group, roots in GROUPS.items():
        print(f"Copying {group}", flush=True)
        for path in group_files(roots, seen):
            relative = path.relative_to(ROOT)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            before = path.stat()
            shutil.copy2(path, target)
            checksum = digest(target)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Source changed during snapshot: {path}")
            entries.append(dict(path=relative.as_posix(), group=group, size=before.st_size, sha256=checksum))
    shutil.copy2(ROOT / "docs/workspace-data.md", destination / "DATASET-NOTICES.md")
    metadata = {"format": 1, "commit": commit, "files": entries}
    manifest = destination / "drive-manifest.json"
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(metadata, separators=(",", ":")) + "\n", encoding="utf-8")
    pending.replace(manifest)
    print(f"Ready: {destination} ({len(entries):,} files, {sum(item['size'] for item in entries):,} bytes)")


def restore_folder(source, desktop_only, openvino):
    metadata = json.loads((source / "drive-manifest.json").read_text(encoding="utf-8"))
    if metadata["format"] != 1 or not metadata["files"]:
        raise ValueError("Unsupported or empty Drive snapshot manifest")
    if revision() != metadata["commit"]:
        raise ValueError(f"Check out snapshot commit {metadata['commit']} before restoring")
    count = 0
    for entry in metadata["files"]:
        group = entry["group"]
        if group == "openvino" and not openvino:
            continue
        if desktop_only and group not in {"desktop", "mvtec-ad", "openvino"}:
            continue
        relative = Path(entry["path"])
        if (not relative.parts or relative.anchor or ".." in relative.parts
                or relative.parts[0] not in SNAPSHOT_ROOTS or any(":" in part for part in relative.parts)):
            raise ValueError(f"Invalid snapshot path: {relative}")
        original = source / relative
        target = ROOT / relative
        if not target.resolve().is_relative_to(ROOT):
            raise ValueError(f"Snapshot target leaves the checkout: {target}")
        if target.exists():
            if target.stat().st_size != entry["size"] or digest(target) != entry["sha256"]:
                raise FileExistsError(f"Existing file differs from snapshot: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
                staged = Path(file.name)
            try:
                shutil.copy2(original, staged)
                if staged.stat().st_size != entry["size"] or digest(staged) != entry["sha256"]:
                    raise ValueError(f"Drive file failed checksum verification: {original}")
                if target.exists():
                    raise FileExistsError(target)
                staged.rename(target)
            finally:
                staged.unlink(missing_ok=True)
        count += 1
    print(f"Verified {count:,} workspace files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "restore", "prepare-folder", "restore-folder"])
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--desktop-only", action="store_true")
    parser.add_argument("--openvino", action="store_true")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.upload)
    elif args.action in {"prepare-folder", "restore-folder"}:
        if not args.source:
            parser.error("folder actions require --source PATH")
        source = args.source.resolve()
        if args.action == "prepare-folder":
            prepare_folder(source)
        else:
            restore_folder(source, args.desktop_only, args.openvino)
    else:
        restore(args.desktop_only, args.openvino, args.source)
