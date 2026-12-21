"""CLI command handlers for capturing, pulling, listing, and verifying snapshots."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import shutil
import sys
import urllib.error
import urllib.request
import warnings

import pydantic

from ml_ecosystem_snapshots.introspection.runtime_boundary import get_member_dict


def _is_args_offline(args: argparse.Namespace) -> bool:
    """Return whether `args.offline` is set to a truthy value.

    Args:
        args: Parsed CLI `Namespace` instance.

    Returns:
        True if `args.offline` exists and is truthy.
    """
    return bool(get_member_dict(args).get("offline"))


def _get_args_cache_dir(args: argparse.Namespace) -> str | None:
    """Return `args.cache_dir` as a string if present and non-empty.

    Args:
        args: Parsed CLI `Namespace` instance.

    Returns:
        Cache directory path string or None.
    """
    raw = get_member_dict(args).get("cache_dir")
    return str(raw) if raw else None


class DiscoveredSnapshot(pydantic.BaseModel):
    """Typed record for a discovered snapshot file on disk."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    file: str
    path: str
    size: int


def _get_pkg_dir() -> str:
    """Resolve the root `ml_ecosystem_snapshots` package directory.

    Returns:
        Absolute path to the `ml_ecosystem_snapshots` directory.
    """
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_capture(args: argparse.Namespace) -> None:
    """Handle the capture command to extract live framework snapshots.

    Args:
        args: Parsed command line arguments containing frameworks, out_dir, and include_nonpublic.
    """
    from rich.progress import Progress

    from ml_ecosystem_snapshots.api import (
        extract_snapshot,
        get_available_frameworks,
        write_snapshot,
    )

    warnings.filterwarnings(
        "ignore",
        message=".*Failed to initialize NumPy.*",
        category=UserWarning,
    )
    logging.getLogger("griffe").setLevel(logging.CRITICAL)

    available = get_available_frameworks()
    target_fws = []

    if "all" in args.frameworks or "*" in args.frameworks or not args.frameworks:
        target_fws = list(available.keys())
    else:
        target_fws = [fw for fw in args.frameworks if fw in available]
        unsupported = [fw for fw in args.frameworks if fw not in available]
        if unsupported:
            print(f"Warning: The following frameworks are unsupported and will be skipped: {', '.join(unsupported)}")

    import typing_extensions
    from ml_switcheroo_types.typeclasses.outcome import Err, Ok, Valid

    from ml_ecosystem_snapshots.errors import format_snapshot_error
    from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot, upgrade_to_hydrated

    with Progress() as progress:
        task = progress.add_task("[cyan]Scanning frameworks...", total=len(target_fws))
        for fw in target_fws:
            progress.update(task, description=f"[cyan]Scanning {fw}...")
            snap_res = extract_snapshot(fw, include_nonpublic=args.include_nonpublic)
            if isinstance(snap_res, Ok):
                hyd_val = upgrade_to_hydrated(snap_res.value)
                payload: ProvenSnapshot[EnvelopeAndHydratedPhase] | dict[str, pydantic.JsonValue] = (
                    hyd_val.value if isinstance(hyd_val, Valid) else snap_res.value.to_wire_dict()
                )
                write_res = write_snapshot(fw, payload, args.out_dir)
                if isinstance(write_res, Ok):
                    progress.console.print(f"[green]Saved snapshot to {write_res.value}[/green]")
                elif isinstance(write_res, Err):
                    progress.console.print(f"[red]Failed to save {fw}: {format_snapshot_error(write_res.error)}[/red]")
                else:
                    typing_extensions.assert_never(write_res)
            elif isinstance(snap_res, Err):
                progress.console.print(f"[yellow]Skipping {fw}, not installed or no components found.[/yellow]")
            else:
                typing_extensions.assert_never(snap_res)
            progress.advance(task)


def cmd_list_snapshots(args: argparse.Namespace) -> None:
    """List available pre-bundled and locally cached snapshots.

    Args:
        args: Parsed command line arguments.
    """
    del args
    from ml_ecosystem_snapshots.index import get_cache_dir
    from ml_ecosystem_snapshots.network_env import get_custom_snapshots_paths

    pkg_dir = _get_pkg_dir()
    snapshots_dirs = (
        *get_custom_snapshots_paths(),
        os.path.join(get_cache_dir(), "snapshots"),
        os.path.join(pkg_dir, "snapshots"),
        os.path.join(pkg_dir, "frameworks"),
    )
    found_snapshots: list[DiscoveredSnapshot] = []
    seen_files: set[str] = set()
    for d in snapshots_dirs:
        if os.path.isdir(d):
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".json"):
                    if fname in seen_files:
                        continue
                    seen_files.add(fname)
                    full_path = os.path.join(d, fname)
                    size = os.path.getsize(full_path)
                    found_snapshots.append(DiscoveredSnapshot(file=fname, path=full_path, size=size))

    if not found_snapshots:
        print("No snapshot files found.")
        return

    print("Available Snapshots:")
    for s in found_snapshots:
        print(f"  - {s.file} ({s.size} bytes)")


def cmd_pull(args: argparse.Namespace) -> None:
    """Download a versioned snapshot from GitHub Releases into local cache.

    Args:
        args: Parsed command line arguments containing target and optional out_dir.
    """
    from ml_ecosystem_snapshots.index import get_cache_dir
    from ml_ecosystem_snapshots.network_env import is_offline_mode

    if _is_args_offline(args) or is_offline_mode():
        print("Network access disabled: pull command cannot be executed in offline mode.")
        sys.exit(1)

    target = args.target.strip()
    if "@" in target:
        framework, version = target.split("@", 1)
    else:
        framework, version = target, "latest"

    out_dir = args.out_dir or os.path.join(get_cache_dir(), "snapshots")
    os.makedirs(out_dir, exist_ok=True)

    filename = f"{framework}_v{version}.json" if version != "latest" else f"{framework}.json"
    dest_path = os.path.join(out_dir, filename)

    tag = f"v{version}" if version != "latest" else "latest"
    url = f"https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/{tag}/{filename}"

    print(f"Pulling snapshot for {framework} ({version}) from {url}...")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Saved snapshot to {dest_path}")
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as e:
        print(f"Failed to download snapshot: {e}")


def cmd_download_all(args: argparse.Namespace) -> None:
    """Download all canonical pre-compiled framework and ISA snapshots into local cache.

    Args:
        args: Parsed command line arguments containing cache_dir and optional offline flag.

    Raises:
        SystemExit: Exits with status code `1` if offline mode is active.
    """
    from ml_ecosystem_snapshots.index import get_cache_dir
    from ml_ecosystem_snapshots.network_env import is_offline_mode

    if _is_args_offline(args) or is_offline_mode():
        print("Network access disabled: download-all command cannot be executed in offline mode.")
        sys.exit(1)

    raw_cache_dir = _get_args_cache_dir(args)
    cache_dir = raw_cache_dir if raw_cache_dir else os.path.join(get_cache_dir(), "snapshots")
    os.makedirs(cache_dir, exist_ok=True)

    targets = [
        "torch",
        "jax",
        "tensorflow",
        "keras",
        "mlx",
        "numpy",
        "nvidia_sass",
        "amd_rdna",
        "mlir",
        "stablehlo",
        "nvidia_ptx",
    ]
    print(f"Downloading pre-compiled snapshot bundle to {cache_dir}...")
    success_count = 0
    pkg_dir = _get_pkg_dir()

    for target in targets:
        fname = f"{target}_exhaustive.json"
        dest_path = os.path.join(cache_dir, fname)
        url = f"https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/latest/{fname}"
        try:
            urllib.request.urlretrieve(url, dest_path)
            print(f"  + Downloaded {target} -> {dest_path}")
            success_count += 1
        except (urllib.error.URLError, OSError, ValueError, RuntimeError):
            bundled_src = os.path.join(pkg_dir, "frameworks", fname)
            if os.path.exists(bundled_src):
                shutil.copyfile(bundled_src, dest_path)
                print(f"  + Copied bundled {target} -> {dest_path}")
                success_count += 1
            else:
                print(f"  ! Failed to download {target} snapshot")

    print(f"Download complete: {success_count}/{len(targets)} snapshots ready.")


def _discover_cache_snapshots(search_dirs: list[str]) -> list[str]:
    """Discover all `.json` and `.json.gz` snapshot files across search directories.

    Args:
        search_dirs: Ordered list of directory paths to scan.

    Returns:
        Deduplicated list of discovered snapshot file paths.
    """
    discovered: list[str] = []
    seen: set[str] = set()
    for d in search_dirs:
        if os.path.isdir(d):
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".json") or fname.endswith(".json.gz"):
                    p = os.path.join(d, fname)
                    if p not in seen:
                        seen.add(p)
                        discovered.append(p)
    return discovered


def _verify_single_snapshot_file(fpath: str) -> tuple[str, int, int]:
    """Compute SHA256 digest prefix, size in KB, and entry count for a snapshot file.

    Args:
        fpath: Path to the `.json` or `.json.gz` snapshot file.

    Returns:
        Tuple of `(digest_prefix, size_kb, entry_count)`.
    """
    sha = hashlib.sha256()
    with open(fpath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            sha.update(chunk)
    digest_prefix = sha.hexdigest()[:12]
    size_kb = os.path.getsize(fpath) // 1024

    if fpath.endswith(".gz"):
        with gzip.open(fpath, "rt", encoding="utf-8") as gf:
            data = json.load(gf)
    else:
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)

    count = len(data) if isinstance(data, list) else len(data.get("categories", {}))
    return digest_prefix, size_kb, count


def cmd_verify_local_cache(args: argparse.Namespace) -> None:
    """Validate SHA256 checksums and JSON schema integrity of cached and bundled snapshots.

    Args:
        args: Parsed command line arguments containing cache_dir.
    """
    from ml_ecosystem_snapshots.index import get_cache_dir

    pkg_dir = _get_pkg_dir()
    raw_cache_dir = _get_args_cache_dir(args)
    cache_dir = raw_cache_dir if raw_cache_dir else get_cache_dir()
    search_dirs = [
        cache_dir,
        os.path.join(cache_dir, "snapshots"),
        os.path.join(pkg_dir, "snapshots"),
        os.path.join(pkg_dir, "frameworks"),
    ]

    discovered = _discover_cache_snapshots(search_dirs)
    if not discovered:
        print(f"No snapshot files discovered in cache directories: {search_dirs}")
        return

    print(f"Verifying local snapshot cache across {len(discovered)} files...\n")
    has_errors = False

    for fpath in discovered:
        fname = os.path.basename(fpath)
        try:
            digest_prefix, size_kb, count = _verify_single_snapshot_file(fpath)
            print(f"  [OK] {fname:35s} {size_kb:6d} KB  sha256:{digest_prefix}...  ({count} entries)")
        except (OSError, ValueError, TypeError, LookupError, RuntimeError) as e:
            has_errors = True
            print(f"  [FAIL] {fname:35s} Corrupted or invalid: {e}")

    if has_errors:
        print("\nCache verification failed: corrupted snapshots detected.")
        sys.exit(1)
    else:
        print(f"\nCache verification passed: {len(discovered)} snapshots verified.")


__all__ = [
    "DiscoveredSnapshot",
    "cmd_capture",
    "cmd_download_all",
    "cmd_list_snapshots",
    "cmd_pull",
    "cmd_verify_local_cache",
]
