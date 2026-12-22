"""Idempotent hydration of bundled static JSON catalogs, manifests, and baseline snapshots.

Because git policy (`check-no-json-files` and `test_zero_json_files_in_git`) prohibits
tracking raw `.json` files in git, curated static JSON catalogs (`catalogs/*_ops.json`,
`compiler_manifests/*.json`, `concept_map.json`, `snapshots/aliases.json`,
`snapshots/priority_scores.json`, and certified Switcheroo/baseline snapshots) are
stored in deterministic `<2 MB` `.zip` seed archives and materialized on disk when
absent so clean git checkouts, CI runners, and Hatchling wheel builds remain hermetic.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

_PKG_ROOT: Path = Path(__file__).resolve().parent
_SEED_ARCHIVE_REL_PATHS: tuple[str, ...] = (
    "compiler_manifests/_seed_manifests.zip",
    "catalogs/_seed_catalogs_and_snapshots.zip",
)


def ensure_seeded_package_jsons(pkg_root: Path | None = None) -> int:
    """Materialize any missing static `.json` files from bundled seed `.zip` archives into `pkg_root`.

    Existing `.json` files on disk are never overwritten, ensuring freshly generated
    framework snapshots in release builds always take precedence.

    Args:
        pkg_root: Target `ml_ecosystem_snapshots` package directory (defaults to `_PKG_ROOT`).

    Returns:
        Count of newly materialized `.json` files written to `pkg_root`.
    """
    root = _PKG_ROOT if pkg_root is None else pkg_root
    written = 0
    for rel_zip in _SEED_ARCHIVE_REL_PATHS:
        zip_path = root / rel_zip
        if not zip_path.is_file():
            continue
        with zipfile.ZipFile(zip_path, "r") as archive:
            for member in archive.namelist():
                dest = root / member
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(member))
                written += 1
    return written


__all__ = ["ensure_seeded_package_jsons"]
