"""Measure the runtime dependency + application footprint for Vercel's 500 MB Python limit."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_FILE = REPO_ROOT / "requirements.txt"


def _parse_top_packages(req_path: Path) -> list[str]:
    names: list[str] = []
    for line in req_path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or clean.startswith("-"):
            continue
        for sep in (">=", "<=", "==", "~=", ">", "<", "["):
            clean = clean.split(sep, 1)[0]
        names.append(clean.strip())
    return names


def _collect_closure(roots: list[str]) -> set[str]:
    visited: set[str] = set()
    queue = list(roots)
    while queue:
        pkg = queue.pop(0)
        norm = pkg.lower().replace("_", "-")
        if norm in visited:
            continue
        visited.add(norm)
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
        for req_str in dist.requires or []:
            if "extra ==" in req_str:
                continue
            dep = req_str.split(";")[0].strip()
            for sep in (">=", "<=", "==", "~=", "!=", ">", "<", "[", "("):
                dep = dep.split(sep, 1)[0]
            dep = dep.strip()
            if dep:
                queue.append(dep)
    return visited


def _dist_size_bytes(dist_name: str) -> int:
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return 0
    total = 0
    for f in dist.files or []:
        path = dist.locate_file(f)
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            pass
    return total


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    roots = _parse_top_packages(REQUIREMENTS_FILE)
    closure = sorted(_collect_closure(roots))
    pkg_bytes = sum(_dist_size_bytes(name) for name in closure)
    code_bytes = (
        _dir_size_bytes(REPO_ROOT / "api")
        + _dir_size_bytes(REPO_ROOT / "src")
        + _dir_size_bytes(REPO_ROOT / "data" / "index.json")
    )
    total_mb = (pkg_bytes + code_bytes) / (1024 * 1024)
    print(f"Runtime packages ({len(closure)} distributions): {pkg_bytes / (1024 * 1024):.2f} MB")
    print(f"App code + index.json: {code_bytes / (1024 * 1024):.2f} MB")
    print(f"Estimated uncompressed Python bundle: {total_mb:.2f} MB (Vercel limit: 500.00 MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
