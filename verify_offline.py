"""Offline cold-replay and SHA-256 manifest verifier for K2-18 b P2 bundle v6.

Verifies:
  1. Zero direct network imports across ALL bundle .py scripts (including sealed
     search_3d_rivals_driver.py, reproduce_all.py, generate_reports.py, etc.).
  2. Strict UTF-8 cleanliness, zero U+2013 / U+2014 typographic dashes across
     all text files in the bundle, and strict GFM Markdown table column counts
     in REPORT.md and RED_TEAM_AUDIT.md (zero unescaped '|' inside cells).
  3. Full offline execution of reproduce_all.py (which ALSO renders REPORT.md and
     RED_TEAM_AUDIT.md programmatically from outputs/forensic_results_v6.json!)
     under PYTHONHASHSEED=0 and -W error::RuntimeWarning with 0 B stderr.
  4. Strict RFC 8259 JSON validity (no NaN/Infinity, no duplicate keys) for all
     JSON files in the bundle.
  5. Exact SHA-256 verification against SHA256SUMS.txt and manifest.sha256
     when invoked with --check-manifest.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

FORBIDDEN_DIRECT_IMPORTS = {
    "urllib", "urllib3", "requests", "httpx", "aiohttp", "socket",
    "astroquery", "http", "ftplib", "smtplib", "xmlrpc",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_direct_network_imports(bundle_dir: Path) -> None:
    py_files = sorted(bundle_dir.glob("*.py"))
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_DIRECT_IMPORTS:
                        raise AssertionError(f"Direct network import '{alias.name}' found in {p.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if top in FORBIDDEN_DIRECT_IMPORTS:
                        raise AssertionError(f"Direct network import 'from {node.module}' found in {p.name}")


def check_text_cleanliness(bundle_dir: Path) -> None:
    text_exts = {".py", ".md", ".csv", ".tsv", ".json", ".txt", ".sha256"}
    for p in sorted(bundle_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        raw = p.read_text(encoding="utf-8")
        if "\u2013" in raw or "\u2014" in raw:
            raise AssertionError(f"Forbidden typographic dash (U+2013/U+2014) found in {p.relative_to(bundle_dir)}")


def check_gfm_tables(bundle_dir: Path) -> None:
    """Verify every Markdown table row in REPORT.md & RED_TEAM_AUDIT.md has exact GFM column counts."""
    for md_name in ("REPORT.md", "RED_TEAM_AUDIT.md"):
        p = bundle_dir / md_name
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        in_table = False
        expected_cols = 0
        for idx, line in enumerate(lines, start=1):
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                # Split on unescaped '|' per GFM tables extension (bars inside code spans STILL split cells!)
                cells = []
                cur = []
                i = 1
                end = len(s) - 1
                while i < end:
                    if s[i] == "\\" and i + 1 < end and s[i + 1] == "|":
                        cur.append("|")
                        i += 2
                    elif s[i] == "|":
                        cells.append("".join(cur))
                        cur = []
                        i += 1
                    else:
                        cur.append(s[i])
                        i += 1
                cells.append("".join(cur))
                if not in_table:
                    in_table = True
                    expected_cols = len(cells)
                elif len(cells) != expected_cols:
                    raise AssertionError(
                        f"GFM table column mismatch in {md_name} line {idx}: got {len(cells)} cells, expected {expected_cols}"
                    )
            else:
                in_table = False
                expected_cols = 0


def check_strict_json(bundle_dir: Path) -> None:
    def no_dup_pairs(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"Duplicate JSON key: {k}")
            d[k] = v
        return d

    def reject_const(val):
        raise ValueError(f"Non-finite JSON constant: {val}")

    for p in sorted(bundle_dir.rglob("*.json")):
        json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=no_dup_pairs, parse_constant=reject_const)


def parse_manifest(path: Path) -> dict[str, str]:
    mapping = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        mapping[rel.replace("\\", "/")] = digest
    return mapping


def check_manifests(bundle_dir: Path) -> None:
    m1_path = bundle_dir / "SHA256SUMS.txt"
    m2_path = bundle_dir / "manifest.sha256"
    if not m1_path.exists() or not m2_path.exists():
        raise FileNotFoundError("Missing SHA256SUMS.txt or manifest.sha256")
    if m1_path.read_bytes() != m2_path.read_bytes():
        raise AssertionError("SHA256SUMS.txt and manifest.sha256 are not byte-identical")
    expected = parse_manifest(m1_path)
    actual_files = sorted(
        p.relative_to(bundle_dir).as_posix()
        for p in bundle_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "manifest.sha256") and "__pycache__" not in p.parts
    )
    if set(actual_files) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(actual_files))
        extra = sorted(set(actual_files) - set(expected.keys()))
        raise AssertionError(f"Manifest file set mismatch: missing={missing}, extra={extra}")
    for rel, exp_hash in expected.items():
        got = sha256_file(bundle_dir / rel)
        if got != exp_hash:
            raise AssertionError(f"SHA-256 mismatch for {rel}: got {got}, expected {exp_hash}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-manifest", action="store_true")
    ap.add_argument("--skip-reproduce", action="store_true")
    args = ap.parse_args()

    bundle_dir = Path(__file__).resolve().parent
    check_direct_network_imports(bundle_dir)

    if not args.skip_reproduce:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", str(bundle_dir / "reproduce_all.py")]
        proc = subprocess.run(cmd, cwd=str(bundle_dir), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"reproduce_all.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        if proc.stderr.strip():
            raise RuntimeError(f"Non-empty stderr during offline replay:\n{proc.stderr}")

    check_text_cleanliness(bundle_dir)
    check_gfm_tables(bundle_dir)
    check_strict_json(bundle_dir)
    if args.check_manifest:
        check_manifests(bundle_dir)
        print("OFFLINE VERIFY + MANIFEST CHECK PASSED (100% BYTE-EXACT).", flush=True)
    else:
        print("OFFLINE VERIFY PASSED (NO MANIFEST CHECK REQUESTED).", flush=True)


if __name__ == "__main__":
    main()
