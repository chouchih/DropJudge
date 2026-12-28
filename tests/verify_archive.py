"""Verify archived source bytes, scope, syntax and high-confidence secret patterns."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/SOURCE_MANIFEST.tsv"
SUFFIXES = {".py", ".source", ".sh", ".json", ".md", ".txt", ".tsv"}
SECRET_PATTERNS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "GitHub token": r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{25,})",
    "model API token": r"(?:sk-[A-Za-z0-9_-]{25,}|hf_[A-Za-z0-9]{24,})",
    "cloud access key": r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "credential URL": r"(?:https?|ssh)://[^/\s:@]+:[^/\s@]+@",
    "known SSH endpoint or password utility": r"(?i)(?:connect\.west[a-z]+\.seetacloud\.com|ssh" + "pass)",
    "credential literal": r"(?i)(?:password|client_secret|secret_key|api_key|access_token)\s*[:=]\s*['\"][^'\n\"]{12,}['\"]",
    "large embedded asset": r"[A-Za-z0-9+/]{2048,}={0,2}",
}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def main():
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    index = {r["archive_path"]: r for r in rows}
    require(len(index) == len(rows) > 0, "Invalid source manifest")
    tracked = set()
    counts = Counter()
    size = 0
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if d != ".git"]
        require(not any((Path(directory) / d).is_symlink() for d in dirs), "Symlink directory")
        for name in files:
            p = Path(directory) / name
            rel = p.relative_to(ROOT).as_posix()
            require(not p.is_symlink() and p.is_file(), f"Non-regular archive entry: {rel}")
            require(name == ".gitignore" or p.suffix in SUFFIXES, f"Disallowed file type: {rel}")
            raw = p.read_bytes()
            require(len(raw) < 512_000 and b"\x00" not in raw, f"Binary or oversized entry: {rel}")
            value = raw.decode("utf-8-sig")
            for key, pattern in SECRET_PATTERNS.items():
                found = re.search(pattern, value)
                require(not found, f"Sensitive pattern ({key}) in {rel}")
            if rel in index:
                want = index[rel]
                require(len(raw) == int(want["bytes"]), f"Size drift: {rel}")
                require(hashlib.sha256(raw).hexdigest() == want["source_sha256"], f"Source drift: {rel}")
                tracked.add(rel)
            if p.suffix == ".py" or p.name.endswith(".py.source"):
                compile(raw, rel, "exec")
                counts["python_syntax"] += 1
            elif p.suffix == ".sh":
                subprocess.run(["bash", "-n", str(p)], check=True)
                counts["shell_syntax"] += 1
            elif p.suffix == ".json":
                json.loads(value)
            counts["files"] += 1
            size += len(raw)
    require(tracked == set(index), "Some selected sources are missing")
    print(json.dumps(dict(counts, source_entries=len(rows), bytes=size, sensitive_findings=0), sort_keys=True))


if __name__ == "__main__":
    main()
