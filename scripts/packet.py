#!/usr/bin/env python3
"""Copy only the named files into a fresh folder for a blind Codex / Claude call (audit, review, scout).

  python scripts/packet.py OUT_DIR PATH... [--root .] [--exclude GLOB ...]

- PATH is relative to the project root (a file or a folder); absolute paths, `..` and symlinks that lead outside the
  root are refused, so nothing else reaches the packet by accident.
- Default excludes: the executor's report and messages (report.md, exec_*), model weights and checkpoints, caches.
- OUT_DIR must not exist yet (a packet is built fresh for each call). Point the call's working folder at it
  (`codex exec -C OUT_DIR`, `cd OUT_DIR && claude -p ...`) and name only files inside it in the prompt.
- `--redact REGEX` (repeatable) replaces every match (after its first group, if it has one) in the copied text files with `[redacted]`; `--blind` adds
  VERDICT_RE, the verdict strings scorers and logs print (`"verdict": "kill"`, `VERDICT: PROMOTE`), so an audit packet
  never shows an earlier verdict even inside a log or a nested results folder.
- Prints the files copied (and how many matches were redacted), so the PI can check the list before the call.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import shutil
import sys
from pathlib import Path

DEFAULT_EXCLUDE = ["report.md", "exec_*", "*.pt", "*.ckpt", "*.safetensors", "*.bin", "checkpoints", "__pycache__",
                   ".git", "*.PROMPT.md"]
VERDICT_RE = r"(?i)(?<=verdict)([\"']?\s*[:=]\s*[\"']?)[A-Za-z_]+"  # keeps the key, hides the value


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def build(out: Path, paths: list[str], root: Path, exclude: list[str], redact: list[str] | None = None) -> list[str]:
    root = root.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists: build each packet in a new folder")
    bad = [p for p in paths if Path(p).is_absolute() or ".." in Path(p).parts or not _inside(root / p, root)]
    if bad:
        raise SystemExit(f"refused (outside the project root): {', '.join(bad)}")
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        raise SystemExit(f"not found: {', '.join(missing)}")
    copied = []

    def skip(name: str) -> bool:
        return any(fnmatch.fnmatch(name, g) for g in exclude)

    for p in paths:
        src = root / p
        files = [src] if src.is_file() else sorted(x for x in src.rglob("*") if x.is_file() or x.is_symlink())
        for f in files:
            rel = f.relative_to(root)
            if any(skip(part) for part in rel.parts):
                continue
            if f.is_symlink() and not _inside(f, root):
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f.resolve(), dst)
            note = ""
            if redact:
                try:
                    text = dst.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    text = None
                if text is not None:
                    n = 0
                    for rx in redact:
                        text, k = re.subn(rx, (lambda m: (m.group(1) if m.re.groups else "") + "[redacted]"), text)
                        n += k
                    if n:
                        dst.write_text(text, encoding="utf-8")
                        note = f"  ({n} redacted)"
            copied.append(rel.as_posix() + note)
    out.mkdir(parents=True, exist_ok=True)
    return copied


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--root", default=".")
    ap.add_argument("--exclude", action="append", default=[], help="extra glob to leave out (repeatable)")
    ap.add_argument("--redact", action="append", default=[], help="regex replaced by [redacted] in text files")
    ap.add_argument("--blind", action="store_true", help="also redact verdict strings (VERDICT_RE); use for audits")
    a = ap.parse_args(argv)
    for f in build(Path(a.out), a.paths, Path(a.root), DEFAULT_EXCLUDE + a.exclude,
                   a.redact + ([VERDICT_RE] if a.blind else [])):
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
