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
- Size: a file over --max-mb (default 20) is not copied; it is listed in the packet's LARGE_FILES.md (path, size, lines)
  so the reader says what it could not check. A packet over 200 MB in all is refused: name the files the role needs,
  not whole results folders (12-14: an audit packet of 2.0 GB, gate packets of 4 MB; every reader turn re-reads them).
- A prereg review packet `experiments/E/calls/review_N` (N >= 2) is refused while an issue of review N-1 has no
  `- Review N-1 issue k:` disposition in prereg.md, or asks for a `probe` and has neither a `results/probes/` file newer
  than that review nor a rejected / removed disposition (PROCESS step 3: decide each issue, measure before resubmitting).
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


MAX_TOTAL_MB = 200


def build(out: Path, paths: list[str], root: Path, exclude: list[str], redact: list[str] | None = None,
          max_mb: float = 20) -> list[str]:
    root = root.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists: build each packet in a new folder")
    bad = [p for p in paths if Path(p).is_absolute() or ".." in Path(p).parts or not _inside(root / p, root)]
    if bad:
        raise SystemExit(f"refused (outside the project root): {', '.join(bad)}")
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        raise SystemExit(f"not found: {', '.join(missing)}")
    copied, large, total = [], [], 0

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
            size = f.resolve().stat().st_size
            if size > max_mb * 1e6:
                try:
                    with open(f.resolve(), "rb") as fh:
                        lines = sum(1 for _ in fh)
                except OSError:
                    lines = "?"
                large.append(f"- {rel.as_posix()}: {size / 1e6:.0f} MB, {lines} lines (not copied: over {max_mb:g} MB)")
                continue
            total += size
            if total > MAX_TOTAL_MB * 1e6:
                shutil.rmtree(out, ignore_errors=True)
                raise SystemExit(f"refused: the packet passes {MAX_TOTAL_MB} MB at {rel}: name the files the role needs, "
                                 "not whole folders (results data, logs)")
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
    if large:
        (out / "LARGE_FILES.md").write_text("# Files left out of this packet for size (the PI has them)\n"
                                            + "\n".join(large) + "\n")
        copied += [x[2:] for x in large]
    return copied


def review_ready(out: Path, root: Path) -> list[str]:
    """Problems that block review N of a prereg (empty = ready). Mechanical: counts lines, compares file times."""
    m = re.search(r"(experiments/[^/]+)/calls/review_(\d+)$", out.resolve().as_posix())
    if not m or int(m.group(2)) < 2:
        return []
    exp = out.resolve().parent.parent
    n = int(m.group(2)) - 1
    rv, pre = exp / f"review_{n}.md", exp / "prereg.md"
    if not rv.exists() or not pre.exists():
        return []
    blk = re.findall(r"```review\s*\n(.*?)```", rv.read_text(errors="ignore"), re.S)
    issues = [ln for ln in (blk[-1] if blk else "").splitlines() if ln.strip().startswith("- {")]
    disp = dict(re.findall(rf"^- Review {n} issue (\d+):\s*(\w+)", pre.read_text(errors="ignore"), re.M))
    probes = exp / "results" / "probes"
    fresh = probes.is_dir() and any(f.stat().st_mtime > rv.stat().st_mtime for f in probes.rglob("*") if f.is_file())
    bad = []
    for k, ln in enumerate(issues, 1):
        d = disp.get(str(k), "").lower()
        if not d:
            bad.append(f"review_{n} issue {k}: no disposition line in prereg.md")
        elif "probe:" in ln and d not in ("rejected", "removed") and not fresh:
            bad.append(f"review_{n} issue {k} asked for a probe: no results/probes file newer than review_{n}.md")
    return bad


LOCK_GUARD_SINCE = 1797168575  # 2026-12-13 22:29 KST: locks made earlier are not checked (they predate the guard)


def lock_ok(exp: Path) -> str:
    """Empty when an executor run (not a probe) may start in this experiment; else why not. Mechanical: a lock must
    match prereg.md and name a passing review or fix check (`- Reviewed: review_N` / `- Fix-checked: fixcheck_N`
    whose file says `ok_to_lock: true`), or, for a baseline or feasibility check that takes no design review (PROCESS
    step 3), say `- Reviewed: none (baseline brief)` / `none (feasibility brief)` with no review file in the folder;
    a prereg with reviews and no lock is still in review."""
    pre, lock = exp / "prereg.md", exp / "prereg.lock"
    if not pre.exists():
        return ""
    root = exp.resolve().parent.parent
    if (root / "kit.json").is_file() and (root / "CHARTER.md").is_file():      # a method nobody selected takes no full run (user 12-19)
        import subprocess
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("idea.py")), "check", str(pre.resolve())], cwd=root, capture_output=True, text=True)
        if r.returncode:
            return f"{exp.name}: {r.stderr.strip()[-600:]}"
    reviewed = list(exp.glob("review_*.md"))
    if not lock.exists():
        return f"{exp.name}: in review, not locked (PROCESS step 4); only probes run before the lock" if reviewed else ""
    if lock.stat().st_mtime < LOCK_GUARD_SINCE:
        return ""
    import hashlib
    if hashlib.sha256(pre.read_bytes()).hexdigest() not in lock.read_text(errors="ignore"):
        return f"{exp.name}: prereg.md changed after the lock (a locked prereg is never edited)"
    text = pre.read_text(errors="ignore")
    if not reviewed and re.search(r"^- Reviewed:\s*none \((?:baseline|feasibility) brief\)", text, re.M):
        return ""
    for f in re.findall(r"^- (?:Reviewed|Fix-checked):\s*((?:review|fixcheck)_\w+)", text, re.M):
        g = exp / f"{f}.md"
        if g.exists() and re.search(r"ok_to_lock:\s*true", g.read_text(errors="ignore")):
            return ""
    return (f"{exp.name}: locked without a passing review or fix check (`- Reviewed: review_N` / `- Fix-checked: "
            "fixcheck_N` naming a file with ok_to_lock: true); 12-13: E-0111 locked and ran over four blocking reviews")


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["--lock-ok"]:
        why = lock_ok(Path(argv[1]))
        if why:
            print(why, file=sys.stderr)
        return 1 if why else 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--root", default=".")
    ap.add_argument("--exclude", action="append", default=[], help="extra glob to leave out (repeatable)")
    ap.add_argument("--redact", action="append", default=[], help="regex replaced by [redacted] in text files")
    ap.add_argument("--blind", action="store_true", help="also redact verdict strings (VERDICT_RE); use for audits")
    ap.add_argument("--max-mb", type=float, default=20, help="files over this size are listed, not copied")
    a = ap.parse_args(argv)
    bad = review_ready(Path(a.out), Path(a.root).resolve())
    if bad:
        raise SystemExit("not ready for the next review (PROCESS step 3):\n  " + "\n  ".join(bad))
    for f in build(Path(a.out), a.paths, Path(a.root), DEFAULT_EXCLUDE + a.exclude,
                   a.redact + ([VERDICT_RE] if a.blind else []), a.max_mb):
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
