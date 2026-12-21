#!/usr/bin/env python3
"""Cross-project, cross-server issue inbox: one JSON file per issue on the orphan branch `inbox` of the template repo,
reached with the ssh key git already uses (no API token).

  python scripts/issue.py report "title" --body-file f.md      a project reports a problem with the kit
  python scripts/issue.py list [--all] | show ID | comment ID --note "..."
  python scripts/issue.py fixed ID --sha abc123 --note "..."   the template session answers
  python scripts/issue.py send PROJECT --title "..." --body-file f.md   the template session: a point for the project's next research review
  python scripts/issue.py inputs | close-input ID --note "..."   review.py (project side): those points, and their close
  python scripts/issue.py done ID --note "..."                 the project closes it after adopting the fix
  python scripts/issue.py wait                                 exits when something new needs this side (run it as a
                                                               background task: its exit wakes the session)

Settings (optional) in kit.json at the project root, key "issues": repo, remote, project, role (project|template),
poll_s, ssh_command, cache. Older projects: the same key in rloop.json is read too. Same format as `rloop issue`.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path


class _Ctx:
    root: Path = Path.cwd()
    cfg: dict = {}


ctx = _Ctx()


def _find_root(start: Path) -> Path:
    for d in [start, *start.parents]:
        if (d / "kit.json").exists() or (d / "rloop.json").exists():
            return d
    return start


def setup(root: Path | None = None, overrides: dict | None = None) -> None:
    ctx.root = (root or _find_root(Path.cwd())).resolve()
    cfg = {}
    for name in ("rloop.json", "kit.json"):  # kit.json wins
        f = ctx.root / name
        if f.exists():
            try:
                cfg.update((json.loads(f.read_text(encoding="utf-8")).get("issues") or {}))
            except ValueError:
                pass
    cfg.update(overrides or {})
    ctx.cfg = {"issues": cfg}


def P(*a: str) -> Path:
    return ctx.root.joinpath(*a)


def wr(p: Path, s: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")


BRANCH = "inbox"


def _default_role() -> str:
    """The template repo itself answers issues; a plain `list` there hid every open one (12-18: role defaulted to project)."""
    r = ctx.root
    # a project always has CHARTER.md; a stray UPGRADING.md copy in one made subset the "template" and listed every project's issues
    return "template" if r and (r / "UPGRADING.md").is_file() and (r / "templates" / "LAB.md").is_file() \
        and not (r / "CHARTER.md").is_file() else "project"


def cfg() -> dict:
    c = ctx.cfg.get("issues") or {}
    repo = c.get("repo") or "dlwns147/ai-research-loop-template"
    return {"repo": repo, "remote": c.get("remote") or f"git@github.com:{repo}.git",
            "project": c.get("project") or (ctx.root.name if ctx.root else "unknown"),
            "role": c.get("role") or _default_role(), "poll_s": float(c.get("poll_s", 300)),
            "ssh_command": c.get("ssh_command"), "cache": c.get("cache")}


def _ssh_command() -> str | None:
    c = cfg()
    if c["ssh_command"]:
        return c["ssh_command"]
    if os.environ.get("GIT_SSH_COMMAND"):
        return os.environ["GIT_SSH_COMMAND"]
    try:
        r = subprocess.run(["git", "-C", str(ctx.root), "config", "core.sshCommand"], capture_output=True, text=True,
                           timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _dir() -> Path:
    c = cfg()
    return Path(c["cache"]) if c["cache"] else Path.home() / ".cache" / "rloop" / "inbox" / c["repo"].replace("/", "__")


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    sc = _ssh_command()
    if sc:
        env["GIT_SSH_COMMAND"] = sc
    r = subprocess.run(["git", "-C", str(_dir()), *args], capture_output=True, text=True, env=env, timeout=120)
    if check and r.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:2])}: {(r.stderr or r.stdout).strip()[:300]}")
    return r


@contextlib.contextmanager
def _locked():
    """One process at a time in the local clone: a `wait` poll that resets it between another call's commit and push
    would drop that commit while the push still says it succeeded (12-20)."""
    d = _dir()
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.parent / (d.name + ".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _sync() -> None:
    """The local clone at the remote's inbox head (created on first use; the branch too, if the remote lacks it)."""
    d = _dir()
    if not (d / ".git").exists():
        # a clone takes the remote's object format (the template repo uses sha256; a fresh `git init` would not match)
        d.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if _ssh_command():
            env["GIT_SSH_COMMAND"] = _ssh_command()
        r = subprocess.run(["git", "clone", "-q", "--no-checkout", cfg()["remote"], str(d)], capture_output=True,
                           text=True, env=env, timeout=300)
        if r.returncode != 0:
            raise SystemExit(f"git clone {cfg()['remote']}: {(r.stderr or r.stdout).strip()[:300]}")
    r = _git("fetch", "-q", "origin", BRANCH, check=False)
    if r.returncode == 0:
        _git("checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}")
        _git("reset", "-q", "--hard", f"origin/{BRANCH}")
    elif _git("rev-parse", "--verify", "-q", BRANCH, check=False).returncode != 0:
        _git("checkout", "-q", "--orphan", BRANCH)
        _git("rm", "-rqf", "--ignore-unmatch", ".")
        (d / "issues").mkdir(exist_ok=True)
        (d / "README.md").write_text("# kit inbox\n\nOne file per issue (`issues/<id>.json`); written by "
                                     "`python scripts/issue.py`.\n", encoding="utf-8")
        _git("add", "-A")
        _git("commit", "-qm", "inbox: start")


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write(change, msg: str) -> dict:
    """Apply change(dir) -> issue dict on a fresh sync, commit and push; retried when another server pushed first."""
    for attempt in range(4):
        with _locked():
            _sync()
            out = change(_dir())
            _git("add", "-A")
            if _git("diff", "--cached", "--quiet", check=False).returncode == 0:
                return out
            _git("commit", "-qm", msg)
            if _git("push", "-q", "origin", f"{BRANCH}:{BRANCH}", check=False).returncode == 0:
                return out
        time.sleep(1 + attempt)
    raise SystemExit("inbox: push kept being rejected (another server writing?); try again")


def _load(d: Path) -> list[dict]:
    out = []
    for f in sorted((d / "issues").glob("*.json")) if (d / "issues").exists() else []:
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return out


def _engine_ref() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(ctx.root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        sha = ""
    return "kit" + (f", project commit {sha}" if sha else "")


def _view(i: dict) -> dict:
    return {"number": i["id"], "title": i["title"], "labels": [f"project:{i['project']}"] + i.get("labels", []),
            "updated": i["updated"], "url": f"inbox:issues/{i['id']}.json", "state": i.get("state", "open")}


def redact(text: str) -> str:
    """Issues live on a shared branch: host names, IPs and home paths are replaced (issues.redact: false keeps them)."""
    import re
    if not text or (ctx.cfg.get("issues") or {}).get("redact") is False:
        return text
    home = str(Path.home())
    text = text.replace(home, "~")
    for h in {socket.gethostname(), socket.gethostname().split(".")[0]}:
        if h:
            text = re.sub(rf"\b{re.escape(h)}\b", "<host>", text)
    return re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>", text)


def report(title: str, body: str) -> dict:
    c = cfg()
    title, body = redact(title), redact(body)
    iid = f"{dt.datetime.now():%y%m%d-%H%M}-{c['project'][:20]}-{secrets.token_hex(2)}"

    def change(d: Path) -> dict:
        i = {"id": iid, "title": title, "project": c["project"], "state": "open", "labels": [], "created": _now(),
             "updated": _now(), "host": redact(socket.gethostname()), "root": redact(str(ctx.root)), "engine": _engine_ref(),
             "body": body, "comments": []}
        (d / "issues").mkdir(exist_ok=True)
        (d / "issues" / f"{iid}.json").write_text(json.dumps(i, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return i
    _write(change, f"issue {iid}: {title[:60]}")
    return {"number": iid, "url": f"inbox:issues/{iid}.json"}


INPUT_HEAD = ("Input for this project's next research review (the 6-hour review, prompts/lab_review6.md): review.py gives it to one reviewer, who checks it in "
              "the records; the researcher does nothing with it here.\n\n")


def send(project: str, title: str, body: str) -> dict:
    """Template side: a point the template analysts found that the project's own reviews may have missed (user 12-20: the research review is
    the project's own). Labelled `review-input`: no session's list or wait shows it; the project's review.py fetches and closes it."""
    iid = f"{dt.datetime.now():%y%m%d-%H%M}-input-{project[:20]}-{secrets.token_hex(2)}"
    title, body = redact(title), redact(body)

    def change(d: Path) -> dict:
        if project not in {i["project"] for i in _load(d)}:
            raise SystemExit(f"no project {project!r} has ever written to the inbox: check the name")
        i = {"id": iid, "title": f"[review input] {title}", "project": project, "state": "open", "labels": ["review-input"],
             "created": _now(), "updated": _now(), "host": redact(socket.gethostname()), "root": "", "engine": "kit",
             "body": INPUT_HEAD + body, "comments": []}
        (d / "issues" / f"{iid}.json").write_text(json.dumps(i, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return i
    _write(change, f"review input {iid}: {title[:60]}")
    return {"number": iid, "url": f"inbox:issues/{iid}.json"}


def inputs() -> list[dict]:
    """Project side: the open review inputs for this project, whole."""
    with _locked():
        _sync()
        issues = _load(_dir())
    p = cfg()["project"]
    return [i for i in issues if i.get("state", "open") == "open" and i.get("project") == p and "review-input" in i.get("labels", [])]


def _update(iid: str, fn, msg: str) -> dict:
    def change(d: Path) -> dict:
        f = d / "issues" / f"{iid}.json"
        if not f.exists():
            raise SystemExit(f"no issue {iid} in the inbox")
        i = json.loads(f.read_text(encoding="utf-8"))
        fn(i)
        i["updated"] = _now()
        f.write_text(json.dumps(i, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return i
    return _write(change, msg)


def list_issues(state: str = "open", label: str | None = None) -> list[dict]:
    with _locked():
        _sync()
        issues = _load(_dir())
    rows = [_view(i) for i in issues if state == "all" or i.get("state", "open") == state]
    return [r for r in rows if not label or label in r["labels"]]


def show(iid: str) -> dict:
    with _locked():
        _sync()
        issues = _load(_dir())
    for i in issues:
        if i["id"] == iid:
            return i
    raise SystemExit(f"no issue {iid} in the inbox")


def comment(iid: str, text: str) -> None:
    _update(iid, lambda i: i["comments"].append({"t": _now(), "host": redact(socket.gethostname()), "text": redact(text)}),
            f"issue {iid}: comment")


def fixed(iid: str, sha: str, note: str) -> None:
    """Template side: the fix is pushed; the project installs it and closes the issue."""
    def fn(i):
        i["comments"].append({"t": _now(), "host": redact(socket.gethostname()),
                              "text": redact(f"Fixed in `{sha}`. {note}".strip()) + " Adopt it as UPGRADING.md says, drop any "
                              f"local patch for this, then `python scripts/issue.py done {iid}`."})
        if "fixed" not in i["labels"]:
            i["labels"].append("fixed")
        i["fixed_sha"] = sha
    _update(iid, fn, f"issue {iid}: fixed in {sha}")


def done(iid: str, note: str = "") -> None:
    """Project side: installed; closes the issue."""
    def fn(i):
        if note:
            i["comments"].append({"t": _now(), "host": redact(socket.gethostname()), "text": redact(note)})
        i["state"] = "closed"
        i["closed"] = _now()
    _update(iid, fn, f"issue {iid}: closed")


def waiting() -> list[dict]:
    """What needs this side now: the template sees open issues without `fixed`; a project sees its `fixed` ones."""
    c = cfg()
    quiet = ("review-input", "note")       # review inputs go to review.py; old research notes are retired (user 12-20)
    if c["role"] == "template":
        return [i for i in list_issues("open") if "fixed" not in i["labels"] and not set(quiet) & set(i["labels"])]
    return [i for i in list_issues("open", f"project:{c['project']}") if "fixed" in i["labels"] and not set(quiet) & set(i["labels"])]


def _seen_path() -> Path:
    return Path.home() / ".cache" / "rloop" / "seen" / f"{cfg()['project']}_{cfg()['role']}.json"


def wait(poll_s: float | None = None, max_s: float | None = None) -> list[dict]:
    """Block until an item needs this side that was not reported before (or max_s passes); print and return them.
    Meant as a session's background task: its exit wakes the session."""
    poll = cfg()["poll_s"] if poll_s is None else poll_s
    try:
        seen = set(json.loads(_seen_path().read_text(encoding="utf-8")))
    except (OSError, ValueError):
        seen = set()
    t0, fails = time.time(), 0
    while True:
        try:
            new = [i for i in waiting() if f"{i['number']}@{i['updated']}" not in seen]
            fails = 0
        except (SystemExit, OSError, subprocess.TimeoutExpired) as e:  # network / key problem: say it, do not hang
            fails += 1                     # 12-16: single fetch timeouts (a busy login node) ended the wait 3 times
            if fails < 5 and not isinstance(e, SystemExit):
                time.sleep(poll)
                continue
            print(f"inbox not reachable ({fails} tries): {e}")
            return []
        if new:
            seen |= {f"{i['number']}@{i['updated']}" for i in new}
            _seen_path().parent.mkdir(parents=True, exist_ok=True)
            wr(_seen_path(), json.dumps(sorted(seen)))
            for i in new:
                print(f"{i['number']} [{', '.join(i['labels'])}] {i['title']}")
            return new
        if max_s is not None and time.time() - t0 >= max_s:
            return []
        time.sleep(poll)



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["report", "list", "show", "wait", "fixed", "done", "comment", "send", "inputs", "close-input"])
    ap.add_argument("arg", nargs="?", help="report: title; send: project; show / fixed / done / comment: issue id")
    ap.add_argument("--title", default="", help="send: the input's title")
    ap.add_argument("--body", default="")
    ap.add_argument("--body-file", default=None)
    ap.add_argument("--sha", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--poll", type=float, default=None)
    ap.add_argument("--role", choices=["project", "template"], default=None)
    ap.add_argument("--project", default=None, help="the project label (default: kit.json, else the root folder name)")
    ap.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    ov = {k: v for k, v in (("role", a.role), ("project", a.project)) if v}
    setup(Path(a.root) if a.root else None, ov)
    if a.action == "report":
        body = Path(a.body_file).read_text(encoding="utf-8") if a.body_file else a.body
        print(json.dumps(report(a.arg, body)))
    elif a.action == "send":
        body = Path(a.body_file).read_text(encoding="utf-8") if a.body_file else a.body
        if not (a.arg and a.title and body.strip()):
            ap.error("send PROJECT --title T --body-file F")
        print(json.dumps(send(a.arg, a.title, body)))
    elif a.action == "inputs":
        print(json.dumps(inputs(), ensure_ascii=False))
    elif a.action == "close-input":
        done(a.arg, a.note)
        print(f"{a.arg}: closed")
    elif a.action == "list":
        for i in (list_issues("open") if a.all else waiting()):
            print(f"{i['number']} [{', '.join(i['labels'])}] {i['title']}")
    elif a.action == "show":
        print(json.dumps(show(a.arg), indent=2, ensure_ascii=False))
    elif a.action == "wait":
        wait(a.poll)
    elif a.action == "fixed":
        fixed(a.arg, a.sha, a.note)
        print(f"{a.arg}: marked fixed")
    elif a.action == "done":
        done(a.arg, a.note)
        print(f"{a.arg}: closed")
    elif a.action == "comment":
        comment(a.arg, a.note)
        print(f"{a.arg}: commented")
    return 0


if __name__ == "__main__":
    sys.exit(main())
