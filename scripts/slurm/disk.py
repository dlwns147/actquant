#!/usr/bin/env python3
"""No Slurm job touches the disk the project is on (user 12-27, the admin's notice a fifth time: it names every running job whose script holds a path of a login
node's disk, and the kit itself wrote the logs there). What a job and the project exchange goes over the storage disk, in <storage>/kit_jobs/:
  disk/<path>    a copy of the project (and of what else of that disk a job names), brought up to date at each submission: only what changed is copied.
                 In the job it stands, read-only, at the path the original has here
  job/<token>/   one submission: what it runs, its log while it runs, its outputs. Gone once the login node has brought them to where they were asked for
Used by sbatch and kjob beside this file. By hand:
  disk.py on             exit 0 where this rule holds, 3 when its storage is away (a `Job storage:` / `Assets:` folder on another disk and a `Job scratch:` line in process/sites.md)
  disk.py sync           bring the copy of this project up to date now
  disk.py wait <job>...  until the outputs of these jobs are here
  disk.py ensure         start the collector when a job is out (the hourly check does); prints what could not be brought
The collector (disk.py follow) is one process per user and storage, started by a submission, over when no job is left."""
from __future__ import annotations

import concurrent.futures
import errno
import fcntl
import glob
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SKIP = {".git", "__pycache__"}
AUTO, NAMED = (50_000, 3e9), (300_000, 60e9)      # files, bytes: a folder a program only mentions; one asked for with --mount


class No(Exception):
    """Why a job cannot be sent; said to who sends it."""


def site(key: str) -> str:
    """The whole value of a line of this machine's block in process/sites.md."""
    import sites
    for ln in sites.mine()[1] or []:
        if m := re.match(r"^\s*-\s*" + key + r"\s*:\s*(.*)$", ln, re.I):
            return m.group(1).strip()
    return ""


def mount(root: str) -> str:
    """The mount point of the disk the project is on; "" when that is the system's own."""
    p = os.environ.get("KIT_JOB_DISK") or os.path.realpath(root)
    while not os.environ.get("KIT_JOB_DISK") and not os.path.ismount(p):
        p = os.path.dirname(p)
    return "" if p == "/" else p


def pattern(m: str) -> str:
    """That disk and its sisters on the other login nodes (/login2-data -> /login[0-9]+-data), for python and bash."""
    return re.sub(r"\d+", "[0-9]+", re.sub(r"([.+*?()|^$\[\]{}])", r"\\\1", m)) + "($|[^A-Za-z0-9_-])"


def storage(root: str) -> list:
    """The folders a job may write besides $KIT_OUT: `Job storage:`, else the user's folder on the disk of `Assets:`; never the project's own disk."""
    me = os.environ.get("USER") or os.popen("id -un").read().strip()
    given = [w for w in site("Job storage").replace("`", " ").replace(",", " ").replace("<user>", me).split(" (")[0].split() if w.startswith("/")]
    if not given and (m := re.search(r"(?<![\w/.])/[\w.-]+(?:/[\w.-]+)*", site("Assets"))) and f"/{me}/" in m.group(0) + "/":
        given = [m.group(0).split(f"/{me}")[0] + f"/{me}"]
    m = os.environ.get("KIT_JOB_DISK")
    if given and not any(os.path.isdir(w) for w in given):       # named and away: never a reason to go back to the project's disk (Codex)
        raise No(f"the storage disk is not reachable now ({', '.join(given)}): submit again when it is")
    return [w for w in given if os.path.isdir(w) and (not (w + "/").startswith(m + "/") if m else os.stat(w).st_dev != os.stat(root).st_dev)]


def store(root: str) -> str:
    """<storage>/kit_jobs where the rule holds, else ""."""
    s = storage(root) if mount(root) and site("Job scratch") else []
    return os.path.join(os.path.realpath(s[0]), "kit_jobs") if s else ""


# ---- the copy

def walk(top: str, most: tuple = (10 ** 9, 1e18), strict: bool = False) -> tuple:
    """({relative path: [size, mtime_ns] or [link target]}, [folders]) below top; No when it is over `most`. strict: what cannot be read is an error."""
    files, dirs, size, todo = {}, [], 0, [""]
    while todo:
        r = todo.pop()
        try:
            es = list(os.scandir(os.path.join(top, r)))
        except OSError:
            if strict:
                raise
            continue
        for e in es:
            p = f"{r}/{e.name}" if r else e.name
            try:
                if e.is_symlink():
                    files[p] = [os.readlink(e.path)]
                elif e.is_dir():
                    if e.name not in SKIP:
                        dirs.append(p)
                        todo.append(p)
                elif e.is_file():
                    s = e.stat()
                    files[p] = [s.st_size, s.st_mtime_ns]
                    size += s.st_size
            except OSError:
                if strict:
                    raise
        if len(files) > most[0] or size > most[1]:
            raise No(f"{top} is too large to copy for a job (over {most[0]} files or {most[1] / 1e9:.0f} GB): name the folder of it you need, or put it on the storage disk once and use it from there")
    return files, dirs


def packages(top: str) -> str:
    """A python installation changes with its site-packages: their times stand for a walk of 30,000 files."""
    ps = [p for p in (top, *glob.glob(f"{glob.escape(top)}/pyvenv.cfg"), *glob.glob(f"{glob.escape(top)}/lib/python*/site-packages")) if os.path.exists(p)]
    return " ".join(f"{p}:{os.stat(p).st_mtime_ns}" for p in ps) if len(ps) > 1 else ""


def put(src: str, dst: str, what: list) -> None:
    """One file or link, whole or not at all."""
    part = f"{dst}.kit{os.getpid()}"
    if os.path.isdir(dst) and not os.path.islink(dst):
        shutil.rmtree(dst)
    if len(what) == 1:
        os.symlink(what[0], part)
    else:
        shutil.copy2(src, part)
    os.replace(part, dst)


def copy(s: str, top: str, most: tuple = (10 ** 9, 1e18), asked_for: bool = True) -> None:
    """disk/<top> is as top is now. One at a time per folder; who waited for a copy begun after its call takes that one. A folder only mentioned (not asked_for):
    a large one is looked at once an hour, one found too large once a day."""
    asked, at = time.time(), s + "/disk" + top
    os.makedirs(s + "/copied", exist_ok=True)
    f = f"{s}/copied/{top.strip('/').replace('/', '+')[-180:]}"
    with open(f + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            had = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            had = {"t": 0, "sig": "", "files": {}, "dirs": []}
        sig = packages(top)
        if had["t"] >= asked or sig and sig == had["sig"]:
            return
        old = asked - had["t"]
        if not asked_for and had.get("no") and old < 86400:
            raise No(had["no"])
        if not asked_for and len(had["files"]) > 5000 and old < 3600:
            return
        t = time.time()
        if os.path.isdir(top) and not os.path.islink(top):
            try:
                files, dirs = walk(top, most)
            except No as x:
                Path(f).write_text(json.dumps({**had, "t": t, "sig": "", "no": str(x)}))
                raise
        else:
            st = os.lstat(top)
            files, dirs = {"": [os.readlink(top)] if stat.S_ISLNK(st.st_mode) else [st.st_size, st.st_mtime_ns]}, []
        p = lambda base, r: os.path.join(base, r) if r else base
        for r in had["files"].keys() - files.keys():
            try:
                os.unlink(p(at, r))
            except OSError:
                pass
        for r in sorted(set(had["dirs"]) - set(dirs), reverse=True):
            try:
                os.rmdir(p(at, r))
            except OSError:
                pass
        os.makedirs(at if "" not in files else os.path.dirname(at), exist_ok=True)
        for r in sorted(set(dirs) - set(had["dirs"])):
            os.makedirs(p(at, r), exist_ok=True)
        new = [r for r, x in files.items() if had["files"].get(r) != x]
        if (n := sum(files[r][0] for r in new if len(files[r]) == 2)) > 2e9:
            print(f"kit: copying {n / 1e9:.1f} GB of {top} to the storage disk (once; later only what changes)", file=sys.stderr, flush=True)

        def one(r: str) -> None:
            try:
                put(p(top, r), p(at, r), files[r])
            except OSError as x:
                if x.errno in (errno.EDQUOT, errno.ENOSPC):
                    raise
                files.pop(r, None)                                # gone or closed to us since the walk
        try:
            with concurrent.futures.ThreadPoolExecutor(16) as ex:
                list(ex.map(one, new))
        except OSError as x:
            raise No(f"no room on the storage disk for the copy of {top}: {x}")
        tmp = f"{f}.{os.getpid()}"
        Path(tmp).write_text(json.dumps({"t": t, "sig": sig, "files": files, "dirs": dirs}))
        os.replace(tmp, f)


def programs(root: str, cwd: str, cmd: list) -> str:
    """The command and the text of the project's scripts it starts, and those they name."""
    text, seen, todo = [" ".join(cmd)], set(), [" ".join(cmd)]
    while todo and len(seen) < 40:
        t = todo.pop(0)
        bases = [root, cwd, *(os.path.join(cwd, d) for d in re.findall(r"\bcd\s+([\w./-]+)", t))]
        for w in re.findall(r"[\w./-]+\.(?:sh|py|sbatch)\b", t):
            f = next((os.path.realpath(os.path.join(b, w)) for b in bases if os.path.isfile(os.path.join(b, w))), "")
            if f and f not in seen and os.path.getsize(f) < 300_000:
                seen.add(f)
                x = Path(f).read_text(errors="replace")
                text.append(x)
                if f.endswith((".sh", ".sbatch")):
                    todo.append(x)
    return "\n".join(text)


def extras(root: str, m: str, text: str) -> list:
    """What else of the project's disk these programs name: files, folders, python installations whole with the interpreter behind their links."""
    out, todo = [], list(dict.fromkeys(w.rstrip("/.") for w in re.findall(re.escape(m) + r"/[\w.@+/-]+", text)))
    inside = lambda p, d: (p + "/").startswith(d + "/")
    while todo:
        p = todo.pop(0)
        if not inside(p, m) or inside(p, root) or inside(root, p) or any(inside(p, d) for d in out) or not os.path.lexists(p) or "/.ssh" in p:
            continue
        d = p
        while d != m and not (os.path.exists(d + "/pyvenv.cfg") or os.path.isdir(d + "/bin") and glob.glob(glob.escape(d) + "/lib/python*/")):
            d = os.path.dirname(d)
        if d != m and os.path.basename(d) not in (".local",) and not inside(root, d):
            out.append(d)
            todo += [q for f in glob.glob(glob.escape(d) + "/bin/python*") for q in hops(f)]
        else:
            out.append(p)
            todo += hops(p)
    return out


def hops(p: str) -> list:
    """The places a link leads over, one by one."""
    out = []
    while os.path.islink(p) and len(out) < 20:
        p = os.path.normpath(os.path.join(os.path.dirname(p), os.readlink(p)))
        out.append(p)
    return out


def prepare(root: str, cwd: str, cmd: list, mounts: list, work: bool) -> list:
    """Everything of the project's disk this job sees is on the storage; mounts of that disk come back as mounts of the copy."""
    s, m, out = store(root), mount(root), []
    text = programs(root, cwd, cmd)
    copy(s, root)
    home = f"{m}/{os.path.basename(os.path.expanduser('~'))}/.local"
    for p in [*extras(root, m, text), *([home] if work and os.path.isdir(home) else [])]:
        try:
            copy(s, p, AUTO, False)
        except No:
            print(f"kit: {p} is not in the job: too large to copy unasked (--mount {p}:{p} asks for it)", file=sys.stderr)
        except OSError:
            pass
    for x in mounts:
        a, _, b = x.partition(":")
        a = os.path.realpath(a)
        if (a + "/").startswith(m + "/"):
            if a == root:
                pass
            elif (root + "/").startswith(a + "/"):               # a folder above the project
                print(f"kit: --mount {x}: of {a} the job sees the project and what the kit copied beside it; name any other folder it needs with its own --mount", file=sys.stderr)
            elif not os.path.exists(a):
                raise No(f"--mount {x}: {a} is not there")
            elif not (a + "/").startswith(root + "/"):
                copy(s, a, NAMED)
            if b.split(":")[0] == a:
                continue                                          # it stands at its own path already
            x = f"{s}/disk{a}:{b.split(':')[0]}:ro"
        out.append(x)
    return out


def freeze(root: str, m: str, j: str, text: str) -> None:
    """The code folders of the investigations this job's programs name, as they are now: the copy goes on with later submissions while the job waits and runs."""
    es = {*re.findall(r"\bE-\d+\b", text), Path(os.environ.get("KIT_RUN_DIR") or "/x/x/x").parent.parent.name}
    ds = [os.path.relpath(d, m) for e in sorted(es) if os.path.isdir(d := f"{root}/experiments/{e}/code") and os.path.realpath(d) == d]
    r = subprocess.run(["tar", "-C", m, "--exclude=__pycache__", "--warning=no-file-changed", "-cf", f"{j}/code.tar", *(["--", *ds] if ds else ["-T", "/dev/null"])], capture_output=True, text=True)
    if r.returncode > 1:
        raise No(f"the code of this job could not be kept: {r.stderr[-300:]}")
    Path(j, "frozen").write_text("".join(f"{d}\n" for d in ds))


# ---- a submission

def new(s: str, root: str, made: float) -> str:
    """made: before the copy was brought up to date; a file changed here after it is not written over."""
    j = f"{s}/job/{time.strftime('%m%d-%H%M%S')}-{secrets.token_hex(4)}"
    os.makedirs(j + "/log")
    os.makedirs(j + "/e")
    save(j, root=root, disk=mount(root), made=made, id="", logs={})
    return j


def load(j: str) -> dict:
    return json.loads(Path(j, "job.json").read_text())


def save(j: str, **kw) -> None:
    d = {**(load(j) if os.path.exists(j + "/job.json") else {}), **kw}
    Path(j, "job.json.new").write_text(json.dumps(d))
    os.replace(j + "/job.json.new", j + "/job.json")


def sent(j: str, id_: str, name: str) -> None:
    """After sbatch took it: the asked place of the log leads to the log while the job runs; then the collector."""
    d = load(j)
    save(j, id=id_, sent=time.time())
    var = {"j": id_, "J": id_, "x": name, "u": os.environ.get("USER", ""), "%": "%"}
    for pat, to in d["logs"].items():
        n = re.sub(r"%(\d*)([jJxu%])", lambda k: var[k.group(2)].zfill(int(k.group(1) or 0)), pat)
        if re.search(r"%\d*[a-zA-Z]", n) or os.path.isdir(f"{to}/{n}"):
            print(f"kit: the log while it runs: {j}/log/", file=sys.stderr)
            continue
        os.makedirs(to, exist_ok=True)
        tmp = f"{to}/.{n}.{os.getpid()}"
        os.symlink(f"{j}/log/{n}", tmp)
        os.replace(tmp, f"{to}/{n}")
    start(os.path.dirname(os.path.dirname(j)))


# ---- bringing it back

def start(s: str) -> None:
    subprocess.Popen([sys.executable, str(HERE / "disk.py"), "follow", s], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, cwd="/")


def tokens(s: str) -> list:
    out = []
    for j in sorted(glob.glob(glob.escape(s) + "/job/*/")):
        try:
            out.append((j.rstrip("/"), load(j)))
        except (OSError, ValueError):
            pass
    return out


def beside(p: str, id_: str) -> str:
    n, k = f"{p}.{id_}", 1
    while os.path.lexists(n):
        n, k = f"{p}.{id_}.{k}", k + 1
    return n


def element(j: str, d: dict, e: str, say) -> None:
    """The outputs of one job (one element of an array): the folder it was told, and the files it changed in its copy of the project's disk."""
    id_ = Path(e, "id").read_text().strip()
    to = Path(e, "to").read_text().strip() if os.path.exists(e + "/to") else ""
    if to and os.path.isdir(e + "/out"):
        to = os.path.join(d["root"], to)
        if os.path.lexists(to):
            say(f"kit: {to} was there already: these outputs are in {(to := beside(to, id_))}")
        os.makedirs(os.path.dirname(to), exist_ok=True)
        part = f"{to}.part"
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(e + "/out", part, symlinks=True)
        os.rename(part, to)
        shutil.rmtree(e + "/out")
    if os.path.isdir(e + "/up"):
        for r, x in sorted(walk(e + "/up", strict=True)[0].items()):
            src, dst = f"{e}/up/{r}", f"{d['disk']}/{r}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.lexists(dst) and (os.path.isdir(dst) and not os.path.islink(dst) or os.lstat(dst).st_mtime > d["made"]):
                say(f"kit: {dst} was changed here while the job ran: the job's is {(dst := beside(dst, id_))}")
            put(src, dst, x)
            os.unlink(src)
        shutil.rmtree(e + "/up")
    Path(e, "got").write_text("")


def bring(j: str, d: dict, over: bool) -> None:
    """What this submission has ready; when its jobs are over, its logs too, and then nothing of it is left on the storage."""
    said: list = []
    for e in sorted(glob.glob(glob.escape(j) + "/e/*/")):
        e = e.rstrip("/")
        if os.path.exists(e + "/id") and (over or os.path.exists(e + "/done")) and not os.path.exists(e + "/got"):
            if over:                                                  # killed between its copy and its word: a whole copy has its name, a cut one is .part
                for x in glob.glob(glob.escape(e) + "/*.part.*"):
                    said.append(f"kit: job {Path(e, 'id').read_text().strip()} was killed while it copied its outputs: what was cut off is lost")
                    shutil.rmtree(x)
            element(j, d, e, said.append)
    if said:
        with open(j + "/said", "a") as f:
            f.write("\n".join(said) + "\n")
    if not over:
        return
    more = Path(j, "said").read_text() if os.path.exists(j + "/said") else ""
    left = {f.name for f in Path(j, "log").iterdir()}
    for pat, to in d["logs"].items():
        rx = re.compile(re.sub(r"%\d*[a-zA-Z]", ".*", re.escape(pat).replace(r"\%", "%")))
        for n in sorted(x for x in left if rx.fullmatch(x)):
            left.discard(n)
            os.makedirs(to, exist_ok=True)
            part = f"{to}/.{n}.{os.getpid()}"
            shutil.copyfile(f"{j}/log/{n}", part)
            if more:
                with open(part, "a") as f:
                    f.write(more)
            os.replace(part, f"{to}/{n}")
        for f in Path(to).glob("*") if os.path.isdir(to) else ():        # a job that never began has no log
            if f.is_symlink() and os.readlink(f).startswith(j + "/") and not f.exists():
                f.unlink()
    shutil.rmtree(j)


def alive() -> dict | None:
    """{job: its script} of the user's jobs Slurm still holds (an array by its first number); None when it does not answer."""
    try:
        r = subprocess.run(["squeue", "-u", str(os.getuid()), "-h", "-o", "%F %o"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return {x[0]: " ".join(x[1:]) for ln in r.stdout.splitlines() if (x := ln.split())} if r.returncode == 0 else None


def follow(s: str) -> int:
    gap, look = float(os.environ.get("KIT_DISK_POLL", 4)), float(os.environ.get("KIT_DISK_SQUEUE", 20))
    while tokens(s):
        with open(s + "/follow.lock", "a") as lk:
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return 0
            at, live, quiet = 0.0, None, {}
            while ts := tokens(s):
                if time.time() - at >= look:
                    at, live = time.time(), alive()
                    fresh = True
                for j, d in ts:
                    if quiet.get(j, 0) > time.time():
                        continue
                    old = time.time() - d["made"]
                    over = bool(fresh and live is not None and d["id"] and at - d.get("sent", d["made"]) > min(30, look) and d["id"] not in live)
                    try:
                        if not d["id"]:                              # its submitter died before it could say the number: found by its script
                            if fresh and old > 60 and (k := next((k for k, c in (live or {}).items() if j + "/" in c), "")):
                                sent(j, k, "")
                            elif old > 86400 and not any(Path(j, "log").iterdir()) and not any(Path(j, "e").iterdir()):
                                shutil.rmtree(j)
                            elif old > 86400:
                                raise No("its job number was never known")
                        else:
                            bring(j, d, over)
                            Path(j, "error").unlink(missing_ok=True)
                    except Exception as x:                           # noqa: BLE001 a full disk, a folder gone: again later, said by the hourly check
                        quiet[j] = time.time() + 300
                        try:
                            Path(j, "error").write_text(f"{type(x).__name__}: {x}")
                        except OSError:
                            pass
                fresh = False
                time.sleep(gap)
    return 0


def wait(s: str, ids: set, most: float = 1800) -> int:
    t = time.time() + most
    while any(d["id"] in ids for _, d in tokens(s)):
        if time.time() > t:
            return 1
        start(s)
        time.sleep(min(3, float(os.environ.get("KIT_DISK_POLL", 3))))
    return 0


def main(a: list) -> int:
    if a[:1] == ["follow"]:
        return follow(a[1])
    root = os.path.realpath(os.environ.get("KIT_ROOT") or ".")
    os.chdir(root)
    try:
        s = store(root)
    except No as x:
        print(f"kit: {x}", file=sys.stderr)
        return 3
    if a[:1] == ["on"]:
        return 0 if s else 1
    if not s:
        return 0
    if a[:1] == ["sync"]:
        copy(s, root)
    elif a[:1] == ["wait"]:
        return wait(s, set(a[1:]))
    elif a[:1] == ["ensure"]:
        ts = tokens(s)
        if ts:
            start(s)
        for j, d in ts:
            if os.path.exists(j + "/error") and os.path.realpath(d["root"]) == root:
                print(f"job {d['id']}: its outputs are not here yet ({Path(j, 'error').read_text()[:200]}); they are in {j}, tried again every 5 minutes")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except No as x:
        sys.exit(f"kit: {x}")
