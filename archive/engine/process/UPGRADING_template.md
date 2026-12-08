# Updating and restarting a running project

**Read this before you stop, restart or update the engine of a project that is running** (`python -m rloop cycle`),
including when you adopt new commits of this template. Commands run from the project root and use the project's own
Python (e.g. `.venv/bin/python`).

A careless restart is expensive. In one project, seven restarts in six hours killed 56 executor calls and 27 GPU jobs,
and each of them started again from scratch.

## 1. Which case are you in?

| What changed or happened | Restart? | What to do |
|---|---|---|
| Only prompts (`rloop/prompts/*.md`) | **No** | Edit them in place. Every call reads its prompt fresh. |
| `rloop.json` (project settings) | Yes | Section 3. |
| Engine code (`rloop/*.py`), e.g. new template commits | Yes | Section 2. Batch the commits first. |
| The engine crashed or was killed | Start it | Section 4. |
| A usage limit stopped the engine | Start after the reset | Section 5. |
| You want the engine on another machine | Yes | Drain first (Section 3), then start it on the new machine. |

**Batch updates.** Restart at most every few hours, not for every template commit. The exception is a fix for
something that is burning money or blocking runs right now.

## 2. Update the engine code (template commits)

1. **See what is new.** Use a clone of the template outside the project; the installed commit is in the project's
   `process/CHANGELOG.md`.
   ```bash
   git -C <template-clone> pull
   git -C <template-clone> log --oneline <installed-commit>..HEAD
   ```
2. **Prepare a staging copy while the engine keeps running.**
   ```bash
   rm -rf /tmp/stage && cp -r rloop /tmp/stage
   ```
   - Port the new commits into `/tmp/stage`, keeping this project's own changes to the engine.
   - Never edit files the running engine uses.
3. **Test the staging copy.** Put it into a copy of the project, or into the template clone if the project has no local
   changes, then:
   ```bash
   python -m pytest -q tests/
   python tests/smoke.py
   ```
4. **Drain.** `python -m rloop drain --wait`
   - The engine starts nothing new, finishes what is running, and exits; `--wait` returns once it has exited.
   - Long experiments make this take hours. See Section 6 if you cannot wait.
   - To cancel the drain: `python -m rloop drain --cancel`.
5. **Install.** `rloop/host/install_engine.sh /tmp/stage`
   - It refuses while the engine is alive.
   - It copies each changed file as `<name>.new` and renames it over the old one. Never edit a running file in place.
6. **Start on the same machine** (the host in `process/engine.json`): `python -m rloop cycle`, in the same way as
   before (e.g. under `nohup`, or `sbatch rloop/host/engine_slurm.sh`).
7. **Verify.** Run `python -m rloop health` (it exits 0 when nothing needs attention) and read the first log lines:
   - `reconcile:` lines should say `adopted`, `resumed`, `continuing the interrupted run` or `kept`. Seeing `killed`
     means work was lost.
   - Check for `WARNING executor permissions` and `executor launch probe` lines.
8. **Record** the installed template commit and what you adapted in `process/CHANGELOG.md`.

## 3. Change `rloop.json`

```bash
python -m rloop drain --wait
cp rloop.json rloop.json.bak
# edit rloop.json (write rloop.json.new, check it with: python -m json.tool rloop.json.new, then mv it)
python -m rloop cycle
python -m rloop health
```

The engine reads `rloop.json` only when it starts.

## 4. After a crash or a kill

Start it again on the **same machine**: `python -m rloop cycle`. A refused start means another engine is still alive;
check `process/engine.json`, and do not delete that file to force a start.

What the restarted engine (from this commit on) does with each experiment that was running:

| State at the stop | What the new engine does |
|---|---|
| Its executor call still runs, or finished meanwhile | **Adopts** it: waits for it and reads its result. Nothing is rerun, and its jobs keep running. |
| Its executor call died, but its Claude session is known | **Resumes** the session ("continue where you stopped"). Local jobs that still run are kept and waited for. |
| The executor had finished and the audit was in progress | **Continues** at the audit with the saved result (`progress.json`). The fix-round counters are kept. |
| None of these (other machine, old engine) | Archives the attempt to `attempts/attempt-N/` and reruns it. |

Idea-stage calls in flight (propose, review, analysis) are lost and redone. They are cheaper than executor calls, but
not free.

## 5. After a usage limit

The engine stopped by itself and kept the work (`process/USAGE_LIMIT.json` holds the message and the reset time).

- `python -m rloop cycle` refuses to start before the reset time; when the message names none, it waits 30 minutes.
- If the limit is already lifted (for example, you switched accounts): `python -m rloop cycle --ignore-limit`.
- `python -m rloop health` shows the limit.

## 6. If waiting for the drain is too long

- **Engine before commit `fb0b226`** (executor calls cannot be adopted): **always drain.** Stopping it kills every
  executor call and job, and each reruns from the start.
- **Engine at `fb0b226` or later:** you may stop it, but only like this:
  - Stop only the engine process, by its exact pid from `process/engine.json`: `kill <pid>`.
  - Never use `pkill -f`, `killall`, or kill a process group. Those kill the executors as well, and can kill your
    own shell.
  - Then install (Section 2, step 5) and start again on the same machine right away.

## Never

- Restart in a loop, or restart for a prompt-only change.
- Run two engines on one project, or delete `process/engine.json` to force a start.
- Move the engine to another machine while executors run. They cannot be adopted from there and will rerun.
- Edit `rloop/*.py` of a running engine in place.
