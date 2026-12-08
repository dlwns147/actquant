"""E-0004 audit fix (round 1): make the six scheduler logs visible to the audit bundle and check them
against the job register.

Why: the engine copies experiment directories into the audit bundle with `ignore_patterns("*.log")`
(rloop/loop.py, copy_any), so `results/jobs/*.log` never reached the auditor although they exist on disk.
This script
  1. copies each log named in results/jobs.jsonl to results/jobs/<name>.log.txt (lines containing
     HF_TOKEN are dropped; there are none, but the filter is applied anyway),
  2. checks, for every register row, that
       - the log file exists and its sha256 is recorded,
       - the .sbatch file's `#SBATCH --output=` is exactly that log path,
       - the .sbatch command line is the register's `cmd`,
       - the log's `[cpu_job] <container>: <command>` line repeats the register command and its container
         name embeds the register's Slurm job_id,
       - the output directory argument in the command equals the RUN MANIFEST `out_dir` (when the run printed
         one) and the results directory exists with a log.txt whose first line matches the manifest,
       - __RLOOP_T1 - __RLOOP_T0 equals the register's measured seconds,
       - the RUN MANIFEST script digest equals the digest of code/e0004_cluster_boot.py where applicable,
  3. writes results/jobs/log_register_check.json.
Read-only on everything except the two outputs above. CPU only, seconds of work.
"""
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
JOBS = RES / "jobs"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    code_digest = sha(EXP / "code" / "e0004_cluster_boot.py")
    rows = [json.loads(l) for l in (RES / "jobs.jsonl").read_text().splitlines() if l.strip()]
    out, all_ok = [], True
    for i, r in enumerate(rows, 1):
        chk = {"register_line": i, "name": r["name"], "job_id": r["job_id"], "rc": r["rc"], "secs": r["secs"]}
        logp, sbp = JOBS / r["log"], JOBS / f"{r['name']}.sbatch"
        chk["log_exists"] = logp.is_file()
        chk["sbatch_exists"] = sbp.is_file()
        if not (chk["log_exists"] and chk["sbatch_exists"]):
            chk["ok"] = False
            out.append(chk)
            all_ok = False
            continue
        raw = logp.read_text(encoding="utf-8", errors="replace").splitlines()
        kept = [l for l in raw if "HF_TOKEN" not in l.upper()]
        chk["log_sha256"] = sha(logp)
        chk["log_lines"] = len(raw)
        chk["lines_redacted"] = len(raw) - len(kept)
        txt = JOBS / f"{r['name']}.log.txt"
        txt.write_text("\n".join(kept) + "\n", encoding="utf-8")
        chk["audit_copy"] = str(txt.relative_to(EXP))
        chk["audit_copy_identical_to_log"] = chk["lines_redacted"] == 0 and txt.read_text() == logp.read_text(
            encoding="utf-8", errors="replace").rstrip("\n") + "\n"

        sb = sbp.read_text().splitlines()
        sb_out = [l.split("=", 1)[1] for l in sb if l.startswith("#SBATCH --output=")]
        chk["sbatch_output_is_log"] = sb_out == [str(logp)]
        cmd_line = [l for l in sb if l.startswith("bash ")]
        chk["sbatch_cmd_equals_register_cmd"] = len(cmd_line) == 1 and shlex.split(cmd_line[0]) == r["cmd"]

        inner = r["cmd"][-1]  # the command passed to cpu_job.sh
        cj = [l for l in raw if l.startswith("[cpu_job] ")]
        m = re.match(r"\[cpu_job\] (\S+): (.*)$", cj[0]) if cj else None
        chk["log_cpu_job_container"] = m.group(1) if m else None
        chk["log_cmd_equals_register"] = bool(m) and m.group(2) == inner
        chk["container_name_has_job_id"] = bool(m) and f"_{r['job_id']}_" in m.group(1)

        t0 = [int(l.split()[1]) for l in raw if l.startswith("__RLOOP_T0 ")]
        t1 = [int(l.split()[1]) for l in raw if l.startswith("__RLOOP_T1 ")]
        chk["log_t1_minus_t0"] = (t1[0] - t0[0]) if t0 and t1 else None
        chk["secs_match_register"] = chk["log_t1_minus_t0"] == int(round(r["secs"]))

        out_arg = inner.split()[-1]
        chk["out_dir_arg"] = out_arg
        out_dir = Path(out_arg)
        chk["out_dir_exists"] = out_dir.is_dir()
        man = [l for l in raw if l.startswith("RUN MANIFEST ")]
        if man:
            mj = json.loads(man[0][len("RUN MANIFEST "):])
            chk["manifest_out_dir_equals_arg"] = mj["out_dir"] == out_arg and mj["argv"][-1] == out_arg
            chk["manifest_script_sha256"] = mj["script_sha256"]
            chk["manifest_script_equals_code_copy"] = mj["script_sha256"] == code_digest
            chk["manifest_NR"] = mj["NR"]
            rlog = out_dir / "log.txt"
            chk["results_log_first_line_equals_manifest"] = rlog.is_file() and \
                rlog.read_text().splitlines()[0] == man[0]
            rm = out_dir / "run_manifest.json"
            chk["results_run_manifest_equals_log_manifest"] = rm.is_file() and json.loads(rm.read_text()) == mj
        else:
            chk["manifest_out_dir_equals_arg"] = None  # round-0 script predates the RUN MANIFEST line
            chk["manifest_note"] = "round-0 script version printed no RUN MANIFEST; out_dir taken from the command"
        # tail of the job log carries the same container name (wrapper cleanup), tying start and end
        chk["container_name_in_log_tail"] = bool(m) and any(l.strip() == m.group(1) for l in raw[-6:])

        req = ["sbatch_output_is_log", "sbatch_cmd_equals_register_cmd", "log_cmd_equals_register",
               "container_name_has_job_id", "secs_match_register", "out_dir_exists", "container_name_in_log_tail"]
        if man:
            req += ["manifest_out_dir_equals_arg", "results_log_first_line_equals_manifest",
                    "results_run_manifest_equals_log_manifest"]
        chk["ok"] = all(chk.get(k) is True for k in req) and r["rc"] == 0
        all_ok &= chk["ok"]
        out.append(chk)

    report = {"why": "audit bundle drops *.log (rloop/loop.py copy_any ignore_patterns); .log.txt copies added",
              "code_copy_sha256": code_digest, "all_ok": all_ok, "jobs": out}
    (JOBS / "log_register_check.json").write_text(json.dumps(report, indent=1))
    for c in out:
        print(c["register_line"], c["name"], c["job_id"], "ok" if c["ok"] else "FAIL",
              {k: v for k, v in c.items() if v is False})
    print("ALL_OK", all_ok)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
