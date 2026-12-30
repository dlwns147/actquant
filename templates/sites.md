# Sites
<!-- One block per machine or container the project runs on (README, "Moving to another site"). The hook prints
the block of the machine the session runs on (scripts/sites.py: $KIT_SITE, else the short host name; extra names after
the first one also match, e.g. a container's id). Only machine facts here; research state stays in the other files.
"Claude binary: auto" = the one found on the machine. "Download:" = how models and datasets are fetched on this
machine (the kit guard prints it when it refuses a download on a capped login node).
"Assets: <folder>/<E>" = where investigations write large files, "Run scratch: <route> :: <folders>" = any other such place (a run host, a second disk) and how it is reached: of an investigation
whose log.md says `- Storage:`, everything there but keep/ goes a day after its close. For those opened before it, "Run scratch: <route> :: <folders> [:: <file names>]" = what the hourly check removes of a CLOSED investigation once no open one (code, commands,
notebook, any project of the user) names its folder: two parts, the WHOLE folder (copies on a run host); three parts, only the files of 50 MB and
more with these names, written down in the folder (a shared disk that also holds records; route `bash -c`): only kinds that can be made again and
the user approved. The route must be the account that owns the files: those a container wrote as root go only through a container, e.g.
`srun -Q --immediate=300 -p <cpu partitions> -q <no-GPU QOS> -c 1 docker run -i --rm --name <user>_sweep -v /data/user:/data/user debian:stable-slim bash -c` (the name starts with
the user's: some clusters end every other container after minutes, exit 137; mounted at the same path, or the check cannot tell which folders an open investigation names; this small public image is fetched in seconds on any node, a
project's own image is on some nodes only and the route then fails on the others). Nothing else on the line: every word is a folder or a name.
"First GPUs: <host> :: <gpus> :: <ssh command> [:: paused <why>]" = our own GPUs, used before the shared queue; one line per server, in order.
`lab.py run` runs the ssh command at every launch that names no GPU and refuses while enough are free (<host> is the name `--on` uses);
`:: paused <why>` = the user took the server away for now: never connected to. The only record of the order: no copy in RESEARCH.md,
memory or directives. -->

## login-a  login01 login02
- Session opened at: /home/user/proj
- Project root: /home/user/proj
- Claude binary: auto
- First GPUs: server-b :: 4-7 :: ssh -F /home/user/.ssh/cfg server-b
- Compute: the First GPUs, then shared: Slurm partitions p1, p2 (48 GB cards); never another GPU
- Ssh server-b: ssh -F /home/user/.ssh/cfg server-b (how watch.py reaches a server for ssh runs' end_file; default `ssh <host>`)
- Job scratch: /local/user/job_<job id> on each compute node (a path first, `<user>` and `<job id>` filled in: where `kjob` puts a job's outputs, home and temporary files while it runs)
- Job storage: /data/user (a disk other than the project's, seen here and on the nodes: with these two lines no job uses the project's disk; the kit keeps the copy jobs run on, their logs and outputs in its kit_jobs/ (scripts/slurm/disk.py);
  a `kjob` job may write there. Without this line the user's folder on the disk of `Assets:`)
- Job defaults: --image name=/data/user/images/name.tar --mount /data/user/assets:/assets (put before the options of every `kjob`; may be left out)
- Shared queue: p1 at most 4 jobs queued or running per user, p2 at most 2 (the cluster's limits; keep them filled)
- Assets: /data/user/proj-assets/<E> (never > 1 GB under the project root)
- Run scratch: ssh server-b docker exec -i box :: /ssd/user/proj/E-*
- Run scratch: bash -c :: /data/user/proj-assets/E-* :: model-*.safetensors
- Download: models and datasets never on this login node (shared; each user's memory is capped): a CPU Slurm job,
  `cd /data/user && MODEL=<org/name> sbatch /data/user/sbatch/download.sh` (CPU partition, no-GPU QOS; writes
  /data/user/models/<org>/<name>); a GPU job that needs it waits with --dependency=afterok
- CPU jobs: `bash scripts/cpu_job.sh <name> <log> '<command>' [-c 8 --mem 16G -t 30]` (tests, builds, analyses: never here)
- CPU partitions: -p <cpu partitions> -q <no-GPU QOS>
- CPU fallback: -p <GPU partitions with idle cards, the weakest first> -q <QOS> --gres=gpu:1
- Template clone: /home/user/ai-research-loop-template
- Site notes: process/site_notes.md "## login-a"
- Probe: process/site_status.login-a.sh

## server-b-ctr  server-b 3f2a9c1e7b44
- Session opened at: /shared/user/proj
- Project root: /shared/user/proj
- Claude binary: auto
- Compute: local GPUs 4-7 (CUDA_VISIBLE_DEVICES); no Slurm here
- Container: docker run --init --security-opt seccomp=unconfined --security-opt apparmor=unconfined -e IS_SANDBOX=1 ... (create line; exec into it with -e IS_SANDBOX=1 when it lacks it)
- Assets: /ssd/user/proj-assets/<E>
- Download: here, inside the container (local GPU server, no per-user cap)
- Template clone: /shared/user/ai-research-loop-template
- Site notes: process/site_notes.md "## server-b-ctr"
- Probe: process/site_status.server-b-ctr.sh
