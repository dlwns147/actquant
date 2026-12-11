# tools/gs15/common.sh — shared settings of the gs15 lane tools (E-0046, E-0052 rev 1). Sourced, not run.
# gs15: 8x RTX PRO 6000 Blackwell 96 GB, shared with other users / projects.
# One persistent container (E-0052, D-039 / D-041): every run is a process in aqrl_main (image actquant:tf5-gs15,
# --gpus all, /NAS:/NAS and /SSD:/SSD, restart unless-stopped; made by the user / PI, never by these tools). A run is
# `bash <E>/results/logs/<run_id>.sh` as root with CUDA_VISIBLE_DEVICES=<gpu_ids> AQRL_EXP=<E> AQRL_RUN=<run_id> in its
# environment, cwd /NAS/SJ/actquant/<tree>. Records live in gs15's /NAS (CIFS, writable only as root = from inside
# aqrl_main), synced with the cluster only through git (branches rloop-records, search-tf5); nothing is pushed.
# The tools work from two places:
#   - the cluster login node: every step goes over ssh to the gs15 host, then `docker exec` into aqrl_main;
#   - inside aqrl_main (the gs15 PI / executors): the same steps run locally (no docker, no ssh).
# Old per-run containers aqrl_<E>_<run_id> with files under /SSD/actquant_rloop/<E>/ (E-0050 / E-0051, before E-0052) are
# still read by status / pull / clean (legacy branch); no new run starts that way.
GS15_HOST=gs02-gs15
GS15_SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=20 -o BatchMode=yes"
# bulk transfers: no shared connection (a shared master starves the NLP pollers)
GS15_RSYNC_SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=20 -o BatchMode=yes"
GS15_ROOT=/SSD/actquant_rloop        # legacy runs only (E-0050 / E-0051); D-042: nothing new goes there
GS15_IMAGE_tf5=actquant:tf5-gs15     # torch 2.11.0 cu128, transformers 5.26.0, kivi_gemv sm_80..120 (docker/tf5/Dockerfile)
GS15_IMAGE_tf4=actquant:tf4-gs15     # build_images.sh only; no tf4 runs (D-039 / D-040)
GS15_IMAGE=$GS15_IMAGE_tf5
GS15_UIDGID=1001:1001                # eco_user (legacy containers ran as it)
GS15_GPU_TYPE=RTXPro6000
GS15_MAIN=aqrl_main
GS15_NAS=/NAS/SJ/actquant            # gs15's own /NAS (inside aqrl_main and on the gs15 host)
GS15_PROJ=$GS15_NAS/rloop            # gs15 project root (clone of rloop-records)
# Where am I? Inside aqrl_main: /.dockerenv and no docker CLI and the gs15 project clone (override: GS15_IN_MAIN=0|1).
if [ -z "${GS15_IN_MAIN:-}" ]; then
  GS15_IN_MAIN=0
  [ -f /.dockerenv ] && ! command -v docker > /dev/null 2>&1 && [ -d $GS15_PROJ ] && GS15_IN_MAIN=1
fi
if [ "$GS15_IN_MAIN" = 1 ]; then PROJ=$GS15_PROJ; else PROJ=/login2-data/leesangjun/SJ/actquant/rloop; fi
# onhost: bash script on stdin, run on the gs15 host (docker available). Not possible from inside aqrl_main.
onhost() { if [ "$GS15_IN_MAIN" = 1 ]; then echo "onhost: not available inside $GS15_MAIN" >&2; return 9; fi
  $GS15_SSH $GS15_HOST bash -s "$@"; }
# onmain: bash script on stdin, run as root inside aqrl_main (from the cluster: ssh + docker exec -i; inside: local bash)
onmain() { if [ "$GS15_IN_MAIN" = 1 ]; then bash -s "$@"; else $GS15_SSH $GS15_HOST docker exec -i $GS15_MAIN bash -s "$@"; fi; }
gs15() { $GS15_SSH $GS15_HOST "$@"; }   # legacy helper (cluster side only)
check_exp() { [[ "$1" =~ ^E-[0-9]{4}$ ]] || { echo "bad experiment id '$1' (want E-NNNN)" >&2; exit 2; }; }
# logs folder of an experiment on gs15's /NAS: <run_id>.sh (the run script), .log, .pid (pid inside aqrl_main, written
# at start), .rc ("<rc> <start> <end>", written at the end)
logdir() { echo $GS15_PROJ/experiments/$1/results/logs; }
# MAINPS_PY: python run as root inside aqrl_main: `python3 - list|kill <E> [<run_id>]` lists "pid run_id cmdline" of the
# processes whose environment has AQRL_EXP=<E> (and AQRL_RUN=<run_id>), or kills them (TERM, then KILL after 20 s).
# Matching is by that environment only (never by user or command name: other sessions run as root in aqrl_main too).
MAINPS_PY=$(cat <<'PY'
import os, sys, signal, time
mode, exp = sys.argv[1], sys.argv[2]; rid = sys.argv[3] if len(sys.argv) > 3 else None
me = os.getpid()
def procs():
    out = []
    for p in os.listdir('/proc'):
        if not p.isdigit() or int(p) == me: continue
        try:
            env = open('/proc/%s/environ' % p, 'rb').read().split(b'\0')
            cmd = open('/proc/%s/cmdline' % p, 'rb').read().replace(b'\0', b' ').decode(errors='replace').strip()
        except OSError: continue
        d = dict(x.decode(errors='replace').split('=', 1) for x in env if b'=' in x)
        if d.get('AQRL_EXP') == exp and (rid is None or d.get('AQRL_RUN') == rid) and cmd: out.append((int(p), d.get('AQRL_RUN'), cmd))
    return out
ps = procs()
if mode == 'list':
    for p, r, c in ps: print(p, r, c[:120])
    sys.exit(0)
for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
    for p, r, c in ps:
        try: os.kill(p, sig); print('sent', sig.name, p, r, c[:80])
        except ProcessLookupError: pass
    for _ in range(wait * 2):
        ps = procs()
        if not ps: break
        time.sleep(0.5)
    if not ps: break
print('left', len(ps)); sys.exit(1 if ps else 0)
PY
)
