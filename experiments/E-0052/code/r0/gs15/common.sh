# tools/gs15/common.sh — shared settings of the gs15 lane tools (E-0046). Sourced, not run.
# gs15: 8x RTX PRO 6000 Blackwell 96 GB, shared with other users / projects. Our footprint lives only under
# /SSD/actquant_rloop (one folder per experiment, shared inputs in assets/, own model copies in models/), in containers
# named aqrl_<E>_<run_id> and in the docker images actquant:tf4-gs15 / actquant:tf5-gs15 (build_images.sh, D-025).
GS15_HOST=gs02-gs15
GS15_SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=20 -o BatchMode=yes"
# bulk transfers: no shared connection (a shared master starves the NLP pollers)
GS15_RSYNC_SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=20 -o BatchMode=yes"
GS15_ROOT=/SSD/actquant_rloop
GS15_IMAGE_tf4=actquant:tf4-gs15   # torch 2.7.1 cu128, transformers 4.51.3, hub 0.30.2, kivi_gemv sm_120 (docker/tf4/Dockerfile)
GS15_IMAGE_tf5=actquant:tf5-gs15   # torch 2.11.0 cu128, transformers 5.26.0, kivi_gemv sm_80..120 (docker/tf5/Dockerfile = E-0045's)
GS15_IMAGE=$GS15_IMAGE_tf5         # helper containers (clean.sh); tf4 image not built on gs15 (D-027)
GS15_UIDGID=1001:1001          # eco_user: every file we make on gs15 stays removable without root
GS15_GPU_TYPE=RTXPro6000
PROJ=/login2-data/leesangjun/SJ/actquant/rloop
SJ=/login2-data/leesangjun/SJ
# One persistent container (E-0052, D-039): every tf5 run is a process in aqrl_main (docker exec), not a container of
# its own. aqrl_main: image tf5, --gpus all, --init, restart unless-stopped, /SSD/actquant_rloop rw + /SSD/huggingface ro,
# CAP_SYS_ADMIN + apparmor=unconfined so that each run gets a private mount namespace (unshare -m) in which /NAS/SJ and
# /login2-data/leesangjun/SJ are its experiment's nas/ mirror (as the old per-run containers had); the run then drops to
# eco_user (setpriv) with CUDA_VISIBLE_DEVICES=<gpu_ids>. Every run process carries AQRL_EXP=<E> AQRL_RUN=<run_id> in its
# environment (status.sh / clean.sh find it by that) and writes runs/<run_id>.pid (pid inside aqrl_main).
# Old per-run containers aqrl_<E>_<run_id> (E-0050 / E-0051, and tf4 runs) are still handled by status / pull / clean.
GS15_MAIN=aqrl_main
# python run inside aqrl_main as eco_user (root there has no CAP_SYS_PTRACE, so it cannot read the environ of eco_user
# processes; the run processes are eco_user after setpriv): `python3 - list|kill <E> [<run_id>]` lists "pid run_id cmdline" of the processes
# whose environment has AQRL_EXP=<E> (and AQRL_RUN=<run_id>), or kills them (TERM, then KILL after 20 s).
# Used in remote scripts as: docker exec -i -u $GS15_UIDGID $GS15_MAIN python3 - list E-0052 <<'PY' / $MAINPS_PY / PY
MAINPS_PY=$(cat <<'PY'
import os, sys, signal, time
mode, exp = sys.argv[1], sys.argv[2]; rid = sys.argv[3] if len(sys.argv) > 3 else None
def procs():
    out = []
    for p in os.listdir('/proc'):
        if not p.isdigit(): continue
        try:
            env = open('/proc/%s/environ' % p, 'rb').read().split(b'\0')
            cmd = open('/proc/%s/cmdline' % p, 'rb').read().replace(b'\0', b' ').decode(errors='replace').strip()
        except OSError: continue
        d = dict(x.decode(errors='replace').split('=', 1) for x in env if b'=' in x)
        if d.get('AQRL_EXP') == exp and (rid is None or d.get('AQRL_RUN') == rid): out.append((int(p), d.get('AQRL_RUN'), cmd))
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
gs15() { $GS15_SSH $GS15_HOST "$@"; }
check_exp() { [[ "$1" =~ ^E-[0-9]{4}$ ]] || { echo "bad experiment id '$1' (want E-NNNN)" >&2; exit 2; }; }
# Layout per experiment on gs15 ($GS15_ROOT/<E>/):
#   nas/   mirror of the cluster's /login2-data/leesangjun/SJ (= /NAS/SJ) holding only what push.sh sent; mounted at /NAS/SJ and
#          /login2-data/leesangjun/SJ, so code with cluster paths runs unchanged:
#            nas/actquant/search[_tf5]/              code tree (no save/, no data_local/)
#            nas/actquant/rloop/experiments/<E>/     code/ + results/ (run logs in results/logs/)
#            nas/<other paths>                       inputs listed in experiments/<E>/code/gs15_inputs.txt
#   ssd/<top>/  inputs that live under the cluster's /SSD (= /data-store1/leesangjun/SSD); mounted read-only at /SSD/<top>
#   runs/<run_id>.sh (command), runs/<run_id>.rc (exit code, written at the end), home/ (HOME, caches)
#   runs/<run_id>.launch (root part in aqrl_main: mounts, then setpriv), runs/<run_id>.pid (pid inside aqrl_main)
