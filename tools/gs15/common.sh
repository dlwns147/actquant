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
