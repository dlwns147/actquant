#!/bin/bash
# push.sh <E> — send experiments/<E>/code, the code tree(s) it needs and the inputs it lists to gs15:/SSD/actquant_rloop/<E>/.
# experiments/<E>/code/gs15_inputs.txt (optional; '#' starts a comment):
#   tree search | tree search_tf5     code tree(s) to send (default: search); save/, data_local/, out/, paper/, prev/,
#                                     .git, __pycache__ and the kivi build/ / *.so / egg-info are left out (the image's kivi_gemv is used) (search_tf5/save stays a symlink to ../search/save)
#   <path>                            a file or folder to send, written as the cluster or container sees it:
#                                     /NAS/SJ/... or /login2-data/leesangjun/SJ/...      -> <E>/nas/...  (seen at /NAS/SJ/...)
#                                     /SSD/... or /data-store1/leesangjun/SSD/...         -> <E>/ssd/...  (seen at /SSD/..., read-only)
#                                     /SSD/huggingface/... is skipped (gs15 has its own copy, mounted read-only)
#                                     search/save/... and /SSD/... inputs are kept once in /SSD/actquant_rloop/assets/
#                                     (persistent, shared) and hard-linked into <E>/ (no second copy, no re-transfer)
# Incremental (rsync); code/ and trees are mirrored with --delete, inputs are only added.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: push.sh <E>}; check_exp "$E"
SRC=$PROJ/experiments/$E; [ -d "$SRC/code" ] || { echo "no $SRC/code" >&2; exit 2; }
D=$GS15_ROOT/$E
LIST=$SRC/code/gs15_inputs.txt
trees=(); inputs=()
if [ -f "$LIST" ]; then
  while read -r a b; do
    [ -z "$a" ] && continue; [[ "$a" == \#* ]] && continue
    if [ "$a" = tree ]; then trees+=("$b"); else inputs+=("$a"); fi
  done < <(sed 's/#.*//' "$LIST")
fi
[ ${#trees[@]} -eq 0 ] && trees=(search)
R() { rsync -a -e "$GS15_RSYNC_SSH" "$@"; }
gs15 "mkdir -p $D/nas/actquant/rloop/experiments/$E/results/logs $D/ssd $D/runs $D/home $GS15_ROOT/assets/nas $GS15_ROOT/assets/ssd" || exit 1
R --delete --exclude=__pycache__ "$SRC/code/" "$GS15_HOST:$D/nas/actquant/rloop/experiments/$E/code/" || exit 1
echo "pushed code/ ($(du -sh "$SRC/code" | cut -f1))"
for t in "${trees[@]}"; do
  case "$t" in search|search_tf5) ;; *) echo "unknown tree '$t'" >&2; exit 2;; esac
  R --delete --exclude=/save/ --exclude=/data_local/ --exclude=/out/ --exclude=/paper/ --exclude=/prev/ \
    --exclude=__pycache__ --exclude=/.git/ --exclude=/quant/kivi_utils/build/ --exclude='/quant/kivi_utils/*.so' \
    --exclude='/quant/kivi_utils/*.egg-info' --exclude='/*.log' \
    "$SJ/actquant/$t/" "$GS15_HOST:$D/nas/actquant/$t/" || exit 1
  echo "pushed tree $t"
done
for p in "${inputs[@]}"; do
  case "$p" in
    /SSD/huggingface/*|/data-store1/leesangjun/SSD/huggingface/*) echo "skip $p (gs15 /SSD/huggingface)"; continue;;
    /NAS/SJ/*) rel=${p#/NAS/SJ/}; base=$SJ; dst=nas;;
    /login2-data/leesangjun/SJ/*) rel=${p#/login2-data/leesangjun/SJ/}; base=$SJ; dst=nas;;
    /SSD/*) rel=${p#/SSD/}; base=/data-store1/leesangjun/SSD; dst=ssd;;
    /data-store1/leesangjun/SSD/*) rel=${p#/data-store1/leesangjun/SSD/}; base=/data-store1/leesangjun/SSD; dst=ssd;;
    *) echo "input outside /NAS/SJ, /login2-data/leesangjun/SJ, /SSD: $p" >&2; exit 2;;
  esac
  [ -e "$base/$rel" ] || { echo "missing input $base/$rel" >&2; exit 2; }
  if [ $dst = ssd ] || [[ "$rel" == actquant/search/save/* ]]; then
    # large static assets (AWQ / HQQ tables, datasets): one shared copy in $GS15_ROOT/assets/, hard-linked into <E>/
    R -R "$base/./$rel" "$GS15_HOST:$GS15_ROOT/assets/$dst/" || exit 1
    gs15 "cd $GS15_ROOT/assets/$dst && cp -al --remove-destination --parents '$rel' $D/$dst/" || exit 1
    echo "pushed $p via assets/ ($(du -sh "$base/$rel" | cut -f1))"
  else
    R -R "$base/./$rel" "$GS15_HOST:$D/$dst/" || exit 1
    echo "pushed $p ($(du -sh "$base/$rel" | cut -f1))"
  fi
done
gs15 "du -sh $D | cut -f1" | sed "s|^|gs15 $D: |"
