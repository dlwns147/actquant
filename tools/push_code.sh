#!/bin/bash
# Push search_tf5 (the tf5-stack code, untracked in actquant) to branch search-tf5 with a private index (main untouched).
set -e
cd /login2-data/leesangjun/SJ/actquant
export GIT_INDEX_FILE=$(mktemp -u /tmp/aqrl_tf5_index.XXXX); trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git add -A search_tf5 2>/dev/null
TREE=$(git write-tree --prefix=search_tf5/)
PARENT=$(git rev-parse -q --verify refs/heads/search-tf5 || true)
if [ -n "$PARENT" ] && [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then echo "code unchanged"; exit 0; fi
C=$(printf 'search_tf5 %s\n' "$(date '+%Y-%m-%d %H:%M')" | git commit-tree "$TREE" ${PARENT:+-p $PARENT})
git update-ref refs/heads/search-tf5 "$C"
GIT_SSH_COMMAND="ssh -i ~/.ssh/sj_key_2 -o IdentitiesOnly=yes" git push -q origin search-tf5 2>&1 | tail -1
echo "pushed search-tf5 $C"
