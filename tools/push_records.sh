#!/bin/bash
# D-035: commit the project records (rloop/, per .gitignore) to branch rloop-records of the actquant repo and push.
# Uses a private index: the user's working branch, index and staged changes are never touched.
set -e
cd /login2-data/leesangjun/SJ/actquant
export GIT_INDEX_FILE=$(mktemp -u /tmp/aqrl_records_index.XXXX)
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git add -A rloop 2>/dev/null
TREE=$(git write-tree --prefix=rloop/ 2>/dev/null || git write-tree)
PARENT=$(git rev-parse -q --verify refs/heads/rloop-records || true)
if [ -n "$PARENT" ] && [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then echo "records unchanged"; exit 0; fi
MSG="rloop records $(date '+%Y-%m-%d %H:%M')"
C=$(printf '%s\n' "$MSG" | git commit-tree "$TREE" ${PARENT:+-p $PARENT})
git update-ref refs/heads/rloop-records "$C"
GIT_SSH_COMMAND="ssh -i ~/.ssh/sj_key_2 -o IdentitiesOnly=yes" git push -q origin rloop-records 2>&1 | tail -2
echo "pushed rloop-records $C"
