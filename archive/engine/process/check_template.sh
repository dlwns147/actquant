#!/bin/bash
# report new ai-research-loop-template commits since the installed one (process/template_commit)
cd /tmp/claude-9112/-home1-leesangjun/5679ecf1-2e12-4871-9c24-0cd669ede693/scratchpad/tpl_new || exit 1
GIT_SSH_COMMAND="ssh -i ~/.ssh/sj_key_2 -o IdentitiesOnly=yes" git pull -q 2>&1 | tail -2
cur=$(cat /login2-data/leesangjun/SJ/actquant/rloop/process/template_commit)
n=$(git rev-list --count $cur..HEAD)
echo "template: installed $cur, upstream $(git rev-parse --short HEAD), $n new commit(s)"
[ "$n" -gt 0 ] && git log --oneline $cur..HEAD && git diff --stat $cur HEAD | tail -1
exit 0
