set -e; cd /code; for f in /out/lcb_rows_*.jsonl; do k=${f#/out/lcb_rows_}; python3 -u lcb99.py score $f /out/lcb_score_${k%.jsonl}.json; done
