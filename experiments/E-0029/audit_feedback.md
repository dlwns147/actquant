# Blocking issues from audit round 0

- The splice parser counts repeated appearances of one key-value record as multiple source records at experiment/code/e0029_census.py:71 and :125. A token-verified 5.155 GiB draw in experiment/results/splice_rows.jsonl:1 is excluded even though its suffix appears in the same key-value record in the context and a demonstration. Deduplicate matches by record identity, add a repeated-record regression case, and recompute the verified splice count and eligible share.
