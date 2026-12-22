# Question
step4_exact.md (frozen): 634 fresh items generated freely by the exact state (EE, out/ex/ex_00..07.jsonl, rid = item + _EE, group = item) against HX and Q9 (out/s2, scored in experiments/E-0187/results/pu_*). Under /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187. Q9 caps more than EE: Q9's remaining state error adds caps. Q9 = EE and HX < EE: capping is the exact model's behaviour and HX gains by closing early. Neither: unresolved. Also: where do Q9's extra caps come from (task, length, items EE solves short), and what does that say about the next intervention?

# Runs
- E-0187-r41 (done, launched 2026-12-22T19:27:38): exact-state free arm on fresh items: ex_07 ex_00 ex_01
  log: experiments/E-0187/runs/r41/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh exfree_1 'bash code/run187ex.sh ex_07 ex_00 ex_01'
- E-0187-r42 (done, launched 2026-12-22T19:27:38): exact-state free arm on fresh items: ex_02 ex_03 ex_04
  log: experiments/E-0187/runs/r42/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh exfree_2 'bash code/run187ex.sh ex_02 ex_03 ex_04'
- E-0187-r43 (done, launched 2026-12-22T19:27:38): exact-state free arm on fresh items: ex_05 ex_06
  log: experiments/E-0187/runs/r43/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh exfree_3 'bash code/run187ex.sh ex_05 ex_06'
