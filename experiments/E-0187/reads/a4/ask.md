# Question
step6b.md, amended design (frozen; /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out/s6/s6_00..19.jsonl, 80 Zebra items x 3 seeds x EX / SW / ST / HX from the same forced text at the solved grid, R = tokens to </think> truncated at 8,192): does state error matter at fixed text (TOTAL = HX - EX), and which part carries it: later writes (HX - ST), stored GDN error (ST - SW), or what earlier error left in the attention cache (SW - EX)? NO MATERIAL EFFECT means the text already written carries the extra length. Also: is the exact state on HX's text as long as HX's own, and what do the long continuations do?

# Runs
- E-0187-r51 (done, launched 2026-12-22T21:21:25): step 6b main, batches 00 04 08 12 16 (4 items x 3 seeds x EX/SW/ST/HX each): later writes vs stored GDN error vs KV history
  log: experiments/E-0187/runs/r51/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh s6main_0 'bash code/run187s6.sh 00 04 08 12 16 '
- E-0187-r52 (done, launched 2026-12-22T21:21:25): step 6b main, batches 01 05 09 13 17 (4 items x 3 seeds x EX/SW/ST/HX each): later writes vs stored GDN error vs KV history
  log: experiments/E-0187/runs/r52/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh s6main_1 'bash code/run187s6.sh 01 05 09 13 17 '
- E-0187-r53 (done, launched 2026-12-22T21:21:25): step 6b main, batches 02 06 10 14 18 (4 items x 3 seeds x EX/SW/ST/HX each): later writes vs stored GDN error vs KV history
  log: experiments/E-0187/runs/r53/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh s6main_2 'bash code/run187s6.sh 02 06 10 14 18 '
- E-0187-r54 (done, launched 2026-12-22T21:21:25): step 6b main, batches 03 07 11 15 19 (4 items x 3 seeds x EX/SW/ST/HX each): later writes vs stored GDN error vs KV history
  log: experiments/E-0187/runs/r54/log.txt
  cmd: env PART=RTXPro6000 bash experiments/E-0187/code/sjobcmd187.sh s6main_3 'bash code/run187s6.sh 03 07 11 15 19 '
