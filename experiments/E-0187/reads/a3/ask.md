# Question
step5.md (frozen): all 768 state heads raised to 8 bit (A8, /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out/s5/A8_00..07.jsonl, 634 fresh items, free generation) against HX1017+quad and the exact state (graded rows pu_HX_*, pu_EE_* in experiments/E-0187/results). Is A8 STRONG (the length reduction vs HX has CI lo > 677 tokens = substantial recovery, so the P2 / PW split into 2-bit and wider heads is informative) or WEAK (8 bit itself does not recover the length, so the split is limited to this codec)? Is A8 distinguishable from exact in accuracy, caps, length? Which items still cap under A8 but not under exact, and why?

# Runs
- E-0187-r46 (done, launched 2026-12-22T20:26:13): step 5 A8 (all heads 8 bit) free generation: A8_07 A8_00 A8_01
  log: experiments/E-0187/runs/r46/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh s5_A8_1 'bash code/run187s5.sh A8_07 A8_00 A8_01'
- E-0187-r47 (done, launched 2026-12-22T20:26:13): step 5 A8 (all heads 8 bit) free generation: A8_02 A8_03 A8_04
  log: experiments/E-0187/runs/r47/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh s5_A8_2 'bash code/run187s5.sh A8_02 A8_03 A8_04'
- E-0187-r48 (done, launched 2026-12-22T20:26:13): step 5 A8 (all heads 8 bit) free generation: A8_05 A8_06
  log: experiments/E-0187/runs/r48/log.txt
  cmd: bash experiments/E-0187/code/sjobcmd187.sh s5_A8_3 'bash code/run187s5.sh A8_05 A8_06'
