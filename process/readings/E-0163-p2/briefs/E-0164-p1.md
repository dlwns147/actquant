# E-0164 p1 — can GGA+PW, the Eq. 8 DP and STEP+PW be compared packed at 5.79 bits per value?
Plan step: 1219-1144-G_80 S2
Open items: process/readings/E-0163-p1/reading.md `next`: "A complete 5.7908-bit GGA+PW, clean Eq. 8 DP and faithful STEP+PW comparison can preserve its specified CUDA codec and PW observables within one measured serving envelope" -> decides whether the published methods can be scored at equal measured memory (S4)
Advances: none — it decides whether the published baselines can be scored at equal measured memory; nothing here is credited to a method of ours
Grounding: none — published methods run as stated; process/frontier.md state rows 1-3
Analysis: the three plans exist (experiments/E-0156/results, planfiles on gs15: DP579, GGA579, STEP579; widths 2, 4, 6, 8, 16; 9,108,064 B or less). GGA+PW and the DP use the GGA codec that the packed engine already has and that E-0163 checks against results/reference.md (experiments/E-0163). STEP needs its own factor fit (r from mean |x|, then the column refit; StateQuant @71d6db6), which the packed engine does not have; experiments/E-0160/code/rep2 has it unpacked, bit-equal to the repository kernel, at 2,621 tok/s. STEP codes, r and c have the same shapes as the GGA fields, so the packed store needs no new layout: check this first on paper.
Derivation: none — published rules, no model of ours is tested
Feeds: D1 state cost model — the published rival at 5.79 bits per value
Stop if: STEP's stored fields do not fit the packed layout at the ledger's bytes; or the packed STEP step shows mismatches left unexplained after one repair -> report and stop.
Executor: sonnet.

Where: gs15 container aqrl_main through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. New folder /SSD/actquant_rloop/E-0164 with copies; never edit another experiment's folder. GPUs 5-7 only, each when it shows < 100 MiB right before launch (E-0163 uses 0-4). Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN, print no environment variables; kill only exact PIDs you started (the last call broke this with pkill -x: do not). Detached runs with START / EXIT stamps and submitted / eta / end lines in experiments/E-0164/jobs.jsonl (run_id starts with E-0164-). Smoke on 1 item first. Scripts that only count or compare finish in about a minute.

Work:
 1. Freeze a STEP+PW reference like experiments/E-0163/results/reference.md (state and queue apart, the repository's Triton fit, PW-S8 cadence, fp16 heads), sha256 before any comparison.
 2. Packed STEP: the encode as a variant of the packed kernel (copy of experiments/E-0159/code/w3 and E-0163's version, pass 2 reading the stored tile, no recompute). Same-input check against the reference with E-0163's script and checkpoints, 4 captured items (experiments/E-0159 cap_a.pt; if its states were captured under another plan, say so and capture with the STEP plan), all 24 layers: unequal and unexplained per width, queue bytes, counters, prompt end.
 3. The GGA+PW and DP plans at 5.79 (widths up to 16) in the packed engine with pass 2 reading the stored tile: the same check, against E-0163's frozen reference.
 4. Bytes and peak: live state bytes per sequence of the three, process peak at one common batch and length; generated tok/s on E-0163's smoke inputs at B = 240, 1 repeat each. No accuracy; rows in a folder named smoke.
 5. GPU-h for the three arms on MATH and ZebraLogic at sizes that detect 4 points with 80 % power (variances from E-0156 acc156, seeds 0-3, pairs DP-GGA and DP-STEP), items from experiments/E-0162/results/data/sets162.json minus the 1,020 the 7 MB contest would take; say how many remain.
What follows (fixed by the plan): qualified -> the published comparison can run; not -> recorded as a gap.
Budget: 8 GPU-h. Write results/probes/p1.md (English, answer first, every check with its number) and one section in report.md. Do not commit. Clean your temp files and triton caches.
