# E-0174: trial of 1220-0719-G_80-S1 (own-rollout exit-hazard head pricing, MCKP re-plan)

status: closed (p5): fork oracle passes (bit-equal), measured two-iteration A1 projection 164-15,397 GPU-h vs the 18 GPU-h gate -> Stop-if fired, A1 implementation closed, HX1017 stays. results/probes/p5.md.
run: E-0174-p5-fork, Slurm 1845917 (n100), done rc 0, 0.50 GPU-h; log results/logs/E-0174-p5-fork.log.

## Close
status: done (12-20 10:4x). Stop-if fired: A1 per-head fork pricing at decode cadence costs >= 164 GPU-h for two iterations vs the 18 GPU-h gate (p5; also review 1220-0935 F5 projection 120 GPU-h). Fork harness itself qualified: decode replay bit-equal, no-op and 14 changed-width forks bit-equal to independent decode; batch-16 vs batch-1 exit probability differs ~1e-5, the size of one head move. A1 as built is closed; HX1017 stays.
