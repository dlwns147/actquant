# PI disposition of launch_2 (12-09 02:25)
launch_2's only issue is in scripts/score.py (kit): paired binary rows subtract separately rounded means, so an exact
0.15 difference reads 0.15000000000000002. It touches only the point-estimate companion verdict; the verdict of record
is results/registered_verdict.json (stats56 exact paired sums), which launch_2 confirms handles the boundary. The kit
cannot be changed here (filed in process/kit_issues_pending.md). Decision: launch on hash 645454149c…; a boundary case
in score.py's companion verdict is reported, not used.
