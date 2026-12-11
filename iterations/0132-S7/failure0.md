# Run failure (round 0): crash

TypeError: unhashable type: 'dict'

```
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1719681_27945: cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke
97994b212a14a62703e46ea0d72c1ba046bf128bd1fc7b72d09af78a19e103f5
[stage] /local-data/leesangjun/leesangjun_actquant_1719681_27945 (synced to /home1 every 10 min and at exit)
python3: can't open file '/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py': [Errno 2] No such file or directory
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1719681_27945
leesangjun_actquant_1719681_27945
leesangjun_actquant_1719681_27945
Error response from daemon: a prune operation is already running
Total reclaimed space: 0B
__RLOOP_T1 1796370003

RLOOP_PROVENANCE host=n5 cuda_visible=all gpus=
__RLOOP_T0 1796370497
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1720000_27269: cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke
515eb5bb80c5caaf7cc7a0fbb1a1a9a4921c5c098c1f14a50027c901570af05c
[stage] /local-data/leesangjun/leesangjun_actquant_1720000_27269 (synced to /home1 every 10 min and at exit)
sanity {"planted_pair_matches": true, "one_byte_over_cap_discarded": true, "second_edit_discarded": true, "illegal_value_discarded": true, "prior_evaluated_excluded": true, "larger_parent_within_cap_skipped": true, "score_swap_same_pair": true, "score_swap_reverses_diff": true, "strict_record": true, "dual_eligible_excluded": true, "deletion_minmax": true}
Traceback (most recent call last):
  File "/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py", line 361, in <module>
    main()
  File "/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py", line 330, in main
    D = load_archive(nm, caps_str, rows_csv)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py", line 214, in load_archive
    chk['protocol_constant_over_rounds'] = len({H[k]['protocol'] for k in H}) == 1
                                               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py", line 214, in <setcomp>
    chk['protocol_constant_over_rounds'] = len({H[k]['protocol'] for k in H}) == 1
                                               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: unhashable type: 'dict'
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1720000_27269
leesangjun_actquant_1720000_27269
leesangjun_actquant_1720000_27269
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796370632
```
