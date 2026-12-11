# Run failure in round 1: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: NameError: name '__file__' is not defined. Did you mean: '__name__'?

Last lines of the failed job log:

```
Traceback (most recent call last):
  File "/NAS/SJ/actquant/search/tests/rloop/t17_passage_order_v2.py", line 158, in <module>
    ka_rep = known_answers(KB); print('[t17v2] known-answer controls ok on bundles', KB[0], '-', KB[-1], json.dumps(ka_rep)[:400], flush=True)
             ^^^^^^^^^^^^^^^^^
  File "/NAS/SJ/actquant/search/tests/rloop/t17_passage_order_v2.py", line 151, in known_answers
    for r in score_bundle(i, fr): got[(r['label_map'], r['length'], r['paired_score'])] += 1
             ^^^^^^^^^^^^^^^^^^^
  File "/NAS/SJ/actquant/search/tests/rloop/t17_passage_order_v2.py", line 127, in score_bundle
    source_offsets=b['offsets'], architecture_hash=arch_hash, arm=a.arm, budget=a.budget, cap_bytes=cap_bytes, memory_bytes=memory_bytes, label_map=lmap,
                                                   ^^^^^^^^^
NameError: name 'arch_hash' is not defined
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1720235_1520
leesangjun_actquant_1720235_1520
leesangjun_actquant_1720235_1520
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796371852

RLOOP_PROVENANCE host=n82 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796373721
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1720564_21242: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_fp16_diag.py
52156e1eead9ca357c90e0c1b71d9b1efe64b27bd48c37bd010facb1f902f3d1
[stage] /local-data/leesangjun/leesangjun_actquant_1720564_21242 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
Traceback (most recent call last):
  File "/NAS/SJ/actquant/search/tests/rloop/t17_fp16_diag.py", line 7, in <module>
    exec(compile(src, 't17v2', 'exec'), ns)   # manifest, prompt builder, tokenizer only (check-only: no model)
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "t17v2", line 16, in <module>
NameError: name '__file__' is not defined. Did you mean: '__name__'?
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1720564_21242
leesangjun_actquant_1720564_21242
leesangjun_actquant_1720564_21242
Total reclaimed space: 0B
Error response from daemon: rw layer snapshot not found for container 4a2924fd7ad44bcd55c88a1909c577838fefce410da196099269d86f36f28a1b
__RLOOP_T1 1796374100
```
