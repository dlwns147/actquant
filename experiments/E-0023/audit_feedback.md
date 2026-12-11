# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: TypeError: Object of type bool is not JSON serializable

Last lines of the failed job log:

```
RLOOP_PROVENANCE host=n82 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796325333
timeout: failed to run command ‘After’: No such file or directory
__RLOOP_T1 1796325333

RLOOP_PROVENANCE host=n5 cuda_visible=all gpus=
__RLOOP_T0 1796326697
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1715068_20398: python3 -u /NAS/SJ/actquant/rloop/experiments/E-0023/code/analyze.py --exp /NAS/SJ/actquant/rloop/experiments/E-0023 --known_only
97b937d6055fc0187a86427df3cc9109f25c8345ccf497949ba2cceb09bd3096
[stage] /local-data/leesangjun/leesangjun_actquant_1715068_20398 (synced to /home1 every 10 min and at exit)
Traceback (most recent call last):
  File "/NAS/SJ/actquant/rloop/experiments/E-0023/code/analyze.py", line 186, in <module>
    main()
  File "/NAS/SJ/actquant/rloop/experiments/E-0023/code/analyze.py", line 71, in main
    ka = known_answer(); json.dump(ka, open(os.path.join(R, 'analysis', 'known_answer.json'), 'w'), indent=1); print('[known]', ka, flush=True)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/conda/lib/python3.11/json/__init__.py", line 179, in dump
    for chunk in iterable:
  File "/opt/conda/lib/python3.11/json/encoder.py", line 432, in _iterencode
    yield from _iterencode_dict(o, _current_indent_level)
  File "/opt/conda/lib/python3.11/json/encoder.py", line 406, in _iterencode_dict
    yield from chunks
  File "/opt/conda/lib/python3.11/json/encoder.py", line 439, in _iterencode
    o = _default(o)
        ^^^^^^^^^^^
  File "/opt/conda/lib/python3.11/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
TypeError: Object of type bool is not JSON serializable
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1715068_20398
leesangjun_actquant_1715068_20398
leesangjun_actquant_1715068_20398
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796326763
```
