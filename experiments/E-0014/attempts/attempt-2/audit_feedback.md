# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: FileNotFoundError: [Errno 2] No such file or directory: '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/provenance/helmet_HEAD_b6866a6.py'

Last lines of the failed job log:

```
Map:  60%|██████    | 30/50 [00:08<00:05,  3.70 examples/s]
Map:  62%|██████▏   | 31/50 [00:08<00:05,  3.70 examples/s]
Map:  64%|██████▍   | 32/50 [00:08<00:04,  3.70 examples/s]
Map:  66%|██████▌   | 33/50 [00:09<00:04,  3.70 examples/s]
Map:  68%|██████▊   | 34/50 [00:09<00:04,  3.67 examples/s]
Map:  70%|███████   | 35/50 [00:09<00:04,  3.69 examples/s]
Map:  72%|███████▏  | 36/50 [00:09<00:03,  3.70 examples/s]
Map:  74%|███████▍  | 37/50 [00:10<00:03,  3.70 examples/s]
Map:  76%|███████▌  | 38/50 [00:10<00:03,  3.71 examples/s]
Map:  78%|███████▊  | 39/50 [00:10<00:02,  3.71 examples/s]
Map:  80%|████████  | 40/50 [00:10<00:02,  3.72 examples/s]
Map:  82%|████████▏ | 41/50 [00:11<00:02,  3.68 examples/s]
Map:  84%|████████▍ | 42/50 [00:11<00:02,  3.69 examples/s]
Map:  86%|████████▌ | 43/50 [00:11<00:01,  3.68 examples/s]
Map:  88%|████████▊ | 44/50 [00:12<00:01,  3.68 examples/s]
Map:  90%|█████████ | 45/50 [00:12<00:01,  3.68 examples/s]
Map:  92%|█████████▏| 46/50 [00:12<00:01,  3.68 examples/s]
Map:  94%|█████████▍| 47/50 [00:12<00:00,  3.69 examples/s]
Map:  96%|█████████▌| 48/50 [00:13<00:00,  3.70 examples/s]
Map:  98%|█████████▊| 49/50 [00:13<00:00,  3.70 examples/s]
Map: 100%|██████████| 50/50 [00:13<00:00,  3.70 examples/s]
Map: 100%|██████████| 50/50 [00:13<00:00,  3.65 examples/s]
[   26.4s] rebuilt icl_trec_fine 50 0 50
[   26.5s] {"KA1_helmet": true, "KA1_longbench": true, "KA5": true}
[   26.5s] === (2) run provenance
Traceback (most recent call last):
  File "/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/code/e0014_exclusive_wins_v2.py", line 216, in <module>
    DEC = dict(helmet=dict(current=gen_block('utils/helmet.py'), head=gen_block(f'{PROVDIR}/helmet_HEAD_b6866a6.py'), current_mtime=mtime('utils/helmet.py')),
                                                                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/code/e0014_exclusive_wins_v2.py", line 208, in gen_block
    out = []; s = open(src).read()
                  ^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/provenance/helmet_HEAD_b6866a6.py'
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1711283_28270
leesangjun_actquant_1711283_28270
leesangjun_actquant_1711283_28270
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796292839
```
