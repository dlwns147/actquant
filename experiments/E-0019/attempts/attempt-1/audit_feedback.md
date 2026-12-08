# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: NameError: name 'nd' is not defined. Did you mean: 'np'?

Last lines of the failed job log:

```
Total reclaimed space: 0B
__RLOOP_T1 1796299504


DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
QEFT CUDA kernel extension is not installed.
[kv_rotation] self_test ok; 2-bit channel quant MSE on gaussian data: plain 0.2507  rotated 0.2539 (gaussian data has no outliers, so ~equal is expected)
[kv_rotation] ENABLED: Hadamard rotation around KV fake_quant in ['model.kivi_utils', 'model.KIVICache', 'model.llama_kivi', 'model.qwen2_kivi', 'model.qwen3_kivi', 'model.mistral_kivi', 'model.gemma3_kivi'] (+ quant.kivi_utils.new_pack); parts=kv (K=channel, V=token); basis=hadamard
[doc_ids] loss-side loader restricted to 16 of 128 documents: [5, 17, 30, 33, 34, 39, 51, 56, 85, 97, 105, 106, 109, 112, 122, 127]
[chat] 'chat:gov_report': no test-side loader (loss/train side only); measure PPL on the raw corpus instead.

Loading checkpoint shards:   0%|          | 0/5 [00:00<?, ?it/s]
Loading checkpoint shards:  20%|██        | 1/5 [00:00<00:02,  1.46it/s]
Loading checkpoint shards:  40%|████      | 2/5 [00:01<00:01,  1.55it/s]
Loading checkpoint shards:  60%|██████    | 3/5 [00:02<00:01,  1.47it/s]
Loading checkpoint shards:  80%|████████  | 4/5 [00:02<00:00,  1.49it/s]
Loading checkpoint shards: 100%|██████████| 5/5 [00:02<00:00,  2.01it/s]
Loading checkpoint shards: 100%|██████████| 5/5 [00:02<00:00,  1.74it/s]

Loading checkpoint shards:   0%|          | 0/5 [00:00<?, ?it/s]
Loading checkpoint shards:  20%|██        | 1/5 [00:00<00:02,  1.47it/s]
Loading checkpoint shards:  40%|████      | 2/5 [00:01<00:01,  1.58it/s]
Loading checkpoint shards:  60%|██████    | 3/5 [00:01<00:01,  1.55it/s]
Loading checkpoint shards:  80%|████████  | 4/5 [00:02<00:00,  1.47it/s]
Loading checkpoint shards: 100%|██████████| 5/5 [00:02<00:00,  1.96it/s]
Loading checkpoint shards: 100%|██████████| 5/5 [00:02<00:00,  1.74it/s]
[awq_table] FP16 master (12.9 GB) on pinned CPU
Traceback (most recent call last):
  File "/NAS/SJ/actquant/search/tests/rloop/e0019_probe.py", line 72, in <module>
    print(f'[e0019] {a.docset}: {nd} documents match the frozen manifest', flush=True)
                                 ^^
NameError: name 'nd' is not defined. Did you mean: 'np'?
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1712017_5030
leesangjun_actquant_1712017_5030
leesangjun_actquant_1712017_5030
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796299704
```
