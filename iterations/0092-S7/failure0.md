# Run failure (round 0): crash



```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796345837
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1716391_30564: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm all --rung A --n 1 --smoke --check-inputs --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl
a827da4915560c4fc5598252febbb838f0570e6590fdd8ff4e341962b0f3b7fa
[stage] /local-data/leesangjun/leesangjun_actquant_1716391_30564 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
usage: t14_redund.py [-h] --arm ARM --out OUT [--n N] [--smoke]
                     [--check-inputs]
t14_redund.py: error: unrecognized arguments: --rung A --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1716391_30564
leesangjun_actquant_1716391_30564
leesangjun_actquant_1716391_30564
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796346017
```
