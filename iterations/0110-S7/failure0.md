# Run failure (round 0): crash



```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796359656
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1717920_15461: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95
0ba650ce7b15e6e7af660a524a22f377e0cd0ec0cfe12e8559d69ca65ee2a46e
[stage] /local-data/leesangjun/leesangjun_actquant_1717920_15461 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
python3: can't open file '/NAS/SJ/actquant/search/tests/rloop/t17_passage_order.py': [Errno 2] No such file or directory
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1717920_15461
leesangjun_actquant_1717920_15461
leesangjun_actquant_1717920_15461
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796359751
```
