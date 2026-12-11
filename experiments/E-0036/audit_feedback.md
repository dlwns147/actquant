# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: (see log)

Last lines of the failed job log:

```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796359957
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1717990_28054: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz
f33962fa5d164840dcc22a998d5c8bfab736e4835327f9a6344d03a9bcdd15b1
[stage] /local-data/leesangjun/leesangjun_actquant_1717990_28054 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
python3: can't open file '/NAS/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py': [Errno 2] No such file or directory
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1717990_28054
leesangjun_actquant_1717990_28054
leesangjun_actquant_1717990_28054
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796360046
```
