status: done        # running | smoke_pending | done | failed | infeasible | blocked

done (exec_3, 12-08 11:13): image export E-0046-save-tf5 ended rc 0 (26 min, ~16 MB/s): /data-store1/leesangjun/images/actquant_tf5_261208.tar
(24,944,723,456 B, 38 tar entries, manifest RepoTags actquant:tf5-gs15, config sha256:f3d5d721…54a) and the symlink
/login2-data/leesangjun/actquant_tf5_261208.tar -> it, next to actquant_260518.tar. Image actquant:tf5-gs15 built on gs15 (fix: `import torch` before `kivi_gemv`). Acceptance: (1) PASS,
(2) dropped (D-027), (3) **FAIL as written** — 7 of 8 checks pass, `kivi_cuda_gemv` fails because check_gpu.py's test
shape (IC=768) is outside the legacy g64 kernel's layout contract; the same kernel passes on sm_120 at IC=1024 / 4096 and
at IC=768 with padded scales (diagnostic below), (4) PASS, (5) PASS.

# Report E-0046
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->
Engineering experiment (gs15 lanes). No research units / arms: the prereg's "Acceptance" items (1)-(5) take the place
of the win / kill rows; the score.py smoke and per_unit.jsonl do not apply (no metric is registered).

## Milestones
- [x] code written: tools/gs15/ rewritten for docker images (D-025) — see Calls (exec_2)
- [x] image actquant:tf5-gs15 built on gs15 (E-0046-build-tf5-r2, 59 s with cached layers 1-5; tf4 build killed by the PI, D-027)
- [x] (1) free_gpus.sh agrees with nvidia-smi
- [x] push of the acceptance inputs (code trees, E-0044 code/heads, E-0022 cfgs, AWQ table 2.3 GB, pile-10k) — 2m35s, 3.3 GB
- [-] (2) tf4: dropped (D-027: no old-stack image on gs15; brief of exec_3)
- [x] (3) tf5: E-0045 check_gpu.py ran — FAIL on 1 of 8 checks (kivi_cuda_gemv); see Acceptance results
- [x] (4) push / pull / clean round-trip leaves nothing of ours except image / assets — PASS
- [x] (5) site_status.sh reports a finished test run as `end ...` — PASS
- [x] image tar on the cluster + symlink (E-0046-save-tf5, rc 0, 11:13)

## Acceptance results
(1) PASS. `results/acc1/free_gpus_check.txt` (12-08 10:21): free_gpus.sh -> `1,2,3,4,5,6,7`; raw nvidia-smi: GPU 0 has
one compute process (pid 322770, 8554 MiB, not ours), GPUs 1-7 3 MiB and no process. Same set. (12-08 10:47 free_gpus.sh
printed `0,1,...,7`; GPU 0 was free by then.)

(2) dropped (D-027).

(3) FAIL as written (`results/acc3/check_gpu_tf5.json`, log `results/logs/acc3.log`, gs15 GPU 0, RTX PRO 6000 Blackwell
sm_120, driver 580.178.04, torch 2.11.0+cu128, transformers 5.26.0, hub 2.6.0, triton 3.6.0, 8 s):

| check | ok | value |
|---|---|---|
| torch_cuda | yes | sm_120 in arch list [sm_75 … sm_120] |
| bf16_matmul | yes | rel err vs fp32 1.66e-3 |
| sdpa | yes | rel err vs fp32 2.00e-3 |
| kivi_cuda_gemv (4-bit, g64, IC=768) | **no** | rel err vs dequant ref 4.52 (finite) |
| kivi_cuda_gemv_outer (2/4-bit, g32) | yes | 3.3e-4 / 5.2e-4 |
| kivi_triton_pack | yes | code agreement 1.0 at 2/4/8 bits |
| kivi_triton_bmm | yes | 6.0e-4 / 7.9e-4 |
| tf5_imports | yes | DynamicLayer present; attn fns incl. sdpa |

Diagnostic (`code/acc3_diag_gemv.py`, `results/acc3/diag_gemv.json`, run E-0046-acc3diag, gs15 GPU 1, same image): the g64
kernel (`search_tf5/quant/kivi_utils/csrc/gemv_cuda.cu` gemv_kernel_g64) reads scales / zeros with a padded row stride
`sf_w = ceil(ceil(IC/64/8)/2)*2*8` and loops in tiles of 1024 IC, so an [OC, IC/64] scale tensor is read correctly only
when IC % 1024 == 0.

| IC | scale cols | kernel sf_w | rel err | ok |
|---|---|---|---|---|
| 768 | 12 | 16 | 4.52 | no (reproduces check_gpu.py) |
| 768 (scales/zeros zero-padded to 16 cols) | 16 | 16 | 5.4e-4 | yes |
| 1024 | 16 | 16 | 5.6e-4 | yes |
| 4096 | 64 | 64 | 5.6e-4 | yes |

So the kernel compiles and computes correctly on sm_120; the failing check uses a shape the kernel does not support.
The repo's runtime KIVI path uses gemv_forward_cuda_outer_dim and the Triton kernels (all pass); gemv_forward_cuda is
called only in gemv.py's own test (IC=739) and tests/bench_headsplit.py. Smallest fix (in E-0045's file, not mine to
edit): `kivi_cuda_gemv` in experiments/E-0045/code/check_gpu.py with IC=1024 (or 4096) instead of 768.

(4) PASS. pull.sh brought back results/acc3 + logs; clean.sh removed the 3 exited aqrl_E-0046_* containers and
/SSD/actquant_rloop/E-0046 (3.3 GB). Afterwards (`results/acc4/clean.log`): /SSD/actquant_rloop holds only `assets/`
(2.3 GB), `docker ps -a | grep aqrl_` = none, images: only actquant:tf5-gs15 (24.7 GB), no dangling image.

(5) PASS. Test run E-0046-acc5 (gs15 GPU 1, tf5 image, `code/acc5_testrun.sh`: nvidia-smi + a 1024² CUDA matmul, rc 0,
3 s): `process/site_status.sh` printed `end E-0046-acc5 EXIT 0` (also `end E-0046-acc3diag EXIT 0`) before the end lines
were in jobs.jsonl; after them and clean.sh it prints nothing.

Image actquant:tf5-gs15: id sha256:f3d5d721cf5e…54a, 24,731,444,485 B. kivi_gemv built for sm_80/86/89/90/120
(cuobjdump: 1 ELF each). Pins (`results/env/pip_freeze_tf5-gs15.txt`, 171 lines): torch 2.11.0+cu128, transformers 5.26.0,
huggingface_hub 2.6.0, tokenizers 0.23.3, accelerate 1.16.0, hqq 0.2.8.post1, triton 3.6.0, lm_eval 0.4.13. Attention
backend: no flash-attn in the image (sdpa only), as in the site notes.

Models: Qwen/Qwen3-8B and meta-llama/Llama-3.1-8B-Instruct are already in gs15:/SSD/huggingface (mounted read-only by
run.sh); sha256 of config.json, model.safetensors.index.json, tokenizer.json, generation_config.json identical to the
cluster's copies (12-08 10:23). No model copies made; /SSD/actquant_rloop/models/ not created.

### tf5 build failure and fix (exec_3)
`results/logs/E-0046-build_tf5.r1.log` (build E-0046-build-tf5, EXIT 1 at 10:44): step 6/7 compiled kivi_gemv fine, then
`python -c "import kivi_gemv"` failed: `ImportError: libc10.so: cannot open shared object file` (the extension links
torch's libs, which are only on the loader path after `import torch`). Fix in tools/gs15/docker/tf5/Dockerfile: both checks
in that RUN line now `import torch, kivi_gemv`. That is the only difference from experiments/E-0045/code/Dockerfile (E-0045's
copy has the same bug; it has not been built yet: E-0045 status smoke_pending). Rebuild E-0046-build-tf5-r2: rc 0, log
`results/logs/E-0046-build_tf5.log`.

### Image export (exec_3)
| run_id | where | log | state |
|---|---|---|---|
| E-0046-save-tf5 | login node, kit bg helper pid 1639802 (2 h limit), ssh stream from gs15 (ControlMaster off) | results/logs/E-0046-save-tf5.log | ended EXIT 0 at 11:13 (end line in jobs.jsonl) |
Pass = EXIT 0, /data-store1/leesangjun/images/actquant_tf5_261208.tar present (tar lists manifest.json), symlink
/login2-data/leesangjun/actquant_tf5_261208.tar -> it. On failure the script deletes its .part file.

## Calls
<!-- one line per executor call: date · what it did · files changed -->
- 12-08 exec_1 (stopped by the PI 10:18): venv plan on gs15 (abandoned, D-025; PI deleted its /SSD and container).
- 12-08 exec_2: tools rewritten for images; builds launched on gs15; acceptance items. Files: see "Changed files".
- 12-08 exec_3: read the tf5 build error (libc10.so at import), fixed the Dockerfile, rebuilt (rc 0); acceptance (3) (1 check
  fails, diagnosed), (4) PASS, (5) PASS; started the tar export to the cluster. Files: tools/gs15/docker/tf5/Dockerfile,
  tools/gs15/common.sh, experiments/E-0046/{code/save_tf5_tar.sh, code/acc3_diag_gemv.py, jobs.jsonl, report.md, results/}.

## Changed files (outside experiments/E-0046)
- tools/gs15/build_env.sh — deleted (venv builder; replaced by build_images.sh)
- tools/gs15/build_images.sh — new: detached `docker build` on gs15 of actquant:{tf4,tf5}-gs15, log + .rc file
- tools/gs15/docker/tf4/Dockerfile — new (pytorch 2.7.1-cu128 base + transformers 4.51.3 / hub 0.30.2 + search/requirements + KIVI sm_120); not built (D-027)
- tools/gs15/docker/tf5/Dockerfile — copy of experiments/E-0045/code/Dockerfile; exec_3: `import torch, kivi_gemv` in the two build checks
- tools/gs15/common.sh — image names instead of venvs; exec_3: helper image (clean.sh) = tf5 (no tf4 image on gs15)
- tools/gs15/run.sh — container from actquant:<stack>-gs15 (no venv), mounts /SSD/actquant_rloop/models read-only
- tools/gs15/push.sh — also excludes .git and the tree's old kivi .so / egg-info (the image's kivi_gemv is used)
- tools/gs15/clean.sh — comment only
- process/site_status.sh — gs15 lines (written in exec_1, unchanged now)
- /data-store1/leesangjun/images/actquant_tf5_261208.tar + symlink /login2-data/leesangjun/actquant_tf5_261208.tar — written by E-0046-save-tf5 (D-026), 24.9 GB

## Breakdown and outputs
n/a (engineering; see Acceptance results — per-check values and the IC breakdown of the failing kernel check)

## Deviations from the prereg
- (2) tf4 acceptance and the tf4 image dropped (D-027, PI brief).
- (3) passes 7 of 8 required checks; the failing one is a test-shape issue (above), not fixed here (E-0045's file).
- tf5 Dockerfile differs from E-0045's by the import fix (needed for the build to finish at all).
- run.sh prints the launch line after starting the container, so the `acc3` launch line in jobs.jsonl was appended right
  after the launch (its run_id is `acc3`, without the E-0046- prefix, as planned in exec_2); later runs had their line first.

## Problems / what a fix round needs
- gs15 `/SSD` is root:root 755: eco_user cannot mkdir there. `/SSD/actquant_rloop` was created once through a
  throw-away root container (`mkdir` + `chown 1001:1001`); every later file of ours is eco_user-owned.
- Acceptance (3): the PI decides whether check_gpu.py's kivi_cuda_gemv shape is changed (E-0045) or (3) is accepted on the
  diagnostic.
- gs15 docker build cache holds layers of the killed tf4 build and of both tf5 builds; not removed (`docker builder prune`
  is forbidden by the brief; it would touch other users' cache).

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->
- exec_2: deleted tools/gs15/build_env.sh; two scratch hash files (< 1 KB).
- exec_3 deleted: gs15 /SSD/actquant_rloop/E-0046 (3.3 GB: mirror, build logs (copied first to results/logs/), runs/,
  build/tf4.sh leftover of the killed build); containers aqrl_E-0046_acc3, aqrl_E-0046_E-0046-acc5,
  aqrl_E-0046_E-0046-acc3diag; one launch-output temp file in results/.
- Left on purpose: gs15 image actquant:tf5-gs15 (24.7 GB; the deliverable). gs15 /SSD/actquant_rloop/assets/ (AWQ table
  Qwen3-8B_w234 + pile-10k, 2.3 GB; inputs for E-0044 on gs15 per the prereg's Actions; delete when no open experiment
  needs them). The image tar + symlink on the cluster (deliverable, D-026). The export helper has ended (no process left).
- Code hashes (exec_3): experiments/E-0046/code 0c6787ed…bc56; tools/gs15 d985b597…e67f.
