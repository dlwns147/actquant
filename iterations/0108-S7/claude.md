I wrote the missing probe script and submitted both runs, but there are no results yet: both jobs were still waiting in the SLURM queue when I stopped.

- **Why the engine's check failed:** `tests/rloop/thinkq_mask_probe.py` didn't exist. I wrote it from `tests/rot_layer_probe.py`, and a copy is in `code/`. It replays the decode cache per layer, builds masks from three sources (last-32-query window, the document's own full prompt, and other documents' query moments), and includes the three sanity checks (16-bit with no pruning, parity against a real cache decode, and the planted 8-channel case).
- **Runs submitted:** the one-item check (1 document, layers 0/17/35, with parity) is job 1718838, and the full 16-document run is job 1718839. I submitted them together because my foreground attempt timed out after 10 minutes while the job sat in the queue. That attempt (job 1718800) was cancelled before it started.
- **Not yet confirmed:** the script compiles, but it hasn't run on a real document yet. If the one-item check fails, the full run will very likely fail too and I'll fix the script.
- **Next step:** when the jobs finish, `code/analyze.py` turns the raw outputs into the metrics, per-document rows, bootstrap intervals and two figures.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0037/results
sanity_test_passed: false
infeasible: false
deviations: ["upstream layers use unquantized KV (clean per-layer inputs, quantized weights)", "16-bit treated as no quantization", "key group size 128 for all options", "byte cap = per-layer bytes of the 3-bit depth-0 option (undefined in prereg; taken from sibling E-0036)", "byte model from utils/func.py compute_memory (prereg named model/KIVICache.py, which has no such function)", "copy query = bigram (t-1,t) present in prompt", "window mask uses repo bf16 scorer; full/transferred use float32 moments", "one-item check submitted concurrently with full run because of queue wait; earlier pending attempt 1718800 cancelled"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_mask_probe.py (new)"]
summary: "Probe script written (was missing); one-item check (job 1718838) and full 16-doc run (job 1718839) submitted detached and pending; no results yet."
```

~~~brief
**What changed.** The E-0037 probe script was missing, which is why the first one-item check failed. It now exists, and both the one-item check and the full run are waiting in the cluster queue. There are no measurements yet.
**What was run.** A new script replays Qwen3-8B's decode cache for each layer and measures attention-output error on 64 continuation tokens per document. It compares three ways of picking which key channels to prune: the last 32 prompt queries (what ThinK does), all prompt queries of the same document, and query statistics borrowed from other documents. It does this at 2, 3 and 4 key bits and at 16, 32, 48 and 64 pruned channels, on 16 gov_report documents (choices are fixed on documents 0–7 and scored on 8–15).
**Result.** None yet. The prereg predicts a full-prompt to transferred error ratio of at least 1.08 at 2-bit, prune 64, and an error reduction of at least 5% under the common memory cap.
**Checks.** The script includes the 16-bit no-pruning check, a parity check against the real cache decode, and the planted 8-channel case. None has run yet. Deviations: clean upstream layers, key group size 128 everywhere, and the memory cap set to the cost of the 3-bit unpruned option, since the prereg left it open.
**Caveats.** The one-item check runs at the same time as the full run instead of before it, so a bug would also make the full run fail.
~~~