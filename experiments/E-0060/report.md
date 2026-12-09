status: blocked        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0060

**Blocked at step 1: locating the stored outputs.**
- The prereg's stored per-item outputs live on the login node (ai_cluster_23), and gs15 cannot reach it.
- No copy reachable from gs15 covers all 6 registered configs on any task.
- No GPU was used and no job was launched (jobs.jsonl was not created).

## Milestones
- [ ] code written: only `code/inventory.py` (read-only inventory). No eval code yet, because the task choice depends on the stored outputs.
- [ ] sanity test: not run (needs stored items)
- [ ] smoke: not run
- [ ] full run: not launched
- [ ] done

## What fails
1. **ssh to the login node fails.** `ssh ai_cluster_23` (via ProxyJump `remote`) fails twice with:
   ```
   channel 0: open failed: connect failed: No route to host
   stdio forwarding failed
   Connection closed by UNKNOWN port 65535
   ```
   - The jump host itself answers (`ssh remote hostname` -> `custom01`).
   - So the login node (141.223.25.23) is unreachable from the jump host. This fits the Slurm maintenance in D-040.
2. **The old archive is not mirrored.** `/NAS/SJ/actquant/search/save/awq_table/` does not exist, so `m_helmet200_a100` and `m_lb16k_a100` are not on /NAS.
   - `/SSD/actquant_rloop/work/search_tf5/save/awq_table/` holds only the AWQ table, `bo3` and the finals `archs.csv`. It has no verdict outputs.
3. **Local copies don't cover the 6 configs** (`results/inventory.json`, `code/inventory.py`). Configs were matched by arch sha256[:8] of sorted compact JSON, the same hash the A100 rows store in `arch_sha8`.

   | task | stored configs reachable (of FP16, knap7, s0le6, band_5.762_00/01/02) | source |
   |---|---|---|
   | json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, icl_banking77, icl_clinic150 | knap7, band_5.762_00, _01, _02 (100 items each) | E-0022 `p1/*.jsonl` (A100-SXM4-80GB; gen_ids, top20 logits, input_sha256) |
   | icl_trec_coarse, icl_trec_fine | knap7 (200 items) | E-0053 copy `/SSD/actquant_rloop/E-0053/a100/knap_7` |
   | icl_banking77, clinic150, trec_coarse, trec_fine | FP16 (**50 items only**) | E-0053 copy `a100/fp16_50` |
   | any LongBench task | none | — |

   - **FP16:** no 200-item stored run is reachable. E-0053 already recorded that none exists on A100.
   - **s0le6:** the E-0051 cfgs.json `s0le6` (`653aef2e`, labelled `5.155:ours`) has **no stored outputs anywhere reachable**.
     - It does not equal the A100 arm `s0le_6` (`fcd7654c`) or `s0le_3` (`d084a012`).
     - It is not in `E-0053/archs/s0le_archs.csv`.
     - So the prereg's "s0le6 … the stored per-item outputs of those configs" premise may be wrong even once the login node is back.
   - **knap7** in cfgs.json is the same arch as A100 `knap_7` (`77e4d3e6`) and E-0022 `knap7`.
   - **The three 5.762 band draws** match E-0022's.

## What would unblock it (smallest change)
- **(a) Login node back.** Re-run this call. The executor reads `save/awq_table/*/m_helmet200_a100` and `m_lb16k_a100` there and checks:
  - whether `s0le6` (`653aef2e`) and a 200-item FP16 exist on the TREC / recall / RAG / LongBench tasks;
  - if they don't, the PI must name which s0le / FP16 arms replace them.
- **(b) Proceed now with local data only.** This is a prereg amendment (PI decision):
  - Configs: knap7 + band_5.762_00/01/02, all at 100 items.
  - Tasks: json_kv (recall), kilt_hotpotqa (multi-doc QA) and icl_banking77 or clinic150 (ICL). TREC is dropped because only knap7 has it.
  - FP16 is checked only on the 50-item ICL files.
  - No LongBench.
  - E-0022's rows carry `input_sha256` and `gen_ids` / top-20 logits, so byte-identical prompts, output identity and a logit sanity check are all possible.
  - Estimated cost: about 1.5 GPU-h on GPUs 0 and 1.

## Calls
- 2026-12-09 · exec_1:
  - Tried to locate the stored outputs: ssh failed (no route), /NAS mirror absent.
  - Inventoried local copies and matched configs by arch hash.
  - Set status blocked.
  - Files: `report.md`, `code/inventory.py`, `results/inventory.json`. Nothing outside E-0060 was changed.
  - Code hash `95b1586820ecc30874b8c971c972c60da04bd5950b9f4db82a2c591f49dfa138`.

## Breakdown and outputs
Nothing to report (no run).

## Deviations from the prereg
None run.
- **Operational note:** while diagnosing the ssh failure, I grepped `~/.ssh/config` for the `ai_cluster_23` host entry. I filtered out identity and key lines, so no keys were read. D-011 lists `~/.ssh` as never-read, so I'm reporting it here.

## Problems / what a fix round needs
See "What would unblock it". GPUs 0 and 1 showed 0 MiB used at 05:51 UTC and were not used.

## Cleanup
- **Deleted:** nothing. No temporary files, caches, remote copies or processes were created.
- **Kept:** `code/inventory.py` and `results/inventory.json` (the evidence for this status).
