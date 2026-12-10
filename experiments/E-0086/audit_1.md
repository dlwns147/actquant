**Hold clearance for the clipped dense Qwen3-8B table.** On 300 paired Qwen3.5-4B GSM8K items, the unclipped build met the prereg’s three-point rule on its 16K thinking point estimate. The clipped build lost **8.33 percentage points** against W4 GPTQ, with a stored paired 95% interval of **−13.0 to −3.7 points**. The dense model itself had no evaluation rows.

The direct clipping comparison lost 29 correct answers and added 31 cap hits. On two inspected failures, the clipped model reached the gold number during thinking but ran out of tokens before delivering its answer. Neither short-answer endpoint resolved a clipping penalty.

The full-run measurement is verified. The formal promote/kill verdict is **unscorable** because the locked prereg registered zero prediction rows. The completed audit includes the endpoint breakdowns, independently recomputed intervals, validity gates, and limits on the released-AWQ comparison. [Completed audit](./audit_template.md)

```audit
pass: false
verdict: unscorable
interval: "No registered win/kill rows. At 16K, stored paired 95% accuracy intervals were scale only minus W4 +0.013 [-0.030, +0.053], clipped minus W4 -0.083 [-0.130, -0.037], and clipped minus scale only -0.097 [-0.143, -0.050]."
full_run_verified: true
scope: "On these 300 Qwen3.5-4B GSM8K items with KV4/PACE-4/8 and one build per recipe, local asymmetric clipping with query/key-type exclusions reduced completed-answer accuracy under 16K sampled thinking. The short endpoints did not resolve a penalty."
published: []
blocking:
  - class: D
    flip: "Clear the clipped dense table under the literal use rule -> hold dense clearance"
    bound: "The unclipped arm gained 4/300 against W4. The clipped arm lost 25/300. Dense Qwen3-8B had zero evaluation rows."
    finding: "The use rule lets an unclipped hybrid-model build clear a clipped dense-model build."
    fix: "Record the Qwen3.5-4B result and leave the clipped dense table's 16K fitness unresolved."
nonblocking:
  - class: V
    flip: "Retain the measurement and narrow the released-AWQ claim to the local adapter"
    bound: "For group extrema [-2, 8] and shrink factor 0.75, the local lower clipping bound is -1.5 and the upstream bound is -6."
    finding: "The measured arm adopts query/key-type exclusions but uses the project's asymmetric clipping search and a GDN-specific exemption."
    fix: "Identify the arm as local asymmetric AWQ clipping with query/key-type exclusions."
```