# E-0186 step for review v2: the amended plan (review v1 all taken) with the ideas round i1 attached; first GPU run = FP histories + 1-history smoke + pilot

Question, design, arms, gates, frozen decision, staging and predictions: results/prereg.md (frozen, code sha in results/prereg_code.sha256;
no GPU output yet). Code: code/h186.py (harness), run186.py (driver), ana186.py (scorer), test186.py (CPU tests 34/34, results/tests/),
mkprompts186.py (prompts batch e). Load check of the three real models (offline, native classes, parity bitwise): results/tests/loadcheck.log.

What changed vs review v1 (all five points taken):
1. Rank fixed at Kr/16 = 8 for all three models (all have read dim 128); r80 descriptive; Xa adaptive-rank secondary; removed energy,
   read share of removed part, exact read-error reduction (with cross term) and KL rescue reported separately.
2. Transported reads: GDN A = a(I - beta k k^T) products; Mamba-2 (prod a) C_s with the real group mapping (granite 1 group / 48 heads,
   nemotron 8 groups / 12 heads each); first consumer verified on tiny models (rel err 1.5e-7). Horizon 64.
3. One common attainable target T per head and write shared by X, R, Xw; scorer gate ENERGY (5 %); corrections stay in the D channel and
   do NOT enter the next re-quantisation (stated); all arms start from one snapshot; gate FLOOR (F vs EX).
4. Pilot qwen + granite, 4 histories each at 4 bit, after a 1-history qwen smoke; expansion rule frozen in prereg.
5. Mamba-2 failure is not read as delta-rule causation; erase-omitted GDN Gramian computed on the same records (descriptive).

Ideas i1 (dispositions logged in log.md, one line each): taken - BASS (Shang & Cao) as the Mamba-2 prior; read-error reduction incl. cross
term; rho_k (H-erase) and V arm (design); ovS / ovV overlaps and per-group statement (outside). Not taken - fold/re-quantise as primary
(E-0185 c1 energy-matching failure), symmetric INT4, K-perp arm, S / P write-time arms (next investigation if ovS >> chance).

Known deviations: simplified harness (no W / KV quant, no dither / PW / HX1017; RTN per read-axis row); prompts are the generator's
programmatic JSON-answer arithmetic families only (DeepScaleR pool is gs15-only and gs15 is off-limits); histories selected by length
(no EOS in 1,344 tokens).

Budget 8 GPU-h: generation ~0.3 GPU-h per model; pilot measured before expansion. What each result changes: see prereg "Reading".
