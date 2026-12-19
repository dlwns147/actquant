# E-0169 path.md (written by p1): the 128-token chunked scoring path is NOT built yet

status: not built — no GPU of p1's lanes was free (see p1.md). p2 must not wait for it.

- Nothing in this file was measured. No serving line, no check against ref163.py, no GPU-h per generation exists for a chunked path.
- Until a later call builds it, the only qualified scoring path is the E-0168 whole-prompt one (E-0168 p2: `serve168.sh`, `E168_QUOT=1 E163_RC0=1 E168_REFFIT=1`, 3,996 tok/s DB7, 0.000882 GPU-h per generation). Naming it here as the provisional path for p2 is a scheduling statement, not the fixed text's chunk path; the stored-state difference between the two paths on the same inputs is NOT yet measured (planned: p1.md `## Continue`, step C).
- What the build needs (read from the code, not tested): the engine prefills with HF `model(...)` on the whole (left-padded) prompt, and `state98.PureWrite` (schedule `prefill=1<<30`) rounds the state once at the prompt end; the chunked path needs 128-token pieces with the reference fit applied to the carried state at each piece end (E-0163 `chunk163.py` does this on vLLM captures) and K3 KV applied to each finished piece before the next piece attends to it.
