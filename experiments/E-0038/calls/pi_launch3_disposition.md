# PI disposition of launch_3 (12-09)
Issue (smoke read production verdict scores before the lock): accepted as a limit, not fixed. The lock is computed by
code from calibration-window objectives only (no verdict data path); no person or code selects after seeing the
exposed scores, so the exposure cannot move the pick. Consequence fixed now, before data: if the lock gives identical
picks (reuse path), the verdict is unaffected; if it gives distinct picks, the fresh-panel claim is read as HOLD (the
check's rule), whatever score.py prints, and the audit is told so. Launch on GPU 5.
