# PI blind answer (written before reading Codex)
(1) Mechanism guess: mid GDN layers hold the "plan/progress" summary that the closing decision reads (stop = a mid-depth feature that must cross a
threshold); per-write noise there blurs that feature each step, so the threshold is not crossed (no-stop). Late layers 20-23 hold output-format/copy
state for the prompt's required object; noise there corrupts the copy. All-layer < subset anomaly: exact state in early layers changes the
trajectory distribution (different reasoning paths, some longer), i.e. early-layer quantisation acts as a regulariser; or the prompts that stop under
RJ only stop because of a mismatch between exact mid layers and noisy early inputs. Untested.
(2) Candidates: A) per-head output sensitivity: E||dy_t|| of the layer output for a unit write error at that head, propagated to the final residual
(one JVP per head on calibration text), times the codec error variance at width w -> cost(head,w). B) decision-direction projection: project the
per-write output error on the residual direction that separates "closing" vs "continuing" states, found unsupervised (e.g. </think> / EOS logit
direction of the base model on its own generations, no labels). C) contraction-weighted: per-write error times (1 - decay) gain of GDN gate per head
(future persistence), since damage is future-only.
(3) Falsification: rank layers by each cost; must put 11,12,14 above 17-23 and 4-6 above 0-3 per byte, without using E-0184 outcomes to fit.
(4) Try A first (closest to theory, cheap); abandon per-head cost route if no candidate ranks the E-0184 layers correctly -> then layer-level budget
rule from mechanism + Eq. 8 within layer.

## User steer (12-21 12:4x, after launch): "do not use the heuristically found layers as-is; find the root cause and a solution for it"
Binding for compare/next step: layers 10-14 / 20-23 are an observation to EXPLAIN, never a rule to deploy and never a fitting target.
Root cause = which property of a head (gate decay, write/state magnitude ratio, key collinearity, read-out weight) turns a per-write error into
lost termination / format, measured causally (intervene on that property, not on layers). Solution follows from that cause (codec, allocation or both).
