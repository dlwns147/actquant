# PM-KVQ (2505.18610, thu-nics/PM-KVQ c8a2bff) -> arms T, F, E, W of step 368 (= N, A, H, I with the integer program)
Replaces the first row of departs.md for the cells where the program has a solution. Correction to that row: "no effect at .50, .60" is WRONG for 6 of the 24 cells (8K .60 A, H; 16K .60 N, A, H, I: one or two layers can end at 3 bit); see experiments/E-0194/room368.txt.

## Now the same as the original
| part | how it is held |
|---|---|
| sensitivity: mean abs of (error x gradient) of the window's loss, a layer, K + V, every width; 512 windows of 2,048 tokens, positions x 4 | sens368.py; its 'code' form = their get_kv_sensitivity to the last digit on a small Qwen2 (test368.py pair) |
| integer program: least total sensitivity, sum of final memory <= budget | their allocate_memory_budget is imported and called; same optimum as full enumeration (3^8) at 242 of 242 budgets with a solution |
| each layer has its own arena = its final width x the maximum length; K and V share the width; what the program leaves over stays unused | mk368.py |
| a layer falls one width when its arena is full, whole layer at once, oldest codes requantised | same token as their cache rule at 84,330 token counts, with the exact window and first token left out on both sides (test368.py times) |

## Still departs
| difference | who chose it | user knows |
|---|---|---|
| sensitivity pairs the error and gradient of the SAME layer (paper Eq 5). The public code pairs layer i with layer n-1-i (states listed forward, gradients backward); both forms are stored, 'paper' is used | step 368 | not yet |
| sensitivities are divided by their mean before the solver: on the raw, very small numbers the same call missed the optimum at 189 of 242 budgets (old sensitivities; cost up to x 1.43) | step 368 | not yet |
| calibration text WikiText-2 train (paper: RedPajama arXiv, not on our disks); no evaluation item in it | step 368 | not yet |
| error measured with the common KV code (K in groups of 128 along tokens, V along channels, Hadamard + signs), not their code (both along channels); the gradient is turned into the same basis | follows from the user's one KV code | code yes, its use here not yet |
| widths 4 > 3 > 2, start 4 (paper 16 > 8 > 4 > 2, start 16) | user | yes |
| one width down = middle of two levels + new min / max (paper: exact right shift, halved widths only) | ours | told 12-31 |
| no K scale | user | yes |
| exact window (up to 128 V, n % 128 K), first token and state are taken off the budget first; theirs holds window and first token, exact, inside the layer's arena without planning for them, so it can overflow near the maximum length | the one ledger of all arms | not yet |
| maximum length = each row's own prompt + target output, so each row has its own program | the settled cap | not yet |
| all layers at their final width and memory full: the text ends (theirs: falls below the plan or raises MemoryError) | user | yes |
| no solution (2 bit everywhere does not hold the maximum length: all .50 cells; .60 at 4K N H I, 8K N): present rows stand, all layers end at 2 bit (theirs returns nothing) | step 368 | not yet |

Ours, not verified against the original on the card: the runs q368* (t368.sh) are still owed.
