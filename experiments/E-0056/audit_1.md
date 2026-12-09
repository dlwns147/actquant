**HOLD.** Across 297 paired copy divergences, restoring the selected query and key weights recovered 144 events. Restoring the same heads’ key cache recovered 140. The paired advantage was **1.35 percentage points**, with a 95% Tango interval of approximately **−4 to +7 points**, below the registered 15-point win threshold. Both weight restores beat their matched random controls. Neither kill condition passed.

The [completed audit](./audit_template.md) includes every decision row, all registered breakdowns, replay examples and validity gates. The full-run verdict file was absent from the blind packet. The independently reconstructed decision agrees with `metrics.json`. One superseded head-selection job lacked a corroborating exit stamp. Both production jobs matched the smoked code hash.

```audit
pass: true
verdict: hold
interval: "qkS−kcG +0.0135 (95% Tango approximately −0.04 to +0.07)"
blocking: []
nonblocking: []
```