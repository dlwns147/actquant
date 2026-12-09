**KILL.** Either targeted restore recovered the first wrong character on an estimated 21.69% of eligible events. Its registered 95% upper bound was 26.38%, well below the 50% threshold. This was the only kill row that fired.

The full run counted 301 eligible events, including two already observed during smoke. Excluding the five reused prompts leaves 299 eligible events in 995 prompts, which misses the strict count win. This qualifies the yield claim without changing the verdict.

I recomputed the weighted point estimates and row decisions, and inspected the stored bootstrap intervals without rerunning code. The [completed audit](./audit_template.md) includes every row, factor-level results, replay examples and validity gates.

```audit
pass: true
verdict: kill
interval: "Union 0.216853 [0.171656, 0.263820]. Disagreement 0.196919 [0.152728, 0.242977]."
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill"
    bound: "301/1000 on the full grid; 299/995 after excluding five final-smoke prompts."
    finding: "Two eligible events had already entered the smoke restore panel."
    fix: "Report both yield denominators and attribute parking to the targeted-union ceiling."
```