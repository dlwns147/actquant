**Unscorable for promotion or kill.** E-0062 registered an engineering deliverable with no win or kill rows. There is no decision threshold or 95% verdict interval. All 25,800 gs15 item scores are present, and the published accuracy and agreement fractions reconcile with the item records. [Completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0062/calls/audit_1/audit_template.md)

The four-item FP16 sanity comparison could not be performed because E-0022 lacks the required reference values. Two superseded launches lack exit stamps. Every retained item traces to one of the five full shards with verified exits.

```audit
pass: true
verdict: unscorable
interval: "N/A — zero registered win or kill rows"
blocking: []
nonblocking:
  - class: V
    flip: "unscorable -> unscorable"
    bound: "All 600 generations in the arm named fp16 used the BF16 evaluator master."
    finding: "The baseline measures an all-16 allocation under BF16. The separate J reference uses torch.float16."
    fix: "Label the generation baseline all-16 BF16 and identify both execution paths for J."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "129 Banking77 misses and 158 Clinic150 misses had positive gold first-content-token margins. Predicting 19 for gold 12 yielded a margin of +3.0."
    finding: "The recorded ICL margin can measure confidence in a digit shared by competing labels."
    fix: "Label it first-content-token margin and use full-label scores for class-level confidence."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "On the NQ three-elves item, an answer containing only one of the three requested names earned full credit. A second configuration earned full credit with the parsed answer [answer] and an incomplete list in trailing text."
    finding: "The production KILT metric establishes benchmark credit, which can include incomplete or incorrectly formatted answers."
    fix: "Retain the registered score and label the category benchmark-credited. Expose parsed output and raw exact match for item-level interpretation."
```