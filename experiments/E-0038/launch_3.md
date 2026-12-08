```launch
ok_to_launch: false
code_sha256: 2673cd6d765bd0b07d13195456006effeab3ebd74a0105ae9a0ffba5650d4391
issues:
- {where: "code/smoke_finalize_tf5.sh:plant", registered: "Lock both architecture hashes before accessing verdict labels, then evaluate on fresh question clusters.", computed: "Before the complete-window objective locked either production pick, the smoke read dep2's real scores on all 1,326 production clusters and reported 74.585 pp against a planted zero baseline. code/smoke_verdict_tf5.sh also exposed both smoke picks' scores on one production cluster per task.", flip: "A win or kill for distinct picks would use a panel whose outcomes were already exposed before selection. The registered decision rule assigns an invalid run HOLD.", fix: "Use disjoint fixtures for smoke tests. Lock the production hashes before opening an untouched verdict panel. If the exposed panel is used, retain HOLD for the registered fresh-panel claim."}
```