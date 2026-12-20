# Tidy the project's directives

`directives.md` in this folder is the project's list of the user's standing instructions. Rewrite it so that its
`## Active` section is one current set whose entries total at most 2300 characters (what every session start shows),
without losing any requirement.

Rules (nothing else changes):
- Keep the header (the lines before `## Active`) as it is.
- Every line that starts with `- D-` keeps its exact text (id, date, scope, words) somewhere in the file: in Active,
  or moved to `## Retired` with a suffix. Never edit, shorten or reword such a line; only add a suffix in Retired.
- Merge entries that say the same thing or overlap: add one new Active entry
  `- D-<next free number> · <today's date> · <scope> · merged D-a, D-b, ... — <the current rule>`, whose rule keeps
  every obligation, exception and scope of each merged entry, and move each merged entry to Retired with the suffix
  ` — merged into D-<n>`. That D-<n> must be in Active and its `merged ...` list must name the entry (checked). Use the widest scope among them, or one merged entry per scope.
- An entry that a later entry replaces in full moves to Retired with ` — superseded by D-<n>`. A clause is never
  dropped because it looks obvious, old or covered by the kit; when unsure, keep it Active.
- Indented `PI reading:` lines stay under their entry (or are folded into the merged rule).
- Order Active by scope (all, PI, exec, scout, gate, audit), newest first within a scope.

Answer with the whole new file and nothing else: no code fence, no comment before or after it.
