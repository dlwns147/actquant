# Tidy the project's memory

`memory.md` in this folder is the project's memory: lessons, the user's preferences on how to work and report, and
pointers, one `- ` line each, newest last. Every session start shows its list (the `- ` lines above `## Archive`) only
up to 1500 characters. Rewrite it so that the list fits, without losing any lesson.

Rules (nothing else changes):
- Keep the header (the lines before the first `- ` line) as it is.
- Every `- ` line keeps its exact text somewhere in the file: in the list, or moved under `## Archive` (at the end;
  create it) with a suffix. Never edit, shorten or reword such a line; only add a suffix in Archive.
- Merge lines that say the same thing or overlap into one new list line
  `- (<today's date>) merged: <the lesson, keeping every condition and instruction of each merged line>`, and move
  each merged line to Archive with the suffix ` — merged`.
- A line that no longer holds (a later line, a directive or the kit's current rules state it in full, or it names a
  finished, one-time situation) moves to Archive with ` — obsolete: <why, citing the later line or the kit rule>`. When unsure,
  keep it in the list.
- Keep the list newest last; a merged line takes the place of its newest original.

Answer with the whole new file and nothing else: no code fence, no comment before or after it.
