# Goal cards (process/goal_card.md): one section per charter goal, at most 2,000 characters

What every plan, idea cycle and result reading of the goal must hold. A summary: CHARTER.md and process/goal_sources.md stay the source,
and each line ends with its source (`[G-12]`, `[CHARTER 1.1]`, a file). The first three lines and `Later` change only with the user's words;
the PI adds to `Rivals` and `Dropped` from the records. plan.py puts the section into each packet and refuses a new plan while it is
missing or older than the user's last change of direction.

## <goal id> <the goal in one line>
- Deliverable: <what the user gets when this is done; is a method of our own required: yes | no> [G-..]
- Final score: <measure, tasks, the margin that counts; what is only a diagnostic> [G-..]
- Rivals: <the strongest existing methods at equal resources, each with its number, or "not run yet"> [file]
- Later: <constraints that count only after a method wins (speed, packaging, other models)> [G-..]
- Dropped: <measures, methods and routes the user or a result closed, a few words each> [file]
