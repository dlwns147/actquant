Method: Test whether quantizing the newest attention-cache entries changes predictions on fixed texts. If the loss is negligible, store those entries at low precision from the start and use the freed memory to keep recurrent state at high precision throughout generation.
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory
