Method: In a hybrid language model, use the known prompt length and total memory budget to size the attention cache with a low-bit codec that randomizes signs in each block. Use that codec from the first token and allocate the remaining memory to higher-precision recurrent state throughout generation.
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory
