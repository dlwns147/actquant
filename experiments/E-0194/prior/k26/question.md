Method: After lowering recurrent-state precision in a hybrid language model, measure how each head’s state error grows at each candidate bit width. Use that stability test alongside the estimated quantization cost to rule out unstable widths when choosing how far to lower state precision during generation.
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory
