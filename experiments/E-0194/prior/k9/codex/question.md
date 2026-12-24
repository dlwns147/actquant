Method: In a recurrent language model with quantized state, rank heads by how much forgetting their old state raises the chance of ending reasoning. Apply extra decay to the highest-ranked heads until the end-of-thinking token, and compensate for writes weakened by quantization throughout generation.
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory
