Method: Measure how quantized writes distort each head’s recurrent-state update relative to the exact update. Use those measurements to calibrate per-head corrections that the deployed codec applies before encoding each new state.
Goal it serves: G-80: best state mixed precision with an own, benchmark-free cost model
