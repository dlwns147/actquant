## L1
Control theory, model reduction for closed-loop use (closed-loop balanced truncation, gap metric, control-relevant identification): a reduced model is judged by its error weighted with the closed-loop sensitivity, so a smaller open-loop error can be worse once the loop is closed. E-0155 p2 has such a pair (first observation line). Can the weight be computed per head from the fp32 model running on its own tokens, and what does it reduce to when the loop is open?
## L2
Numerical weather prediction (error growth, bred vectors, analysis increments): errors grow only along the directions the model's own cycle keeps alive. Is the state rounding error of a head aligned with the directions that survive the model's own generated tokens, and does that alignment depend on width?
