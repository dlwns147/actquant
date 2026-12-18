# Discussion round 5 (final round if you agree)
The PI accepts from your last answer: absolute gated-and-projected readout error over the 16K horizon with signed sums
inside a layer; whole-plan score that reranks plans, no head prices in the DP without a separate proof; retrodiction on
the archived 7 MB family first; clamped vs live check; clean-snapshot propagation and 16K Eq. 8 as rivals; growth rate
alone and Eq. 8 + growth dropped; stopping is a diagnostic, not the target. Three amendments, accept / reject / modify:

A. Sensitivity. C(b) adds ||delta||^2 over layers with equal weight, so a direction the model ignores costs as much as one
   it depends on; you name this your strongest risk. Amendment: define C_w(b) with a downstream weight computed on the
   generic stream from the fp32-state model (label-loss gradient g at the layer output, (g . delta)^2 averaged over the
   block), freeze BOTH C and C_w in advance, name one primary. Which one is primary, and why? Say what C_w adds to a
   16K Eq. 8 (propagated signed error inside the square, instead of snapshot residuals).
B. Redraw noise. E-0152-p5.md: any change at an early layer redraws all downstream rounding errors, so in LIVE replay the
   difference between two plans has a floor that is not a plan effect. Amendment: the live check includes a null (the same
   plan under a harmless perturbation that redraws the rounding) and the ordering counts only beyond the null's spread.
C. Order of work. The user asked for mathematical modeling first and experiments only where the model needs them, and
   PROCESS makes a derivation author do a feasibility check first. Amendment: start the derivation now (exact propagation
   law with read-before-write and PW timing; when error-dependent writes differ from clean-snapshot ones and with which
   sign and size at 2, 3, 4 bits; the cheaper forecast from the shared fp32 trace), freeze the 7 MB retrodiction set in
   parallel, and run the GPU pilot only after the derived forecast is frozen. You wrote "before committing to a
   derivation". Do you object to this order, and why?

The blind reading of E-0153 p1+p2 (reading-E-0153-p1p2.md) proposes instead a CPU note on when finishing probability
preserves the accuracy order. Is that still worth running now that accuracy and cap rate are not calibration targets?

Answer per amendment, then the final joint plan in at most 12 lines (target, derived, measured, rivals, frozen forecasts,
drop rule, first two steps), then what remains open. End with the ```consult block.
