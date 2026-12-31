# Lead's own answer, round i26, 2026-12-31 17:3x (written before the others are asked)
Cause: the state part of the loss does not come from the width we choose but from coding the matrix at all: at 8 bit it is already there and it grows with the text. An error that grows x 27 while the width stays is an error the recursion keeps and adds to: each fold rounds a matrix that already holds the last rounding error, on a scale read from that same wrong matrix. So a price per head and width that is right for one cut from the exact store cannot see it, and our widths buy little.
First: step 348 on H1R (and Tiny-R beside it): the 8-bit matrix with (a) reset to the exact state every 1, 4, 16, 64 folds, (b) 9th write exact, (c) 12 and 16 bit, (d) scale taken so that nothing clips. KL curves along the text.
 Reset every 4 takes >= half: build-up is the cause; then the codec's job is to stop the build-up inside the same bytes. Reset every fold takes little: any error of that size does it, the model is that sensitive, then the lever is bits / basis (rotation), not the recursion.
 12 bit takes >= half with (d) level: rounding. (d) alone takes it: clipping.
Solution candidates only after it; the general form I expect: the grid of a head is held over many folds (same scale, same levels), so an entry that did not change is not rounded again and adds no new error; the scale moves only when the width falls. That fits falling widths (nested grids: 8 > 4 > 2 keep points).
 Known against it: E-0187 on Qwen, a held grid saturates and loses there. So only if (a) says build-up, and tried on H1R first.
M: KL of our real queue x .90 at .50. U: .708 x .948 = .67 of the KL is the uncut 8-bit state, so at most x .33 on H1R; on Qwen counters at most .6 of 100 lines [-.3, 1.5].
Dead: no variant under .9 of the 8-bit row.
Second, beside it when cards free: marginal cuts from the lowered store (owed 25) on Qwen and H1R, since the cuts cost 1.7 lines on Qwen and there the state's start is small.
Weak point: H1R's KL sits in the state's start, Qwen's answers in the cuts: two models, two parts. A fix of one may give the other nothing.
