## mkniah16k

| arm | correct | wrong_record | malformed | malformed subtypes | cap hits | '*' in answer |
|---|---|---|---|---|---|---|
| bf16 | 100 | 0 | 0 | {} | 0 | 0 |
| ref | 100 | 0 | 0 | {} | 0 | 0 |
| base3 | 79 | 20 | 1 | {'other_number': 1} | 0 | 0 |
| spike | 77 | 21 | 2 | {'other_number': 2} | 0 | 0 |
| fisher | 97 | 2 | 1 | {'partial': 1} | 0 | 0 |
| rand | 86 | 14 | 0 | {} | 0 | 0 |

- **base3** wins: 79; losses vs ref: 21
  - win: `mk59101-0` gold `3213883` -> `'3213883.'` (correct), margin 0.38, log p(gold first) -0.76, depth 0.08
  - loss: `mk59101-13` gold `9211101` -> `'8568889.'` (wrong_record), margin -0.25, log p(gold first) -1.10, depth 0.04; ref said `'9211101.'` (margin 9.25)
  - loss: `mk59101-15` gold `7264046` -> `'6912740.'` (wrong_record), margin -0.38, log p(gold first) -1.02, depth 0.83; ref said `'7264046.'` (margin 8.00)
- **spike** wins over base3: 4; losses vs ref: 23
  - win: `mk59101-15` gold `7264046` -> `'7264046.'` (correct), margin 0.38, log p(gold first) -0.60, depth 0.83; base3 said `'6912740.'`
  - loss: `mk59101-13` gold `9211101` -> `'8568889.'` (wrong_record), margin -2.50, log p(gold first) -2.69, depth 0.04; ref said `'9211101.'` (margin 9.25)
  - loss: `mk59101-2` gold `9742980` -> `'3915278.'` (wrong_record), margin -0.87, log p(gold first) -1.48, depth 0.47; ref said `'9742980.'` (margin 9.50)
- **fisher** wins over base3: 19; losses vs ref: 3
  - win: `mk59101-13` gold `9211101` -> `'9211101.'` (correct), margin 1.00, log p(gold first) -0.43, depth 0.04; base3 said `'8568889.'`
  - loss: `mk59101-15` gold `7264046` -> `'6912740.'` (wrong_record), margin -0.63, log p(gold first) -1.19, depth 0.83; ref said `'7264046.'` (margin 8.00)
  - loss: `mk59101-56` gold `1386121` -> `'3002747.'` (wrong_record), margin -1.38, log p(gold first) -2.09, depth 0.17; ref said `'1386121.'` (margin 10.75)
- **rand** wins over base3: 10; losses vs ref: 14
  - win: `mk59101-15` gold `7264046` -> `'7264046.'` (correct), margin 0.12, log p(gold first) -1.02, depth 0.83; base3 said `'6912740.'`
  - loss: `mk59101-13` gold `9211101` -> `'8568889.'` (wrong_record), margin -1.88, log p(gold first) -2.29, depth 0.04; ref said `'9211101.'` (margin 9.25)
  - loss: `mk59101-16` gold `1994911` -> `'7932261.'` (wrong_record), margin -0.12, log p(gold first) -1.13, depth 0.40; ref said `'1994911.'` (margin 8.38)

## lookup8k

| arm | correct | wrong_record | malformed | malformed subtypes | cap hits | '*' in answer |
|---|---|---|---|---|---|---|
| bf16 | 99 | 1 | 0 | {} | 0 | 0 |
| ref | 99 | 1 | 0 | {} | 0 | 0 |
| base3 | 35 | 12 | 53 | {'splice': 2} | 2 | 58 |
| spike | 45 | 22 | 33 | {'splice': 1} | 0 | 6 |
| fisher | 72 | 7 | 21 | {} | 0 | 4 |
| rand | 38 | 6 | 56 | {} | 5 | 4 |

- **base3** wins: 35; losses vs ref: 64
  - win: `s59001-1` gold `clean bat` -> `' **clean bat**.'` (correct), margin 2.50, log p(gold first) -2.48, depth 0.06
  - loss: `s59001-0` gold `fancy salmon` -> `' 11.'` (malformed), margin -2.38, log p(gold first) -6.92, depth 0.05; ref said `' fancy salmon.'` (margin 9.94)
  - loss: `s59001-10` gold `huge carp` -> `' a large fish.'` (malformed), margin -0.38, log p(gold first) -5.16, depth 0.86; ref said `' huge carp.'` (margin 9.38)
- **spike** wins over base3: 16; losses vs ref: 54
  - win: `s59001-11` gold `thick eagle` -> `' thick eagle.'` (correct), margin 4.44, log p(gold first) -0.12, depth 0.04; base3 said `' **small**.'`
  - loss: `s59001-0` gold `fancy salmon` -> `' wet robin.'` (wrong_record), margin -2.12, log p(gold first) -4.85, depth 0.05; ref said `' fancy salmon.'` (margin 9.94)
  - loss: `s59001-10` gold `huge carp` -> `' a.'` (malformed), margin -2.69, log p(gold first) -6.10, depth 0.86; ref said `' huge carp.'` (margin 9.38)
- **fisher** wins over base3: 41; losses vs ref: 27
  - win: `s59001-11` gold `thick eagle` -> `' thick eagle.'` (correct), margin 4.25, log p(gold first) -0.42, depth 0.04; base3 said `' **small**.'`
  - loss: `s59001-0` gold `fancy salmon` -> `' not explicitly defined in the text.'` (malformed), margin -2.19, log p(gold first) -5.43, depth 0.05; ref said `' fancy salmon.'` (margin 9.94)
  - loss: `s59001-10` gold `huge carp` -> `' the old mouse.'` (malformed), margin 1.38, log p(gold first) -2.34, depth 0.86; ref said `' huge carp.'` (margin 9.38)
- **rand** wins over base3: 16; losses vs ref: 61
  - win: `s59001-10` gold `huge carp` -> `' huge carp.'` (correct), margin 3.38, log p(gold first) -1.81, depth 0.86; base3 said `' a large fish.'`
  - loss: `s59001-0` gold `fancy salmon` -> `' not explicitly defined in the text. The text mentions "the value of record" in the context of other values (like "the value of record RXUSAJEX4W7 is not defined"), but it does not provide the actual value itself.'` (malformed), margin -2.75, log p(gold first) -5.90, depth 0.05; ref said `' fancy salmon.'` (margin 9.94)
  - loss: `s59001-12` gold `mighty ant` -> `' not explicitly defined in the text. The document contains the sentence "The value of record BC7MCCMHSL is warm cat." However, the question asks for the value of the *record*, not the *record*. This is a common puzzle question format where the answer is the value of the *record* itself'` (malformed), margin -1.62, log p(gold first) -4.50, depth 0.20; ref said `' mighty ant.'` (margin 10.06)

