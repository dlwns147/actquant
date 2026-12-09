# E-0068 examples (per arm: a win and a loss vs a0, think 16K and long context; quoted outputs)

## a1

- think win (arm correct, a0 wrong): idx 16 gold 230 | arm: answer '230', correct, 9146 tok, </think> at 8649, loop False, margin median 3.12, low-margin frac 0.118, ent 0.620 | a0: answer None, cap_open_think, 16384 tok, margin median 2.88, ent 0.629
- think loss (arm wrong, a0 correct): idx 78 gold 6 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 4.25, low-margin frac 0.112, ent 0.514 | a0: answer '6', correct, 15194 tok, margin median 4.38, ent 0.504

## a2

- think win (arm correct, a0 wrong): idx 16 gold 230 | arm: answer '230', correct, 14938 tok, </think> at 14505, loop False, margin median 3.25, low-margin frac 0.126, ent 0.616 | a0: answer None, cap_open_think, 16384 tok, margin median 2.88, ent 0.629
- think loss (arm wrong, a0 correct): idx 24 gold 26 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 9.00, low-margin frac 0.087, ent 0.386 | a0: answer '26', correct, 1861 tok, margin median 8.00, ent 0.261

## a3

- think win (arm correct, a0 wrong): idx 77 gold 100 | arm: answer '100', correct, 2205 tok, </think> at 1903, loop False, margin median 8.25, low-margin frac 0.068, ent 0.292 | a0: answer None, cap_open_think, 16384 tok, margin median 9.50, ent 0.391
- think loss (arm wrong, a0 correct): idx 8 gold 45 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 3.12, low-margin frac 0.128, ent 0.634 | a0: answer '45', correct, 4965 tok, margin median 6.12, ent 0.435
- lk16k loss: s68016-63 depth 0.0322 gold 'grand ape' | arm ' white turtle.' (wrong_record, margin -0.88, gold lp -1.27) | a0 ' grand ape.' (correct, margin 2.88)
- mk64k loss: mk68164-23 depth 0.4176 gold '6470474' | arm '1600431.' (wrong_record, margin -0.12, gold lp -0.76) | a0 '6470474.' (correct, margin 8.38)

## a4

- think win (arm correct, a0 wrong): idx 16 gold 230 | arm: answer '230', correct, 11985 tok, </think> at 11646, loop False, margin median 2.62, low-margin frac 0.140, ent 0.708 | a0: answer None, cap_open_think, 16384 tok, margin median 2.88, ent 0.629
- think loss (arm wrong, a0 correct): idx 116 gold 42 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 3.62, low-margin frac 0.119, ent 0.569 | a0: answer '42', correct, 10676 tok, margin median 3.62, ent 0.581

## a5

- think win (arm correct, a0 wrong): idx 16 gold 230 | arm: answer '230', correct, 11071 tok, </think> at 10638, loop False, margin median 2.75, low-margin frac 0.135, ent 0.690 | a0: answer None, cap_open_think, 16384 tok, margin median 2.88, ent 0.629
- think loss (arm wrong, a0 correct): idx 37 gold 2 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 3.00, low-margin frac 0.128, ent 0.643 | a0: answer '2', correct, 12576 tok, margin median 2.62, ent 0.684

## a6

- think win (arm correct, a0 wrong): idx 16 gold 230 | arm: answer '230', correct, 8587 tok, </think> at 8331, loop False, margin median 2.88, low-margin frac 0.130, ent 0.697 | a0: answer None, cap_open_think, 16384 tok, margin median 2.88, ent 0.629
- think loss (arm wrong, a0 correct): idx 8 gold 45 | arm: answer None, cap_open_think, 16384 tok, </think> at None, loop False, margin median 3.88, low-margin frac 0.113, ent 0.591 | a0: answer '45', correct, 4965 tok, margin median 6.12, ent 0.435
- mk16k loss: mk68116-42 depth 0.9498 gold '6760848' | arm '9660672.' (wrong_record, margin -0.12, gold lp -0.76) | a0 '6760848.' (correct, margin 7.12)
- lk64k loss: s68064-36 depth 0.7953 gold 'rich vole' | arm ' dry worm.' (wrong_record, margin -2.00, gold lp -2.26) | a0 ' rich vole.' (correct, margin 3.50)

