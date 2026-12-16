# p42 step 1: group inventory (96 groups = GDN layer*4 + rank block)

| plan | bytes | hist heads(2/4/6/8/16/32) |
|---|---|---|
| DG82 | 9,078,880 | 280/184/192/112/0/0 |
| J_wiki | 9,066,592 | 264/192/224/88/0/0 |
| G_math | 9,080,928 | 240/176/320/32/0/0 |
| DW82 | 9,078,880 | 280/192/176/120/0/0 |

|C| (both wiki plans wider than both math plans) = 3, |N| (both math wider) = 3

## C: group (layer.blk): DG82/J_wiki/G_math/DW82 widths, mean log10 memory
- g1 (L0.1): 8/8/6/6, log10mem 2.78
- g5 (L1.1): 6/6/4/4, log10mem 1.42
- g8 (L2.0): 8/8/6/6, log10mem 2.43
- layers: [0, 1, 2]; mean width wiki 7.33 vs math 5.33; mean log10 memory 2.21 (all groups 1.52)
- GDN layers 0-11: 3, 12-23: 0

## N: group (layer.blk): DG82/J_wiki/G_math/DW82 widths, mean log10 memory
- g53 (L13.1): 4/4/6/6, log10mem 1.80
- g55 (L13.3): 2/2/4/4, log10mem 0.82
- g66 (L16.2): 2/2/4/4, log10mem 1.30
- layers: [13, 16]; mean width wiki 2.67 vs math 4.67; mean log10 memory 1.30 (all groups 1.52)
- GDN layers 0-11: 0, 12-23: 3

S1: base DW82, swapped 6 groups (6 -> from DG82); bytes 9,091,168 (ref 9,078,880, +0.135 %)

S2: base DG82, swapped 6 groups (6 -> from DW82); bytes 9,066,592 (ref 9,078,880, -0.135 %)

S1a: base DW82, swapped 3 groups (3 -> from DG82); bytes 9,177,184 (ref 9,078,880, +1.083 %)