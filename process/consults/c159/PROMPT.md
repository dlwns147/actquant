Do not open mine.md here. Answer in under 350 words.
Setting: experiments/E-0194 (plan.md, log.md steps 208, 209). A recurrent state is re-encoded at every token. At 2 bit our codec uses a subtractive 'quad' dither; at 3 bit and up nearest rounding (inherited, never tested in accuracy). The user asks: "디더 쓸거면 3비트도 쓰는게 낫지 않나 그럼?" (if dither is used, is it not better to use it at 3 bit too?)
Per write, median of 768 heads, share lost (old content / decay+erase / new token), %:
 2 bit nearest .07 / 32.4 / 32.4 (engine, 16 texts), dither 4.45 / 6.7 / 8.0 ; read error in replay (2 texts, mean) .27/.24 nearest, .33/.29 dither; accuracy of a fixed plan with vs without dither at its 2-bit heads: MATH +11.6, Zebra +7.7 points (E-0173)
 3 bit nearest .46 / 18.3 / 13.6 (engine), .42 / 16.0 / 12.8 (replay); dither 1.55 / 2.35 / 2.45 (replay); worst tenth of heads new-token loss 63 % nearest, 5 % dither; read error .076/.077 nearest, .296/.297 dither
 4 bit nearest .19 / 3.6 / 2.1, dither .35 / .49 / .63; read error .034 vs .13
Our arm X also corrects the lost share of decay+erase and new token by a gain per head and width.
Step 208 dropped dither at 3 to 8 bit by a frozen rule on the replay read error. (1) Is that rule fit to decide, given 2 bit? (2) What is the cheapest decisive test of 3-bit dither in our own method (which arms, cap, length, n, kill rule), and must prices and constants be redone? (3) Forecast with a range. (4) Any fault in the numbers above.
