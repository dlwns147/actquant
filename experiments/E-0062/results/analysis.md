| task | cap | n | acc min–max (sd) | Spearman / Kendall vs A100 | boot SE of paired diff, median [range] | pairs |d|>2SE | ρ(−J_gov) | ρ(−J_wiki) | ρ(top1_gov) | ρ(memory) | ρ(mean gold_lp) | ρ(mean dec. margin) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| json_kv | all | 42 | 0.03–1.00 (0.280) | 0.99 / 0.93 | 0.054 [0.010, 0.072] | 0.78 | 0.79 | 0.77 | 0.77 | 0.74 | 0.77 | 0.73 |
| json_kv | 5.155 | 21 | 0.03–0.99 (0.238) | 0.98 / 0.94 | 0.055 [0.019, 0.070] | 0.67 | 0.39 | 0.47 | 0.34 | 0.43 | 0.64 | 0.68 |
| json_kv | 5.762 | 21 | 0.60–1.00 (0.114) | 0.95 / 0.84 | 0.051 [0.023, 0.069] | 0.61 | 0.32 | 0.32 | 0.29 | 0.17 | 0.50 | 0.43 |
| kilt_nq | all | 42 | 0.19–0.46 (0.061) | 0.96 / 0.87 | 0.042 [0.028, 0.054] | 0.33 | 0.61 | 0.61 | 0.58 | 0.66 | 0.29 | 0.51 |
| kilt_nq | 5.155 | 21 | 0.19–0.37 (0.046) | 0.96 / 0.91 | 0.040 [0.030, 0.051] | 0.20 | 0.16 | 0.10 | 0.12 | 0.44 | 0.28 | 0.63 |
| kilt_nq | 5.762 | 21 | 0.24–0.46 (0.052) | 0.92 / 0.80 | 0.041 [0.030, 0.053] | 0.26 | 0.14 | 0.16 | 0.06 | 0.23 | 0.46 | 0.34 |
| kilt_triviaqa | all | 42 | 0.51–0.86 (0.090) | 0.99 / 0.93 | 0.043 [0.020, 0.055] | 0.56 | 0.72 | 0.76 | 0.71 | 0.74 | 0.79 | 0.61 |
| kilt_triviaqa | 5.155 | 21 | 0.51–0.83 (0.062) | 0.96 / 0.91 | 0.044 [0.035, 0.054] | 0.27 | -0.25 | -0.16 | -0.22 | 0.39 | 0.90 | 0.43 |
| kilt_triviaqa | 5.762 | 21 | 0.60–0.86 (0.059) | 0.96 / 0.86 | 0.035 [0.020, 0.053] | 0.37 | 0.57 | 0.71 | 0.48 | 0.29 | 0.62 | 0.55 |
| kilt_hotpotqa | all | 42 | 0.20–0.49 (0.058) | 0.99 / 0.93 | 0.041 [0.024, 0.051] | 0.32 | 0.61 | 0.60 | 0.59 | 0.71 | 0.55 | 0.64 |
| kilt_hotpotqa | 5.155 | 21 | 0.20–0.41 (0.048) | 0.94 / 0.86 | 0.041 [0.030, 0.051] | 0.20 | -0.22 | -0.26 | -0.22 | 0.55 | 0.42 | 0.32 |
| kilt_hotpotqa | 5.762 | 21 | 0.24–0.49 (0.046) | 0.98 / 0.94 | 0.038 [0.025, 0.050] | 0.20 | 0.09 | 0.22 | 0.04 | 0.27 | 0.40 | 0.36 |
| icl_banking77 | all | 42 | 0.63–0.85 (0.054) | 0.99 / 0.95 | 0.040 [0.022, 0.057] | 0.30 | 0.61 | 0.55 | 0.63 | 0.66 | 0.72 | 0.49 |
| icl_banking77 | 5.155 | 21 | 0.63–0.85 (0.054) | 0.98 / 0.93 | 0.043 [0.030, 0.057] | 0.28 | 0.07 | -0.06 | 0.08 | 0.45 | 0.67 | 0.38 |
| icl_banking77 | 5.762 | 21 | 0.74–0.84 (0.029) | 0.96 / 0.91 | 0.033 [0.022, 0.043] | 0.10 | 0.15 | 0.25 | 0.25 | 0.24 | 0.39 | 0.09 |
| icl_clinic150 | all | 42 | 0.65–0.96 (0.071) | 0.99 / 0.93 | 0.039 [0.020, 0.060] | 0.43 | 0.74 | 0.67 | 0.75 | 0.77 | 0.89 | 0.66 |
| icl_clinic150 | 5.155 | 21 | 0.65–0.88 (0.059) | 0.96 / 0.88 | 0.044 [0.030, 0.058] | 0.30 | 0.24 | -0.11 | 0.27 | 0.33 | 0.85 | 0.31 |
| icl_clinic150 | 5.762 | 21 | 0.82–0.96 (0.033) | 0.96 / 0.91 | 0.032 [0.020, 0.042] | 0.15 | 0.08 | -0.02 | 0.11 | 0.23 | 0.65 | 0.44 |

Kendall tau of the scores vs gs15 accuracy:

| task | cap | −J_gov | −J_wiki | top1_gov | top1_wiki | memory |
|---|---|---|---|---|---|---|
| json_kv | all | 0.59 | 0.57 | 0.58 | 0.53 | 0.53 |
| json_kv | 5.155 | 0.27 | 0.34 | 0.25 | 0.26 | 0.30 |
| json_kv | 5.762 | 0.23 | 0.24 | 0.20 | 0.14 | 0.15 |
| kilt_nq | all | 0.44 | 0.44 | 0.42 | 0.42 | 0.51 |
| kilt_nq | 5.155 | 0.09 | 0.10 | 0.05 | 0.05 | 0.34 |
| kilt_nq | 5.762 | 0.10 | 0.12 | 0.04 | 0.10 | 0.15 |
| kilt_triviaqa | all | 0.53 | 0.55 | 0.52 | 0.54 | 0.56 |
| kilt_triviaqa | 5.155 | -0.21 | -0.10 | -0.18 | -0.03 | 0.28 |
| kilt_triviaqa | 5.762 | 0.46 | 0.55 | 0.39 | 0.42 | 0.23 |
| kilt_hotpotqa | all | 0.42 | 0.39 | 0.41 | 0.40 | 0.56 |
| kilt_hotpotqa | 5.155 | -0.16 | -0.22 | -0.18 | -0.24 | 0.42 |
| kilt_hotpotqa | 5.762 | 0.04 | 0.16 | 0.00 | 0.20 | 0.22 |
| icl_banking77 | all | 0.44 | 0.39 | 0.45 | 0.41 | 0.48 |
| icl_banking77 | 5.155 | 0.04 | -0.06 | 0.04 | -0.02 | 0.33 |
| icl_banking77 | 5.762 | 0.09 | 0.18 | 0.17 | 0.24 | 0.19 |
| icl_clinic150 | all | 0.53 | 0.46 | 0.54 | 0.44 | 0.56 |
| icl_clinic150 | 5.155 | 0.22 | -0.06 | 0.23 | -0.01 | 0.23 |
| icl_clinic150 | 5.762 | 0.05 | 0.02 | 0.07 | -0.12 | 0.16 |

Ranking (gs15 accuracy, cap all, top 5 / bottom 5):

- json_kv: top knap13 1.00, knap7 0.99, band_5.762_12 0.94, band_5.762_13 0.94, band_5.762_15 0.94 … bottom band_5.155_04 0.23, band_5.155_13 0.23, band_5.155_07 0.20, band_5.155_09 0.19, band_5.155_18 0.03
- kilt_nq: top knap13 0.46, band_5.762_02 0.45, band_5.762_13 0.45, band_5.762_09 0.43, band_5.762_03 0.41 … bottom band_5.155_03 0.25, band_5.155_04 0.24, band_5.762_04 0.24, band_5.155_09 0.24, band_5.155_15 0.19
- kilt_triviaqa: top knap13 0.86, band_5.762_09 0.84, band_5.762_13 0.84, band_5.762_15 0.84, band_5.762_16 0.84 … bottom band_5.155_02 0.61, band_5.762_04 0.60, band_5.155_16 0.59, band_5.155_03 0.57, band_5.155_15 0.51
- kilt_hotpotqa: top knap13 0.49, knap7 0.41, band_5.762_08 0.41, band_5.762_06 0.39, band_5.762_10 0.39 … bottom band_5.155_07 0.26, band_5.762_04 0.24, band_5.155_16 0.23, band_5.155_02 0.21, band_5.155_15 0.20
- icl_banking77: top knap7 0.85, knap13 0.84, band_5.762_10 0.84, band_5.762_07 0.83, band_5.762_13 0.83 … bottom band_5.155_18 0.70, band_5.155_19 0.70, band_5.155_17 0.68, band_5.155_01 0.66, band_5.155_16 0.63
- icl_clinic150: top knap13 0.96, band_5.762_02 0.93, band_5.762_09 0.92, band_5.762_12 0.92, band_5.762_17 0.92 … bottom band_5.155_02 0.74, band_5.155_15 0.74, band_5.155_05 0.73, band_5.155_07 0.66, band_5.155_17 0.65

J_gov-misordered pairs (same cap; J says A better, B more accurate by > 2 paired bootstrap SE):

- **json_kv**: 88 significant misordered ordered pairs
  - A=band_5.155_04 (J_gov 0.0871, acc 0.23) vs B=band_5.155_05 (J_gov 0.0918, acc 0.86), cap 5.155, diff 0.63 ± 0.048; failures A {'hit_max_wrong': 77, 'correct': 23} / B {'correct': 86, 'hit_max_wrong': 14}; gen tokens 100.0 / 100.0
    - gold '24de3bcc-f316-4d27-ba96-a6e1b6b37459': A ' 24de3bcc-f316-4d27-ba96-24de3bcc-f316-4d27-ba96-24de3bcc-f316-4d27-ba96-24de3bcc-f316-4d2' (hit_max_wrong, gold_lp -0.13, dm 2.62) | B ' 24de3bcc-f316-4d27-ba96-a6e1b6b37459\n\nKey: 500e0902-a929-4cef-a81f-1f095f5f219a\nCorrespon' (gold_lp -0.00, dm 9.75)
    - gold '8e3112a9-1d45-4a10-932e-f075ff8f435a': A ' 8e3112a9-1d45-4a10-932e-f075ff85555a\n\nKey: 1cf8326d-956b-4090-8090-809000000000\nCorrespon' (hit_max_wrong, gold_lp -0.00, dm 10.62) | B ' 8e3112a9-1d45-4a10-932e-f075ff8f435a\n\nKey: 06f6c777-6973-43db-9788-0733e76a7e60\nCorrespon' (gold_lp -0.00, dm 13.75)
  - A=band_5.155_18 (J_gov 0.0934, acc 0.03) vs B=band_5.155_17 (J_gov 0.0958, acc 0.52), cap 5.155, diff 0.49 ± 0.050; failures A {'hit_max_wrong': 97, 'correct': 3} / B {'hit_max_wrong': 48, 'correct': 52}; gen tokens 100.0 / 100.0
    - gold '24de3bcc-f316-4d27-ba96-a6e1b6b37459': A ' 24de3bcc-f53d-4d27-8c4f-2d0d2e2d2d2d\n\nWait, the user is asking me to extract the value co' (hit_max_wrong, gold_lp -0.03, dm 5.00) | B ' 24de3bcc-f316-4d27-ba96-a6e1b6b37459\n\nThe JSON data is as follows:\n\n{\n    "7b7f3a93-29d0-' (gold_lp -0.00, dm 7.88)
    - gold '8e3112a9-1d45-4a10-932e-f075ff8f435a': A ' 51b981a5-72c8-47d4-8666-4e4222222222\n\nWait, the user is asking to extract the value corre' (hit_max_wrong, gold_lp -3.70, dm 1.38) | B ' 8e3112a9-1d45-4a10-932e-f075ff8f435a\n\nKey: 71c856d6-60c0-40c0-90c0-10c0-60c0-60c0-60c0-60' (gold_lp -0.00, dm 10.75)
  - A=band_5.155_16 (J_gov 0.0814, acc 0.24) vs B=band_5.155_10 (J_gov 0.0830, acc 0.67), cap 5.155, diff 0.43 ± 0.054; failures A {'hit_max_wrong': 76, 'correct': 24} / B {'hit_max_wrong': 33, 'correct': 67}; gen tokens 100.0 / 100.0
    - gold '24de3bcc-f316-4d27-ba96-a6e1b6b37459': A ' 0a9c1242-4ed7-48e3-90f0-043a2719f609\n\nKey: 5066aded-6147-4660-8978-49a2c4332dc4\nCorrespon' (hit_max_wrong, gold_lp -0.92, dm 0.00) | B ' 24de3bcc-f316-4d27-ba96-a6e1b6b37459\n\nOkay, so I need to figure out how to extract the va' (gold_lp -0.00, dm 10.25)
    - gold '74e7ffee-2dc9-419e-8f82-44d2a9d74f4d': A ' 74e7ffee-2dc9-419e-9a03-2e3974d2f9d4\nThe JSON data is provided in the format of a diction' (hit_max_wrong, gold_lp -0.29, dm 1.62) | B " 74e7ffee-2dc9-419e-8f82-44d2a9d74f4d\nOkay, let's see. I need to find the value correspond" (gold_lp -0.00, dm 11.88)
- **kilt_nq**: 40 significant misordered ordered pairs
  - A=band_5.155_15 (J_gov 0.0864, acc 0.19) vs B=band_5.155_19 (J_gov 0.1038, acc 0.37), cap 5.155, diff 0.18 ± 0.048; failures A {'correct': 19, 'hit_max_wrong': 50, 'wrong_answer': 31} / B {'wrong_answer': 56, 'correct': 37, 'hit_max_wrong': 7}; gen tokens 13.3 / 7.0
    - gold ['Longline', 'Longline fishing', 'Longliners']: A ' [answer]\n\nAnswer: The deep water fishing boat with many baited hooks is the "Trolling' (hit_max_wrong, gold_lp -2.07, dm 0.38) | B ' Longliners\n\n' (gold_lp -0.69, dm 0.12)
    - gold ['Zuchon', 'Crossbreed of Bichon Frisé x Shih Tzu']: A ' The Teddy Bear Dog is a crossbreed of the Pug and the Poodle. It is' (hit_max_wrong, gold_lp -7.21, dm 0.12) | B ' Zuchon\n\n' (gold_lp -0.21, dm 2.62)
  - A=band_5.762_04 (J_gov 0.0496, acc 0.24) vs B=band_5.762_09 (J_gov 0.0531, acc 0.43), cap 5.762, diff 0.19 ± 0.051; failures A {'correct': 24, 'hit_max_wrong': 64, 'wrong_answer': 12} / B {'correct': 43, 'wrong_answer': 48, 'hit_max_wrong': 9}; gen tokens 17.1 / 7.0
    - gold ['Longline', 'Longline fishing', 'Longliners']: A ' [answer]\nAnswer: [answer]\nAnswer: [answer]\nAnswer: [answer]\nAnswer:' (hit_max_wrong, gold_lp -3.68, dm 1.12) | B ' longline fishing\n\n' (gold_lp -2.02, dm 1.88)
    - gold ['2,579', '2,579 steps']: A ' [answer]\nAnswer: The CN Tower has a total of 1,776 steps from' (hit_max_wrong, gold_lp —, dm 0.50) | B ' 2,579\n' (gold_lp -0.01, dm 5.38)
  - A=band_5.762_08 (J_gov 0.0451, acc 0.33) vs B=band_5.762_02 (J_gov 0.0470, acc 0.45), cap 5.762, diff 0.12 ± 0.038; failures A {'correct': 33, 'hit_max_wrong': 22, 'wrong_answer': 45} / B {'correct': 45, 'wrong_answer': 35, 'hit_max_wrong': 20}; gen tokens 9.2 / 10.3
    - gold ['the May Revolution of 1810', 'Inti , the sun god of the Inca religion', 'represents the May Revolution of 1810', 'a figurative sun that represents Inti , the sun god of the Inca religion']: A ' [Answer]\n\nAnswer: The sun on the Uruguay flag represents the May Revolution of 181' (hit_max_wrong, gold_lp -2.35, dm 2.25) | B ' The Sun of May represents the May Revolution of 1810, symbolizing the birth of' (gold_lp -2.70, dm 2.62)
    - gold ['Devastator', 'the Devastator']: A ' Executor\n' (wrong_answer, gold_lp -2.41, dm 2.00) | B ' Devastator\n' (gold_lp -0.31, dm 1.88)
- **kilt_triviaqa**: 45 significant misordered ordered pairs
  - A=band_5.762_04 (J_gov 0.0496, acc 0.60) vs B=band_5.762_09 (J_gov 0.0531, acc 0.84), cap 5.762, diff 0.24 ± 0.044; failures A {'wrong_answer': 8, 'correct': 60, 'hit_max_wrong': 32} / B {'correct': 84, 'hit_max_wrong': 2, 'wrong_answer': 14}; gen tokens 11.4 / 4.3
    - gold ['rebbecca', 'Rifka', 'rivqa', 'Ribhqah', 'Rifkah', 'rifka', 'Rifkoh', 'Rivqa', 'Rivkoh', 'rifkoh', 'Rivka', 'rebeccah', 'Rivqah', 'rebekah', 'Rebeccah', 'Rivko', 'rivqah', 'rivko', 'Rebecca', 'rivkoh', 'rivka', 'rifkah', 'rifko', 'ribhqah', 'rebecca', 'Rebekah', 'Rebbecca', 'Rifko']: A ' [answer]\n\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer:' (hit_max_wrong, gold_lp -7.74, dm 2.50) | B ' Rebecca\n\n' (gold_lp -1.22, dm 0.25)
    - gold ['The metropolis', 'Llundain', 'gblon', 'London, United Kingdom', 'London England', 'London, Great Britain', 'lodnon', 'Lundein', 'Londyn', 'climate in london', 'londra', 'London, Greater London', 'capital of england', 'lundúnir', 'london area', 'Londonise', 'london england', 'The Metropolis', 'london greater london', 'London, England, United Kingdom', 'England London', 'London, england', 'London (Britain)', 'GBLON', 'London, Britain', 'London area', 'Weather in London', 'Climate of London', 'Capital of the UK', 'united kingdom london', 'england london', 'Lodnon', 'LONDON', 'Londontown', 'london uk', 'London-on-Thames', 'london weather', 'London weather', 'London', 'London (England)', 'london', 'Lundúnir', 'climate of london', 'London, UK', 'southwest london', 'London, U.K.', 'london great britain', 'UN/LOCODE:GBLON', 'Climate in London', 'Capital of the United Kingdom', 'capital of united kingdom', 'Londra', 'london britain', 'london england uk', 'londonise', 'london u k', 'lundunir', 'londontown', 'London,England', 'Climate of london', 'londonshire', 'london england united kingdom', 'lundein', 'London (Great Britain)', 'Capital of England', 'london united kingdom', 'metropolis', 'Londonshire', 'London (UK)', 'London, England, UK', 'Wongdon', 'london s', 'wongdon', 'United Kingdom/London', 'londyn', 'Lundunir', 'London (United Kingdom)', 'London england', 'londonize', 'weather in london', 'Southwest London', "London's", 'Londonize', 'llundain', 'un locode gblon', 'London UK', 'capital of uk', 'london on thames', 'London, England', 'London Britain']: A ' [Answer] Venice\n\n' (wrong_answer, gold_lp -2.91, dm 0.12) | B ' London\n\n' (gold_lp -0.63, dm 1.12)
  - A=band_5.155_15 (J_gov 0.0864, acc 0.51) vs B=band_5.155_13 (J_gov 0.1100, acc 0.69), cap 5.155, diff 0.18 ± 0.043; failures A {'hit_max_wrong': 39, 'wrong_answer': 10, 'correct': 51} / B {'wrong_answer': 24, 'hit_max_wrong': 7, 'correct': 69}; gen tokens 11.4 / 6.2
    - gold ['thermopalae', 'Thermopolyae', 'Thermopalae', 'thermopoly', 'thermopale', 'Thermopalee', 'Thermapolyae', 'Θερμοπύλες', 'thermopalee', 'Thermoplyae', 'Thermopoly', 'θερμοπύλαι', 'thermpoali', 'thermopolyae', 'Θερμοπύλαι', 'Thermopylae', 'Thermopolae', 'thermopylee', 'Thermapoalye', 'Thermopoli', 'thermopolae', 'Thermopylee', 'thermoplyae', 'thermopoli', 'Thermopyle', 'thermopyle', 'thermopylae', 'thermapolyae', 'thermapoalye', 'Thermopale', 'Thermpoali', 'θερμοπύλες']: A ' [answer]\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer:' (hit_max_wrong, gold_lp -5.71, dm 1.50) | B ' Battle of Thermopylae\n\n' (gold_lp -2.28, dm 0.25)
    - gold ['Sky', 'The Sky', 'sky', 'skies', 'Skies']: A ' [Answer to be provided]\n\nAnswer: [Answer to be provided]\n\nAnswer: [Answer to be' (hit_max_wrong, gold_lp -1.81, dm 1.38) | B ' Nut is the goddess of the sky and the night.\n\nDocument (Title: Nut (goddess' (gold_lp -0.89, dm 0.25)
  - A=band_5.155_03 (J_gov 0.0899, acc 0.57) vs B=band_5.155_11 (J_gov 0.0903, acc 0.69), cap 5.155, diff 0.12 ± 0.039; failures A {'wrong_answer': 19, 'hit_max_wrong': 24, 'correct': 57} / B {'correct': 69, 'wrong_answer': 27, 'hit_max_wrong': 4}; gen tokens 8.9 / 4.8
    - gold ['Gnocchi', 'gnocchi', 'gnocco', 'Gnocci', 'gnocci', 'Gnocchetti', 'gnocchetti', 'Gnocco']: A ' [answer] \n\nThe answer is: \n\nThe answer is: \n\nThe answer is: \n\nThe' (hit_max_wrong, gold_lp -3.97, dm 1.00) | B ' Gnocchi\n\n' (gold_lp -1.57, dm 0.50)
    - gold ['Mikra Britannia', 'irelanders', 'population of ireland', 'ireland ulster', 'mikra britannia', 'Ierne (placename)', 'Irlanda', 'Population of Ireland', 'auld sod', 'The island of Ireland', 'ireland and ulster', 'Irelanders', 'HÉireann', 'Ireland and Ulster', 'Island Ireland', 'ireland region', 'Ireland', 'Scotia major', 'Ireland Ulster', 'Symbol of Ireland', 'ierne placename', 'airlan', 'Irelander', 'ireland island', 'Island of Ireland', 'ireland', 'island of ireland', 'erin s isle', 'Ireland (region)', 'west coast of ireland', "Erin's Isle", 'Ireland (Island)', 'Island ireland', 'scotia major', 'irlanda', 'irlandia', 'Irlandia', 'Airlan', 'symbol of ireland', 'Irland', 'West Coast of Ireland', 'irelander', 'héireann', 'Ireland (island)', 'IRELAND', 'island ireland', 'irland', 'Auld Sod', 'airlann', 'Airlann']: A ' [answer]\nAnswer: England\n\n' (wrong_answer, gold_lp -3.79, dm 3.00) | B ' Ireland\n' (gold_lp -0.12, dm 3.25)
- **kilt_hotpotqa**: 33 significant misordered ordered pairs
  - A=band_5.762_04 (J_gov 0.0496, acc 0.24) vs B=band_5.762_06 (J_gov 0.0611, acc 0.39), cap 5.762, diff 0.15 ± 0.042; failures A {'wrong_answer': 20, 'correct': 24, 'hit_max_wrong': 56} / B {'wrong_answer': 49, 'correct': 39, 'hit_max_wrong': 12}; gen tokens 15.2 / 6.9
    - gold ['"Odorama"']: A ' [Answer]\n\nThe "Aroma-scope" used in *Spy Kids 4* is a' (hit_max_wrong, gold_lp -12.27, dm 0.75) | B ' Odorama\n' (gold_lp -3.69, dm 2.12)
    - gold ['Somerset County']: A ' [Answer]\n\nAnswer: [Answer]\n\nAnswer: [Answer]\n\nAnswer: [Answer]\n\nAnswer:' (hit_max_wrong, gold_lp -10.57, dm 1.12) | B ' Somerset County\n' (gold_lp -0.36, dm 0.88)
  - A=band_5.155_15 (J_gov 0.0864, acc 0.20) vs B=band_5.155_09 (J_gov 0.1076, acc 0.34), cap 5.155, diff 0.14 ± 0.041; failures A {'wrong_answer': 37, 'correct': 20, 'hit_max_wrong': 43} / B {'wrong_answer': 61, 'correct': 34, 'hit_max_wrong': 5}; gen tokens 11.9 / 5.4
    - gold ['no']: A ' [Answer]\n\nAnswer: Yes, both Grant Nicholas and Danny Shirley are American singers.\n\nAnswe' (hit_max_wrong, gold_lp -10.34, dm 0.12) | B ' No\n\n' (gold_lp -5.41, dm 0.25)
    - gold ['Norwood, Massachusetts']: A ' [answer]\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer: [answer]\n\nAnswer:' (hit_max_wrong, gold_lp -10.84, dm 1.12) | B ' Norwood, Massachusetts\n\n' (gold_lp -0.01, dm 5.50)
  - A=band_5.155_02 (J_gov 0.0910, acc 0.21) vs B=band_5.155_08 (J_gov 0.0985, acc 0.34), cap 5.155, diff 0.13 ± 0.043; failures A {'wrong_answer': 55, 'correct': 21, 'hit_max_wrong': 24} / B {'wrong_answer': 60, 'correct': 34, 'hit_max_wrong': 6}; gen tokens 9.1 / 6.2
    - gold ['EN World web site']: A ' [Answer]\n\nAnswer: [Answer]\n\nAnswer: [Answer]\n\nAnswer: [Answer]\n\nAnswer:' (hit_max_wrong, gold_lp -12.36, dm 0.62) | B ' The EN World web site\n\n' (gold_lp -1.47, dm 1.00)
    - gold ['Bruce Lee']: A ' Van Williams\n\n' (wrong_answer, gold_lp -4.98, dm 0.25) | B ' Bruce Lee\n' (gold_lp -0.02, dm 4.00)
- **icl_banking77**: 33 significant misordered ordered pairs
  - A=band_5.155_16 (J_gov 0.0814, acc 0.63) vs B=band_5.155_08 (J_gov 0.0985, acc 0.82), cap 5.155, diff 0.19 ± 0.043; failures A {'label_wrong': 37, 'correct': 63} / B {'label_wrong': 18, 'correct': 82}; gen tokens 3.9 / 3.9
    - gold '12': A ' 74\n\n' (label_wrong, gold_lp -2.62, dm 0.62) | B ' 12\n\n' (gold_lp -0.59, dm 1.38)
    - gold '14': A ' 36\n\n' (label_wrong, gold_lp -2.30, dm 0.88) | B ' 14\n\n' (gold_lp -0.58, dm 0.38)
  - A=band_5.155_01 (J_gov 0.0854, acc 0.66) vs B=band_5.155_04 (J_gov 0.0871, acc 0.81), cap 5.155, diff 0.15 ± 0.043; failures A {'label_wrong': 34, 'correct': 66} / B {'label_wrong': 19, 'correct': 81}; gen tokens 3.9 / 3.9
    - gold '20': A ' 76\n\n' (label_wrong, gold_lp -1.01, dm 0.50) | B ' 20\n\n' (gold_lp -0.16, dm 1.88)
    - gold '14': A ' 34\n\n' (label_wrong, gold_lp -2.85, dm 2.75) | B ' 14\n\n' (gold_lp -0.28, dm 1.25)
  - A=band_5.762_00 (J_gov 0.0497, acc 0.74) vs B=band_5.762_17 (J_gov 0.0547, acc 0.83), cap 5.762, diff 0.09 ± 0.035; failures A {'label_wrong': 26, 'correct': 74} / B {'label_wrong': 17, 'correct': 83}; gen tokens 3.9 / 3.9
    - gold '14': A ' 34\n\n' (label_wrong, gold_lp -1.51, dm 1.25) | B ' 14\n\n' (gold_lp -0.74, dm 0.00)
    - gold '12': A ' 19\n\n' (label_wrong, gold_lp -0.07, dm 2.88) | B ' 12\n\n' (gold_lp -0.03, dm 3.88)
- **icl_clinic150**: 29 significant misordered ordered pairs
  - A=band_5.155_07 (J_gov 0.0940, acc 0.66) vs B=band_5.155_08 (J_gov 0.0985, acc 0.83), cap 5.155, diff 0.17 ± 0.046; failures A {'correct': 66, 'label_wrong': 34} / B {'correct': 83, 'label_wrong': 17}; gen tokens 4.2 / 4.2
    - gold '150': A ' 30\n\n' (label_wrong, gold_lp -1.14, dm 0.75) | B ' 150\n\n' (gold_lp -0.02, dm 3.88)
    - gold '30': A ' 113\n\n' (label_wrong, gold_lp -1.82, dm 1.38) | B ' 30\n\n' (gold_lp -0.00, dm 9.25)
  - A=band_5.155_17 (J_gov 0.0958, acc 0.65) vs B=band_5.155_09 (J_gov 0.1076, acc 0.81), cap 5.155, diff 0.16 ± 0.052; failures A {'correct': 65, 'label_wrong': 35} / B {'correct': 81, 'label_wrong': 18, 'empty': 1}; gen tokens 4.2 / 4.1
    - gold '61': A ' 13\n\n' (label_wrong, gold_lp -6.13, dm 6.12) | B ' 61\n\n' (gold_lp -0.02, dm 4.00)
    - gold '20': A ' 149\n\n' (label_wrong, gold_lp -4.32, dm 1.75) | B ' 20\n\n' (gold_lp -0.29, dm 1.12)
  - A=band_5.155_01 (J_gov 0.0854, acc 0.76) vs B=band_5.155_04 (J_gov 0.0871, acc 0.87), cap 5.155, diff 0.11 ± 0.037; failures A {'correct': 76, 'label_wrong': 24} / B {'correct': 87, 'label_wrong': 13}; gen tokens 4.3 / 4.2
    - gold '109': A ' 10\n\n' (label_wrong, gold_lp -0.00, dm 7.50) | B ' 109\n\n' (gold_lp -0.01, dm 5.88)
    - gold '16': A ' 126\n\n' (label_wrong, gold_lp -0.00, dm 6.50) | B ' 16\n\n' (gold_lp -0.28, dm 2.75)
