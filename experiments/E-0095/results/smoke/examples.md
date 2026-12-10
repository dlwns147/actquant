# E-0095 examples (think, ours capped / awqonly finished; first 5 per model by idx; last 400 characters of the generation)


## qwen35_4b

- idx 51 ours (capped): ftype cap_open_think, tokens 1243, correct False, margin median 11.12, entropy mean 0.202, loop False
  ...'4 feet.\n    $$2 \\times 4 = 8 \\text{ square feet}$$\n\n4.  **Calculate the total amount of fabric used:**\n    Add the area of the living room rectangle and the bedroom rectangle.\n    $$24 + 8 = 32 \\text{ square feet}$$\n\n5.  **Calculate the remaining fabric:**\n    Subtract the used fabric from the original bolt.\n    $$192 - 32 = 160 \\text{ square feet}$$\n\n\\boxed{160}<|im_end|>'
- idx 51 awqonly (finished): ftype correct, tokens 1243, correct True, margin median 11.12, entropy mean 0.202, loop False
  ...'4 feet.\n    $$2 \\times 4 = 8 \\text{ square feet}$$\n\n4.  **Calculate the total amount of fabric used:**\n    Add the area of the living room rectangle and the bedroom rectangle.\n    $$24 + 8 = 32 \\text{ square feet}$$\n\n5.  **Calculate the remaining fabric:**\n    Subtract the used fabric from the original bolt.\n    $$192 - 32 = 160 \\text{ square feet}$$\n\n\\boxed{160}<|im_end|>'

## qwen35_2b

(no item where ours capped and awqonly finished)

## qwen3_4b

(no item where ours capped and awqonly finished)

## qwen3_1.7b

(no item where ours capped and awqonly finished)
