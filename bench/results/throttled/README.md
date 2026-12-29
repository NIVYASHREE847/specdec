Not valid for speed claims. In this Kaggle session the T4 cut its clock to about 390 MHz while plain vLLM ran
(throttle reason 0x4, power cap) and ran at about 1,275 MHz for our tree engine. Plain vLLM reached 19.7 tok/s here,
but 35.5 tok/s in `vllm_3b.csv`. The race was repeated with plain vLLM before and after the tree engine.
