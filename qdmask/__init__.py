"""qdmask: choose which tokens enter the SFT loss by their question dependence (QD).

Modules:
- data        load data, split, chat template, tokenisation (shared by scoring, training and evaluation)
- masks       copied words, the answer tail, top-k / random token selection (numpy only)
- conditions  the experimental conditions
- losses      log-probabilities, entropy and loss at response positions (torch)
- modeling    load the model, add LoRA, check the Gated DeltaNet fast path (torch + transformers)
- scores      read and write the token-score file
- merge       merge LoRA into the original weight files so vLLM can load them
- answer      answer extraction and grading for GSM8K / MATH
- errors      split wrong answers into set-up errors and arithmetic errors
- stats       McNemar test, pass@k
"""
