GPT-2's byte-level BPE files (`vocab.json`, `merges.txt`), copied from the Hugging Face `gpt2` repository
(OpenAI, MIT license). `depthlab prepare --tokenizer gpt2 --vocab-size N` keeps the 256 byte symbols and the first
N - 257 merges, and puts `<|endoftext|>` at id N - 1 (`depthlab/data.py`, `gpt2_truncated_tokenizer`).
