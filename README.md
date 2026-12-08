# Arabic Mini-GPT: a small language model trained from scratch

A decoder-only Transformer (GPT-style) language model for **Modern Standard Arabic**, built and trained from random initialization with PyTorch. The tokenizer (byte-level BPE) is also written from scratch. No pretrained model and no external LLM API is used.

> University project: Master ISI 2026/2027, *Technologie émergente en système d'information*, TP n°10
> Authors: _<name 1>_, _<name 2>_

---

## Contents

1. [Project overview](#project-overview)
2. [Pipeline](#pipeline)
3. [Corpus](#corpus)
4. [Preprocessing and normalization](#preprocessing-and-normalization)
5. [Tokenizer (BPE from scratch)](#tokenizer-bpe-from-scratch)
6. [Model architecture](#model-architecture)
7. [Training](#training)
8. [Text generation](#text-generation)
9. [Streamlit interface](#streamlit-interface)
10. [Results](#results)
11. [Repository structure](#repository-structure)
12. [How to run](#how-to-run)
13. [Limitations](#limitations)
14. [References](#references)

---

## Project overview

The goal is to understand and build every stage of a small LLM:

| Stage | What was done |
|---|---|
| Domain | Arabic language (Arabic Wikipedia) |
| Corpus | About 30 MB of plain text collected with the Wikipedia API |
| Preprocessing | Arabic-specific normalization, deduplication, train/validation split |
| Tokenizer | Byte-level BPE trained from scratch, vocabulary of 8,000 tokens |
| Model | GPT-style decoder-only Transformer, trained from random initialization |
| Loss | Cross-entropy on next-token prediction |
| Interface | Streamlit chat app |

The model is **not** a chatbot. It continues a text prompt in the style of its training data (Arabic Wikipedia).

## Pipeline

```
Wikipedia API  ->  corpuse_ar.txt (raw)
                        |  normalize_ar + deduplicate
                        v
                  corpus_clean.txt
                        |  train BPE merges (8 MB sample)
                        v
                   merges.json
                        |  encode every article + <|endoftext|>
                        v
              train.npy / val.npy  (token ids)
                        |  train GPT (PyTorch)
                        v
                    gpt_ar.pt   ->   generate()   ->   Streamlit app
```

## Corpus

- **Source:** Arabic Wikipedia, collected through the public MediaWiki API (`ar.wikipedia.org/w/api.php`) with Python's `urllib`. Random main-namespace articles are requested as plain text.
- **Filtering:** articles under 500 characters are skipped, and section headings (`== ... ==`) are removed.
- **Size:** about 30 MB of text (16.8 million characters).
- **After cleaning:** 5,909 articles, no duplicates, median article length of 1,432 characters.
- **Composition:** about 75.7% Arabic letters, 2.2% Latin letters, 2.4% digits. Characters from other scripts make up about 0.1% and are left in.

Wikipedia text is available under the CC BY-SA license.

## Preprocessing and normalization

`normalize_ar()` is applied to the corpus and, later, to every user prompt, so the model sees the same kind of text at inference as in training:

- Unicode NFKC normalization (for example presentation forms like `ﻻ` become `لا`)
- Removal of invisible characters and URLs
- Removal of diacritics (tashkeel) and Quranic marks, and of tatweel (`ـ`)
- Alef unification: `أ إ آ ٱ` become `ا`
- Persian letters mapped to Arabic ones; Arabic-Indic and Persian digits mapped to `0-9`
- Whitespace collapsed to single spaces

Lines shorter than 100 characters and duplicate lines are dropped.

**Consequence:** the model writes Arabic without hamza distinctions or diacritics (for example `اهلا`, not `أهلاً`). This is intentional and keeps the vocabulary small.

Split: the **last 10% of the articles** form the validation set (5,319 train articles, 590 validation articles), so validation text is never seen in training.

## Tokenizer (BPE from scratch)

A byte-level BPE tokenizer in the style of GPT-2, written without any tokenization library.

- **Base vocabulary:** the 256 byte values, so there is never an unknown token.
- **Pre-tokenization:** a GPT-2-style regex (with the `regex` module) splits the text into words, numbers and punctuation. The space stays attached to the front of the following word. Merges never cross these piece boundaries.
- **Training:** merges are learned on the first 8 million characters of the cleaned corpus. Distinct pieces are counted once and weighted by frequency, which makes training fast.
- **Vocabulary size:** 256 bytes + 7,744 merges = **8,000 tokens**, plus one special token `<|endoftext|>` (id 8000), so the model uses `vocab_size = 8001`.
- **Encoding:** normalization, regex split, then merges applied in the order they were learned (with a cache for repeated pieces).
- **Decoding:** token ids to bytes to UTF-8 text with `errors="replace"`.

### Tokenizer measurements

| Measure | Value |
|---|---|
| Merges | 7,744 |
| Compression on training sample | 6.07 bytes per token |
| Compression on unseen text | 5.91 bytes per token |
| Whole corpus | 6.02 bytes (3.40 characters) per token |
| Train tokens | 4,437,185 |
| Validation tokens | 499,024 |
| Round trip `decode(encode(text)) == text` | passes (on held-out text and full articles) |

## Model architecture

A decoder-only Transformer implemented in PyTorch (following Karpathy's *Let's build GPT*), with:

- token embeddings and learned positional embeddings
- causal multi-head self-attention
- Transformer blocks (attention, feed-forward, residual connections, LayerNorm)
- a final linear layer predicting the next token

Configuration (update this table if you change it):

| Parameter | Value |
|---|---|
| Layers (`n_layer`) | 4 |
| Attention heads (`n_head`) | 4 |
| Embedding dimension (`n_embd`) | 256 |
| Context length (`block_size`) | 256 |
| Vocabulary size | 8,001 |
| Dropout | 0.2 |

## Training

- Parameters are randomly initialized (no pretrained weights).
- Objective: next-token prediction with cross-entropy loss.
- Optimizer: AdamW, learning rate 3e-4.
- Batches: random windows of `block_size` tokens from `train.npy`, targets shifted by one token.
- Train and validation loss are logged every 250 iterations, and the checkpoint with the **best validation loss** is saved to `gpt_ar.pt`.
- Hardware: NVIDIA GTX 1650 (4 GB) in fp32.

Training hyperparameters used: _batch size ..., iterations ..., training time ..._ (fill in).

## Text generation

`generate()` samples one token at a time from the model, with **temperature** and **top-k** sampling, and stops at the `<|endoftext|>` token or after a maximum number of new tokens.

```python
ids = torch.tensor([encode("مدينة وهران هي")], device=device)
print(decode(generate(model, ids, max_new_tokens=100, temperature=0.8, top_k=50)[0].tolist()))
```

Prompts that start a Wikipedia-style sentence work best.

## Streamlit interface

`app.py` provides a simple chat page where the user can:

- type a prompt
- send it to the model
- read the generated text
- see the history of previous interactions (kept in `st.session_state`)

The model and tokenizer are loaded once with `@st.cache_resource`.

## Results

> Fill in after training. Do not compare these numbers with other models: the vocabulary and data are different.

| Metric | Value |
|---|---|
| Initial loss (untrained, about ln 8001) | _..._ |
| Bigram baseline, validation loss | _..._ |
| Final model, best validation loss | _..._ |
| Perplexity (exp of validation loss) | _..._ |

**Loss curves:** _insert train/validation plot here._

**Sample generations:**

| Prompt | Output | Comment |
|---|---|---|
| _..._ | _..._ | _..._ |

## Repository structure

```
.
├── README.md
├── toknization.ipynb     # corpus download, normalization, BPE training, encode/decode
├── merges.json           # learned BPE merges (id, id -> new id)
├── corpus_clean.txt      # cleaned corpus (not tracked, see below)
├── corpuse_ar.txt        # raw corpus (not tracked)
├── tokenizer.py          # (planned) normalize_ar, encode, decode, loaded by training and app
├── train.ipynb           # (planned) GPT model, training loop, evaluation
├── app.py                # (planned) Streamlit interface
├── gpt_ar.pt             # (planned) trained weights
├── train.npy, val.npy    # (planned) encoded token ids
└── note.txt
```

Large files (`corpus*.txt`, `*.npy`, `*.pt`) are best kept out of git. They can be regenerated with the notebook.

## How to run

```bash
pip install torch numpy regex streamlit
```

1. **Build the corpus and tokenizer:** run `toknization.ipynb` from top to bottom. This downloads the corpus (if needed), cleans it, trains the BPE merges, and writes `merges.json`.
2. **Encode the data:** run the encoding cell to produce `train.npy` and `val.npy`.
3. **Train the model:** run `train.ipynb` (a GPU is recommended; Google Colab also works).
4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```

Check that PyTorch sees your GPU with `torch.cuda.is_available()`.

## Limitations

- **Small model, small data:** about 4.9 million training tokens and a few million parameters. Expect Arabic-looking text with plausible words and phrases, but weak long-range coherence.
- **No factual reliability:** names, dates and numbers in the output are often invented.
- **Not an assistant:** it continues text, it does not answer questions.
- **Normalization:** output has no hamza variants or diacritics.
- **Overfitting:** the model sees the data many times, so validation loss stops improving before training loss does. The best-validation checkpoint is the one kept.
- **Corpus bias:** random Wikipedia articles cover many topics, which is harder for a small model than a narrow domain.

## References

- A. Vaswani et al., *Attention Is All You Need*, 2017.
- A. Karpathy, *Let's build GPT: from scratch, in code, spelled out* and *Let's build the GPT Tokenizer* (YouTube); repositories `nanoGPT`, `minbpe`.
- S. Raschka, *Build a Large Language Model (From Scratch)*, Manning.
- Arabic Wikipedia, via the MediaWiki API.
