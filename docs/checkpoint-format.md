# Checkpoint format

The engine accepts a specific little-endian binary format: the legacy (v0) float32 export layout used by [llama2.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/export.py). It is not a general model-format converter. Use appropriately licensed weights and a matching tokenizer.

## Header

The first 28 bytes contain seven signed 32-bit integers, in this order:

| Field | Meaning |
|---|---|
| `dim` | Model/embedding dimension |
| `hidden_dim` | Feed-forward hidden dimension |
| `n_layers` | Number of Transformer layers |
| `n_heads` | Query attention heads |
| `n_kv_heads` | Key/value attention heads |
| `vocab_size` | Absolute value is vocabulary size; positive selects tied output weights, negative selects a separate classifier |
| `seq_len` | KV-cache context capacity |

Dimensions must be positive, `abs(vocab_size) >= 3`, `dim` must be divisible by `n_heads`, `n_heads` must be divisible by `n_kv_heads`, and the per-head dimension must be even for interleaved RoPE. Define:

- `d = dim`, `h = hidden_dim`
- `head_dim = d / n_heads`
- `kv_dim = head_dim * n_kv_heads`
- `v = abs(vocab_size)`, `L = n_layers`

Grouped-query attention uses contiguous groups of query heads sharing a key/value head; ordinary multi-head attention is the case `n_heads == n_kv_heads`.

## Payload

All values are finite IEEE-754 binary32, encoded little-endian. Matrices in the file are output-major. Each block below that is repeated per layer is stored for *all* layers before the following block (not one complete layer at a time).

| Block | Values / shape |
|---|---|
| Token embeddings | `v × d` |
| Attention RMSNorm | `L × d` |
| Query projection | `L × d × d` |
| Key projection | `L × kv_dim × d` |
| Value projection | `L × kv_dim × d` |
| Output projection | `L × d × d` |
| Feed-forward RMSNorm | `L × d` |
| Gate projection | `L × h × d` |
| Down projection | `L × d × h` |
| Up projection | `L × h × d` |
| Final RMSNorm | `d` |
| Legacy RoPE cosine/sine arrays | Optional for tied classifiers: two arrays, each `seq_len × head_dim / 2` values |
| Separate classifier | Only for untied classifiers: `v × d`, following both RoPE arrays |

The full legacy layout includes both RoPE arrays. For positive vocabulary sizes only, the engine also accepts the original mini-engine compact variant that ends after final RMSNorm. With a negative vocabulary size, both arrays and the separate classifier are required. Ordinary standard RoPE with base 10,000 is recomputed in the engine; the old table bytes are validated and skipped, not used as a custom positional encoding.

The loader verifies exact file size, dimension arithmetic, finite values, and an estimated allocation budget. The default model budget is 1 GiB, including weights, KV caches, layer/cache records and transpose scratch. Projection matrices are transposed as they are read, with at most 64 KiB of temporary float storage (less for smaller matrices); the loader does not keep a second full-size copy of a large projection. This is **not** a process-wide memory cap; reloading can retain the prior model until success, and inference working memory is separate. A failed load leaves the previous model unchanged.

There is no magic/version tag in legacy v0 itself. This check does not prove that a structurally valid file is an authentic or correctly trained model.

## Tokenizer format

The matching legacy `tokenizer.bin` uses a little-endian 32-bit maximum token piece byte length, followed by exactly the number of vocabulary records specified by the checkpoint. The vocabulary count is not encoded separately in this file. Each record contains a finite binary32 score, a nonzero 32-bit piece byte length, and that many raw bytes.

The loader rejects trailing/truncated records, duplicate pieces and duplicate explicit byte fallback entries. It accepts 3–262,144 vocabulary entries, a file of at most 64 MiB, and pieces up to the stated maximum (bounded at 1 MiB). Encoding input is also bounded at 1 MiB.

Ordinary input is matched by UTF-8 code point where present; otherwise the corresponding explicit `<0xHH>` byte fallback pieces are required. Malformed UTF-8 is consumed one byte at a time; byte round-tripping requires a representable ordinary piece or the needed valid fallback entries, and missing fallback pieces are errors. Score-ranked adjacent BPE merges use a deterministic leftmost tie break; byte fallback pieces are atomic, not literal text to merge. Encoding itself does not insert BOS/EOS; IDs 0, 1 and 2 are not ordinary encoding candidates. The optional legacy dummy space prefix requires an ordinary space piece, and decoding immediately after BOS can remove one leading ASCII space from an ordinary piece. Custom CLI BOS/EOS IDs affect generation control, not the tokenizer's reserved IDs or its fixed suppression of IDs 1 and 2 during decoding.

This is not a complete SentencePiece pipeline. It does not read `tokenizer.json`, implement arbitrary text normalization/chat templates, or promise exact tokenization equivalence for every external model. Exact duplicate pieces and multiple representations of the same fallback byte are rejected. The decoder returns raw bytes, which can include invalid UTF-8, control bytes, and NUL; choose an appropriate output consumer. Transport/display behavior is platform dependent unless independently exercised.

## Scope

The format is designed for standard, small legacy/v0 float32 checkpoints. Native regression fixtures use synthetic data and check the supported layout and computations; they do not establish support for every pretrained model. In particular, the engine does not load GGUF, safetensors, PyTorch/Hugging Face weights, LoRA adapters, modern quantized checkpoint versions, or alternative RoPE configurations. The original repository's separate adaptation experiment is not a checkpoint format supported by this engine.

See the [llama2.c reference loader](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c) for the upstream legacy format context. This document describes the mini-engine's own supported subset, not affiliation with or full equivalence to that project.
