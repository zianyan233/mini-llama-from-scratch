# mini-llama-from-scratch

A lightweight, portable C++20 CPU inference engine with a standalone CLI and an embeddable static library for legacy LLaMA-style FP32 checkpoints. It implements decoder-only Transformer inference, grouped-query attention, KV caching and binary BPE tokenization without a third-party inference runtime.

## Build

Requirements: a C++20 compiler, CMake 3.20 or newer, and Python 3.10 or newer for the synthetic fixture generator and CLI tests. Set `-DBUILD_TESTING=OFF` for a runtime-only build. The inference runtime itself does not require Python.

A code-only checkout is sufficient. Avoid downloading any historical model assets:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse \
  https://github.com/zianyan233/mini-llama-from-scratch.git
cd mini-llama-from-scratch
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set include src tests docs cmake benchmarks
```

From the project root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

On Windows with the Visual Studio 2022 C++ tools, the equivalent PowerShell
commands are:

```powershell
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build build-win --config Release --parallel 2
ctest --test-dir build-win -C Release --output-on-failure --no-tests=error
```

The Windows generator places the executable under `build-win/Release`. See
[building and embedding](docs/portability.md) for the installed CLI and CMake
consumer checks.

The commands above use a single-configuration generator, as commonly used on Linux and macOS. Local Linux x86-64 validation of this revision (GCC 14.2.0, CMake 3.31.10, Python 3.12.16) passed **7/7 Release CTest targets**, the installed CLI regression, an independent installed-library CMake consumer, and smoke runs of all four benchmark executables. Debug AddressSanitizer/UndefinedBehaviorSanitizer tests also passed 7/7 with leak detection disabled due to the sandbox's LeakSanitizer restriction; leak checking is not verified.

The previous published revision `0c49b7f` passed [Linux x86-64 Debug/Release CI](https://github.com/zianyan233/mini-llama-from-scratch/actions/runs/52286277598). The expanded workflow is configured for Linux, macOS and Windows on x86-64 and ARM64; actual results on each platform are required before claiming support. See [building and embedding](docs/portability.md) for native compiler requirements, Windows multi-configuration generator instructions and the installed CMake consumer test.

To install the CLI and static library to a local prefix:

```sh
prefix="$(mktemp -d)"
cmake --install build --config Release --prefix "$prefix"
"$prefix/bin/mini_llama" --version
```

On Windows PowerShell, install the Visual Studio Release build into a temporary
prefix and run the installed CLI with:

```powershell
$prefix = Join-Path $env:TEMP "mini-llama-install"
cmake --install build-win --config Release --prefix $prefix
& (Join-Path $prefix "bin\mini_llama.exe") --version
```

## Run a tiny synthetic model

No trained model or personal dataset is needed. Generate two deterministic fixtures:

```sh
work="$(mktemp -d)"
python3 tests/toy_fixture.py "$work/tied"
python3 tests/toy_fixture.py "$work/untied" --untied

./build/mini_llama \
  --model "$work/tied/toy-model.bin" \
  --tokenizer "$work/tied/toy-tokenizer.bin" \
  --prompt A --no-bos --no-eos --max-tokens 3
printf '\n'

./build/mini_llama \
  --model "$work/untied/toy-model.bin" \
  --tokenizer "$work/untied/toy-tokenizer.bin" \
  --prompt A --no-bos --no-eos --max-tokens 3
printf '\n'
```

The same synthetic runs in Windows PowerShell use a temporary directory and
the Visual Studio Release executable:

```powershell
$work = Join-Path $env:TEMP ("mini-llama-toy-" + [guid]::NewGuid().ToString("N"))
$exe = Join-Path $PWD "build-win\Release\mini_llama.exe"
python tests\toy_fixture.py (Join-Path $work "tied")
python tests\toy_fixture.py (Join-Path $work "untied") --untied

& $exe --model (Join-Path $work "tied\toy-model.bin") `
  --tokenizer (Join-Path $work "tied\toy-tokenizer.bin") `
  --prompt A --no-bos --no-eos --max-tokens 3
& $exe --model (Join-Path $work "untied\toy-model.bin") `
  --tokenizer (Join-Path $work "untied\toy-tokenizer.bin") `
  --prompt A --no-bos --no-eos --max-tokens 3
```

Expected generated text on stdout: `AAA` and `BBB` respectively. These toy fixtures have known output by construction and are **not useful language models**. Both expectations were exercised by the local Linux CLI regression test. Diagnostics/statistics are written to stderr. The CLI does not echo the supplied prompt as generated text.

Run the actual CLI regression suite on the built executable:

```sh
python3 tests/test_cli_smoke.py --exe "$(pwd)/build/mini_llama"
```

## Scope

- IEEE-754 float32 CPU inference using the C++ standard library, with no third-party inference runtime.
- Legacy llama2.c-style v0 checkpoint loading, including standard multi-head and grouped-query attention, tied and untied output weights, and the matching legacy binary BPE tokenizer.
- Portable blocked matrix multiplication with a row-major single-query path, tiled transpose, RMSNorm, interleaved RoPE, SiLU/SwiGLU, and absolute-position causal attention. The Transformer attends directly to strided KV cache slices and reuses attention score/value scratch buffers across heads, without materializing copied cache histories. These C++ paths do not require a particular ISA extension; performance depends on the compiler, CPU and workload.
- Autoregressive generation with a KV cache, greedy decoding and optional seeded temperature sampling.

Only the specific legacy FP32 layouts described in [Checkpoint and tokenizer formats](docs/checkpoint-format.md) are supported. There is no GGUF, safetensors, modern quantized checkpoint, LoRA, GPU, model-training or general SentencePiece/chat-template support. The bundled tests use tiny synthetic data; they do not establish compatibility with every external pretrained model.

## Use your own compatible checkpoint

Supply an appropriately licensed legacy/v0 FP32 checkpoint and matching tokenizer explicitly:

```sh
./build/mini_llama \
  --model /path/to/model.bin \
  --tokenizer /path/to/tokenizer.bin \
  --prompt "Once upon a time" --max-tokens 64
```

Use `--help` and `--version` without loading a model. The main controls are:

| Option | Default / purpose |
|---|---|
| `--model`, `--tokenizer` | Legacy local files (defaults `stories15M.bin`, `tokenizer.bin`); no automatic download |
| `--prompt`, `--max-tokens` | Input text; up to 80 new tokens by default, bounded by the model context |
| `--temperature`, `--seed` | Temperature 0 is greedy; positive temperature samples using the unsigned seed (default 0) |
| `--bos-id`, `--no-bos` | Prepend token 1 by default; change or disable it |
| `--eos-id`, `--no-eos` | Stop on token 2 by default; change or disable that stopping rule |
| `--dummy-prefix` | Opt-in legacy dummy space prefix (requires a matching tokenizer space piece) |
| `--max-model-bytes` | Estimated model allocation budget, default 1 GiB |

The same executable, inputs and seed can reproduce sampling; byte-identical output across compilers or platforms is not guaranteed. Invalid command-line options return exit 2; loading or runtime errors return exit 1. A runtime error after generation starts may have emitted partial text.

The CLI reports prefill/generated token counts, stop reason, prefill time, generation time and generated tokens per second to stderr. Generation timing includes output handling; it is not a controlled throughput benchmark. The model loader rejects invalid dimensions, nonfinite weights, inconsistent file lengths and models exceeding its estimated allocation budget. It is not a model authenticity check or a process-wide memory sandbox. Failed CLI operations return a nonzero status; output may contain raw byte-token data and should be captured appropriately.

## Performance

The second optimization pass focuses on reducing allocation traffic in KV-cache attention. Across four synthetic in-memory decode profiles on the same pinned CPU, allocation calls decreased by 34.04–43.64% and total requested allocation bytes by 49.85–80.93%. Those counts are **not peak RSS**. The tiny GQA decode case took about 40.3% more elapsed time, while measured moderate decode cases had lower aggregated medians. End-to-end synthetic CLI timing was also mixed: long GQA greedy generation was 147.252 → 78.751 ms, while seeded generation was 84.800 → 109.569 ms for the same token count. All 60 CLI trials produced identical output bytes within each profile/mode; observed RSS did not decrease. See [the second-pass measurements, all cases, original reports and reproduction commands](docs/performance-phase2.md). Timing variability on the shared host prevents a universal speedup claim.

### Historical first optimization pass

The implementation favors contiguous row access and portable blocking rather than hard-coded ISA tuning. The first published optimization pass (`0c49b7f`) was compared with the original implementation at `6fd0443e` on one pinned logical CPU of an AMD EPYC 9V74 Linux x86_64 cloud VM, using identical GCC 14.2.0 `-std=c++20 -O3 -DNDEBUG -fPIC` flags. Representative historical measured median times (ms; two trials, nine timed samples each):

| Operator / shape | Original ms | Upgraded ms | Speed ratio |
|---|---:|---:|---:|
| Decode-sized GEMM, 1 × 1024 × 1025 | 2.030 | 0.289 | 7.02× |
| GEMM, 64 × 256 × 256 | 5.101 | 0.744 | 6.86× |
| Prefill attention, 31 × 31 × 64 | 0.095 | 0.047 | 2.03× |
| RMSNorm, 32 × 4097 | 0.142 | 0.185 | 0.77× |

RMSNorm was about 30.5% slower on the tested shape, while its maximum absolute error against the double-precision reference decreased from `2.68e-6` to `5.96e-8`. See the [complete eight-case results, machine/compiler configuration, raw CSVs and exact baseline comparison commands](docs/performance.md), including the trade-offs and limitations. These are synthetic CPU operator measurements, **not end-to-end tokens per second** or a speedup guarantee on other hardware.

To reproduce the current operator microbenchmark:

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DMINI_LLAMA_BUILD_BENCHMARKS=ON
cmake --build build-bench --target mini_llama_bench_ops --parallel 2
./build-bench/mini_llama_bench_ops 9
```

The benchmark checks numerical output against a scalar reference, performs two warmups and reports median/minimum/maximum timing across the requested nine samples. Run it on your own hardware with fixed compiler flags; use the direct, identical baseline/candidate build commands in the linked comparison for relative measurements.

## Layout

- `include/` and `src/`: tensor operations, Transformer, KV cache, checkpoint loader and tokenizer.
- `main.cpp`: command-line generation frontend; CMake also provides the `mini_llama::core` library target for C++ clients.
- `tests/`: small original synthetic model/tokenizer and regression fixtures.
- `benchmarks/`: optional CPU operator microbenchmark.
- `docs/`: supported file format and project history.

## Development and provenance

See [CONTRIBUTING](CONTRIBUTING.md). The project originated through AI pair programming; see the separate [project history](docs/history.md).

The original inference-engine code, build/test/benchmark tooling and documentation are licensed under the standard [MIT License](LICENSE) (Copyright 2026 Yuanhongde Wang): `include/`, `src/`, `main.cpp`, `CMakeLists.txt`, `cmake/`, `tests/`, `benchmarks/`, `docs/`, this README, CONTRIBUTING and the CI workflow. This license grants no new rights to unchanged historical `scripts/` or `weights/`, external models, adapters, tokenizers, datasets or third-party material. Any pre-existing applicable rights, licenses and obligations remain unchanged.
