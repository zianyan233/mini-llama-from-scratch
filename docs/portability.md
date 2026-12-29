# Building and embedding the CPU engine

The engine uses a C++20 static library and a small CLI. It is designed to build from source without a GPU, third-party inference runtime or pretrained weight download. The host still needs an appropriate C++20 compiler, IEEE-754 binary32 floats, eight-bit bytes and enough memory for its local model and cache.

## Portability and validation

The optimized CPU kernels retain portable C++ scalar/loop implementations and scalar remainder handling. Compilers may auto-vectorize those loops for the target, but the project does not require AVX, AVX2, AVX-512, NEON or a particular vendor CPU feature, and it does not claim runtime ISA dispatch. Avoid `-march=native`, explicit ISA flags or other machine-specific tuning when distributing a binary intended for a wider set of CPUs. Build a native binary for each operating system and architecture; a static C++ package is not a cross-platform binary distribution.

At revision `c618977`, [all seven GitHub Actions jobs passed](https://github.com/zianyan233/mini-llama-from-scratch/actions/runs/52297640433) on the following native runner configurations:

| System | Target architecture | Compiler / generator | Configurations |
|---|---|---|---|
| Ubuntu 24.04 | x86-64 | GCC / Unix Makefiles | Debug, Release |
| Ubuntu 24.04 | ARM64 | GCC / Unix Makefiles | Release |
| macOS 15 (Intel) | x86-64 | AppleClang / Unix Makefiles | Release |
| macOS 15 (Apple Silicon) | ARM64 | AppleClang / Unix Makefiles | Release |
| Windows Server 2022 | x86-64 | MSVC / Visual Studio 17 2022 | Release |
| Windows 11 ARM | ARM64 | MSVC / Visual Studio 18 2026 | Release |

These results cover the listed compilers, architectures and build configurations with synthetic fixtures. They are not evidence for untested hardware or pretrained models. See [workflow runs](https://github.com/zianyan233/mini-llama-from-scratch/actions) for other revisions. Separately, an earlier local Linux x86-64 build smoke-tested all four benchmark executables and passed all seven Debug ASan/UBSan tests with leak detection disabled. That check does not verify leaks.

The workflow uses pinned action revisions and a pinned Python interpreter for the tiny fixture tests, never downloads pretrained weights or historical training data, and uses no repository secrets or write permission. Each job verifies host/target architecture, actual compiler identity, required regression execution using a fresh JUnit report and CTest exit status, and architecture and behavior of the installed CLI and a separate installed-library consumer. The CI verifier requires CTest 3.21 or newer for JUnit output; ordinary source builds retain the CMake 3.20 minimum. Failed, skipped or unavailable jobs are not support evidence.

## Build and try

See the [README](../README.md) for the code-only sparse checkout and POSIX quick start. CMake 3.20 or newer is required. Python 3.10+ is a dependency of the synthetic test/benchmark helpers, not the inference library or executable.

On Linux and macOS, select Release at configure time with Unix Makefiles. The same build tree then supplies the configuration for build, test and install. On macOS choose the native target if explicitly setting `CMAKE_OSX_ARCHITECTURES`.

```sh
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

Visual Studio is multi-configuration: build and install with `--config Release` and test with `ctest -C Release`. The x86-64 PowerShell example uses Visual Studio 2022 C++ and CMake 3.21+. For the Windows 11 ARM64 CI configuration, use Visual Studio 2026 C++ and CMake 4.2+, replacing the generator and architecture with `-G "Visual Studio 18 2026" -A ARM64` for both engine and consumer.

```powershell
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build build-win --config Release --parallel 2
ctest --test-dir build-win -C Release --output-on-failure --no-tests=error

$prefix = Join-Path $env:TEMP "mini-llama-install"
cmake --install build-win --config Release --prefix "$prefix"
& (Join-Path $prefix "bin\mini_llama.exe") --version
python tests/test_cli_smoke.py --exe (Join-Path $prefix "bin\mini_llama.exe")
```

For a Visual Studio generator, the uninstalled executable normally lives under `build-win/Release/mini_llama.exe`; for a Unix single-configuration generator, it normally lives in `build/mini_llama`. A runtime-only build can use `-DBUILD_TESTING=OFF` and does not require Python.

The CLI and library use local paths and byte-oriented tokenization; model-file path encoding and terminal presentation are platform-dependent. The installed CLI regression checks exact LF/NUL output bytes, including on both Windows targets, where the executable sets binary output mode. Use an appropriate byte-capable output consumer.

## Embed from CMake

For the Unix Makefiles build, install the CLI and library into a local prefix:

```sh
prefix="$(mktemp -d)"
cmake --install build --prefix "$prefix"
```

A C++ consumer can use the installed package:

```cmake
find_package(mini_llama 0.1 CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE mini_llama::core)
```

The installed target propagates the C++20 compile requirement and public header directory. The small, separate [installed consumer](../tests/consumer/) actually links `mini_llama::core` and exercises matrix multiplication; each CI job builds and tests it against the installed package. To reproduce it in a separate build tree:

```sh
cmake -S tests/consumer -B build-consumer -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix" -DBUILD_TESTING=ON
cmake --build build-consumer --parallel 2
ctest --test-dir build-consumer --output-on-failure --no-tests=error
```

For the x86-64 PowerShell example, reuse the install prefix from above and match the library's generator, architecture and configuration:

```powershell
cmake -S tests/consumer -B build-consumer-win -G "Visual Studio 17 2022" -A x64 `
  "-DCMAKE_PREFIX_PATH=$prefix" -DBUILD_TESTING=ON
cmake --build build-consumer-win --config Release --parallel 2
ctest --test-dir build-consumer-win -C Release --output-on-failure --no-tests=error
```

Public headers expose tensors and CPU operators (`tensor.h`, `ops.h`), model loading and forward inference (`loader.h`, `model.h`), and tokenization (`tokenizer.h`). The library's inference state and KV caches are mutable; the API does not promise safe concurrent calls that share a model or cache instance. Use separate state or synchronization as appropriate. This is a C++ interface, not a stable C ABI or an across-compiler binary compatibility guarantee. Build and link the consumer against a matching compiler, standard library, target architecture and configuration.

Supported checkpoint and tokenizer layouts are documented separately in [checkpoint-format.md](checkpoint-format.md). The project does not acquire weights on your behalf, and the synthetic tests do not establish support for arbitrary third-party pretrained models, GPU backends, or untested architectures.
