# Contributing to LionEngine

Thanks for considering a contribution. Small, understandable changes are the easiest to review and the safest way to improve an experimental inference engine.

## Before you start

1. Check the README for the current project status and platform limits.
2. For a large change or a new dependency, open a discussion or issue first.
3. Keep the change focused. Explain the problem it solves and how you checked it.
4. Do not include model weights, build outputs, personal paths, credentials, API keys, or private logs.

## License and third-party code

Original LionEngine material is licensed under Apache-2.0; see [LICENSE](LICENSE). The identified upstream-derived or reference components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and keep their applicable notices and terms. Do not paste code from another project without checking its exact source, version, and license. Model weights are separate and follow each model's license.

Contributions intended for inclusion in LionEngine are offered under Apache-2.0, unless the contributor clearly states otherwise before submission.

## What helps

- Reproducible bug reports with the operating system, compiler, build type, exact command, and relevant error.
- Tests for numerical correctness, malformed input, memory limits, or CPU/GPU agreement.
- Documentation that distinguishes measured results from estimates.
- Performance work with before/after measurements under the same conditions.
- Linux portability fixes. End-to-end Linux inference has not yet been verified.

Never attach model files. If a model is relevant, name its public source and revision, quantization, and checksum when appropriate. Redact usernames, local paths, and secrets from logs.

## Build and test

Requirements: CMake 3.24 or newer, a C++20 compiler, and Ninja for the presets. CUDA is optional and requires a compatible NVIDIA toolkit and GPU.

On Windows, open an x64 Visual Studio Developer Command Prompt, then run:

    cmake --preset cpu-release
    cmake --build --preset cpu-release
    ctest --preset cpu-release

For a Linux CPU build, the following is an initial build path; it does not imply that end-to-end inference is supported or verified on Linux:

    CC=gcc CXX=g++ cmake -S . -B out/linux-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DLION_ENABLE_CUDA=OFF
    cmake --build out/linux-cpu
    ctest --test-dir out/linux-cpu --output-on-failure

CUDA builds are optional. Do not claim CUDA or Linux success unless the relevant build and tests actually ran on that platform.

## Pull requests

- Use a short branch name and one focused change.
- Describe the user-visible effect, implementation, and tests run.
- List tests that were not run and why.
- Include benchmark hardware and exact conditions; do not compare unlike runs.
- Do not push directly to the default branch.
- Be respectful. Beginners and imperfect first attempts are welcome.

## Reporting a benchmark

Include model and public revision, quantization, prompt/context size, requested and completed output tokens, CPU/GPU and driver, compiler/build flags, warmups and repetitions, prefill and decode separately, and peak RAM/VRAM. Keep raw outputs free of private paths and secrets.
