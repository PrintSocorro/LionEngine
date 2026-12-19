# LionEngine

**An experimental, local-first C++ engine for running large language models on personal hardware.**

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [日本語](README.ja.md)

LionEngine is a personal project exploring how far a custom inference engine can go on everyday hardware. The goal is to run models locally and make inference faster and more reliable through careful engineering.

## Project status

This is an active experiment, not a finished or broadly supported product. The codebase includes C++20 inference components, GGUF model handling, CPU code, and an experimental NVIDIA CUDA path. Qwen-family models are the current focus.

Most validation so far is narrow and hardware-specific. Long-context testing, repeatable benchmark profiles, complete GPU offload, and end-to-end Linux inference still need work. Linux portability is a goal; it is not yet a verified end-to-end capability. Model weights are not included.

The creator has observed results close to Llama in some personal benchmarks. Reproducible conditions and a full benchmark report are still needed, so treat that as an anecdote rather than a general performance claim.

## At a glance

- **Language and build:** C++20 and CMake 3.24 or newer.
- **Current target:** Windows x64; Linux portability is in progress.
- **GPU target:** NVIDIA GeForce RTX 3060 with 12 GB VRAM.
- **Model format:** GGUF, with Qwen-family experiments.
- **Models:** Bring your own weights and follow each model’s license.

## Contribute

Ideas, bug reports, documentation, and code contributions are welcome.

- [Contributing as a human](CONTRIBUTING.md)
- [Instructions for AI coding agents](AI_CONTRIBUTING.md)

The original LionEngine code is licensed under Apache-2.0. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Reused components and model weights keep their own licenses.

## A note from the creator

> Hello, it's me again, PrintSocorro. This project was born for the sole purpose of running LLMs on my PC and optimizing as much as possible, because I was getting annoyed with common engines freezing on my PC. Maybe that's because I don't know how to configure them? Maybe; after all, I'm kind of dumb.
>
> This project is completely vibe-coded and I have no idea what each component does, but in some benchmarks it got close to Llama. I also didn't spend money on the project, since I used free APIs and a six-month trial I got from Codex Business.
>
> By the way, my GPU is an RTX 3060 12GB.
>
> If you'd like to contribute, feel free; that would help a lot.
>
> Jesus Christ is Lord.
