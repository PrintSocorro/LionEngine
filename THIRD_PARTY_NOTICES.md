# Third-party notices

This file records third-party material and dependencies identified from the current source comments, build configuration, and tokenizer test fixtures. It does not change upstream licenses. The root [LICENSE](LICENSE) applies to original LionEngine material; the items below retain their own notices and terms.

This is a provenance inventory, not a legal certification. If another copied or adapted component is identified, add its source, exact revision, affected files, and license here before distributing it.

## Source material and generated reference data

### Hugging Face Transformers: Qwen2 byte-level BPE alphabet

- **Use in LionEngine:** `engine/tokenizer/tokenizer.cpp` implements the GPT-2/Qwen2 byte-to-Unicode alphabet and cites the Qwen2 tokenizer implementation at Transformers v4.51.3.
- **Upstream:** [Qwen2 tokenizer source](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/tokenization_qwen2.py)
- **License:** Apache License 2.0. [Upstream license](https://github.com/huggingface/transformers/blob/v4.51.3/LICENSE). The standard Apache-2.0 text is included in the root `LICENSE`.
- **Attribution:** Copyright 2018- The Hugging Face team. All rights reserved.

### Hugging Face Tokenizers: generated Unicode ranges

- **Use in LionEngine:** `engine/tokenizer/qwen3_unicode_tables.hpp` contains generated Unicode letter and number ranges. `tests/tokenizer/generate_qwen3_unicode_tables.py` uses the Hugging Face Tokenizers 0.21.1 library as the reference when generating them; the library is not a runtime dependency.
- **Upstream:** [Tokenizers v0.21.1](https://github.com/huggingface/tokenizers/tree/v0.21.1)
- **License:** Apache License 2.0. [Upstream license](https://github.com/huggingface/tokenizers/blob/v0.21.1/LICENSE). The standard Apache-2.0 text is included in the root `LICENSE`.
- **Attribution:** Hugging Face Tokenizers contributors.

### GGML / llama.cpp: numerical and format references

The following LionEngine files contain explicitly identified translations or compatibility behavior based on pinned GGML/llama.cpp references. This entry does not claim that every listed file is copied source code; most implement compatible formats, arithmetic order, or test oracles.

- `architectures/qwen3/swiglu_x64.hpp`: scalar translation of the SSE2 exponential path.
- `architectures/qwen3/softmax_x64.hpp`: follows the pinned GGML exponential approximation.
- `engine/include/lion/q8_k_vec_dot.hpp`, `engine/include/lion/quantization.hpp`, `engine/quantization/q4_k.cpp`, `architectures/qwen3/forward.cpp`, and `architectures/qwen3/moe_router.cpp`: arithmetic, layout, and operation-order compatibility references.
- `tests/qwen3/*_x64_test.cpp` and `tests/qwen3/moe_router_test.cpp`: selected outputs and oracle comparisons captured from GGML for tests; no GGML implementation source is vendored by these tests.
- `engine/loader/gguf.cpp`: GGUF type/layout reference at commit `795de7bc58446f6fa425121372fc22aa259dbbd2`.
- **Numerical reference:** [llama.cpp commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`](https://github.com/ggml-org/llama.cpp/tree/2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737).
- **Format reference:** [llama.cpp commit `795de7bc58446f6fa425121372fc22aa259dbbd2`](https://github.com/ggml-org/llama.cpp/tree/795de7bc58446f6fa425121372fc22aa259dbbd2).
- **License:** MIT. The identified revisions carry these notices:

```text
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Copyright (c) 2022 Georgi Gerganov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Qwen3 tokenizer reference fixtures

- **Use in LionEngine:** `tests/tokenizer/fixtures/qwen3_reference.json`, `qwen3_added_tokens.tsv`, `qwen3_segment_vectors.tsv`, and `qwen3_full_text_vectors.tsv` record small tokenizer configuration and expected-output test vectors generated against the official Qwen3-0.6B tokenizer at the pinned revision below. The full vocabulary, merge tables, tokenizer files, and model weights are not included in this repository.
- **Upstream:** [Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
- **License:** Apache-2.0. [Model repository license at that revision](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE). This does not grant rights to other Qwen model weights or revisions.

## Test and build dependencies (not vendored)

- **GoogleTest:** CMake can fetch GoogleTest at commit `f8d7d77c06936315286eb55f8de22cd23c188571` for tests when an installed package is not found. It is not vendored in this repository. Its BSD-3-Clause notice is reproduced below.
- **Hugging Face Tokenizers:** used as an optional external oracle for tokenizer fixture generation and comparison, not linked into the production engine. See the source-data entry above.
- **GGML / llama.cpp test oracle:** `tests/qwen3/swiglu_x64_test.cpp` can use externally supplied GGML headers and DLLs as a test reference. They are not vendored; see the MIT notices above.
- **Qt 6 and NVIDIA CUDA Toolkit:** optional, externally installed build dependencies. They are not bundled here and remain subject to their respective vendor terms.
- **Model weights:** no weights are included. Downloaded models and tokenizer files must be used under the license attached to that exact model/revision. The Qwen3 reference fixtures identify their upstream revision in `tests/tokenizer/fixtures/qwen3_reference.json`.

### GoogleTest BSD-3-Clause notice

```text
Copyright 2008, Google Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
    * Neither the name of Google Inc. nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
