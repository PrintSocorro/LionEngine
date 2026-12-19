#!/usr/bin/env python3
"""Generate LE-001-C2a vectors from pinned public Qwen3 tokenizer metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import tokenizers
from tokenizers import Regex, Tokenizer
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import Split


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ORACLE_VERSION = "0.21.1"
BASE_URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
OFFICIAL_HASHES = {
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
CASES = [
    ("empty", ""),
    ("basic", "Hello world"),
    ("portuguese", "Olá, mundo!"),
    ("nfc_composed", "café"),
    ("nfc_decomposed", "cafe\u0301"),
    ("cjk_emoji", "汉字🙂"),
    ("numbers", "3.14159"),
    ("contractions", "I'm YOU'RE we'll"),
    ("whitespace", "  espaço  "),
    ("newlines", "linha 1\r\nlinha 2\n\nfim"),
    ("nul", "a\x00b"),
    ("adjacent_added", "<|im_start|><tool_call></tool_call><|im_end|>"),
    ("unicode_oracle_categories", "A\U0001e4d0B A\U00011f02B A\U00031350B"),
    ("unicode_noncharacters", "A\ufdd0B A\U0010ffffB"),
    ("unicode_whitespace", "a\u0085b\u00a0c  \r\n \t "),
    ("unicode_numbers", "aⅧ²٢2b"),
    ("hangul_nfc", "\u1100\u1161\u11a8 한글"),
    ("nfc_around_noncharacters", "cafe\u0301\ufdd0 A\u0301"),
    ("casefold_contractions", "a'ſ YOU'RE aren't"),
    ("special_chat", "<|im_start|>user\nOlá<|im_end|>"),
    ("added_tool_call", '<tool_call>{"x":1}</tool_call>'),
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def ensure_official_file(name: str, cache: Path, offline: bool) -> dict[str, object]:
    destination = cache / name
    if not destination.exists():
        if offline:
            raise RuntimeError(f"missing cached {name}; rerun without --offline to fetch tokenizer metadata only")
        cache.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "LionEngine-LE-001-C2a"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if sha256(data) != OFFICIAL_HASHES[name]:
            raise RuntimeError(f"SHA-256 mismatch while downloading {name}")
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)

    data = destination.read_bytes()
    actual_hash = sha256(data)
    if actual_hash != OFFICIAL_HASHES[name]:
        raise RuntimeError(f"cached {name} has SHA-256 {actual_hash}, expected {OFFICIAL_HASHES[name]}")
    return {
        "url": f"{BASE_URL}/{name}",
        "sha256": actual_hash,
        "bytes": len(data),
    }


def field_text(text: str) -> str:
    data = text.encode("utf-8")
    return data.hex() if data else "-"


def field_ids(ids: list[int]) -> str:
    return ",".join(map(str, ids)) if ids else "-"


def split_added_tokens(text: str, added_tokens: list[dict[str, object]]) -> list[tuple[str, dict[str, object] | None]]:
    by_length = sorted(added_tokens, key=lambda token: len(str(token["content"])), reverse=True)
    chunks: list[tuple[str, dict[str, object] | None]] = []
    plain_start = 0
    cursor = 0
    while cursor < len(text):
        match = next(
            (token for token in by_length if text.startswith(str(token["content"]), cursor)),
            None,
        )
        if match is None:
            cursor += 1
            continue
        if plain_start < cursor:
            chunks.append((text[plain_start:cursor], None))
        chunks.append((str(match["content"]), match))
        cursor += len(str(match["content"]))
        plain_start = cursor
    if plain_start < len(text):
        chunks.append((text[plain_start:], None))
    return chunks


def main() -> None:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=repository / "out" / "tokenizer-qwen3-c2a" / "cache",
        help="ignored directory for the four pinned public metadata files",
    )
    parser.add_argument("--offline", action="store_true", help="forbid downloads and require a populated cache")
    args = parser.parse_args()

    if tokenizers.__version__ != ORACLE_VERSION:
        raise RuntimeError(f"tokenizers {ORACLE_VERSION} is required, found {tokenizers.__version__}")

    official_files = {
        name: ensure_official_file(name, args.cache_dir, args.offline)
        for name in OFFICIAL_HASHES
    }
    tokenizer_path = args.cache_dir / "tokenizer.json"
    config_path = args.cache_dir / "tokenizer_config.json"
    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer_config = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    normalizer_config = tokenizer_data.get("normalizer")
    if normalizer_config != {"type": "NFC"}:
        raise RuntimeError(f"unsupported normalizer in pinned reference: {normalizer_config}")
    normalizer = NFC()

    pre_tokenizer_config = tokenizer_data["pre_tokenizer"]
    if pre_tokenizer_config.get("type") != "Sequence":
        raise RuntimeError("pinned pre-tokenizer is no longer the expected Sequence")
    split_config = pre_tokenizer_config["pretokenizers"][0]
    if split_config.get("type") != "Split" or split_config.get("behavior") != "Isolated":
        raise RuntimeError("pinned first pre-tokenizer is no longer isolated Split")
    if split_config.get("invert") is not False or split_config["pattern"].get("Regex") is None:
        raise RuntimeError("pinned Split configuration changed")
    splitter = Split(Regex(split_config["pattern"]["Regex"]), behavior="isolated", invert=False)

    byte_level_config = pre_tokenizer_config["pretokenizers"][1]
    if byte_level_config != {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }:
        raise RuntimeError("pinned ByteLevel configuration changed")

    added_tokens = sorted(tokenizer_data["added_tokens"], key=lambda token: token["id"])
    if len(added_tokens) != 26:
        raise RuntimeError(f"expected 26 added tokens, found {len(added_tokens)}")

    full_rows = ["# name\tinput_hex\tnormalized_hex\texpected_ids"]
    segment_rows = ["# case\tindex\tkind\tinput_hex\texpected_ids"]
    for name, text in CASES:
        normalized = normalizer.normalize_str(text)
        encoding = tokenizer.encode(text, add_special_tokens=True)
        decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        if decoded != normalized:
            raise RuntimeError(f"{name}: oracle decode {decoded!r} != normalized input {normalized!r}")
        full_rows.append(
            "\t".join((name, field_text(text), field_text(normalized), field_ids(encoding.ids)))
        )

        segment_index = 0
        for chunk, added in split_added_tokens(normalized, added_tokens):
            pieces = [(chunk, True)] if added is not None else [
                (piece, False) for piece, _ in splitter.pre_tokenize_str(chunk)
            ]
            if added is None and "".join(piece for piece, _ in pieces) != chunk:
                raise RuntimeError(f"{name}: Split does not cover the complete chunk")
            for piece, _ in pieces:
                kind = "special" if added is not None else "bpe"
                if added is not None:
                    expected_ids = [int(added["id"])]
                else:
                    reparsed = [part for part, _ in splitter.pre_tokenize_str(piece)]
                    if reparsed != [piece]:
                        raise RuntimeError(f"{name}: segment is not stable under a second Split: {piece!r}")
                    expected_ids = tokenizer.encode(piece, add_special_tokens=False).ids
                if tokenizer.decode(expected_ids, skip_special_tokens=False) != piece:
                    raise RuntimeError(f"{name}: segment decode mismatch at index {segment_index}")
                segment_rows.append(
                    "\t".join(
                        (name, str(segment_index), kind, field_text(piece), field_ids(expected_ids))
                    )
                )
                segment_index += 1

    added_rows = ["# id\ttext_hex\tspecial"]
    for token in added_tokens:
        added_rows.append(
            f"{token['id']}\t{field_text(str(token['content']))}\t{1 if token['special'] else 0}"
        )

    reference = {
        "schema": "lion.tokenizer.qwen3-reference.v1",
        "model": MODEL,
        "revision": REVISION,
        "oracle": {
            "library": "Hugging Face Tokenizers",
            "package": "tokenizers",
            "version": ORACLE_VERSION,
        },
        "official_files": official_files,
        "normalizer": normalizer_config,
        "pre_tokenizer": pre_tokenizer_config,
        "post_processor": tokenizer_data["post_processor"],
        "decoder": tokenizer_data["decoder"],
        "added_token_count": len(added_tokens),
        "slow_tokenizer_config": {
            key: tokenizer_config.get(key)
            for key in (
                "tokenizer_class",
                "add_bos_token",
                "add_prefix_space",
                "split_special_tokens",
                "clean_up_tokenization_spaces",
                "errors",
                "bos_token",
                "eos_token",
                "pad_token",
                "unk_token",
            )
        },
        "full_text_case_count": len(CASES),
        "segment_vector_count": len(segment_rows) - 1,
        "scope": {
            "full_text": "Expected IDs from the official tokenizer for raw-text and reconstructed-segment comparisons.",
            "segments": "Executed by the C1 BpeTokenizer probe with the complete official vocab.json and merges.txt in ignored out/.",
            "special_segments": "Executed through exact encode_special lookup using qwen3_added_tokens.tsv.",
        },
    }

    output = Path(__file__).resolve().parent / "fixtures"
    output.mkdir(parents=True, exist_ok=True)
    generated = {
        "qwen3_full_text_vectors.tsv": "\n".join(full_rows) + "\n",
        "qwen3_segment_vectors.tsv": "\n".join(segment_rows) + "\n",
        "qwen3_added_tokens.tsv": "\n".join(added_rows) + "\n",
        "qwen3_reference.json": json.dumps(reference, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    }
    for filename, contents in generated.items():
        write_text(output / filename, contents)

    checksum_lines = []
    for filename, contents in generated.items():
        digest = sha256(contents.encode("utf-8"))
        checksum_lines.append(f"{digest}  {filename}")
        print(f"{digest}  {filename}")
    write_text(output / "qwen3_sha256sums.txt", "\n".join(checksum_lines) + "\n")
    print(
        f"Generated {len(CASES)} full-text cases, {len(segment_rows) - 1} real segments, "
        f"and {len(added_tokens)} added-token entries"
    )


if __name__ == "__main__":
    main()
