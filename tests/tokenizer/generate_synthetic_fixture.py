#!/usr/bin/env python3
"""Regenerate the small synthetic LE-001-C1 fixtures using only Python's stdlib."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def byte_codepoints() -> list[int]:
    direct = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    codepoints = [0] * 256
    extra = 0
    for byte in range(256):
        if byte in direct:
            codepoints[byte] = byte
        else:
            codepoints[byte] = 256 + extra
            extra += 1
    return codepoints


def bpe_ids(data: bytes, vocabulary: dict[str, int], ranks: dict[tuple[str, str], int]) -> list[int]:
    codepoints = byte_codepoints()
    encoded = "".join(chr(codepoints[byte]) for byte in data)
    word = tuple(encoded)
    while len(word) > 1:
        candidates = [(ranks[pair], pair) for pair in zip(word, word[1:]) if pair in ranks]
        if not candidates:
            break
        _, selected = min(candidates, key=lambda item: item[0])
        merged: list[str] = []
        index = 0
        while index < len(word):
            if index + 1 < len(word) and (word[index], word[index + 1]) == selected:
                merged.append(word[index] + word[index + 1])
                index += 2
            else:
                merged.append(word[index])
                index += 1
        word = tuple(merged)
    return [vocabulary[symbol] for symbol in word]


def main() -> None:
    output = Path(__file__).resolve().parent / "fixtures"
    output.mkdir(parents=True, exist_ok=True)

    codepoints = byte_codepoints()
    byte_tokens = [chr(codepoint) for codepoint in codepoints]
    vocabulary = {token: byte for byte, token in enumerate(byte_tokens)}
    merge_specs = [
        ("a", "a", 256),
        ("a", "b", 257),
        ("ab", "ab", 258),
        ("ab", "c", 259),
        (byte_tokens[0x20], "a", 260),
        (byte_tokens[0x20], "ab", 261),
        (byte_tokens[0x20], "abab", 262),
        (byte_tokens[0xC3], byte_tokens[0xA9], 263),
        (byte_tokens[0xF0], byte_tokens[0x9F], 264),
        (byte_tokens[0x99], byte_tokens[0x82], 265),
        (byte_tokens[0xF0] + byte_tokens[0x9F], byte_tokens[0x99] + byte_tokens[0x82], 266),
        (byte_tokens[0x0A], byte_tokens[0x0A], 267),
        ("aa", "aa", 268),
    ]
    for left, right, token_id in merge_specs:
        result = left + right
        if result in vocabulary:
            raise ValueError(f"duplicate synthetic token: {result!r}")
        vocabulary[result] = token_id

    ranks = {(left, right): rank for rank, (left, right, _) in enumerate(merge_specs)}
    cases = [
        ("empty", b"", []),
        ("single_a", b"a", [97]),
        ("no_merge_ac", b"ac", [97, 99]),
        ("overlap_aaa", b"aaa", [256, 97]),
        ("overlap_aaaa", b"aaaa", [268]),
        ("overlap_aaaaa", b"aaaaa", [268, 97]),
        ("repeated_pair_abab", b"abab", [258]),
        ("rank_priority_ababc", b"ababc", [258, 99]),
        ("second_round_abc", b"abc", [259]),
        ("space_a", b" a", [260]),
        ("space_ab", b" ab", [261]),
        ("space_abab", b" abab", [262]),
        ("utf8_composed_e_accent", bytes.fromhex("c3a9"), [263]),
        ("utf8_decomposed_e_accent", bytes.fromhex("65cc81"), [101, 204, 129]),
        ("utf8_emoji", bytes.fromhex("f09f9982"), [266]),
        ("two_newlines", b"\n\n", [267]),
        ("nul_around_a", bytes.fromhex("006100"), [0, 97, 0]),
    ]

    vectors = ["# name\tinput_hex\texpected_ids"]
    for name, data, expected in cases:
        actual = bpe_ids(data, vocabulary, ranks)
        if actual != expected:
            raise ValueError(f"{name}: expected {expected}, calculated {actual}")
        vectors.append(f"{name}\t{data.hex() or '-'}\t{','.join(map(str, expected)) or '-'}")

    ordered_vocabulary = dict(sorted(vocabulary.items(), key=lambda item: item[1]))
    (output / "vocab.json").write_text(
        json.dumps(ordered_vocabulary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    merge_lines = ["#version: 0.2"] + [f"{left} {right}" for left, right, _ in merge_specs]
    (output / "merges.txt").write_text("\n".join(merge_lines) + "\n", encoding="utf-8", newline="\n")
    (output / "vectors.tsv").write_text("\n".join(vectors) + "\n", encoding="utf-8", newline="\n")

    checksum_lines = []
    for filename in ("vocab.json", "merges.txt", "vectors.tsv"):
        digest = hashlib.sha256((output / filename).read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {filename}")
        print(f"{digest}  {filename}")
    (output / "SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="ascii", newline="\n"
    )
    print(f"Generated {len(vocabulary)} vocabulary entries, {len(merge_specs)} merges, {len(cases)} vectors")


if __name__ == "__main__":
    main()
