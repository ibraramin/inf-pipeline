#!/usr/bin/env python3
"""Generate the deterministic 200-string tokenizer differential corpus.

The corpus mixes prose, contractions, code, numbers, whitespace, CJK, RTL,
emoji and ZWJ sequences so the Qwen pre-tokenizer regex and byte-level BPE are
exercised well beyond plain English. Output is one string per line, UTF-8, no
embedded newlines, exactly 200 lines.

Decomposition-sensitive sequences (a base character that NFC would compose) are
deliberately excluded: the engine applies the `tokenizer.json` normalizer (Qwen
pins NFC), while llama.cpp does not implement BPE normalizers. Combining marks
on non-composing bases are kept.

Usage: gen_strings.py OUT_PATH
"""

import sys

HAND = [
    "The quick brown fox jumps over the lazy dog.",
    "don't",
    "we'll",
    "I'M",
    "they've",
    "it's",
    "you'd",
    "can't",
    "Hello, world!",
    "hello world",
    " hello",
    "  two spaces",
    "\tTabbed\tline",
    "root@example.com",
    "https://example.com/a/b?c=d&e=f",
    "3.14159",
    "-273",
    "1e-9",
    "0xFF",
    "1_000_000",
    "def f(x): return x * 2",
    "if (a && b) { c++; }",
    "SELECT * FROM t WHERE x = 1;",
    'fn main() { println!("hi"); }',
    "#include <stdio.h>",
    "C++",
    "Rust",
    "Tokio",
    "wasm32-unknown-unknown",
    "Qwen3-0.6B",
    "GGUF v3",
    "Q8_0",
    "Q4_K_M",
    "naïve café résumé",
    "Москва",
    "Αθήνα",
    "İstanbul",
    "你好，世界",
    "日本語のテキスト",
    "한국어 문장",
    "ภาษาไทย",
    "مرحبا بالعالم",
    "שלום עולם",
    "नमस्ते दुनिया",
    "🙂",
    "🚀🔥",
    "👨\u200d👩\u200d👧\u200d👦",
    "🇺🇸🇯🇵",
    "q\u0301",
    "①❶Ⅰ",
    "a" * 40,
    "ab" * 30,
    "xyzzy " * 12,
    "line1 line2\tline3",
    "   leading spaces",
    "MiXeD CaSe WoRdS",
    "<|im_start|>user<|im_end|>",
    "{\"key\": [1, 2, 3], \"ok\": true}",
    "SELECT\nWHERE",
    "ends with punctuation?!.",
    "semi;colons:and,commas",
    "underscore_name and dash-name",
    "100% sure",
    "$12.50 + €9,99",
]

WORDS = [
    "model",
    "token",
    "vector",
    "matrix",
    "layer",
    "prompt",
    "cache",
    "batch",
    "quant",
    "kernel",
    "tensor",
    "logit",
    "rope",
    "norm",
    "tokenizer",
    "embedding",
    "rerank",
    "pipeline",
    "desktop",
    "config",
]


def build():
    corpus = list(HAND)
    for index, word in enumerate(WORDS):
        corpus.append(f"{word} {index}")
        corpus.append(f"{word}_{index}")
        corpus.append(f"{word.upper()}{index}")
        corpus.append(f" {word}")
        corpus.append(f"{word}-{index}!")
    for index in range(20):
        corpus.append(f"{index:04d}-{index * index:05d}-{index ** 3:06d}")
        corpus.append(" ".join(["token"] * (index % 7 + 1)))
        corpus.append("".join(chr(0x4E00 + (index * 37) % 0x1000) for _ in range(index % 6 + 1)))
        corpus.append("".join("é" if i % 2 == 0 else "q\u0301" for i in range(index % 5 + 1)))
        corpus.append("🙂" * (index % 4 + 1))

    unique = []
    seen = set()
    for text in corpus:
        if not text or "\n" in text or "\r" in text or text in seen:
            continue
        seen.add(text)
        unique.append(text)

    filler = 0
    while len(unique) < 200:
        text = f"filler case {filler}"
        filler += 1
        if text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique[:200]


def main():
    if len(sys.argv) != 2:
        print("usage: gen_strings.py OUT_PATH", file=sys.stderr)
        return 2
    corpus = build()
    assert len(corpus) == 200, len(corpus)
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as handle:
        for text in corpus:
            handle.write(text + "\n")
    print(f"generated {len(corpus)} strings -> {sys.argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
