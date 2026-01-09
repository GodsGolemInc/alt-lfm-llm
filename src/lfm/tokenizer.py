from __future__ import annotations


class ByteTokenizer:
    def __init__(self) -> None:
        self.vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        data = bytes(int(x) % 256 for x in ids)
        return data.decode("utf-8", errors="replace")
