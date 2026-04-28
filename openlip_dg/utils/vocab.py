from __future__ import annotations

from pathlib import Path


class CharVocabulary:
    """Simple CTC vocabulary. Index 0 is reserved for the blank symbol."""

    blank_token = "<blank>"
    unk_token = "<unk>"

    def __init__(self, tokens: list[str]) -> None:
        if not tokens or tokens[0] != self.blank_token:
            tokens = [self.blank_token, self.unk_token] + [t for t in tokens if t not in {self.blank_token, self.unk_token}]
        self.id_to_token = tokens
        self.token_to_id = {token: idx for idx, token in enumerate(tokens)}

    @classmethod
    def from_file(cls, path: str | Path) -> "CharVocabulary":
        tokens = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(tokens)

    @classmethod
    def from_texts(cls, texts: list[str]) -> "CharVocabulary":
        chars = sorted({char for text in texts for char in text.replace(" ", "")})
        return cls(chars)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("\n".join(self.id_to_token) + "\n", encoding="utf-8")

    def encode(self, text: str) -> list[int]:
        unk = self.token_to_id[self.unk_token]
        return [self.token_to_id.get(char, unk) for char in text.replace(" ", "")]

    def decode(self, ids: list[int], collapse_ctc: bool = True) -> str:
        output: list[str] = []
        previous = None
        for idx in ids:
            if collapse_ctc and idx == previous:
                continue
            previous = idx
            if idx == 0:
                continue
            token = self.id_to_token[idx] if 0 <= idx < len(self.id_to_token) else self.unk_token
            output.append(token)
        return "".join(output)

    def __len__(self) -> int:
        return len(self.id_to_token)
