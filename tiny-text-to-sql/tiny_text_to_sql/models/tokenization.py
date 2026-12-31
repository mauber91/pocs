"""Tokenizer wrappers for from-scratch BPE (P1/P2) and HuggingFace WordPiece (P3a/P3b)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class CustomBPETokenizer:
    """From-scratch BPE tokenizer trained strictly on training text+schemas (zero eval leakage)."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_token_id = tokenizer.token_to_id("<PAD>")
        self.cls_token_id = tokenizer.token_to_id("<CLS>")
        self.sep_token_id = tokenizer.token_to_id("<SEP>")
        self.bos_token_id = tokenizer.token_to_id("<BOS>")
        self.eos_token_id = tokenizer.token_to_id("<EOS>")
        self.unk_token_id = tokenizer.token_to_id("<UNK>")

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @classmethod
    def train_from_texts(cls, texts: Iterable[str], vocab_size: int = 16384) -> "CustomBPETokenizer":
        tok = Tokenizer(models.BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tok.decoder = decoders.ByteLevel()
        specials = [
            "<PAD>", "<BOS>", "<EOS>", "<CLS>", "<SEP>", "<UNK>",
            "<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>",
        ]
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=1, special_tokens=specials)
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "CustomBPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode_word(self, text: str) -> List[int]:
        return self._tok.encode(text).ids

    def encode_sql(self, text: str, max_len: int = 158) -> List[int]:
        ids = self._tok.encode(text).ids[:max_len]
        return [self.bos_token_id] + ids + [self.eos_token_id]

    def decode_sql(self, ids: List[int]) -> str:
        filtered = [i for i in ids if i not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)]
        return self._tok.decode(filtered, skip_special_tokens=False).strip()


class HFWordPieceWrapper:
    """Thin wrapper around HuggingFace AutoTokenizer matching SubwordTokenizer protocol."""

    def __init__(self, model_name: str) -> None:
        import os
        from transformers import AutoTokenizer

        cache_dir = os.environ.get("HF_HOME")
        self._tok = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=bool(cache_dir),
        )
        cls_id = self._tok.cls_token_id if self._tok.cls_token_id is not None else self._tok.bos_token_id
        sep_id = self._tok.sep_token_id if self._tok.sep_token_id is not None else self._tok.eos_token_id
        pad_id = self._tok.pad_token_id if self._tok.pad_token_id is not None else sep_id
        assert cls_id is not None and sep_id is not None and pad_id is not None, (
            f"Tokenizer {model_name} missing special token IDs: cls={cls_id}, sep={sep_id}, pad={pad_id}"
        )
        self.cls_token_id = int(cls_id)
        self.sep_token_id = int(sep_id)
        self.pad_token_id = int(pad_id)

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    def encode_word(self, text: str) -> List[int]:
        return self._tok.encode(text, add_special_tokens=False)
