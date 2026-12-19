from pathlib import Path
from typing import Iterable, List
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers


SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP>"]


class SQLBPETokenizer:
    """Custom BPE tokenizer trained jointly on NL questions, schemas, and SQL queries."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.pad_id = self.tokenizer.token_to_id("<PAD>")
        self.bos_id = self.tokenizer.token_to_id("<BOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        self.unk_id = self.tokenizer.token_to_id("<UNK>")
        self.sep_id = self.tokenizer.token_to_id("<SEP>")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        save_path: str = "artifacts/bpe_tokenizer.json",
    ) -> "SQLBPETokenizer":
        tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            min_frequency=2,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(save_path)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str) -> "SQLBPETokenizer":
        return cls(Tokenizer.from_file(path))

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_bos_eos: bool = True) -> List[int]:
        ids = self.tokenizer.encode(text).ids
        if add_bos_eos:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)