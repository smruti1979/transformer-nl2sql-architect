from typing import Dict, List, Tuple
import torch
from torch.utils.data import Dataset, Sampler
from src.data.tokenizer import SQLBPETokenizer


def format_nl2sql_input(question: str, columns: List[str]) -> str:
    schema_str = " | ".join(columns)
    return f"{question.strip()} <SEP> {schema_str}"


def wikisql_to_sql_string(example: Dict) -> str:
    """Converts WikiSQL structured dict into a clean, canonical SQL query string."""
    agg_ops = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
    cond_ops = ["=", ">", "<", "OP"]

    sql = example["sql"]
    cols = example["table"]["header"]
    sel_col = cols[sql["sel"]]
    agg = agg_ops[sql["agg"]]

    select_clause = f"SELECT {agg}({sel_col})" if agg else f"SELECT {sel_col}"
    where_clauses = []
    for col_idx, op_idx, val in zip(
        sql["conds"]["column_index"],
        sql["conds"]["operator_index"],
        sql["conds"]["condition"],
    ):
        col_name = cols[col_idx]
        op = cond_ops[op_idx]
        val_str = f"'{val}'" if isinstance(val, str) else str(val)
        where_clauses.append(f"{col_name} {op} {val_str}")

    if where_clauses:
        return f"{select_clause} FROM table WHERE " + " AND ".join(where_clauses)
    return f"{select_clause} FROM table"


class NL2SQLDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        tokenizer: SQLBPETokenizer,
        max_len: int = 256,
    ) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        for src_text, tgt_text in pairs:
            src_ids = tokenizer.encode(src_text, add_bos_eos=True)[:max_len]
            tgt_ids = tokenizer.encode(tgt_text, add_bos_eos=True)[:max_len]
            self.samples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


class BucketBatchSampler(Sampler[List[int]]):
    """Groups sequences of similar lengths to minimize <PAD> token overhead."""

    def __init__(self, dataset: NL2SQLDataset, batch_size: int, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            perm = torch.randperm(len(indices)).tolist()
            indices = [indices[i] for i in perm]

        # Sort within mega-batches of 50x batch_size
        pool_size = self.batch_size * 50
        batches = []
        for i in range(0, len(indices), pool_size):
            pool = indices[i : i + pool_size]
            pool.sort(key=lambda idx: len(self.dataset[idx][0]))
            for j in range(0, len(pool), self.batch_size):
                batches.append(pool[j : j + self.batch_size])

        if self.shuffle:
            batch_perm = torch.randperm(len(batches)).tolist()
            batches = [batches[i] for i in batch_perm]

        yield from batches

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def collate_nl2sql(
    batch: List[Tuple[List[int], List[int]]], pad_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_src = max(len(x[0]) for x in batch)
    max_tgt = max(len(x[1]) for x in batch)

    src_tensor = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt_tensor = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)

    for i, (src, tgt) in enumerate(batch):
        src_tensor[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        tgt_tensor[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)

    return src_tensor, tgt_tensor