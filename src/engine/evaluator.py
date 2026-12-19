import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.data.dataset import format_nl2sql_input, wikisql_to_sql_string
from src.data.tokenizer import SQLBPETokenizer
from src.model.transformer import Seq2SeqTransformer


@dataclass
class EvaluationReport:
    total_samples: int
    exact_match_acc: float
    execution_acc: float
    syntax_valid_rate: float
    avg_latency_ms: float

    def summary(self) -> str:
        return (
            f"Samples: {self.total_samples} | "
            f"Execution Acc: {self.execution_acc:.2f}% | "
            f"Exact Match: {self.exact_match_acc:.2f}% | "
            f"Valid SQL: {self.syntax_valid_rate:.2f}% | "
            f"Avg Latency: {self.avg_latency_ms:.2f} ms"
        )


class SQLiteWikiSQLEvaluator:
    """Executes predicted SQL against in-memory SQLite tables to measure true semantic accuracy."""

    AGG_FUNCS = {"MAX", "MIN", "COUNT", "SUM", "AVG"}

    def __init__(
        self,
        model: Seq2SeqTransformer,
        tokenizer: SQLBPETokenizer,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @staticmethod
    def _sanitize_identifier(name: str, idx: int) -> str:
        """Converts arbitrary WikiSQL column headers into safe SQLite column identifiers."""
        cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        if not cleaned or cleaned[0].isdigit():
            cleaned = f"col_{idx}_{cleaned}"
        return f"c_{idx}_{cleaned}"

    @staticmethod
    def _coerce_cell(val: Any, col_type: str) -> Any:
        """Coerces WikiSQL cell values into numeric types when schema type is 'real'."""
        if val is None:
            return None
        if col_type == "real":
            try:
                return float(str(val).replace(",", "").strip())
            except ValueError:
                return str(val).strip().lower()
        return str(val).strip().lower()

    def _build_in_memory_db(
        self, headers: List[str], types: List[str], rows: List[List[Any]]
    ) -> Tuple[sqlite3.Connection, Dict[str, str]]:
        """Creates an in-memory SQLite table and returns (connection, raw_col_to_safe_col_map)."""
        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()

        col_map: Dict[str, str] = {}
        col_defs: List[str] = []

        for idx, (raw_name, col_type) in enumerate(zip(headers, types)):
            safe_name = self._sanitize_identifier(raw_name, idx)
            # Map lowercase raw header -> safe SQLite column name
            col_map[raw_name.strip().lower()] = safe_name
            sql_type = "REAL" if col_type == "real" else "TEXT"
            col_defs.append(f'"{safe_name}" {sql_type}')

        cursor.execute(f"CREATE TABLE data_table ({', '.join(col_defs)})")

        placeholders = ", ".join(["?"] * len(headers))
        coerced_rows = [
            [self._coerce_cell(cell, ctype) for cell, ctype in zip(row, types)]
            for row in rows
        ]
        cursor.executemany(f"INSERT INTO data_table VALUES ({placeholders})", coerced_rows)
        conn.commit()
        return conn, col_map

    def _rewrite_query_for_sqlite(
        self, sql_query: str, col_map: Dict[str, str]
    ) -> str:
        """Maps canonical 'FROM table' and raw column names onto safe SQLite identifiers."""
        query = sql_query.strip()
        # Replace canonical table name with SQLite table name
        query = re.sub(r"\bFROM\s+table\b", "FROM data_table", query, flags=re.IGNORECASE)

        # Sort column names longest-first so multi-word headers match before substrings
        for raw_col in sorted(col_map.keys(), key=len, reverse=True):
            safe_col = col_map[raw_col]
            pattern = re.compile(rf"(?<![\w\"']){re.escape(raw_col)}(?![\w\"'])", re.IGNORECASE)
            query = pattern.sub(f'"{safe_col}"', query)

        # Normalize string literal comparisons to lowercase to match coerced TEXT cells
        query = re.sub(
            r"=\s*'([^']*)'",
            lambda m: f"= '{m.group(1).strip().lower()}'",
            query,
        )
        return query

    @staticmethod
    def _normalize_result_set(rows: List[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
        """Normalizes SQLite output rows for order-independent comparison."""
        normalized = []
        for row in rows:
            norm_row = tuple(
                round(v, 4) if isinstance(v, float) else (str(v).strip().lower() if v is not None else None)
                for v in row
            )
            normalized.append(norm_row)
        return sorted(normalized, key=lambda r: str(r))

    def execute_pair(
        self, example: Dict[str, Any], pred_sql: str, gold_sql: str
    ) -> Tuple[bool, bool]:
        """Executes both gold and predicted SQL on the example's table.

        Returns:
            (is_syntax_valid, is_execution_match)
        """
        table = example["table"]
        conn, col_map = self._build_in_memory_db(
            headers=table["header"],
            types=table["types"],
            rows=table["rows"],
        )

        try:
            cursor = conn.cursor()

            gold_exec_sql = self._rewrite_query_for_sqlite(gold_sql, col_map)
            cursor.execute(gold_exec_sql)
            gold_res = self._normalize_result_set(cursor.fetchall())

            pred_exec_sql = self._rewrite_query_for_sqlite(pred_sql, col_map)
            cursor.execute(pred_exec_sql)
            pred_res = self._normalize_result_set(cursor.fetchall())

            return True, (pred_res == gold_res)
        except sqlite3.Error:
            return False, False
        finally:
            conn.close()

    @torch.inference_mode()
    def evaluate_dataset(
        self,
        dataset_split: Any,
        max_samples: Optional[int] = 1000,
        beam_size: int = 1,
        max_new_tokens: int = 96,
    ) -> EvaluationReport:
        """Runs end-to-end generation + SQLite execution benchmarking on a WikiSQL split."""
        import time

        total = len(dataset_split) if max_samples is None else min(len(dataset_split), max_samples)
        exact_matches = 0
        exec_matches = 0
        syntax_valid = 0
        total_latency_ms = 0.0

        for idx in range(total):
            ex = dataset_split[idx]
            src_text = format_nl2sql_input(ex["question"], ex["table"]["header"])
            gold_sql = wikisql_to_sql_string(ex)

            src_ids = torch.tensor(
                [self.tokenizer.encode(src_text)], dtype=torch.long, device=self.device
            )

            t0 = time.perf_counter()
            if beam_size > 1:
                out_ids = self.model.generate_beam_search(
                    src_ids, beam_size=beam_size, max_new_tokens=max_new_tokens
                )
            else:
                out_ids = self.model.generate_greedy(
                    src_ids, max_new_tokens=max_new_tokens, use_cache=True
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_latency_ms += (time.perf_counter() - t0) * 1000.0

            pred_sql = self.tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)

            if pred_sql.strip().lower() == gold_sql.strip().lower():
                exact_matches += 1

            is_valid, is_exec_match = self.execute_pair(ex, pred_sql, gold_sql)
            if is_valid:
                syntax_valid += 1
            if is_exec_match:
                exec_matches += 1

        return EvaluationReport(
            total_samples=total,
            exact_match_acc=(exact_matches / max(total, 1)) * 100.0,
            execution_acc=(exec_matches / max(total, 1)) * 100.0,
            syntax_valid_rate=(syntax_valid / max(total, 1)) * 100.0,
            avg_latency_ms=total_latency_ms / max(total, 1),
        )