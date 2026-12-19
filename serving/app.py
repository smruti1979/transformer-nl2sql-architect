import time
from typing import List
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from src.data.dataset import format_nl2sql_input
from src.data.tokenizer import SQLBPETokenizer
from src.model.transformer import Seq2SeqTransformer

app = FastAPI(title="NL2SQL Transformer Inference Service")


class QueryRequest(BaseModel):
    question: str
    columns: List[str]
    beam_size: int = 1


class QueryResponse(BaseModel):
    sql: str
    latency_ms: float
    tokens_generated: int


# Load artifacts at startup
TOKENIZER = SQLBPETokenizer.load("artifacts/bpe_tokenizer.json")
CKPT = torch.load("artifacts/best.pt", map_location="cpu", weights_only=False)
MODEL = Seq2SeqTransformer(CKPT["config"])
MODEL.load_state_dict(CKPT["model_state"])
MODEL.eval()


@app.post("/generate", response_model=QueryResponse)
def generate_sql(req: QueryRequest) -> QueryResponse:
    prompt = format_nl2sql_input(req.question, req.columns)
    src_ids = torch.tensor([TOKENIZER.encode(prompt)], dtype=torch.long)

    t0 = time.perf_counter()
    if req.beam_size > 1:
        out_ids = MODEL.generate_beam_search(src_ids, beam_size=req.beam_size, max_new_tokens=96)
    else:
        out_ids = MODEL.generate_greedy(src_ids, max_new_tokens=96, use_cache=True)
    latency_ms = (time.perf_counter() - t0) * 1000

    token_list = out_ids[0].tolist()
    sql_str = TOKENIZER.decode(token_list, skip_special_tokens=True)

    return QueryResponse(
        sql=sql_str,
        latency_ms=round(latency_ms, 2),
        tokens_generated=len(token_list),
    )