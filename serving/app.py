import time
from typing import List
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel

from src.data.dataset import format_nl2sql_input
from src.data.tokenizer import SQLBPETokenizer

app = FastAPI(title="NL2SQL ONNX Transformer Inference Service")

class QueryRequest(BaseModel):
    question: str
    columns: List[str]
    max_new_tokens: int = 96

class QueryResponse(BaseModel):
    sql: str
    latency_ms: float
    tokens_generated: int

TOKENIZER = SQLBPETokenizer.load("artifacts/bpe_tokenizer.json")
ENC_SESSION = ort.InferenceSession("artifacts/onnx/encoder.onnx", providers=["CPUExecutionProvider"])
DEC_SESSION = ort.InferenceSession("artifacts/onnx/decoder.onnx", providers=["CPUExecutionProvider"])

@app.get("/health")
def health_check():
    return {"status": "healthy", "runtime": "onnxruntime"}

@app.post("/generate", response_model=QueryResponse)
def generate_sql(req: QueryRequest) -> QueryResponse:
    prompt = format_nl2sql_input(req.question, req.columns)
    src_ids = np.array([TOKENIZER.encode(prompt)], dtype=np.int64)

    t0 = time.perf_counter()
    encoder_out = ENC_SESSION.run(None, {"src_ids": src_ids})[0]

    generated = [TOKENIZER.bos_id]
    for _ in range(req.max_new_tokens):
        tgt_ids = np.array([generated], dtype=np.int64)
        logits = DEC_SESSION.run(None, {"tgt_ids": tgt_ids, "encoder_out": encoder_out})[0]
        next_token = int(np.argmax(logits[0, -1, :]))
        generated.append(next_token)
        if next_token == TOKENIZER.eos_id:
            break

    latency_ms = (time.perf_counter() - t0) * 1000
    sql_str = TOKENIZER.decode(generated, skip_special_tokens=True)

    return QueryResponse(
        sql=sql_str,
        latency_ms=round(latency_ms, 2),
        tokens_generated=len(generated) - 1,
    )