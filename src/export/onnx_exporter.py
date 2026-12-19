from pathlib import Path
import torch
from src.model.transformer import Seq2SeqTransformer


class EncoderWrapper(torch.nn.Module):
    def __init__(self, model: Seq2SeqTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, src_ids: torch.Tensor) -> torch.Tensor:
        return self.model.encode(src_ids)


class DecoderWrapper(torch.nn.Module):
    def __init__(self, model: Seq2SeqTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, tgt_ids: torch.Tensor, encoder_out: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.model.decode(tgt_ids=tgt_ids, encoder_out=encoder_out, use_cache=False)
        return logits


def export_to_onnx(model: Seq2SeqTransformer, output_dir: str = "artifacts/onnx") -> None:
    model.eval().cpu()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dummy_src = torch.randint(4, 100, (1, 16), dtype=torch.long)
    dummy_tgt = torch.randint(4, 100, (1, 8), dtype=torch.long)

    enc_wrapper = EncoderWrapper(model)
    torch.onnx.export(
        enc_wrapper,
        (dummy_src,),
        str(out_path / "encoder.onnx"),
        input_names=["src_ids"],
        output_names=["encoder_out"],
        dynamic_axes={"src_ids": {0: "batch", 1: "src_len"}, "encoder_out": {0: "batch", 1: "src_len"}},
        opset_version=17,
    )

    dummy_enc_out = enc_wrapper(dummy_src)
    dec_wrapper = DecoderWrapper(model)
    torch.onnx.export(
        dec_wrapper,
        (dummy_tgt, dummy_enc_out),
        str(out_path / "decoder.onnx"),
        input_names=["tgt_ids", "encoder_out"],
        output_names=["logits"],
        dynamic_axes={
            "tgt_ids": {0: "batch", 1: "tgt_len"},
            "encoder_out": {0: "batch", 1: "src_len"},
            "logits": {0: "batch", 1: "tgt_len"},
        },
        opset_version=17,
    )
    print(f"Exported encoder.onnx and decoder.onnx to {out_path}")