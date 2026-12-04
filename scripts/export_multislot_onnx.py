"""Export a Multi-Slot backbone and its two projection heads."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_70m_dual_encoder import AutoTokenizer, ModernBertModel, LoraConfig, get_peft_model
from ranker.multislot import pack_slots
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from peft import set_peft_model_state_dict


class HiddenStates(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def export_graph(wrapper, inputs, graph):
    with torch.inference_mode():
        torch.onnx.export(
            wrapper, inputs, graph,
            input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "last_hidden_state": {0: "batch", 1: "sequence"},
            },
            opset_version=18, dynamo=False,
        )


def store_fp16_embeddings(path):
    """Keep the large embedding table compact while the INT8 graph runs in FP32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path)
    table = next(
        initializer for initializer in model.graph.initializer
        if initializer.name.endswith(".tok_embeddings.weight")
    )
    consumers = [node for node in model.graph.node if table.name in node.input]
    if len(consumers) != 1 or consumers[0].op_type != "Gather":
        raise ValueError("Unexpected consumers of the token embedding table")
    gather = consumers[0]
    output = gather.output[0]
    gather.output[0] = output + "_fp16"
    index = next(i for i, node in enumerate(model.graph.node) if node is gather)
    model.graph.node.insert(index + 1, helper.make_node(
        "Cast", [gather.output[0]], [output], to=TensorProto.FLOAT,
    ))
    table.CopyFrom(numpy_helper.from_array(
        numpy_helper.to_array(table).astype(np.float16), name=table.name,
    ))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    precision = torch.float16 if args.precision == "fp16" else torch.float32
    snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=True) if args.snapshot else None
    checkpoint = Path(snapshot["base"]) if snapshot else args.checkpoint
    backbone = ModernBertModel.from_pretrained(
        checkpoint, torch_dtype=torch.float32 if snapshot else precision, attn_implementation="sdpa",
        local_files_only=True,
    )
    if snapshot:
        adapted = get_peft_model(backbone, LoraConfig(
            r=8, lora_alpha=16, target_modules=["Wqkv", "Wo", "Wi"], lora_dropout=0.05,
        ))
        set_peft_model_state_dict(adapted, snapshot["adapter"])
        backbone = adapted.merge_and_unload().to(precision)
    backbone = backbone.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    wrapper = HiddenStates(backbone).eval()
    ids, positions = pack_slots(tokenizer, "", ["つきと", "ちきゅうの", "きょりを", "はかる"], "")
    input_ids = torch.tensor([ids], device=device)
    attention_mask = torch.ones_like(input_ids)

    args.output.mkdir(parents=True, exist_ok=True)
    graph = args.output / f"dual-encoder-v2-70m-{args.precision}.onnx"
    with torch.inference_mode():
        expected = wrapper(input_ids, attention_mask).float().cpu().numpy()
    if args.precision == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        with TemporaryDirectory(dir=args.output) as directory:
            full = Path(directory) / "backbone-fp32.onnx"
            export_graph(wrapper, (input_ids, attention_mask), full)
            quantize_dynamic(full, graph, op_types_to_quantize=["MatMul"],
                             per_channel=True, weight_type=QuantType.QInt8)
        store_fp16_embeddings(graph)
    else:
        export_graph(wrapper, (input_ids, attention_mask), graph)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {
        "input_ids": input_ids.cpu().numpy(), "attention_mask": attention_mask.cpu().numpy(),
    })[0].astype(np.float32)
    if args.precision == "fp16":
        np.testing.assert_allclose(actual[0, positions], expected[0, positions], atol=0.10, rtol=0.04)
    else:
        a, b = actual[0, positions], expected[0, positions]
        cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        if not np.all(cosine >= 0.98):
            raise ValueError(f"Model quantization failed reference check: {cosine.tolist()}")
    heads = snapshot["heads"] if snapshot else torch.load(
        checkpoint / "heads.pt", map_location="cpu", weights_only=True,
    )
    np.savez(
        args.output / "proj_heads.npz",
        **{f"{name}_{param}": value.detach().numpy().astype(np.float16)
           for name, state in heads.items() for param, value in state.items()},
    )
    shutil.copy2(checkpoint / "tokenizer.json", args.output / "tokenizer.json")
    print(f"ONNX CPU reference check passed: {graph.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

