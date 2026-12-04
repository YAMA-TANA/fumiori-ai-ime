"""Train the 70M Multi-Slot dual encoder on sentence-level listwise targets."""

from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reuse the project's Windows-compatible Transformers import.
from scripts.train_70m_dual_encoder import AutoTokenizer, ModernBertModel, LoraConfig, get_peft_model
from ranker.multislot import pack_slots
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from peft import get_peft_model_state_dict, set_peft_model_state_dict


class MultiSlotEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.slot_head = nn.Linear(width, width)
        self.candidate_head = nn.Linear(width, width)
        for head in (self.slot_head, self.candidate_head):
            nn.init.eye_(head.weight)
            nn.init.zeros_(head.bias)

    def hidden(self, ids, mask):
        return self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state

    def queries(self, ids, mask, indices):
        slots = self.hidden(ids, mask)[indices[:, 0], indices[:, 1]]
        return F.normalize(self.slot_head(F.layer_norm(slots, (slots.shape[-1],))).float())

    def candidates(self, ids, mask):
        hidden = self.hidden(ids, mask)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return F.normalize(self.candidate_head(F.layer_norm(pooled, (pooled.shape[-1],))).float())


def make_batch(samples, tokenizer):
    rows, indices, words, targets, teachers = [], [], {}, [], []
    for row, sample in enumerate(samples):
        slots = sample["slots"]
        ids, positions = pack_slots(
            tokenizer, sample.get("preceding_text", ""),
            [slot["read"] for slot in slots], sample.get("following_text", ""),
        )
        rows.append(torch.tensor(ids))
        for position, slot in zip(positions, slots):
            candidates = slot["candidates"][:10]
            if len(candidates) < 2:
                continue
            indices.append((row, position))
            targets.append([words.setdefault(word, len(words)) for word in candidates])
            teachers.append(slot.get("teacher_probs"))

    input_ids = pad_sequence(rows, batch_first=True, padding_value=tokenizer.pad_token_id)
    candidate_ids = tokenizer(list(words), padding=True, truncation=True, max_length=24, return_tensors="pt")
    candidate_indices = pad_sequence([torch.tensor(row) for row in targets], batch_first=True, padding_value=-1)
    soft = torch.zeros(candidate_indices.shape, dtype=torch.float32)
    for row, teacher in enumerate(teachers):
        if teacher is not None:
            teacher = torch.tensor(teacher, dtype=torch.float32)
            if len(teacher) != len(targets[row]) or not torch.isfinite(teacher).all() or teacher.min() < 0 or teacher.sum() <= 0:
                raise ValueError("invalid teacher_probs")
            soft[row, :len(teacher)] = teacher / teacher.sum()
    return (
        input_ids, input_ids.ne(tokenizer.pad_token_id).long(), torch.tensor(indices),
        candidate_ids.input_ids, candidate_ids.attention_mask, candidate_indices, soft,
    )


def run_scores(model, batch, device):
    ids, mask, indices, candidate_ids, candidate_mask, groups, soft = (
        t.to(device) for t in batch
    )
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        queries = model.queries(ids, mask, indices)
        candidates = model.candidates(candidate_ids, candidate_mask)
        scores = torch.einsum("sd,skd->sk", queries, candidates[groups.clamp_min(0)])
    return scores.float().masked_fill(groups < 0, -1e4), indices[:, 0], soft


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    correct = exact = total = sentences = 0
    for batch in loader:
        scores, indices, _ = run_scores(model, batch, device)
        right = scores.argmax(dim=1).eq(0)
        correct += int(right.sum())
        total += len(right)
        count = batch[0].size(0)
        exact += count - len(torch.unique(indices[~right]))
        sentences += count
    model.train()
    return {"correct": correct, "slots": total, "exact": exact, "sentences": sentences}


def copy_trainable_state(model):
    weights = get_peft_model_state_dict(model.backbone)
    heads = {
        name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
        for name in ("slot_head", "candidate_head")
    }
    return {key: value.detach().cpu().clone() for key, value in weights.items()}, heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--base", type=Path)
    checkpoint.add_argument("--resume", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--score-margin", type=float, default=0.0)
    parser.add_argument("--hardest-slot-weight", type=float, default=0.0)
    parser.add_argument("--lora-layers", type=int)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-limit", type=int, default=192)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--snapshot-best", type=Path)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--select-trained", action="store_true")
    args = parser.parse_args()
    base = args.resume or args.base
    if base.resolve() == args.output.resolve():
        parser.error("output must not replace the source checkpoint")
    if args.learning_rate <= 0 or args.validation_interval < 1 or args.validation_limit < 1:
        parser.error("learning rate and validation sizes must be positive")
    if args.patience < 0 or ((args.snapshot_best or args.patience) and not args.validation):
        parser.error("snapshot and early stopping require validation; patience cannot be negative")
    if not 0 <= args.hardest_slot_weight <= 1:
        parser.error("hardest-slot-weight must be between zero and one")

    torch.manual_seed(24)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    backbone = ModernBertModel.from_pretrained(
        base, attn_implementation="sdpa", local_files_only=True,
    )
    encoder = get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, target_modules=["Wqkv", "Wo", "Wi"], lora_dropout=0.05,
    ))
    layers = args.lora_layers or (backbone.config.num_hidden_layers + 1) // 2
    if not 1 <= layers <= backbone.config.num_hidden_layers:
        parser.error("lora-layers must fit the backbone")
    for name, parameter in encoder.named_parameters():
        if "lora_" in name and ".layers." in name:
            layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            parameter.requires_grad_(layer >= backbone.config.num_hidden_layers - layers)
    model = MultiSlotEncoder(encoder).to(device)
    if args.resume:
        heads = torch.load(args.resume / "heads.pt", map_location="cpu", weights_only=True)
        for name, state in heads.items():
            getattr(model, name).load_state_dict(state)
    with args.dataset.open(encoding="utf-8") as handle:
        samples = [json.loads(line) for line in handle if line.strip()]
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda rows: make_batch(rows, tokenizer))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    validation = None
    best = None
    history = []
    step = 0
    unimproved = 0
    if args.validation:
        with args.validation.open(encoding="utf-8") as source:
            valid_samples = [json.loads(line) for line in islice(filter(str.strip, source), args.validation_limit)]
        validation = DataLoader(valid_samples, batch_size=args.batch_size,
                                collate_fn=lambda rows: make_batch(rows, tokenizer))

    def measure():
        nonlocal best, unimproved
        result = validate(model, validation, device)
        history.append({"step": step, **result})
        print(f"validation step {step} {json.dumps(result)}", flush=True)
        selection = (result["correct"], result["exact"])
        if step == 0 and args.select_trained:
            return
        if best is None or selection > best[0]:
            best = selection, step, copy_trainable_state(model)
            unimproved = 0
            if args.snapshot_best:
                adapter, heads = best[2]
                args.snapshot_best.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.snapshot_best.with_suffix(".tmp")
                torch.save({"base": str(base.resolve()), "step": step, "adapter": adapter, "heads": heads}, temporary)
                temporary.replace(args.snapshot_best)
        else:
            unimproved += 1

    if validation is not None:
        measure()

    stop = False
    for _ in range(args.epochs):
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            scores, row_indices, soft = run_scores(model, batch, device)
            logits = scores / 0.07
            slot_loss = F.cross_entropy(
                logits, torch.zeros(scores.size(0), dtype=torch.long, device=device),
                reduction="none",
            )
            loss = slot_loss.mean()
            if args.hardest_slot_weight:
                hardest = slot_loss.new_zeros(batch[0].size(0))
                hardest = hardest.scatter_reduce(0, row_indices, slot_loss, reduce="amax")
                loss = torch.lerp(loss, hardest.mean(), args.hardest_slot_weight)
            if args.score_margin > 0:
                gap = scores[:, 0] - scores[:, 1:].amax(dim=1)
                loss = loss + 2.0 * F.relu(args.score_margin - gap).mean()
            labeled = soft.sum(dim=1) > 0
            if labeled.any():
                loss = loss + 0.3 * F.kl_div(
                    logits[labeled].log_softmax(dim=1), soft[labeled], reduction="batchmean",
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"{device} step {step} loss={loss.item():.4f}", flush=True)
            if validation is not None and step % args.validation_interval == 0:
                measure()
            stop = bool((args.max_steps and step >= args.max_steps) or
                        (args.patience and unimproved >= args.patience))
            if stop:
                break
        if stop:
            break
    if validation is not None and history[-1]["step"] != step:
        measure()
    selected = step
    if best is not None:
        _, selected, (weights, heads) = best
        set_peft_model_state_dict(encoder, weights)
    else:
        _, heads = copy_trainable_state(model)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(heads, args.output / "heads.pt")
    encoder.merge_and_unload().save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "training_metrics.json").write_text(
        json.dumps({"steps": step, "selected_step": selected, "validation": history}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

