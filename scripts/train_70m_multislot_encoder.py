"""Train the 70M Multi-Slot dual encoder on sentence-level listwise targets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reuse the project's Windows-compatible Transformers import.
from scripts.train_70m_dual_encoder import AutoTokenizer, ModernBertModel, LoraConfig, get_peft_model
from ranker.multislot import pack_slots
from scripts.multislot_training_data import assert_disjoint
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from peft import get_peft_model_state_dict, set_peft_model_state_dict


class MultiSlotEncoder(nn.Module):
    def __init__(self, backbone, proj_dim: int | None = None):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        out_dim = int(proj_dim) if proj_dim is not None else width
        self.proj_dim = out_dim
        self.slot_head = nn.Linear(width, out_dim)
        self.candidate_head = nn.Linear(width, out_dim)
        if width == out_dim:
            for head in (self.slot_head, self.candidate_head):
                nn.init.eye_(head.weight)
                nn.init.zeros_(head.bias)
        else:
            # Share an initial semi-orthogonal projection between both heads so
            # pre-trained Dual-Encoder cosine geometry (e.g. ruri-v3-130m 768->384)
            # is preserved at step 0 instead of scrambled by mismatched random maps.
            shared = torch.empty(out_dim, width)
            nn.init.orthogonal_(shared)
            for head in (self.slot_head, self.candidate_head):
                with torch.no_grad():
                    head.weight.copy_(shared)
                    head.bias.zero_()

    def hidden(self, ids, mask):
        return self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state

    def queries(self, ids, mask, indices):
        slots = self.hidden(ids, mask)[indices[:, 0], indices[:, 1]]
        return F.normalize(self.slot_head(F.layer_norm(slots, (slots.shape[-1],))).float())

    def candidates(self, ids, mask):
        hidden = self.hidden(ids, mask)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return F.normalize(self.candidate_head(F.layer_norm(pooled, (pooled.shape[-1],))).float())


def make_batch(samples, tokenizer, max_candidates=10, return_mozc_flags=False, mix_kanji_prob=0.0, rng=None):
    import random as _random
    r = rng if rng is not None else _random
    rows, indices, words, targets, teachers, mozc_gold_flags = [], [], {}, [], [], []
    for row, sample in enumerate(samples):
        slots = sample["slots"]
        slot_inputs = [slot["read"] for slot in slots]
        # Task 3.2 training alignment: for a fraction of multi-slot examples,
        # replace a subset of slots with their gold kanji surface so conditional
        # 2-pass refinement sees zero input distribution shift.
        fixed_mask = [False] * len(slots)
        if mix_kanji_prob > 0.0 and len(slots) >= 2 and r.random() < mix_kanji_prob:
            amb = [i for i, s in enumerate(slots) if len(s["candidates"]) >= 2]
            if len(amb) >= 2:
                # Keep at least 1 ambiguous slot as hiragana to supervise; convert 1..half others to gold kanji
                n_fix = r.randint(1, max(1, len(amb) // 2))
                for fi in r.sample(amb, n_fix):
                    slot_inputs[fi] = slots[fi]["candidates"][0]
                    fixed_mask[fi] = True
        ids, positions = pack_slots(
            tokenizer, sample.get("preceding_text", ""),
            slot_inputs, sample.get("following_text", ""),
        )
        rows.append(torch.tensor(ids))
        for s_idx, (position, slot) in enumerate(zip(positions, slots)):
            if fixed_mask[s_idx]:
                continue
            candidates = slot["candidates"][:max_candidates]
            if len(candidates) < 2:
                continue
            indices.append((row, position))
            targets.append([words.setdefault(word, len(words)) for word in candidates])
            tp = slot.get("teacher_probs")
            teachers.append(tp[:len(candidates)] if tp is not None else None)
            mozc_gold_flags.append(bool(slot.get("mozc_top1_gold", False)))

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
    base_tuple = (
        input_ids, input_ids.ne(tokenizer.pad_token_id).long(), torch.tensor(indices),
        candidate_ids.input_ids, candidate_ids.attention_mask, candidate_indices, soft,
    )
    if return_mozc_flags:
        return (*base_tuple, torch.tensor(mozc_gold_flags, dtype=torch.bool))
    return base_tuple


def run_scores(model, batch, device, amp_dtype=torch.float16):
    ids, mask, indices, candidate_ids, candidate_mask, groups, soft = (
        t.to(device) for t in batch
    )
    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        queries = model.queries(ids, mask, indices)
        candidates = model.candidates(candidate_ids, candidate_mask)
        scores = torch.einsum("sd,skd->sk", queries, candidates[groups.clamp_min(0)])
    return scores.float().masked_fill(groups < 0, -1e4), indices[:, 0], soft


@torch.inference_mode()
def validate(model, loader, device, amp_dtype=torch.float16):
    model.eval()
    correct = exact = total = sentences = 0
    for batch in loader:
        scores, indices, _ = run_scores(model, batch, device, amp_dtype=amp_dtype)
        right = scores.argmax(dim=1).eq(0)
        correct += int(right.sum())
        total += len(right)
        count = batch[0].size(0)
        exact += count - len(torch.unique(indices[~right]))
        sentences += count
    model.train()
    return {"correct": correct, "slots": total, "exact": exact, "sentences": sentences}


def copy_trainable_state(model, full_mode=False):
    if full_mode:
        weights = {
            key: value.detach().cpu().clone()
            for key, value in model.backbone.named_parameters()
            if value.requires_grad
        }
    else:
        weights = {
            key: value.detach().cpu().clone()
            for key, value in get_peft_model_state_dict(model.backbone).items()
        }
    heads = {
        name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
        for name in ("slot_head", "candidate_head")
    }
    return weights, heads


def apply_trainable_state(model, weights, heads, full_mode=False):
    if full_mode:
        params = dict(model.backbone.named_parameters())
        with torch.no_grad():
            for key, tensor in weights.items():
                params[key].copy_(tensor.to(params[key].device, dtype=params[key].dtype))
    else:
        set_peft_model_state_dict(model.backbone, weights)
    for name, state in heads.items():
        getattr(model, name).load_state_dict(state)


def lr_factor(step, total_steps, warmup_steps, schedule):
    if schedule != "cosine" or total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--base", type=Path)
    checkpoint.add_argument("--resume", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-dataset", type=Path, action="append", default=[],
                        help="Additional supervised rows, including real Mozc candidate captures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--teacher-weight", type=float, default=0.15)
    parser.add_argument("--score-margin", type=float, default=0.04)
    parser.add_argument("--hardest-slot-weight", type=float, default=0.35)
    parser.add_argument("--selection", choices=["sentence", "slot"], default="sentence")
    parser.add_argument("--allow-teacher-disagreement", action="store_true",
                        help="Legacy distillation: accept soft targets that contradict gold")
    parser.add_argument("--train-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora-layers", type=int)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--proj-dim", type=int, default=None,
                        help="Output projection dimension (e.g. 384 for 130M 768->384 bottleneck)")
    parser.add_argument("--precision", choices=["auto", "fp16", "bf16"], default="auto")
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
    if args.grad_accum < 1 or args.temperature <= 0 or args.teacher_weight < 0 or args.score_margin < 0:
        parser.error("grad-accum and temperature must be positive; teacher-weight must be non-negative")
    if args.patience < 0 or ((args.snapshot_best or args.patience) and not args.validation):
        parser.error("snapshot and early stopping require validation; patience cannot be negative")
    if not 0 <= args.hardest_slot_weight <= 1:
        parser.error("hardest-slot-weight must be between zero and one")

    torch.manual_seed(24)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and (args.precision == "bf16" or (args.precision == "auto" and torch.cuda.is_bf16_supported()))
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    backbone = ModernBertModel.from_pretrained(
        base, attn_implementation="sdpa", local_files_only=True,
    )
    full_mode = args.train_mode == "full"
    if full_mode:
        encoder = backbone
        layers = args.lora_layers or backbone.config.num_hidden_layers
        if not 1 <= layers <= backbone.config.num_hidden_layers:
            parser.error("lora-layers must fit the backbone")
        min_layer = backbone.config.num_hidden_layers - layers
        for name, parameter in encoder.named_parameters():
            if "tok_embeddings" in name:
                parameter.requires_grad_(args.unfreeze_embeddings)
            elif ".layers." in name:
                layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
                parameter.requires_grad_(layer >= min_layer)
            else:
                parameter.requires_grad_(True)
    else:
        encoder = get_peft_model(backbone, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            target_modules=["Wqkv", "Wo", "Wi"], lora_dropout=0.05,
        ))
        layers = args.lora_layers or (backbone.config.num_hidden_layers + 1) // 2
        if not 1 <= layers <= backbone.config.num_hidden_layers:
            parser.error("lora-layers must fit the backbone")
        for name, parameter in encoder.named_parameters():
            if "lora_" in name and ".layers." in name:
                layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
                parameter.requires_grad_(layer >= backbone.config.num_hidden_layers - layers)
    model = MultiSlotEncoder(encoder, proj_dim=args.proj_dim).to(device)
    if args.resume:
        heads = torch.load(args.resume / "heads.pt", map_location="cpu", weights_only=True)
        for name, state in heads.items():
            getattr(model, name).load_state_dict(state)
    samples = []
    for dataset in [args.dataset, *args.extra_dataset]:
        with dataset.open(encoding="utf-8") as handle:
            samples.extend(json.loads(line) for line in handle if line.strip())
    if not samples:
        parser.error("training dataset is empty")
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda rows: make_batch(rows, tokenizer))
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p for name in ("slot_head", "candidate_head")
        for p in getattr(model, name).parameters() if p.requires_grad
    ]
    head_lr = args.head_lr if args.head_lr is not None else args.learning_rate
    param_groups = [
        {"params": backbone_params, "lr": args.learning_rate, "base_lr": args.learning_rate},
        {"params": head_params, "lr": head_lr, "base_lr": head_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    total_opt_steps = (len(loader) * args.epochs + args.grad_accum - 1) // args.grad_accum
    if args.max_steps:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = int(total_opt_steps * args.warmup_ratio) if args.lr_schedule == "cosine" else 0
    validation = None
    best = None
    history = []
    step = 0
    unimproved = 0
    if args.validation:
        with args.validation.open(encoding="utf-8") as source:
            all_validation = [json.loads(line) for line in source if line.strip()]
        assert_disjoint(samples, all_validation)
        if not all_validation:
            parser.error("validation dataset is empty")
        valid_samples = all_validation[:args.validation_limit]
        validation = DataLoader(valid_samples, batch_size=args.batch_size,
                                collate_fn=lambda rows: make_batch(rows, tokenizer))

    def measure():
        nonlocal best, unimproved
        result = validate(model, validation, device, amp_dtype=amp_dtype)
        history.append({"step": step, **result})
        print(f"validation step {step} {json.dumps(result)}", flush=True)
        selection = ((result["exact"], result["correct"]) if args.selection == "sentence"
                     else (result["correct"], result["exact"]))
        if step == 0 and args.select_trained:
            return
        if best is None or selection > best[0]:
            best = selection, step, copy_trainable_state(model, full_mode=full_mode)
            unimproved = 0
            if args.snapshot_best and not full_mode:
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
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for batch_index, batch in enumerate(loader):
            scores, row_indices, soft = run_scores(model, batch, device, amp_dtype=amp_dtype)
            logits = scores / args.temperature
            slot_loss = F.cross_entropy(
                logits, torch.zeros(scores.size(0), dtype=torch.long, device=device),
                reduction="none",
            )
            # Every sentence gets equal weight, rather than letting long sentences
            # with many ambiguous slots dominate the gradient.
            sentence_count = batch[0].size(0)
            sums = slot_loss.new_zeros(sentence_count).scatter_add(0, row_indices, slot_loss)
            counts = slot_loss.new_zeros(sentence_count).scatter_add(0, row_indices, torch.ones_like(slot_loss))
            active = counts > 0
            loss = (sums[active] / counts[active]).mean()
            if args.hardest_slot_weight:
                hardest = slot_loss.new_zeros(sentence_count)
                hardest = hardest.scatter_reduce(0, row_indices, slot_loss, reduce="amax")
                loss = torch.lerp(loss, hardest[active].mean(), args.hardest_slot_weight)
            if args.score_margin > 0:
                gap = scores[:, 0] - scores[:, 1:].amax(dim=1)
                loss = loss + 2.0 * F.relu(args.score_margin - gap).mean()
            labeled = soft.sum(dim=1) > 0
            if not args.allow_teacher_disagreement:
                # A generic relevance teacher can prefer a wrong homophone.
                # Keep human/corpus gold authoritative; distill only agreeing rows.
                labeled &= soft[:, 0] >= soft.amax(dim=1)
            if labeled.any() and args.teacher_weight > 0:
                loss = loss + args.teacher_weight * F.kl_div(
                    logits[labeled].log_softmax(dim=1), soft[labeled], reduction="batchmean",
                )
            scaled_loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            micro += 1
            remainder = micro % args.grad_accum
            final_batch = epoch == args.epochs - 1 and batch_index == len(loader) - 1
            if remainder and not final_batch:
                continue
            factor = lr_factor(step, total_opt_steps, warmup_steps, args.lr_schedule)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            if use_scaler:
                scaler.unscale_(optimizer)
            if remainder:
                # Do not discard the final partial accumulation window.
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(args.grad_accum / remainder)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"{device} step {step} loss={loss.item():.4f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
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
        apply_trainable_state(model, weights, heads, full_mode=full_mode)
    else:
        _, heads = copy_trainable_state(model, full_mode=full_mode)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(heads, args.output / "heads.pt")
    saved_backbone = encoder if full_mode else encoder.merge_and_unload()
    saved_backbone.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "training_metrics.json").write_text(
        json.dumps({"steps": step, "selected_step": selected, "validation": history,
                    "selection": args.selection, "score_margin": args.score_margin,
                    "hardest_slot_weight": args.hardest_slot_weight,
                    "teacher_weight": args.teacher_weight,
                    "teacher_disagreement": args.allow_teacher_disagreement,
                    "training_rows": len(samples)}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

