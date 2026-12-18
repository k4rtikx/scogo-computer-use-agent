"""Prefix-cached GRPO for verifiable 1080P screenshot tasks.

Each task screenshot/image prefix is prefilled once per group; G compact
actions are sampled from cloned KV caches, verified against the task bbox/key
target, and the LoRA policy is updated on the short suffix with a k3 KL anchor
to the frozen base (adapter-disabled) policy. No backprop through visual
prefix tokens keeps native 1080P RL feasible on a 16 GB GPU.
"""
from __future__ import annotations
import argparse, copy, gc, json, math, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for p in (REPO, TRAINING_DIR):
    sys.path.insert(0, str(p))

import torch  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration  # noqa: E402

from adapter_metadata import save_adapter  # noqa: E402
from omni_common import build_messages  # noqa: E402
from omni_lora import lora_targets, trainable_by_branch  # noqa: E402
from openskydive.omni_images import configure_image_pixels, omit_audio_tower  # noqa: E402
from openskydive.compact import parse_compact_commands  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def group_advantages(rewards, eps=1e-4):
    n = float(len(rewards))
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    if math.sqrt(var) <= eps:
        return [0.0] * len(rewards)
    std = math.sqrt(var)
    return [(r - mean) / (std + eps) for r in rewards]


def hit(pt, box, margin=4):
    if pt is None or not box:
        return False
    x, y = pt
    x1, y1, x2, y2 = box
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def point_box_distance(pt, box):
    x, y = pt
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 - y, 0, y - y2)
    return math.hypot(dx, dy)


def verify_reward(raw, rec, width, height):
    """Binary success (1.0) with dense localization shaping for near misses."""
    try:
        actions = parse_compact_commands(raw, width, height)
    except Exception:
        return 0.0
    if not actions:
        return 0.0
    a = actions[0]
    target = rec["target"]["action"]
    ta = target.get("type")
    if ta in ("click", "double_click", "right_click"):
        if a.type != ta or a.x is None or a.y is None:
            return 0.0
        box = rec.get("bbox")
        if hit((int(a.x), int(a.y)), box, 4):
            return 1.0
        if not box:
            return 0.0
        dist = point_box_distance((int(a.x), int(a.y)), box)
        return round(0.25 * max(0.0, 1.0 - dist / 300.0), 5)
    if ta == "key":
        ok = a.type == "key" and str(a.keys or "").strip().lower() == str(target.get("keys") or "").strip().lower()
        return 1.0 if ok else 0.0
    if ta == "type":
        ok = a.type == "type" and str(a.text or "") == str(target.get("text") or "")
        return 1.0 if ok else 0.0
    return 1.0 if a.type == ta else 0.0


def sample_token(logits, temperature, top_p):
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 0.999:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        if sorted_probs.sum() <= 0:
            sorted_probs[0] = 1.0
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs / sorted_probs.sum())
    return int(torch.multinomial(probs, 1).item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--init-adapter", default="")
    p.add_argument("--tasks", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--results", default="")
    p.add_argument("--status", default="")
    p.add_argument("--image-max-pixels", type=int, default=2359296)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--tasks-per-iter", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tasks", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status) if args.status else out_dir / "status.json"
    results_path = Path(args.results) if args.results else out_dir / "results.json"
    status = {"stage": "load", "updated_at": time.time()}

    def update(**kw):
        status.update(kw); status["updated_at"] = time.time()
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    update()
    data_root = Path(args.image_root)
    records = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    supported = []
    for r in records:
        if (r.get("target_kind", "single") != "single" or r.get("audio") or r.get("prev_image")
                or r.get("history")):
            continue
        if not (r.get("target") or {}).get("action"):
            continue
        supported.append(r)
    records = supported
    if args.max_tasks:
        random.Random(args.seed).shuffle(records)
        records = records[:args.max_tasks]
    log(f"RL tasks={len(records)} images={len({r['image'] for r in records})}")

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    configure_image_pixels(processor, args.image_max_pixels)
    tok = processor.tokenizer
    image_token_id = int(processor.image_token_id)
    eos_id = tok.eos_token_id
    im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
    stop_ids = {int(x) for x in (eos_id, im_end_id) if isinstance(x, int) and x >= 0}

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True, local_files_only=True,
    )
    omitted = omit_audio_tower(model)
    if args.init_adapter:
        log(f"merging init adapter {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter)
        model = model.merge_and_unload()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        **lora_targets("none"), bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    base = model.get_base_model()
    core = base.model
    lm_head = model.get_output_embeddings()
    embed = model.get_input_embeddings()
    trainable = [x for x in model.parameters() if x.requires_grad]
    log(f"audio_omitted_mib={omitted / 2**20:.1f} trainable={sum(x.numel() for x in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    total_steps = max(1, int(args.iterations))
    warmup = max(1, min(5, total_steps // 10))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / warmup
        progress = min(1.0, float(step - warmup + 1) / max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def build_prompt(rec):
        msgs = build_messages(rec, data_root, include_target=False, compact=True)
        enc = processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        pv = enc["pixel_values"].to(device, dtype=torch.bfloat16)
        grid = enc["image_grid_thw"].to(device)
        pos, _ = core.get_rope_index(ids, grid, None, attn, False, None, None)
        return ids, attn, pv, grid, pos

    @torch.inference_mode()
    def sample_group(prep, k):
        cache0, logits0, attn0, start_pos = prep
        results = []
        for _ in range(k):
            cache = copy.deepcopy(cache0)
            logits = logits0
            attn = attn0
            cur_pos = start_pos
            gen = []
            for _step in range(args.max_new_tokens):
                tid = sample_token(logits[0], args.temperature, args.top_p)
                if tid in stop_ids:
                    break
                gen.append(tid)
                text = tok.decode(gen, skip_special_tokens=True)
                if "\n" in text:
                    break
                tok_t = torch.tensor([[tid]], dtype=torch.long, device=device)
                attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=device)], dim=1)
                tok_pos = torch.full((3, 1, 1), cur_pos, dtype=torch.long, device=device)
                out = base.model(input_ids=tok_t, attention_mask=attn, position_ids=tok_pos, cache=cache, use_cache=True)
                logits = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
                cur_pos += 1
            raw = tok.decode(gen, skip_special_tokens=True).strip()
            results.append((gen, raw))
            del cache
        return results

    all_stats = []
    t_start = time.time()
    update(stage="train", iteration=0, total_iterations=total_steps, tasks=len(records))
    order = list(range(len(records)))
    random.shuffle(order)
    cursor = 0
    for iteration in range(1, total_steps + 1):
        if cursor + args.tasks_per_iter > len(order):
            random.shuffle(order); cursor = 0
        batch_idx = order[cursor:cursor + args.tasks_per_iter]
        cursor += args.tasks_per_iter
        optimizer.zero_grad(set_to_none=True)
        active_rollouts = 0
        metrics = {"rewards": [], "successes": [], "turns": 0, "active_turns": 0, "kl": 0.0, "pg": 0.0, "skipped_groups": 0}
        nll_total = 0.0
        for idx in batch_idx:
            rec = records[idx]
            t_task = time.time()
            ids, attn, pv, grid, pos = build_prompt(rec)
            model.eval()
            with torch.no_grad():
                out = base.model(
                    input_ids=ids, attention_mask=attn, position_ids=pos,
                    pixel_values=pv, image_grid_thw=grid, use_cache=True,
                )
                prompt_cache = out.cache
                first_logits = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].detach()
            t_prefill = time.time()
            start_pos = int(pos.max().item()) + 1
            samples = sample_group((prompt_cache, first_logits, attn, start_pos), args.group_size)
            t_sample = time.time()
            del prompt_cache, first_logits, out
            width, height = [int(x) for x in (rec.get("screen_size") or [1280, 800])]
            rewards = []
            raws = []
            for gen, raw in samples:
                r = verify_reward(raw, rec, width, height)
                rewards.append(float(r))
                raws.append(raw)
            advs = group_advantages(rewards)
            log(f"  task {idx} prefill={t_prefill-t_task:.1f}s sample={t_sample-t_prefill:.1f}s "
                f"lens={[len(g) for g,_ in samples]} rewards={[round(r,3) for r in rewards]} "
                f"raws={[r[:70] for _,r in samples]}")
            metrics["rewards"].extend(rewards)
            metrics["successes"].extend([bool(r >= 0.999) for r in rewards])
            metrics["turns"] += len(samples)
            if not any(abs(a) > 1e-8 for a in advs):
                metrics["skipped_groups"] += 1
                continue
            # Shared image/system prefix cache for update and reference KL.
            ipos = (ids[0] == image_token_id).nonzero().flatten()
            prefix_len = int(ipos[-1].item()) + 1
            prefix_ids = ids[:, :prefix_len].contiguous()
            prompt_suffix = ids[:, prefix_len:].contiguous()
            prefix_pos = pos[:, :, :prefix_len].contiguous()
            model.eval()
            with torch.no_grad():
                pref = base.model(
                    input_ids=prefix_ids, attention_mask=torch.ones_like(prefix_ids),
                    position_ids=prefix_pos, pixel_values=pv, image_grid_thw=grid, use_cache=True,
                )
                cache_policy = pref.cache
                del pref
                with model.disable_adapter():
                    pref_r = base.model(
                        input_ids=prefix_ids, attention_mask=torch.ones_like(prefix_ids),
                        position_ids=prefix_pos, pixel_values=pv, image_grid_thw=grid, use_cache=True,
                    )
                    cache_ref = pref_r.cache
                    del pref_r
            P = int(prompt_suffix.shape[1])
            for (gen, raw), reward, adv in zip(samples, rewards, advs):
                if abs(adv) <= 1e-8 or not gen:
                    continue
                response_ids = torch.tensor([gen], dtype=torch.long, device=device)
                R = len(gen)
                suffix_ids = torch.cat([prompt_suffix, response_ids], dim=1)
                full_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
                full_attn = torch.ones_like(full_ids)
                full_pos, _ = core.get_rope_index(full_ids, grid, None, full_attn, False, None, None)
                suffix_pos = full_pos[:, :, prefix_len:].contiguous()
                # Reference logprobs (frozen base, no grad).
                model.eval()
                with torch.no_grad():
                    ref_cache = copy.deepcopy(cache_ref)
                    ref_out = base.model(
                        inputs_embeds=embed(suffix_ids), attention_mask=full_attn,
                        position_ids=suffix_pos, cache=ref_cache, use_cache=True,
                    )
                    ref_logits = lm_head(ref_out.last_hidden_state[:, P - 1:P - 1 + R, :])
                    ref_lp = torch.log_softmax(ref_logits.float(), dim=-1).gather(
                        2, response_ids.unsqueeze(-1)).squeeze(-1)
                    del ref_cache, ref_out, ref_logits
                # Policy suffix forward with gradients.
                model.train()
                pol_cache = copy.deepcopy(cache_policy)
                pol_out = base.model(
                    inputs_embeds=embed(suffix_ids), attention_mask=full_attn,
                    position_ids=suffix_pos, cache=pol_cache, use_cache=True,
                )
                pol_logits = lm_head(pol_out.last_hidden_state[:, P - 1:P - 1 + R, :])
                new_lp = torch.log_softmax(pol_logits.float(), dim=-1).gather(
                    2, response_ids.unsqueeze(-1)).squeeze(-1)
                # ratio=1 at on-policy sampling; PPO clip surrogate reduces to -adv*logp.
                pg_loss = -float(adv) * new_lp.mean()
                diff = torch.clamp(ref_lp - new_lp, min=-20.0, max=20.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                loss = pg_loss + float(args.kl_coef) * kl
                if not torch.isfinite(loss):
                    del pol_cache, pol_out, pol_logits, new_lp, loss
                    continue
                (loss / max(1, args.tasks_per_iter * args.group_size)).backward()
                metrics["active_turns"] += 1
                metrics["kl"] += float(kl.detach())
                metrics["pg"] += float(pg_loss.detach())
                nll_total += float((-new_lp.detach().mean()).item())
                del pol_cache, pol_out, pol_logits, new_lp, loss, suffix_ids, full_ids, full_attn, full_pos, suffix_pos
            del cache_policy, cache_ref, prompt_suffix, prefix_ids, prefix_pos, pv, grid, ids, attn, pos
            log(f"  task {idx} update_done elapsed={time.time()-t_task:.1f}s")
            gc.collect()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0)) if metrics["active_turns"] else 0.0
        optimizer.step(); scheduler.step()
        active = max(1, metrics["active_turns"])
        row = {
            "iteration": iteration,
            "tasks": args.tasks_per_iter,
            "rollouts": len(metrics["rewards"]),
            "success_rate": round(sum(metrics["successes"]) / max(1, len(metrics["rewards"])), 4),
            "mean_reward": round(sum(metrics["rewards"]) / max(1, len(metrics["rewards"])), 4),
            "active_turns": metrics["active_turns"],
            "skipped_groups": metrics["skipped_groups"],
            "pg_loss": round(metrics["pg"] / active, 5),
            "kl": round(metrics["kl"] / active, 5),
            "nll": round(nll_total / active, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "elapsed_s": round(time.time() - t_start, 1),
            "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        }
        all_stats.append(row)
        update(stage="train", iteration=iteration, total_iterations=total_steps, last=row)
        if iteration % 1 == 0:
            log(f"iter {iteration}/{total_steps} succ={row['success_rate']:.3f} "
                f"active={row['active_turns']}/{row['rollouts']} pg={row['pg_loss']:.4f} "
                f"kl={row['kl']:.4f} gnorm={row['grad_norm']:.3f} elapsed={row['elapsed_s']:.0f}s")
        if args.save_every and iteration % args.save_every == 0:
            save_adapter(model, processor, out_dir / f"checkpoint-{iteration}", image_max_pixels=args.image_max_pixels)
            log(f"saved checkpoint-{iteration}")
        torch.cuda.empty_cache()
    save_adapter(model, processor, out_dir / "final", image_max_pixels=args.image_max_pixels)
    summary = {
        "model": args.model, "init_adapter": args.init_adapter, "tasks_file": str(args.tasks),
        "tasks": len(records), "iterations": total_steps, "tasks_per_iter": args.tasks_per_iter,
        "group_size": args.group_size, "temperature": args.temperature, "top_p": args.top_p,
        "lr": args.lr, "kl_coef": args.kl_coef, "image_max_pixels": args.image_max_pixels,
        "elapsed_s": round(time.time() - t_start, 1), "history": all_stats,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    update(stage="done", done_flag=True, elapsed_s=summary["elapsed_s"])
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
