"""Prefix-cached pass@1..pass@k sampling evaluation for the 1080P compact policy.

Samples K completions per held-out screenshot task at temperature/top-p,
verifies clicks against target bbox and keys/types exactly, and reports the
unbiased pass@k estimator (1 - C(n-c,k)/C(n,k)) plus sampled pass@1.
"""
from __future__ import annotations
import argparse, collections, copy, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
from PIL import Image

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(TRAINING_DIR))
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from peft import PeftModel
from omni_common import build_messages
from openskydive.omni_images import configure_image_pixels
from openskydive.actions import normalize_action
from openskydive.compact import parse_compact_commands
import eval_retrain_1080 as er


def hit(pt, box, margin=4):
    if pt is None or not box:
        return False
    x, y = pt
    x1, y1, x2, y2 = box
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def sample_token(logits, temperature, top_p):
    if temperature <= 0:
        return int(logits.argmax())
    x = logits.float() / temperature
    probs = torch.softmax(x, dim=-1)
    if top_p < 0.999:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        if sorted_probs.sum() <= 0:
            sorted_probs[0] = 1.0
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs / sorted_probs.sum())
    return int(torch.multinomial(probs, 1).item())


def verify_action(raw, rec, width, height):
    """Parse exactly like production (clamped) and verify functional correctness."""
    try:
        actions = parse_compact_commands(raw, width, height)
    except Exception:
        return False, None, "parse_error"
    if not actions:
        return False, None, "empty"
    a = actions[0]
    target = rec["target"]["action"]
    ta = target.get("type")
    if ta in ("click", "double_click", "right_click"):
        ok = (a.type == ta and a.x is not None and a.y is not None
              and hit((int(a.x), int(a.y)), rec.get("bbox"), 4))
        return ok, a, ""
    if ta == "key":
        ok = a.type == "key" and str(a.keys or "").strip().lower() == str(target.get("keys") or "").strip().lower()
        return ok, a, ""
    if ta == "type":
        ok = a.type == "type" and str(a.text or "") == str(target.get("text") or "")
        return ok, a, ""
    return a.type == ta, a, ""


def pass_at_k(n, c, k):
    if k > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


class PrefixSampler:
    def __init__(self, model_id, adapter, image_max_pixels=2359296, dtype=torch.bfloat16):
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id, local_files_only=True)
        configure_image_pixels(self.processor, image_max_pixels)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa",
            low_cpu_mem_usage=True, local_files_only=True,
        )
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
            print(f"loaded adapter {adapter}", flush=True)
        self.model.to("cuda").eval()
        self.base = self.model.get_base_model()
        self.core = self.base.model
        self.tok = self.processor.tokenizer
        eos = self.tok.eos_token_id
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = {int(x) for x in (eos, im_end) if isinstance(x, int) and x >= 0}
        self.device = torch.device("cuda")

    @torch.inference_mode()
    def prepare(self, rec, data_dir):
        msgs = build_messages(rec, data_dir, include_target=False, compact=True)
        enc = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        attn = enc["attention_mask"].to(self.device)
        pv = enc["pixel_values"].to(self.device, dtype=torch.bfloat16)
        grid = enc["image_grid_thw"].to(self.device)
        pos, _ = self.core.get_rope_index(ids, grid, None, attn, False, None, None)
        out = self.model(
            input_ids=ids, attention_mask=attn, position_ids=pos,
            pixel_values=pv, image_grid_thw=grid, use_cache=True,
        )
        start_pos = int(pos.max().item()) + 1
        return {
            "cache": out.cache, "logits": out.logits[:, -1, :].detach(),
            "attn": attn, "start_pos": start_pos,
        }

    @torch.inference_mode()
    def sample(self, prep, k, temperature, top_p, max_new_tokens):
        outs = []
        attn0 = prep["attn"]
        for _ in range(k):
            cache = copy.deepcopy(prep["cache"])
            logits = prep["logits"]
            attn = attn0
            cur_pos = prep["start_pos"]
            gen = []
            for _step in range(max_new_tokens):
                tid = sample_token(logits[0], temperature, top_p)
                if tid in self.stop_ids:
                    break
                gen.append(tid)
                text = self.tok.decode(gen, skip_special_tokens=True)
                if "\n" in text:
                    break
                tok_t = torch.tensor([[tid]], dtype=torch.long, device=self.device)
                attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=self.device)], dim=1)
                tok_pos = torch.full((3, 1, 1), cur_pos, dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=tok_t, attention_mask=attn, position_ids=tok_pos,
                    cache=cache, use_cache=True,
                )
                logits = out.logits[:, -1, :]
                cur_pos += 1
            outs.append(self.tok.decode(gen, skip_special_tokens=True).strip())
            del cache
        return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "training/outputs/qwen25-omni-3b-compact-v2-thinker-fp16"))
    p.add_argument("--adapter", default="")
    p.add_argument("--data", required=True)
    p.add_argument("--kind", choices=["desktop", "groundcua"], default="desktop")
    p.add_argument("--out", required=True)
    p.add_argument("--ks", default="1,2,4,8")
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--max-per-category", type=int, default=15)
    p.add_argument("--max-per-platform", type=int, default=1)
    p.add_argument("--width-min", type=int, default=1600)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--exclude-train", default="")
    p.add_argument("--image-max-pixels", type=int, default=2359296)
    args = p.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    data_dir = Path(args.data)
    sel_args = SimpleNamespace(
        data=str(data_dir), seed=args.seed, width_min=args.width_min, kind=args.kind,
        exclude_train=args.exclude_train, max_per_platform=args.max_per_platform,
        max_per_category=args.max_per_category, max_records=args.max_records,
    )
    rows = er.select_rows(sel_args)
    if args.max_records:
        rows = rows[: args.max_records]
    print(f"selected {len(rows)} tasks from {data_dir} K={args.num_samples} T={args.temperature}", flush=True)
    sampler = PrefixSampler(args.model, args.adapter or None, args.image_max_pixels)
    t0 = time.time()
    task_results = []
    totals = collections.Counter()
    for i, rec in enumerate(rows):
        prep = sampler.prepare(rec, data_dir)
        raw_outs = sampler.sample(prep, args.num_samples, args.temperature, args.top_p, args.max_new_tokens)
        del prep
        width, height = [int(x) for x in (rec.get("screen_size") or [1280, 800])]
        successes = []
        parsed = []
        for raw in raw_outs:
            ok, act, err = verify_action(raw, rec, width, height)
            successes.append(bool(ok))
            parsed.append(act.to_dict() if act is not None else None)
        c = sum(successes)
        row = {
            "id": rec.get("id"), "platform": rec.get("platform"), "category": rec.get("category"),
            "task": rec.get("task"), "target": rec.get("target"), "bbox": rec.get("bbox"),
            "samples": raw_outs, "parsed": parsed, "successes": successes, "correct": c,
            "n": len(successes),
            "pass_k": {str(k): pass_at_k(len(successes), c, k) for k in ks if k <= len(successes)},
        }
        task_results.append(row)
        totals["n"] += 1
        totals["correct"] += c
        totals["samples"] += len(successes)
        totals["any_correct"] += int(c > 0)
        if (i + 1) % 5 == 0:
            print(f"done {i+1}/{len(rows)} elapsed={time.time()-t0:.0f}s "
                  f"sampled_pass1={totals['correct']/max(1,totals['samples']):.3f} "
                  f"any_pass={totals['any_correct']/max(1,totals['n']):.3f}", flush=True)
    n = len(task_results)
    sampled_pass1 = totals["correct"] / max(1, totals["samples"])
    unbiased = {}
    for k in ks:
        vals = [pass_at_k(r["n"], r["correct"], k) for r in task_results if r["n"] >= k]
        unbiased[str(k)] = round(sum(vals) / max(1, len(vals)), 4)
    summary = {
        "model": args.model, "adapter": args.adapter, "data": str(data_dir), "kind": args.kind,
        "records": n, "num_samples": args.num_samples, "temperature": args.temperature,
        "top_p": args.top_p, "elapsed_s": round(time.time() - t0, 1),
        "sampled_pass1": round(sampled_pass1, 4),
        "any_correct_rate": round(totals["any_correct"] / max(1, n), 4),
        "pass_at_k": unbiased,
        "samples_total": totals["samples"], "correct_total": totals["correct"],
        "tasks": task_results,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
