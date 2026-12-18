"""Evaluate a Qwen2.5-Omni thinker (base or LoRA adapter) on the virtual desktop.

Two metrics:
1. next-action exact match on held-out eval trajectory records (teacher-forced
   context, greedy generation, normalized action equality);
2. closed-loop task success on held-out eval tasks executed on a fresh virtual
   desktop for up to --max-steps steps.

Example:
    python training/evaluate_omni.py --tag base
    python training/evaluate_omni.py --adapter training/outputs/qwen25-omni-3b-lora --tag lora
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omni_common import apply_hybrid_swa_config, build_messages, load_jsonl  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from openskydive.omni_images import configure_image_pixels, image_grid_info  # noqa: E402

# Heavy dependencies are optional at import time so `--help` works in a base install.
_IMPORT_ERROR: Exception | None = None
try:
    import torch  # noqa: E402
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration, LogitsProcessor, LogitsProcessorList  # noqa: E402
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc

from openskydive.actions import Action  # noqa: E402
from training.action_eval import norm as normalize_action, parse_predictions  # noqa: E402
from openskydive.backends.virtual import VirtualDesktop  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def move_batch(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved = {}
    for k, v in batch.items():
        if not torch.is_tensor(v):
            continue
        moved[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
    return moved


class _EarlyClickProcessor:
    """Force EOS once a complete click/move coordinate command is emitted.

    Clicks ignore the label in exact-match evaluation and the parser defaults the
    label to "ui element"; stopping after the full X/Y digits saves decoding the
    label tokens without generate(stop_strings=...) per-token overhead. The next
    predicted token logits are inspected so we only force EOS when the next token
    is not another digit (tokenizers split digits, e.g. 124 -> "1","2","4").
    """

    _RE = re.compile(r"^(click|double_click|right_click|move)\s+-?\d+\s+-?\d+$")

    def __init__(self, tokenizer, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos = tokenizer.eos_token_id

    def __call__(self, input_ids, scores):
        gen = input_ids[0, self.prompt_len:]
        if 0 < len(gen) <= 20:
            text = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
            if self._RE.match(text):
                nxt = int(scores[0].argmax())
                piece = self.tokenizer.decode([nxt], skip_special_tokens=True).strip() if nxt != self.eos else ""
                if not (piece and piece[0].isdigit()):
                    scores.fill_(float("-inf"))
                    if self.eos is not None:
                        scores[0, self.eos] = 0.0
        return scores


class OmniActor:
    def __init__(
        self,
        model_id: str,
        adapter: str | None,
        device: str = "cuda",
        max_new_tokens: int = 128,
        image_max_pixels: int = 0,
        dtype_name: str = "bf16",
        load_in_4bit: bool = False,
        compact: bool = False,
        compact_thought: bool = False,
        swa_window: int = 0,
        swa_global_every: int = 6,
        merge_adapter: bool = False,
        early_click_stop: bool = False,
        compact_minimal: bool = False,
    ) -> None:
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        configure_image_pixels(self.processor, image_max_pixels)
        self.first_image_batch: dict[str, Any] = {}
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
        self.compact = bool(compact)
        self.compact_thought = bool(compact_thought)
        self.merge_adapter = bool(merge_adapter)
        self.early_click_stop = bool(early_click_stop)
        self.compact_minimal = bool(compact_minimal)
        self.last_prep_ms = 0.0
        self.last_gen_ms = 0.0
        self.last_out_tokens = 0
        self.last_in_tokens = 0
        self.swa_info: dict[str, Any] = {}
        model_config = None
        if swa_window:
            model_config = Qwen2_5OmniThinkerConfig.from_pretrained(model_id)
            self.swa_info = apply_hybrid_swa_config(model_config, swa_window, swa_global_every)
            log(f"hybrid SWA config: {self.swa_info}")
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_id,
                config=model_config,
                quantization_config=quant_config,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        else:
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_id,
                config=model_config,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            if self.merge_adapter and not load_in_4bit:
                model = model.merge_and_unload()
                log(f"loaded LoRA adapter from {adapter} and merged into base weights")
            else:
                log(f"loaded LoRA adapter from {adapter}")
        if load_in_4bit:
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
            model.to(self.device)
        model.eval()
        self.model = model
        self.max_new_tokens = max_new_tokens

    def _encode(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        enc = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if not self.first_image_batch:
            self.first_image_batch.update(image_grid_info(self.processor, enc))
        return {k: v for k, v in enc.items() if torch.is_tensor(v)}

    def generate(self, messages: list[dict[str, Any]]) -> tuple[str, float]:
        with torch.inference_mode():
            tp = time.perf_counter()
            inputs = move_batch(self._encode(messages), self.device, self.dtype)
            prep_ms = (time.perf_counter() - tp) * 1000.0
            plen = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            eos_id = getattr(self.processor.tokenizer, "eos_token_id", None)
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id
                pad_id = getattr(self.processor.tokenizer, "pad_token_id", None) or eos_id
                gen_kwargs["pad_token_id"] = pad_id
            if self.compact and self.early_click_stop:
                # Force EOS once click/move coordinates are complete (skips label tokens).
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [_EarlyClickProcessor(self.processor.tokenizer, plen)]
                )
            # Note: explicit eos_token_id already stops the compact adapters cleanly
            # (verified: 12 tokens ending at <|im_end|>), so stop_strings is omitted
            # here to avoid transformers' per-token decode overhead (~200ms/step).
            gen = self.model.generate(**inputs, **gen_kwargs)
            gen_ms = (time.perf_counter() - t0) * 1000.0
        tokens = gen[:, plen:]
        text = self.processor.batch_decode(tokens, skip_special_tokens=True)[0]
        self.last_prep_ms = prep_ms
        self.last_gen_ms = gen_ms
        self.last_out_tokens = int(tokens.shape[1])
        self.last_in_tokens = plen
        return text.strip(), prep_ms + gen_ms

    def predict(self, record: dict[str, Any], data_dir: Path, *, task: str | None = None, history: list[str] | None = None) -> tuple[str, float, dict[str, Any] | None, str]:
        msgs = build_messages(
            record,
            data_dir,
            include_target=False,
            task=task,
            history=history,
            compact=self.compact,
            compact_thought=self.compact_thought,
            compact_minimal=self.compact_minimal,
        )
        raw, latency = self.generate(msgs)
        size = record.get("screen_size") or [1280, 800]
        try:
            plans = parse_predictions(raw, (int(size[0]), int(size[1])), compact=self.compact)
            payload = plans[0].to_dict()
            if self.compact or len(plans) > 1:
                payload["actions"] = [p.action.to_dict() for p in plans]
            return raw, latency, payload, ""
        except (ValueError, TypeError, OverflowError) as exc:
            return raw, latency, None, str(exc)


def run_desktop_action(desktop: VirtualDesktop, action: Action) -> str:
    t = action.type
    if t in {"click", "double_click"}:
        return desktop.click(int(action.x or 0), int(action.y or 0)).detail
    if t == "type":
        return desktop.type_text(action.text or "").detail
    if t == "key":
        return desktop.press_key(action.keys or "").detail
    if t == "annotate":
        return desktop.add_annotation(action, 6000, 6000).detail
    if t in {"move", "scroll", "wait", "right_click"}:
        return "ok"
    return f"unsupported {t}"


def expected_for_task(task_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    recs = [r for r in records if r["task_id"] == task_id]
    cat = recs[0]["category"]
    task = recs[0]["task"]
    out: dict[str, Any] = {"category": cat, "task": task, "modality": recs[0].get("modality"), "lang": recs[0].get("lang")}
    if cat in {"notes", "message"}:
        texts = []
        for r in recs:
            a = (r.get("target") or {}).get("action") or {}
            if a.get("type") == "type":
                texts.append(a.get("text"))
        out["text"] = texts[0] if texts else None
    if cat == "delete":
        m = re.search(r"[\w\-.]+\.(?:md|csv|png|txt)", task)
        out["file"] = m.group(0) if m else None
    return out


def task_success(desktop: VirtualDesktop, exp: dict[str, Any]) -> bool:
    cat = exp["category"]
    if cat == "notes":
        return desk_notes(desktop) == exp.get("text")
    if cat == "message":
        return bool(desktop.messages) and desktop.messages[-1] == exp.get("text")
    if cat == "delete":
        return exp.get("file") not in desktop.files if exp.get("file") else False
    if cat == "annotate":
        return len(desktop.annotations) >= 1
    return False


def desk_notes(desktop: VirtualDesktop) -> str:
    return desktop.notes_text


async def evaluate(args: argparse.Namespace) -> int:
    data_dir = Path(args.data)
    all_eval = load_jsonl(data_dir / "eval.jsonl")
    records = [r for r in all_eval if r.get("target_kind", "single") == "single" and (r.get("target") or {}).get("action")]
    if args.max_records:
        records = records[: args.max_records]
    if getattr(args, "drop_prev_image", False):
        records = [{k: v for k, v in r.items() if k != "prev_image"} for r in records]
    actor = OmniActor(
        args.model,
        args.adapter,
        max_new_tokens=args.max_new_tokens,
        image_max_pixels=args.image_max_pixels,
        dtype_name=args.dtype,
        load_in_4bit=args.load_in_4bit,
        compact=args.compact,
        compact_thought=args.compact_thought,
        swa_window=args.swa_window,
        swa_global_every=args.swa_global_every,
        merge_adapter=args.merge_adapter,
        early_click_stop=args.early_click_stop,
        compact_minimal=args.compact_minimal,
    )
    if args.warmup and records:
        _raw, _lat, _pred, _err = actor.predict(records[0], data_dir)
        log(f"warmup generation done in {_lat:.1f} ms")
    log(
        f"model={args.model} adapter={args.adapter or 'none'} eval_records={len(records)} "
        f"format={'compact' + ('+thought' if args.compact_thought else '') if args.compact else 'json'}"
        f" merged={bool(args.merge_adapter)} early_click_stop={bool(args.early_click_stop)}"
        + (f" swa_window={args.swa_window}" if args.swa_window else "")
    )

    # 1) Next-action accuracy on eval records.
    exact = 0
    parsed_ok = 0
    latencies: list[float] = []
    prep_latencies: list[float] = []
    gen_latencies: list[float] = []
    out_token_counts: list[int] = []
    samples: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        raw, lat, pred, err = actor.predict(rec, data_dir)
        latencies.append(lat)
        prep_latencies.append(actor.last_prep_ms)
        gen_latencies.append(actor.last_gen_ms)
        out_token_counts.append(actor.last_out_tokens)
        if pred is None:
            ok = False
        else:
            parsed_ok += 1
            ok = normalize_action(pred.get("action", {})) == normalize_action(rec["target"].get("action", {}))
        exact += int(ok)
        if len(samples) < 12:
            samples.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "modality": rec["modality"],
                    "target_action": rec["target"].get("action"),
                    "pred_action": (pred or {}).get("action") if pred else None,
                    "raw": raw[:400],
                    "exact": ok,
                    "error": err[:160] if err else "",
                    "latency_ms": round(lat, 1),
                    "prep_ms": round(actor.last_prep_ms, 1),
                    "gen_ms": round(actor.last_gen_ms, 1),
                    "out_tokens": actor.last_out_tokens,
                }
            )
        if (i + 1) % 5 == 0 or i + 1 == len(records):
            log(f"  record {i + 1}/{len(records)} exact={exact} parsed={parsed_ok} avg_lat={sum(latencies)/len(latencies):.0f}ms")

    def _pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        vals = sorted(values)
        idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return round(vals[idx], 1)

    total_gen_s = sum(gen_latencies) / 1000.0
    next_action = {
        "records": len(records),
        "exact": exact,
        "exact_rate": round(exact / len(records), 4) if records else 0.0,
        "parsed_rate": round(parsed_ok / len(records), 4) if records else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": _pct(latencies, 0.5),
        "p95_latency_ms": _pct(latencies, 0.95),
        "avg_prep_ms": round(sum(prep_latencies) / len(prep_latencies), 1) if prep_latencies else 0.0,
        "avg_gen_ms": round(sum(gen_latencies) / len(gen_latencies), 1) if gen_latencies else 0.0,
        "avg_out_tokens": round(sum(out_token_counts) / len(out_token_counts), 2) if out_token_counts else 0.0,
        "decode_tokens_per_s": round(sum(out_token_counts) / total_gen_s, 1) if total_gen_s > 0 else 0.0,
        "samples": samples,
    }

    # 2) Closed-loop rollout on held-out eval tasks.
    task_ids = []
    seen = set()
    for rec in all_eval:
        if rec.get("modality") == "audio" and args.text_only_rollout:
            pass
        if rec["task_id"] not in seen:
            seen.add(rec["task_id"])
            task_ids.append(rec["task_id"])
    if args.max_tasks:
        task_ids = task_ids[: args.max_tasks]
    if args.no_rollout:
        task_ids = []
    per_task = []
    succeeded = 0
    log(f"closed-loop eval on {len(task_ids)} held-out tasks (max_steps={args.rollout_steps})")
    for tid in task_ids:
        recs = [r for r in all_eval if r["task_id"] == tid]
        exp = expected_for_task(tid, all_eval)
        use_audio = args.audio_rollout and any(r.get("audio") for r in recs)
        base_rec = next((r for r in recs if bool(r.get("audio")) == use_audio), recs[0])
        desktop = VirtualDesktop()
        history: list[str] = []
        actions_trace: list[dict[str, Any]] = []
        model_calls = 0
        t0 = time.perf_counter()
        task_ok = False
        status = "max_steps"
        # Rollout frames are scratch files: keep them out of the dataset directory.
        with tempfile.TemporaryDirectory(prefix="openskydive-rollout-") as tmp_dir:
            frame_dir = Path(tmp_dir)
            frame_paths: list[Path] = []
            for step in range(args.rollout_steps):
                frame = desktop.render()
                frame_rel = f"__rollout_{tid}_{step}.jpg"
                frame_path = frame_dir / frame_rel
                frame.convert("RGB").save(frame_path, format="JPEG", quality=88)
                frame_paths.append(frame_path)
                audio_rel = base_rec.get("audio") if use_audio else None
                audio_abs = str((data_dir / audio_rel).resolve()) if audio_rel else None
                probe = {
                    "task": base_rec["task"],
                    "image": frame_rel,
                    "audio": audio_abs,
                    "history": history,
                }
                if args.prev_frame and not getattr(args, "drop_prev_image", False) and len(frame_paths) >= 2:
                    probe["prev_image"] = frame_paths[-2].name
                raw, lat, pred, err = actor.predict(probe, frame_dir)
                model_calls += 1
                if pred is None:
                    actions_trace.append({"step": step + 1, "raw": raw[:300], "error": err[:200], "latency_ms": round(lat, 1)})
                    status = "parse_error"
                    break
                if isinstance(pred.get("actions"), list):
                    pred_actions = pred["actions"]
                else:
                    pred_actions = [pred.get("action") or {}]
                broke = False
                for act_dict in pred_actions:
                    actions_trace.append({"step": len(actions_trace) + 1, "action": act_dict, "latency_ms": round(lat, 1)})
                    try:
                        allowed = {k: v for k, v in act_dict.items() if k in Action.__dataclass_fields__}
                        action = Action(**allowed)
                    except Exception as exc:  # noqa: BLE001
                        status = f"bad_action: {exc}"
                        broke = True
                        break
                    if action.type == "done":
                        status = "done"
                        broke = True
                        break
                    detail = run_desktop_action(desktop, action)
                    history.append(f"{action.describe()} -> {detail}")
                if broke:
                    break
        task_ok = task_success(desktop, exp)
        elapsed = (time.perf_counter() - t0) * 1000.0
        succeeded += int(task_ok)
        per_task.append(
            {
                "task_id": tid,
                "task": exp["task"],
                "category": exp["category"],
                "modality": "audio" if use_audio else "text",
                "success": task_ok,
                "status": status,
                "steps": len(actions_trace),
                "model_calls": model_calls,
                "elapsed_ms": round(elapsed, 1),
                "trace": actions_trace,
            }
        )
        log(f"  {tid} {exp['category']:<8} {'AUDIO' if use_audio else 'text ':<5} success={task_ok} status={status} actions={len(actions_trace)} calls={model_calls} {elapsed/1000:.1f}s")

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "data": str(data_dir),
        "output_format": ("compact" + ("+thought" if args.compact_thought else "")) if args.compact else "json",
        "merge_adapter": bool(args.merge_adapter),
        "warmup": bool(args.warmup),
        "early_click_stop": bool(args.early_click_stop),
        "compact_minimal_prompt": bool(args.compact_minimal),
        "swa": actor.swa_info,
        "image_max_pixels": args.image_max_pixels,
        "first_image_batch": actor.first_image_batch,
        "next_action": next_action,
        "rollout": {
            "tasks": len(per_task),
            "successes": succeeded,
            "task_success_rate": round(succeeded / len(per_task), 4) if per_task else 0.0,
            "per_task": per_task,
        },
        "timestamp": time.time(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"written {out}")
    log(f"SUMMARY next_action exact {next_action['exact']}/{next_action['records']} ({next_action['exact_rate']*100:.1f}%) · rollout {succeeded}/{len(per_task)} ({result['rollout']['task_success_rate']*100:.1f}%)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "virtual"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "eval.json"))
    parser.add_argument("--tag", default=None)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--image-max-pixels", type=int, default=0, help="Cap image pixels to match training (e.g. 262144)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model/compute dtype (use fp16 on T4)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base weights in 4-bit NF4 (QLoRA evaluation on 16 GB GPUs)")
    parser.add_argument("--no-rollout", action="store_true", help="Only run next-action exact match (skip VirtualDesktop closed-loop rollout)")
    parser.add_argument("--audio-rollout", action="store_true", help="Use audio instructions for tasks that have audio")
    parser.add_argument("--prev-frame", action="store_true", help="Include the previous observation in rollout prompts (for temporal models)")
    parser.add_argument("--text-only-rollout", action="store_true")
    parser.add_argument("--compact", action="store_true", help="Evaluate a compact-command (low-latency L2) model")
    parser.add_argument("--compact-thought", action="store_true", help="With --compact: target includes an optional short think: line")
    parser.add_argument("--swa-window", type=int, default=0, help="Hybrid sliding-window attention window (0 = model default)")
    parser.add_argument("--swa-global-every", type=int, default=6, help="With --swa-window: one full layer every N+1 layers")
    parser.add_argument("--merge-adapter", action="store_true", help="Merge LoRA into base weights before generation (removes PEFT per-token overhead; non-4bit)")
    parser.add_argument("--warmup", action="store_true", help="Run one untimed warmup generation before measuring latency")
    parser.add_argument("--early-click-stop", action="store_true", help="Compact mode: stop generation after click/move coordinates (skips label tokens)")
    parser.add_argument("--drop-prev-image", action="store_true", help="Do not send prev_image in eval prompts (lower TTFT for L2 latency tests)")
    parser.add_argument("--compact-minimal-prompt", dest="compact_minimal", action="store_true", help="Use the short compact system prompt (fewer prefill tokens)")
    args = parser.parse_args()
    if _IMPORT_ERROR is not None:
        print(
            "error: training dependencies are missing (torch/transformers). "
            "Install them first, e.g. `pip install torch transformers peft accelerate qwen-omni-utils soundfile`. "
            f"Details: {_IMPORT_ERROR}",
            file=sys.stderr,
        )
        return 2
    if args.tag and args.out.endswith("eval.json"):
        args.out = str(Path(args.out).with_name(f"eval_{args.tag}.json"))
    return asyncio.run(evaluate(args))


if __name__ == "__main__":
    raise SystemExit(main())
