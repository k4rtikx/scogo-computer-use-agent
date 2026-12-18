"""Collect verifiable-reward RL rollouts on the virtual desktop environment.

Runs a policy (scripted expert for smoke/tests or an OpenAI-compatible local
model endpoint such as vLLM) against ``rl_env.VerifiableDesktopEnv`` tasks and
writes:

* ``rollouts.jsonl`` — trajectories with per-step screenshots, actions, raw
  model outputs and verifiable rewards;
* ``meta.json`` — success rate / reward summaries per category;
* optional standard SFT dataset (``--sft-out``) built from successful
  trajectories for rejection-sampling / reward-weighted post-training;
* optional same-state preference pairs (``--prefs-out``) for offline analysis
  built from differing actions taken at the same observed state.

Example::

    python training/collect_rollouts.py --policy provider \
      --base-url http://127.0.0.1:8000/v1 --model local-omni --format compact \
      --tasks training/data/rl_tasks.jsonl --group-size 4 --temperature 0.8 \
      --out-dir training/data/rl_rollouts_v3 \
      --sft-out training/data/rl_sft_v3 \
      --prefs-out training/data/rl_prefs_v3/preferences.jsonl

The SFT dataset can be passed to ``train_lora.py`` (and reward-weighted RFT);
online RL post-training is handled by ``train_grpo.py`` with the same
verifiable environment tasks.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from training.action_eval import first_action  # noqa: E402
from openskydive.providers.base import PlanContext, model_frame_size_for_context  # noqa: E402
from openskydive.providers.mock import MockProvider  # noqa: E402
from openskydive.providers.openai_compat import OpenAICompatProvider  # noqa: E402
from rl_env import EnvTask, VerifiableDesktopEnv, load_tasks, task_fingerprint, verify_desktop  # noqa: E402


class RolloutPolicy(Protocol):
    async def act(self, obs: dict[str, Any], task: EnvTask) -> tuple[dict[str, Any] | None, str]: ...

    async def aclose(self) -> None: ...


class ScriptedPolicy:
    """Deterministic expert policy used for smoke tests and env validation."""

    def __init__(self) -> None:
        self.planner = MockProvider()

    async def act(self, obs: dict[str, Any], task: EnvTask) -> tuple[dict[str, Any] | None, str]:
        history = obs.get("history") or []
        ctx = PlanContext(
            task=task.instruction,
            step=len(history) + 1,
            screen=obs["screen"],
            screen_size=tuple(obs["screen_size"]),
            history=list(history),
            metadata=obs.get("metadata") or {},
        )
        plan = self.planner._plan(ctx)
        action = plan.get("action")
        if not isinstance(action, dict):
            return None, json.dumps(plan, ensure_ascii=False)
        return action, json.dumps(plan, ensure_ascii=False)

    async def aclose(self) -> None:
        return None


class ProviderPolicy:
    """Policy backed by an OpenAI-compatible vision/omni endpoint."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "local-omni",
        api_key: str = "local",
        fmt: str = "compact",
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_tokens: int | None = None,
    ) -> None:
        self.fmt = "json" if fmt == "json" else "compact"
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.provider = OpenAICompatProvider(
            model=model,
            base_url=base_url,
            api_key=api_key or "local",
            timeout=timeout,
            compact=(self.fmt == "compact"),
            training_prompt=(self.fmt == "json"),
            reuse_connections=True,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    async def act(self, obs: dict[str, Any], task: EnvTask) -> tuple[dict[str, Any] | None, str]:
        screen = obs["screen"]
        screen_size = tuple(int(x) for x in obs["screen_size"])
        history = list(obs.get("history") or [])
        meta = dict(obs.get("metadata") or {})
        meta.setdefault("mode", "virtual")
        ctx = PlanContext(
            task=task.instruction,
            step=len(history) + 1,
            screen=screen,
            prev_screen=obs.get("prev_screen"),
            screen_size=screen_size,
            history=history,
            metadata=meta,
        )
        raw = ""
        async for chunk in self.provider.stream_raw(ctx):
            raw += str(chunk)
        try:
            action = first_action(raw, model_frame_size_for_context(ctx), compact=self.fmt == "compact", screen=screen_size)
        except (ValueError, TypeError, OverflowError):
            return None, raw
        return action.to_dict(), raw

    async def aclose(self) -> None:
        await self.provider.aclose()


def _save_image(image: Image.Image, images_dir: Path, cache: dict[str, tuple[str, str]]) -> tuple[str, str]:
    digest = hashlib.sha1(image.convert("RGB").tobytes()).hexdigest()
    if digest in cache:
        return cache[digest]
    rel = f"images/{digest[:20]}.jpg"
    dest = images_dir.parent / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        image.convert("RGB").save(dest, format="JPEG", quality=85)
    digest_tuple = (rel, digest)
    cache[digest] = digest_tuple
    return digest_tuple


def history_to_strings(history: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for item in history:
        if isinstance(item, str):
            out.append(item)
            continue
        desc = str(item.get("describe") or (item.get("action") or {}).get("type") or "?")
        ok = "ok" if item.get("ok") else "FAILED"
        out.append(f"{desc} -> {ok}: {item.get('detail', '')}")
    return out


async def collect_rollouts(
    tasks: list[EnvTask],
    policy: RolloutPolicy,
    *,
    out_dir: Path,
    group_size: int = 1,
    seed: int = 0,
    max_tasks: int = 0,
    max_steps: int | None = None,
    policy_name: str = "scripted",
    temperature: float = 0.0,
    fmt: str = "compact",
) -> dict[str, Any]:
    if group_size < 1:
        raise ValueError("group_size must be positive")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_cache: dict[str, tuple[str, str]] = {}
    selected = tasks[: max_tasks] if max_tasks and max_tasks > 0 else tasks
    rollouts: list[dict[str, Any]] = []

    for ti, task in enumerate(selected):
        for gi in range(group_size):
            steps: list[dict[str, Any]] = []
            env = VerifiableDesktopEnv(max_steps=max_steps)
            obs = await env.reset(task, seed=seed, task_index=ti)
            prev_rel: str | None = None
            info: dict[str, Any] = {}
            policy_error: str | None = None
            while not env.done:
                image_rel, _ = await asyncio.to_thread(_save_image, obs["screen"], out_dir / "images", image_cache)
                history_before = list(obs.get("history") or [])
                try:
                    action, raw_output = await policy.act(obs, task)
                except Exception as exc:  # noqa: BLE001
                    action, raw_output = None, ""
                    policy_error = f"{type(exc).__name__}: {exc}"
                if action is None:
                    if policy_error is None:
                        policy_error = "policy returned no parseable action"
                    break
                obs_next, reward, done, step_info = await env.step(action)
                steps.append(
                    {
                        "step": len(steps) + 1,
                        "action": env.history[-1].get("action") or action,
                        "raw_output": raw_output,
                        "image": image_rel,
                        "prev_image": prev_rel,
                        "history": history_before,
                        "reward": round(float(reward), 6),
                        "done": bool(done),
                        "action_ok": bool((step_info.get("action_result") or {}).get("ok")),
                        "detail": step_info.get("detail", ""),
                        "success": bool(step_info.get("success")),
                        "progress": step_info.get("progress", 0.0),
                    }
                )
                info = step_info
                prev_rel = image_rel
                obs_next["prev_screen"] = obs["screen"]
                obs = obs_next
            success, progress, detail = verify_desktop(task, env.desktop)
            total_reward = round(sum(float(s["reward"]) for s in steps), 6)
            rollouts.append(
                {
                    "rollout_id": f"{task.task_id}-g{gi}",
                    "task_id": task.task_id,
                    "task": task.instruction,
                    "category": task.category,
                    "verifier": task.verifier,
                    "params": dict(task.params),
                    "group_index": gi,
                    "group_size": group_size,
                    "steps": steps,
                    "steps_count": len(steps),
                    "total_reward": total_reward,
                    "success": bool(success),
                    "progress": round(float(progress), 4),
                    "detail": detail,
                    "termination": "policy_error" if policy_error else ("success" if success else info.get("termination")),
                    "policy_error": policy_error,
                    "screen_size": list(env.screen_size),
                }
            )

    rollouts_path = out_dir / "rollouts.jsonl"
    rollouts_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts) + ("\n" if rollouts else ""),
        encoding="utf-8",
    )
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rollouts}):
        rs = [r for r in rollouts if r["category"] == cat]
        by_category[cat] = {
            "rollouts": len(rs),
            "successes": sum(1 for r in rs if r["success"]),
            "success_rate": round(sum(1 for r in rs if r["success"]) / len(rs), 4) if rs else 0.0,
            "avg_reward": round(sum(r["total_reward"] for r in rs) / len(rs), 4) if rs else 0.0,
        }
    fingerprints = [task_fingerprint(t) for t in selected]
    meta = {
        "policy": policy_name,
        "format": fmt,
        "temperature": temperature,
        "seed": seed,
        "tasks": len(selected),
        "unique_tasks": len(set(fingerprints)),
        "duplicate_tasks": len(selected) - len(set(fingerprints)),
        "task_fingerprints": fingerprints,
        "group_size": group_size,
        "rollouts": len(rollouts),
        "successes": sum(1 for r in rollouts if r["success"]),
        "success_rate": round(sum(1 for r in rollouts if r["success"]) / len(rollouts), 4) if rollouts else 0.0,
        "avg_reward": round(sum(r["total_reward"] for r in rollouts) / len(rollouts), 4) if rollouts else 0.0,
        "categories": by_category,
        "timestamp": time.time(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"meta": meta, "rollouts": rollouts, "out_dir": str(out_dir)}


def export_sft_dataset(
    rollouts: list[dict[str, Any]],
    *,
    rollouts_dir: Path,
    out_dir: Path,
    include_only_success: bool = True,
    eval_ratio: float = 0.0,
) -> dict[str, Any]:
    """Convert successful rollouts into a standard training dataset directory."""
    if not 0.0 <= eval_ratio <= 1.0:
        raise ValueError("eval_ratio must be in [0, 1]")
    rollouts_dir = Path(rollouts_dir)
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    skipped_failed_actions = 0
    for rollout in rollouts:
        if include_only_success and not rollout.get("success"):
            continue
        for step in rollout.get("steps") or []:
            # A successful trajectory can contain a failed action followed by
            # a recovery. Keep the failure in history, never as an SFT label.
            if step.get("action_ok") is False:
                skipped_failed_actions += 1
                continue
            image_rel = str(step.get("image") or "")
            if not image_rel:
                continue
            src_img = rollouts_dir / image_rel
            dest_img = out_dir / image_rel
            if src_img.exists() and not dest_img.exists():
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, dest_img)
            prev_rel = step.get("prev_image")
            if prev_rel:
                src_prev = rollouts_dir / str(prev_rel)
                dest_prev = out_dir / str(prev_rel)
                if src_prev.exists() and not dest_prev.exists():
                    dest_prev.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_prev, dest_prev)
            records.append(
                {
                    "id": f"{rollout['rollout_id']}-s{step['step']}",
                    "task_id": rollout["task_id"],
                    "split": "train",
                    "task": rollout["task"],
                    "instruction": rollout["task"],
                    "category": rollout.get("category", "rl"),
                    "lang": "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in rollout["task"]) else "en",
                    "modality": "text",
                    "image": image_rel,
                    "prev_image": prev_rel or None,
                    "audio": None,
                    "history": history_to_strings(step.get("history") or []),
                    "target_kind": "single",
                    "target": {"thought": "", "message": "", "action": step["action"]},
                    "step": step["step"],
                    "screen_size": list(rollout.get("screen_size") or [1280, 800]),
                    "source_dataset": "rl_rollout",
                    "source_rollout_id": rollout["rollout_id"],
                    "rl_total_reward": rollout.get("total_reward", 0.0),
                    "rl_success": bool(rollout.get("success")),
                }
            )
    # Repeated scripted instructions can have different generated task IDs.
    # Keep all episodes of the same instruction together across seeds.
    if eval_ratio:
        for r in records:
            bucket = int(hashlib.sha1(r["task"].encode("utf-8")).hexdigest()[:8], 16) / (1 << 32)
            if bucket < eval_ratio:
                r["split"] = "eval"
    train = [r for r in records if r["split"] == "train"]
    evals = [r for r in records if r["split"] == "eval"]
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train) + ("\n" if train else ""),
        encoding="utf-8",
    )
    (out_dir / "eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in evals) + ("\n" if evals else ""),
        encoding="utf-8",
    )
    meta = {
        "name": "openskydive-rl-sft",
        "source_rollouts": str(rollouts_dir),
        "train_records": len(train),
        "eval_records": len(evals),
        "source_rollouts_success_only": include_only_success,
        "skipped_failed_actions": skipped_failed_actions,
        "unique_task_ids": len({r["task_id"] for r in records}),
        "image_files": len(list((out_dir / "images").glob("*"))),
        "timestamp": time.time(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def extract_preference_pairs(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair differing actions from the same observed state within task groups."""
    by_state: dict[tuple[str, str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    for rollout in rollouts:
        for step in rollout.get("steps") or []:
            key = (
                str(rollout.get("task_id")),
                str(step.get("image") or ""),
                str(step.get("prev_image") or ""),
                json.dumps(step.get("history") or [], sort_keys=True, ensure_ascii=False),
            )
            by_state[key].append((rollout, step))

    pairs: list[dict[str, Any]] = []
    for key, items in sorted(by_state.items()):
        if len(items) < 2:
            continue
        # Choose by final rollout outcome/reward (not a single shaped step).
        ranked = sorted(
            items,
            key=lambda rs: (
                float(rs[0].get("total_reward", 0.0)),
                bool(rs[0].get("success")),
                -int(rs[1].get("step", 0)),
            ),
            reverse=True,
        )
        best_rollout, best_step = ranked[0]
        worst_rollout, worst_step = ranked[-1]
        best_action = best_step.get("action")
        worst_action = worst_step.get("action")
        if best_action == worst_action:
            continue
        if float(best_rollout.get("total_reward", 0.0)) <= float(worst_rollout.get("total_reward", 0.0)):
            continue
        pairs.append(
            {
                "id": f"pref_{len(pairs):05d}",
                "task_id": best_rollout["task_id"],
                "task": best_rollout["task"],
                "category": best_rollout.get("category", "rl"),
                "image": best_step["image"],
                "prev_image": best_step.get("prev_image"),
                "history": history_to_strings(best_step.get("history") or []),
                "screen_size": list(best_rollout.get("screen_size") or [1280, 800]),
                "chosen": {
                    "action": best_action,
                    "raw_output": best_step.get("raw_output", ""),
                    "reward": best_rollout.get("total_reward", 0.0),
                    "success": bool(best_rollout.get("success")),
                },
                "rejected": {
                    "action": worst_action,
                    "raw_output": worst_step.get("raw_output", ""),
                    "reward": worst_rollout.get("total_reward", 0.0),
                    "success": bool(worst_rollout.get("success")),
                },
                "chosen_reward": best_rollout.get("total_reward", 0.0),
                "rejected_reward": worst_rollout.get("total_reward", 0.0),
            }
        )
    return pairs


def write_preference_pairs(pairs: list[dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + ("\n" if pairs else ""),
        encoding="utf-8",
    )


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    tasks = load_tasks(Path(args.tasks) if args.tasks else None, n_tasks=args.n_tasks, seed=args.seed, max_steps=args.max_steps)
    if args.require_disjoint_from:
        train = load_tasks(Path(args.require_disjoint_from), n_tasks=0, seed=0, max_steps=args.max_steps)
        check_holdout(train, tasks[:args.max_tasks] if args.max_tasks > 0 else tasks)
    if args.policy == "provider":
        policy: RolloutPolicy = ProviderPolicy(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            fmt=args.format,
            temperature=args.temperature,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
        )
    else:
        policy = ScriptedPolicy()
    try:
        result = await collect_rollouts(
            tasks,
            policy,
            out_dir=Path(args.out_dir),
            group_size=args.group_size,
            seed=args.seed,
            max_tasks=args.max_tasks,
            max_steps=args.max_steps,
            policy_name=args.policy,
            temperature=args.temperature,
            fmt=args.format,
        )
        rollouts = result["rollouts"]
        if args.sft_out:
            sft_meta = export_sft_dataset(
                rollouts,
                rollouts_dir=Path(args.out_dir),
                out_dir=Path(args.sft_out),
                include_only_success=not args.sft_include_failed,
                eval_ratio=args.sft_eval_ratio,
            )
            result["sft"] = sft_meta
        pairs = extract_preference_pairs(rollouts)
        if args.prefs_out:
            write_preference_pairs(pairs, Path(args.prefs_out))
        result["preference_pairs"] = len(pairs)
        return result
    finally:
        await policy.aclose()


def check_holdout(train: list[EnvTask], evaluation: list[EnvTask]) -> None:
    """Fail before connecting to a provider if a supposedly new evaluation is contaminated."""
    known = {task_fingerprint(task) for task in train}
    keys = [task_fingerprint(task) for task in evaluation]
    repeats = len(keys) - len(set(keys))
    overlap = sum(key in known for key in keys)
    if repeats or overlap:
        raise ValueError(f"invalid holdout: {repeats} duplicate rows, {overlap} rows overlap training")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["scripted", "provider"], default="scripted")
    parser.add_argument("--tasks", default="", help="RL task JSONL (exports from rl_env.py)")
    parser.add_argument("--require-disjoint-from", metavar="TRAIN_JSONL",
                        help="Reject repeated eval tasks and overlaps with a training suite before inference")
    parser.add_argument("--n-tasks", type=int, default=16)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--out-dir", default=str(TRAINING_DIR / "data" / "rl_rollouts"))
    parser.add_argument("--sft-out", default="")
    parser.add_argument("--sft-include-failed", action="store_true")
    parser.add_argument("--sft-eval-ratio", type=float, default=0.0)
    parser.add_argument("--prefs-out", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="local-omni")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--format", choices=["compact", "json"], default="compact")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional provider output token limit per action")
    args = parser.parse_args(argv)
    result = asyncio.run(_run(args))
    print(json.dumps({"meta": result["meta"], "preference_pairs": result.get("preference_pairs", 0), "sft": result.get("sft")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
