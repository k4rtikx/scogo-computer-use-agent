"""Offline checks for the actual training schedule and action-scoring paths."""

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from training import eval_l2_server, eval_real_l2
from training.action_eval import first_action
from training.optimizer_step import apply_gradients, build_cosine_scheduler


@pytest.mark.parametrize("steps", [1, 4, 50])
def test_actual_first_and_last_learning_rate_are_positive(steps):
    torch = pytest.importorskip("torch")
    weight = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([weight], lr=1e-4, weight_decay=0)
    scheduler = build_cosine_scheduler(optimizer, total_steps=steps)
    rates = []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]["lr"])
        previous = weight.item()
        (weight - 1).square().backward()
        assert apply_gradients(optimizer, scheduler, None, valid=1, divisor=1) is None
        assert weight.item() > previous
    assert min(rates) > 0 and max(rates) == pytest.approx(1e-4)
    assert scheduler.get_last_lr() == [0.0]


def test_response_mask_rejects_mismatched_prompt_or_missing_target(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from training import train_lora

    monkeypatch.setattr(train_lora, "torch", torch)
    record = dict(id="r1", task="click", image="x.png", target={"action": {"type": "click", "x": 2, "y": 1}})
    for full, message in (([1, 2, 7, 8], "prefix mismatch"), ([1, 2, 3], "no supervised")):
        def encode(*args, add_generation_prompt, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3] if add_generation_prompt else full])}
        with pytest.raises(ValueError, match=message):
            train_lora.encode_sample(record, tmp_path, SimpleNamespace(apply_chat_template=encode))


@pytest.mark.parametrize("compact,raw", [
    (True, "click 1280 10 edge"),
    (True, "click -1 1 edge"),
    (False, '{"action":{"type":"click","x":20,"y":800}}'),
    (False, '{"action":{"type":"drag","x":1,"y":2,"to_x":1280,"to_y":10}}'),
])
def test_training_never_clips_invalid_pixels_to_a_hit(compact, raw):
    from training.train_grpo import parse_model_action

    assert parse_model_action(raw, (1280, 800), compact=compact) is None
    with pytest.raises(ValueError, match="out_of_bounds"):
        first_action(raw, (1280, 800), compact=compact, screen=(2560, 1600))


def test_server_eval_rescales_and_rejects_out_of_frame_actions(tmp_path):
    Image.new("RGB", (2560, 1600)).save(tmp_path / "frame.jpg")
    replies = iter(["click 640 400 center", "click 1280 799 edge"])

    class Provider:
        async def stream_raw(self, ctx):
            assert ctx.screen_size == (2560, 1600)
            yield next(replies)

    rows = [
        dict(image="frame.jpg", task="click", target={"action": {"type": "click", "x": x, "y": y}})
        for x, y in [(1280, 800), (2559, 1599)]
    ]
    args = SimpleNamespace(format="compact", model="fake", base_url="local", out=str(tmp_path / "out.json"),
                           drop_prev_image=False)
    assert asyncio.run(eval_l2_server._evaluate(args, Provider(), tmp_path, rows)) == 0
    summary = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert summary["exact"] == 1 and summary["parsed_rate"] == 0.5
    assert "out_of_bounds" in summary["samples"][1]["error"]


def test_shared_exact_match_checks_drag_endpoints_and_app_names():
    from training.evaluate_omni import normalize_action

    for norm in (eval_l2_server.norm, eval_real_l2.norm, normalize_action):
        action = {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4}
        assert norm(action) != norm(dict(action, to_x=30))
        assert norm({"type": "open_app", "text": "Notes"}) != norm({"type": "open_app", "text": "Files"})


def test_out_of_frame_virtual_actions_never_reach_the_desktop():
    from training.rl_env import VerifiableDesktopEnv, generate_tasks

    async def run():
        env = VerifiableDesktopEnv(max_steps=2)
        await env.reset(generate_tasks(1)[0])
        _, reward, _, info = await env.step({"type": "click", "x": 1280, "y": 50})
        assert reward < 0 and "out_of_bounds" in info["error"]
        assert not info["action_result"]["ok"]

    asyncio.run(run())


@pytest.mark.parametrize("stats", [
    {"skip_reason": "no_finite_loss"}, {"loss": float("inf")}, {"kl": float("nan")},
    {"nonfinite_turns": 1, "updated": True},
])
def test_monitor_reports_skipped_and_partial_nonfinite_turns(stats):
    from training.train_monitor import evaluate_window

    result = evaluate_window([{"iteration": 1, "grpo": stats, "reward_std": 0.5}])
    assert not result["healthy"]
    assert any(a["code"] == "numerical_instability" for a in result["alerts"])


def test_monitor_checks_variance_within_each_task():
    from training.train_monitor import evaluate_window

    row = {
        "reward_std": 0.5, "grpo": {"updated": True},
        "task_stats": [{"rewards": [0.0, 0.0]}, {"rewards": [1.0, 1.0]}],
    }
    result = evaluate_window([row, row])
    assert result["metrics"]["within_group_reward_std"] == 0
    assert [a["code"] for a in result["alerts"]] == ["low_reward_variance"]
    row["task_stats"][0]["rewards"] = [0.0, 1.0]
    assert evaluate_window([row, row])["healthy"]


def test_task_fingerprints_ignore_ids_and_step_limit_but_keep_starting_state():
    from training.rl_env import EnvTask, task_fingerprint

    task = EnvTask("test", "Open Files", "open_app", "app_open", params={"app": "files"})
    identical = replace(task, task_id="train", max_steps=4)
    assert task_fingerprint(task) == task_fingerprint(identical)
    assert task_fingerprint(task) != task_fingerprint(replace(task, initial_state={"active_app": "notes"}))
    assert task_fingerprint(task) != task_fingerprint(replace(task, params={"app": "notes"}))


def test_strict_holdout_catches_repeated_content_before_inference():
    from training.collect_rollouts import check_holdout
    from training.rl_env import generate_curriculum_tasks, generate_tasks

    train, evaluation = generate_curriculum_tasks(seed=7), generate_tasks(24, 99)
    with pytest.raises(ValueError, match="duplicate rows.*overlap training"):
        check_holdout(train, evaluation)
    check_holdout(train, [replace(evaluation[0], instruction="new instruction")])


def test_local_adapter_preserves_budget_and_requires_the_original_sft_stage(tmp_path):
    from training.adapter_metadata import export_pixels, save_adapter

    def read(override=None, init=False, merged=False):
        return export_pixels(str(tmp_path), override, has_init_adapter=init, model_includes_init_adapter=merged)

    assert read() == 0  # legacy
    component = SimpleNamespace(save_pretrained=lambda path: None)
    save_adapter(component, component, tmp_path, image_max_pixels=262144, requires_init_adapter=True)
    with pytest.raises(ValueError, match="--init-adapter"):
        read()
    assert read(init=True) == read(merged=True) == 262144
    assert read(65536, init=True) == 65536
    assert read(0, init=True) == 0
    with pytest.raises(ValueError, match="non-negative"):
        read(-1, init=True)


def test_grpo_token_budget_depends_on_format(monkeypatch):
    from training import train_grpo

    async def get_budget(args):
        return args.max_new_tokens

    monkeypatch.setattr(train_grpo, "train", get_budget)
    assert train_grpo.main([]) == 128
    assert train_grpo.main(["--compact"]) == 16
    assert train_grpo.main(["--compact", "--max-new-tokens", "24"]) == 24
    for option, value in [("--lr", "0"), ("--temperature", "nan"), ("--iterations", "0")]:
        with pytest.raises(SystemExit):
            train_grpo.main([option, value])
