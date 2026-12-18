"""Exercise the LoRA training loop without downloading a checkpoint."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from types import SimpleNamespace

import pytest


def test_training_lines_precede_filtering_and_count_blank_lines(tmp_path):
    from training.train_lora import load_training_rows

    rows = [
        {"id": "hold", "task": "x"},
        {"id": "a", "task": "y", "target_kind": "chunk"},
        {"id": "dup", "task": "z"},
        {"id": "dup", "task": "z"},
        {"task": "打开"},
    ]
    data = ("\r\n\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows)).encode()
    (tmp_path / "train.jsonl").write_bytes(data)
    (tmp_path / "eval.jsonl").write_text('{"id":"hold","task":"held out"}', encoding="utf-8")
    selected = load_training_rows(
        tmp_path, check_overlap=True, include_chunks=False, max_records=2,
    )
    assert selected.rows == rows[2:4] and selected.lines == [5, 7]
    assert selected.excluded_overlap == 1 and selected.sha256 == hashlib.sha256(data).hexdigest()
    assert load_training_rows(tmp_path, check_overlap=False, include_chunks=True, max_records=0) == (
        rows, [1, 3, 5, 7, 9], 5, 0, selected.sha256,
    )


def test_short_lora_runs_encode_on_demand_and_flush_each_epoch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from training import train_lora as trainer

    backend = torch
    if not torch.cuda.is_available():
        # Exercise the entire loop with real CPU gradients on CPU-only test hosts.
        # Only the trainer sees the test device. Production still requires CUDA.
        backend = SimpleNamespace(**vars(torch))
        backend.device = lambda _: torch.device("cpu")
        backend.cuda = SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda _: "CPU test",
            get_device_properties=lambda _: SimpleNamespace(total_memory=0),
            max_memory_allocated=lambda: 0,
        )
        backend.amp = SimpleNamespace(GradScaler=lambda _: torch.amp.GradScaler("cpu"))

    targets = []

    class Processor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            if not add_generation_prompt:
                targets.append(messages[-1]["content"][0]["text"])
            return {"input_ids": torch.tensor([[1, 2]] if add_generation_prompt else [[1, 2, 3]])}

        def save_pretrained(self, path):
            pass

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.config = SimpleNamespace()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def get_base_model(self):
            return self

        def gradient_checkpointing_enable(self, **kwargs):
            pass

        def enable_input_require_grads(self):
            pass

        def forward(self, input_ids, labels):
            assert labels.tolist() == [[-100, -100, 3]]
            return SimpleNamespace(loss=(self.weight - 0.25).square())

        def save_pretrained(self, path):
            assert self.weight.item() > 0

    monkeypatch.setattr(trainer, "_IMPORT_ERROR", None)
    monkeypatch.setattr(trainer, "torch", backend)
    monkeypatch.setattr(trainer, "Qwen2_5OmniProcessor", Processor, raising=False)
    monkeypatch.setattr(trainer, "Qwen2_5OmniThinkerForConditionalGeneration", Model, raising=False)
    monkeypatch.setattr(trainer, "LoraConfig", SimpleNamespace, raising=False)
    monkeypatch.setattr(trainer, "get_peft_model", lambda model, cfg: model, raising=False)
    row = dict(task="Save", image="frame.jpg", bbox=[20, 30, 40, 50],
               target={"action": dict(type="click", x=30, y=40, label="Save")})
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(dict(row, id=i)) for i in range(5)), encoding="utf-8")
    results = tmp_path / "results.json"

    def run(label_mode, *extra, expected=0):
        targets.clear()
        monkeypatch.setattr(sys, "argv", [
            "train_lora", "--data", str(tmp_path), "--output", str(tmp_path), "--results", str(results),
            "--compact", label_mode, "--grad-accum", "4", "--epochs", "2", *extra,
        ])
        assert trainer.main() == expected
        return json.loads(results.read_text(encoding="utf-8"))

    short = run("--drop-grounding-labels", "--max-steps", "1")
    assert short["optimizer_steps"] == 1 and short["samples_encoded"] == 4
    step = json.loads((tmp_path / "train_log.jsonl").read_text(encoding="utf-8"))
    order = list(range(1, 6))
    random.Random(short["seed"]).shuffle(order)
    assert step["lr"] == short["lr"] and step["train_jsonl_lines"] == order[:4]
    assert short["applied_records"] == short["unique_applied_records"] == 4
    assert short["applied_by_source"] == {"unknown": 4}
    assert short["drop_grounding_labels"] and not short["drop_click_labels"]
    assert targets == ["click 30 40"] * 4
    full = run("--drop-click-labels", "--dtype", "fp16", "--save-every", "2")
    assert full["checkpoints"] == [str(tmp_path / "step_2")]
    assert (tmp_path / "step_2" / "openskydive_training.json").is_file()
    assert full["drop_click_labels"] and not full["drop_grounding_labels"]
    assert targets == ["click 30 40"] * 5
    assert full["samples_encoded"] == full["encoding_cache_hits"] == 5
    assert full["optimizer_steps"] == 4 and full["skipped_updates"] == 0
    log = (tmp_path / "train_log.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["records"] for line in log.splitlines()] == [4, 1, 4, 1]
    assert full["loss_first"] == json.loads(log.splitlines()[0])["loss"]
    assert full["loss_last"] == json.loads(log.splitlines()[-1])["loss"]
    assert full["selected_by_source"] == {"unknown": 5}
    assert full["applied_by_source"] == {"unknown": 10}
    assert full["applied_records"] == 10 and full["unique_applied_records"] == 5
    assert not full["eval_overlap_checked"]
    (tmp_path / "eval.jsonl").write_text(json.dumps(dict(row, id=0, task="Hold out this task")), encoding="utf-8")
    guarded = run("--drop-click-labels", "--max-records", "4")
    assert guarded["eval_overlap_checked"] and guarded["excluded_eval_overlap"] == 1
    assert guarded["train_records"] == 4
    assert all(sorted(json.loads(line)["train_jsonl_lines"]) == [2, 3, 4, 5]
               for line in (tmp_path / "train_log.jsonl").read_text(encoding="utf-8").splitlines())
    legacy = run("--drop-click-labels", "--allow-eval-overlap")
    assert legacy["allow_eval_overlap"] and not legacy["eval_overlap_checked"]
    assert legacy["train_records"] == 5
    with monkeypatch.context() as scoped:
        original = Model.forward
        finite = iter([True, False, True, True])

        def sometimes_invalid(self, **kwargs):
            output = original(self, **kwargs)
            if not next(finite):
                output.loss = output.loss * float("nan")
            return output

        scoped.setattr(Model, "forward", sometimes_invalid)
        partial = run("--drop-click-labels", "--allow-eval-overlap", "--max-steps", "1")
        assert partial["applied_records"] == partial["unique_applied_records"] == 3
        step = json.loads((tmp_path / "train_log.jsonl").read_text(encoding="utf-8"))
        assert step["train_jsonl_lines"] == [order[0], order[2], order[3]]
    monkeypatch.setattr(trainer, "apply_gradients", lambda *a, **kw: "no_finite_loss")
    skipped = run("--drop-click-labels", "--epochs", "1", expected=4)
    assert skipped["status"] == "no_updates" and skipped["optimizer_steps"] == 0
    assert skipped["applied_records"] == skipped["unique_applied_records"] == 0
    assert skipped["applied_by_source"] == {}
    assert (tmp_path / "train_log.jsonl").read_text(encoding="utf-8") == ""
