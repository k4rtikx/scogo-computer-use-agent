"""Tests for the v3 weighted, quality-filtered dataset mixer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import build_mix  # noqa: E402
from check_dataset import check_dataset  # noqa: E402


def _mk_image(path: Path, size=(320, 200), color=(30, 40, 50)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def _rec(
    rid: str,
    task: str,
    image: str,
    *,
    task_id: str | None = None,
    action: dict | None = None,
    screen_size=(320, 200),
    step: int = 1,
):
    return {
        "id": rid,
        "task_id": task_id or rid,
        "split": "train",
        "task": task,
        "instruction": task,
        "image": image,
        "audio": None,
        "history": [],
        "target_kind": "single",
        "target": {
            "thought": "test",
            "message": "",
            "action": action or {"type": "click", "x": 20, "y": 30, "label": "Settings"},
        },
        "step": step,
        "screen_size": list(screen_size),
    }


def _write_source(root: Path, name: str, train: list[dict], eval_rows: list[dict] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("eval", eval_rows or [])):
        (d / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
    return d


def test_build_mix_weighted_selection_rebalances_capped_sources(tmp_path):
    src_root = tmp_path / "sources"
    a_dir = src_root / "a"
    b_dir = src_root / "b"
    c_dir = src_root / "c"
    _mk_image(a_dir / "img/a.jpg")
    _mk_image(b_dir / "img/b.jpg")
    _mk_image(c_dir / "img/c.jpg")

    a_train = [
        _rec("a0", "Do A task 0", "img/a.jpg"),
        _rec("a1", "Do A task 1", "img/a.jpg", action={"type": "click", "x": 21, "y": 30, "label": "Settings"}),
    ]
    b_train = [
        _rec(f"b{i}", f"Do B task {i}", "img/b.jpg", action={"type": "click", "x": 20 + i, "y": 30, "label": f"B{i}"})
        for i in range(10)
    ]
    c_train = [
        _rec(f"c{i}", f"Do C task {i}", "img/c.jpg", action={"type": "click", "x": 20, "y": 30 + i, "label": f"C{i}"})
        for i in range(10)
    ]
    for d, train in ((a_dir, a_train), (b_dir, b_train), (c_dir, c_train)):
        _write_source(src_root, d.name, train, [])

    recipe = {
        "name": "unit-rebalance",
        "seed": 7,
        "max_per_task": 20,
        "sources": [
            {"name": "a", "dir": str(a_dir), "weight": 0.4},
            {"name": "b", "dir": str(b_dir), "weight": 0.3},
            {"name": "c", "dir": str(c_dir), "weight": 0.3},
        ],
    }
    out = tmp_path / "mixed"
    meta = build_mix.build_mix(recipe, out, total_train=10, seed=7)
    selected = {s["name"]: s["selected"] for s in meta["sources"]}
    assert selected == {"a": 2, "b": 4, "c": 4}
    assert meta["train_records"] == 10
    assert sum(selected.values()) == 10
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10
    assert len({r["id"] for r in rows}) == 10
    assert {r["source_dataset"] for r in rows} == {"a", "b", "c"}
    assert all((out / r["image"]).exists() for r in rows)
    report, errors = check_dataset(out)
    assert not errors, errors
    assert report["train"]["records"] == 10


def test_filter_records_quality_gates_and_task_cap(tmp_path):
    d = tmp_path / "q"
    _mk_image(d / "good.jpg")
    raw = [
        _rec("good0", "Click OK", "good.jpg", action={"type": "click", "x": 10, "y": 10, "label": "OK"}),
        _rec("good1", "Click Cancel", "good.jpg", action={"type": "click", "x": 20, "y": 20, "label": "Cancel"}),
        _rec("dup", "Click OK", "good.jpg", action={"type": "click", "x": 10, "y": 10, "label": "OK"}),
        _rec("oob", "Too far", "good.jpg", action={"type": "click", "x": 999, "y": 10, "label": "Bad"}),
        _rec("nolabel", "No label", "good.jpg", action={"type": "click", "x": 10, "y": 10, "label": ""}),
        _rec("noop", "No-op", "good.jpg", action={"type": "noop"}),
        _rec("missing", "Missing image", "missing.jpg"),
        _rec("mismatch", "Bad size", "good.jpg", screen_size=(640, 400)),
    ]
    for i in range(1, 5):
        raw.append(
            _rec(
                f"t3-s{i}",
                "Click A",
                "good.jpg",
                task_id="t3",
                step=i,
                action={"type": "click", "x": 30 + i, "y": 30, "label": "A"},
            )
        )
    kept, stats = build_mix.filter_records(
        raw,
        d,
        source_name="q",
        max_per_task=2,
        seed=1,
    )
    assert stats["kept"] == len(kept) == 4
    assert stats["duplicate_record"] == 1
    assert stats["coordinate_out_of_bounds"] == 1
    assert stats["missing_click_label"] == 1
    assert stats["dropped_action"] == 1
    assert stats["missing_image"] == 1
    assert stats["screen_size_mismatch"] == 1
    assert stats["capped_by_max_per_task"] == 2
    task_counts: dict[str, int] = {}
    for rec in kept:
        tid = rec["task_id"]
        task_counts[tid] = task_counts.get(tid, 0) + 1
    assert task_counts["t3"] == 2


def test_build_mix_deterministic_eval_copy_and_missing_source(tmp_path):
    src_root = tmp_path / "src"
    a_dir = src_root / "a"
    _mk_image(a_dir / "img/a.jpg")
    train = [
        _rec("a0", "Do A task 0", "img/a.jpg"),
        _rec("a1", "Do A task 1", "img/a.jpg", action={"type": "click", "x": 21, "y": 30, "label": "Settings"}),
    ]
    eval_rows = [_rec("a-e0", "Eval task", "img/a.jpg", action={"type": "click", "x": 25, "y": 35, "label": "Eval"})]
    _write_source(src_root, "a", train, eval_rows)
    recipe = {
        "name": "unit-deterministic",
        "seed": 9,
        "sources": [
            {"name": "a", "dir": str(a_dir), "weight": 1.0},
            {"name": "missing", "dir": str(tmp_path / "does-not-exist"), "weight": 1.0},
        ],
    }
    out1 = tmp_path / "m1"
    out2 = tmp_path / "m2"
    meta1 = build_mix.build_mix(recipe, out1, total_train=2, seed=9)
    meta2 = build_mix.build_mix(recipe, out2, total_train=2, seed=9)
    assert meta1["train_records"] == 2 and meta1["eval_records"] == 1
    missing = next(s for s in meta1["sources"] if s["name"] == "missing")
    assert missing["missing"] is True and missing["selected"] == 0
    assert (out1 / "train.jsonl").read_text(encoding="utf-8") == (out2 / "train.jsonl").read_text(encoding="utf-8")
    report, errors = check_dataset(out1)
    assert not errors, errors
    assert report["train"]["records"] == 2 and report["eval"]["records"] == 1
    # IDs and task IDs are namespaced by source.
    rows = [json.loads(line) for line in (out1 / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["id"].startswith("a:") and r["task_id"].startswith("a:") for r in rows)


def test_build_mix_cli(tmp_path, capsys):
    a_dir = tmp_path / "src" / "a"
    _mk_image(a_dir / "img/a.jpg")
    _write_source(tmp_path / "src", "a", [_rec("a0", "Do A", "img/a.jpg")], [])
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "name": "cli-test",
                "seed": 3,
                "sources": [{"name": "a", "dir": str(a_dir), "weight": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = build_mix.main(["--recipe", str(recipe), "--out", str(out), "--total-train", "1"])
    captured = capsys.readouterr()
    assert rc == 0, captured.out
    assert "mixed dataset valid" in captured.out
    assert (out / "meta.json").exists()


def test_rebuild_preserves_previous_mix_on_bad_input_or_copy_failure(tmp_path, monkeypatch):
    source = _write_source(tmp_path, "source", [_rec("a", "Do A", "a.jpg")])
    _mk_image(source / "a.jpg")
    recipe = {"sources": [{"name": "a", "dir": str(source), "weight": 1.0}]}
    out = tmp_path / "out"
    build_mix.build_mix(recipe, out)
    original = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="sources"):
        build_mix.build_mix({"sources": []}, out)
    assert all((out / p).read_bytes() == data for p, data in original.items())

    with monkeypatch.context() as patch:
        def fail_copy(*args, **kwargs):
            raise OSError("disk full")
        patch.setattr(build_mix.shutil, "copy2", fail_copy)
        with pytest.raises(OSError, match="disk full"):
            build_mix.build_mix(recipe, out)
    assert all((out / p).read_bytes() == data for p, data in original.items())

    with monkeypatch.context() as patch:
        rename = Path.rename

        def fail_publish(src, dst):
            if src.name == "new" and dst == out.resolve():
                raise OSError("publish interrupted")
            return rename(src, dst)

        patch.setattr(Path, "rename", fail_publish)
        with pytest.raises(OSError, match="publish interrupted"):
            build_mix.build_mix(recipe, out)
    assert all((out / p).read_bytes() == data for p, data in original.items())

    (source / "a.jpg").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="no usable training records"):
        build_mix.build_mix(recipe, out)
    assert all((out / p).read_bytes() == data for p, data in original.items())

    assert not list(tmp_path.glob(".openskydive-mix-*"))
    _mk_image(source / "a.jpg", color=(80, 90, 100))
    build_mix.build_mix(recipe, out)
    assert not check_dataset(out)[1]
    assert len(list((out / "images").iterdir())) == 1
    assert (out / "train.jsonl").read_bytes() != original[Path("train.jsonl")]


def test_mixer_refuses_sources_and_unrelated_output_files(tmp_path):
    root = tmp_path / "datasets"
    source = _write_source(root, "source", [_rec("a", "Do A", "a.jpg")])
    _mk_image(source / "a.jpg")
    recipe = {"sources": [{"name": "a", "dir": str(source), "weight": 1.0}]}
    for output in [source, root]:
        with pytest.raises(ValueError, match="source"):
            build_mix.build_mix(recipe, output)
        assert (source / "train.jsonl").is_file()
    out = tmp_path / "mixed"
    build_mix.build_mix(recipe, out)
    notes = out / "images" / "notes.txt"
    notes.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated"):
        build_mix.build_mix(recipe, out)
    assert notes.read_text(encoding="utf-8") == "keep"


def test_mix_holds_out_entire_tasks_across_sources_before_sampling(tmp_path):
    train = [
        _rec("a0", "Open Settings", "a.jpg", task_id="trajectory"),
        _rec("a1", "Another step", "a.jpg", task_id="trajectory"),
        _rec("a2", "New screen", "a.jpg", task_id="shared"),
        _rec("a3", "Safe", "a.jpg", task_id="unique"),
    ]
    a = _write_source(tmp_path, "a", train, [_rec("e1", "Same ID", "a.jpg", task_id="shared")])
    b = _write_source(tmp_path, "b", [_rec("b0", "Disabled source", "renamed.jpg")], [
        _rec("e2", "Unrelated task", "renamed.jpg", task_id="unique"),
        _rec("e3", "Open Settings", "renamed.jpg", action={"type": "wait"}),
    ])
    _mk_image(a / "a.jpg")
    _mk_image(b / "renamed.jpg")
    recipe = {"sources": [
        {"name": "a", "dir": str(a), "max_records": 1},
        {"name": "b", "dir": str(b), "weight": 0, "eval_max_records": 1},
    ]}
    out = tmp_path / "mixed"
    meta = build_mix.build_mix(recipe, out, total_train=5)
    assert meta["input_overlap"] == 0
    assert meta["shortfall"] == 4
    assert meta["eval_records"] == 2
    assert meta["sources"][0]["filtered"]["excluded_eval_overlap"] == 3
    assert meta["sources"][1]["selected"] == 0
    assert json.loads((out / "train.jsonl").read_text(encoding="utf-8"))["source_id"] == "a3"
    assert not check_dataset(out, strict_splits=True)[1]


def test_filter_preserves_distinct_temporal_and_audio_inputs(tmp_path):
    _mk_image(tmp_path / "a.jpg")
    _mk_image(tmp_path / "prev.jpg", color=(180, 130, 150))
    (tmp_path / "command.wav").write_bytes(b"sample")
    base = _rec("a", "Click A", "a.jpg")
    rows = [base, dict(base, id="b", prev_image="prev.jpg"),
            dict(base, id="c", audio="command.wav"),
            dict(base, id="d", history=["old"] + ["same"] * 10),
            dict(base, id="e", history=["other"] + ["same"] * 10)]
    kept, stats = build_mix.filter_records(rows, tmp_path, source_name="demo")
    assert [r["id"] for r in kept] == ["a", "b", "c", "d"]
    assert stats["duplicate_record"] == 1


def test_allocate_counts_redistributes_before_rounding_and_respects_zero():
    assert build_mix._allocate_counts({"a": 1, "b": 0}, {"a": 1, "b": 20}, 10) == {"a": 1, "b": 0}
    assert build_mix._allocate_counts(
        {"a": 0.8, "b": 0.19, "c": 0.01}, {"a": 1, "b": 100, "c": 100}, 10,
    ) == {"a": 1, "b": 9, "c": 0}


def test_malformed_eval_data_aborts_rebuild(tmp_path):
    source = _write_source(tmp_path, "source", [_rec("a", "Do A", "a.jpg")])
    _mk_image(source / "a.jpg")
    recipe = {"sources": [{"name": "a", "dir": str(source)}]}
    out = tmp_path / "out"
    build_mix.build_mix(recipe, out)
    previous = (out / "meta.json").read_bytes()
    for bad in ("null", "[]", "{broken"):
        (source / "eval.jsonl").write_text("\n" + bad, encoding="utf-8")
        with pytest.raises(ValueError, match=r"eval.jsonl:2"):
            build_mix.build_mix(recipe, out)
        assert (out / "meta.json").read_bytes() == previous


def test_local_demo_recipe_builds_isolated_multimodal_data(tmp_path):
    path = TRAINING_DIR / "mix_recipes" / "v3_local_demo.json"
    recipe = json.loads(path.read_text(encoding="utf-8"))
    meta = build_mix.build_mix(recipe, tmp_path / "demo", recipe_dir=path.parent)
    assert all(s["selected"] and s["eval_selected"] for s in meta["sources"])
    assert meta["audio_records"] and meta["prev_frame_records"] and meta["chunk_records"]
    assert meta["shortfall"] == meta["input_overlap"] == 0


def test_v3_recipe_files_have_expected_mix_proportions():
    recipe_dir = TRAINING_DIR / "mix_recipes"
    names = [
        "v3_midtrain_3b.json",
        "v3_l2_3b_pilot.json",
        "v3_l2_3b_scale.json",
        "v3_7b_qlora.json",
    ]
    recipes = {name: json.loads((recipe_dir / name).read_text(encoding="utf-8")) for name in names}
    for name, recipe in recipes.items():
        total = sum(float(s.get("weight", 0)) for s in recipe["sources"])
        assert abs(total - 1.0) < 1e-6, (name, total)
        assert recipe["total_train"] >= 30000
    pilot = {s["name"]: s["weight"] for s in recipes["v3_l2_3b_pilot.json"]["sources"]}
    assert pilot["videocua"] == 0.18 and pilot["groundcua"] == 0.15
    assert pilot["real_desktop"] == 0.15 and pilot["distilled"] == 0.20
    assert pilot["virtual_v2"] == 0.10
    mid = {s["name"]: s["weight"] for s in recipes["v3_midtrain_3b.json"]["sources"]}
    assert "virtual_v2" not in mid and mid["groundcua"] == 0.40



def test_build_mix_accepts_distilled_jsonl(tmp_path):
    d = tmp_path / "distilled"
    _mk_image(d / "img/a.jpg")
    row = _rec("d0", "Click Save", "img/a.jpg")
    row["split"] = "distilled"
    (d / "distilled.jsonl").write_text(json.dumps(row) + chr(10), encoding="utf-8")
    recipe = {
        "name": "distilled-source",
        "seed": 1,
        "sources": [{"name": "distilled", "dir": str(d), "weight": 1.0}],
    }
    out = tmp_path / "out"
    meta = build_mix.build_mix(recipe, out, total_train=1)
    assert meta["train_records"] == 1
    report, errors = check_dataset(out)
    assert not errors, errors
