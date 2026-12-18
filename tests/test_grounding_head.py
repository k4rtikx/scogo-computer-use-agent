"""Torch tests for the intra-cell continuous grounding head."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))


@pytest.mark.parametrize("nested,cache_name", [(False, "past_key_values"), (True, "cache")])
def test_grounding_features_use_visual_backbone_and_reuse_only_matching_prefixes(nested, cache_name):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import grounding_head as gh

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.images = 0
            if not nested:
                # On the legacy Thinker this is the text-only decoder.
                self.model = torch.nn.Identity()
                self.lm_head = torch.nn.Linear(1, 23)

        def get_image_features(self, pixels):
            self.images += 1
            return pixels.float().sum()

        def get_rope_index(self, ids, *args):
            return torch.arange(ids.size(1)).view(1, 1, -1).expand(3, -1, -1), None

        def forward(self, input_ids, attention_mask, pixel_values=None, **kwargs):
            if pixel_values is not None:
                base = self.get_image_features(pixel_values) + input_ids[0, 0]
            else:
                state = kwargs[cache_name]
                assert state["used"] is False
                state["used"] = True
                base = state["base"]
                assert attention_mask.shape == (1, 5)
            hidden = input_ids.unsqueeze(-1).float() + base
            result = SimpleNamespace(hidden_states=[hidden], logits=hidden)
            if kwargs["use_cache"]:
                setattr(result, cache_name, {"base": base, "used": False})
            return result

    visual = Vision()
    wrapper = SimpleNamespace(model=visual) if nested else visual
    model = gh.prepare_grounding_backbone(wrapper)
    assert model is visual and not model.training
    if not nested:
        assert isinstance(model.lm_head, torch.nn.Identity)
    state = {}

    def extract(prefix=1, suffix=5, frame="a", value=8, use_cache=True):
        enc = {
            "input_ids": torch.tensor([[prefix, 9, 9, 2, suffix]]),
            "attention_mask": torch.ones((1, 5)),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
            "pixel_values": torch.tensor([[value]]),
        }
        return gh.extract_prompt_features(
            model, enc, image_id=9, merge_size=2, text_max_tokens=1,
            image_key=frame, prefix_state=state, use_prefix_cache=use_cache,
        )

    q, p, shape, text = extract()
    assert q.item() == 14 and text.item() == 14 and shape == (1, 2)
    assert p[0, :, 0].tolist() == [18, 18]
    assert extract(suffix=6)[0].item() == 15
    assert extract(suffix=7)[0].item() == 16 and visual.images == 1
    assert extract(prefix=3)[0].item() == 16 and visual.images == 2
    assert extract(prefix=3, frame="b", value=2)[0].item() == 10 and visual.images == 3
    uncached = extract(use_cache=False)
    assert visual.images == 4
    torch.testing.assert_close(uncached[0], q)
    torch.testing.assert_close(uncached[1], p)
    torch.testing.assert_close(uncached[3], text)


def test_grounding_head_targets_decode_and_loss_are_geometrically_consistent():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    rows, cols = 4, 6
    origin = gh.cells(rows, cols, torch.device("cpu"))
    assert origin[0].tolist() == [0.0, 0.0]
    assert origin[1].tolist() == [1.0, 0.0]
    assert origin[cols].tolist() == [0.0, 1.0]

    boxes = torch.tensor([[.063, .324, .091, .356], [0., 0., 1., 1.], [.39, .1, .5, .77]])
    mass, target = gh.box_targets(boxes, (rows, cols))
    torch.testing.assert_close(mass.sum(-1), torch.ones(3))
    # Decoding target mass as logits + target offsets puts points inside each box.
    points = gh.decode(mass.clamp_min(1e-8).log(), target, (rows, cols))
    assert ((boxes[:, :2] <= points) & (points <= boxes[:, 2:])).all()

    head = gh.GroundingHead(hidden_size=16, latent=8)
    query = torch.randn(1, 16)
    patches = torch.randn(1, rows * cols, 16)
    logits, offsets = head(query, patches)
    assert logits.shape == (1, rows * cols)
    assert offsets.shape == (1, rows * cols, 2)
    assert (offsets >= 0).all() and (offsets <= 1).all()
    loss = gh.spatial_loss(logits, offsets, boxes[:1], (rows, cols))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    # Normalized box conversion and continuous-offset decode hit pixel boxes.
    bbox_norm = gh.bbox_to_normalized([1162, 5, 1182, 15], 1280, 675)
    assert bbox_norm == pytest.approx([1162 / 1280, 5 / 675, 1182 / 1280, 15 / 675])
    center = torch.tensor([(bbox_norm[0] + bbox_norm[2]) / 2, (bbox_norm[1] + bbox_norm[3]) / 2])
    hit = gh.point_hit(center, [1162, 5, 1182, 15], (1280, 675))
    assert hit["bbox_hit"] and hit["center_hit"] and hit["center_err_px"] == 0.0
    miss = gh.point_hit(torch.tensor([0.1, 0.1]), [1162, 5, 1182, 15], (1280, 675))
    assert not miss["bbox_hit"] and not miss["center_hit"]


def test_current_frame_extracts_latest_lookalike_frame():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    # Two 2x2 merged images (each 4 placeholders: grid 4x4 merge 2 => 4).
    input_ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]])
    hidden = torch.arange(input_ids.numel(), dtype=torch.float32).view(1, -1, 1).expand(1, -1, 4).clone()
    query, patches, shape = gh.current_frame(
        hidden, input_ids, torch.tensor([[1, 4, 4], [1, 4, 4]]), image_id=9, merge_size=2
    )
    assert shape == (2, 2)
    assert query.shape == (1, 4)
    # Latest image occupies the last 4 placeholder positions (indices 6..9).
    assert patches[0, :, 0].tolist() == [6.0, 7.0, 8.0, 9.0]
    assert query[0, 0].item() == 10.0

def test_v2_head_is_position_aware_and_supports_extra_data_contract():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    head = gh.GroundingHeadV2(hidden_size=16, latent=8, heads=4)
    query = torch.randn(1, 16)
    patches = torch.randn(1, 24, 16)
    logits, offsets = head(query, patches, (4, 6))
    assert logits.shape == (1, 24) and offsets.shape == (1, 24, 2)
    loss = gh.spatial_loss(logits, offsets, torch.tensor([[.1, .2, .3, .4]]), (4, 6))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    pos = gh.cell_position_features((4, 6), torch.device("cpu"), torch.float32)
    assert pos.shape == (24, 2) and pos.min() >= -1.0 and pos.max() <= 1.0
    assert isinstance(gh.make_head("v2", 16, latent=8, heads=4), gh.GroundingHeadV2)
    with pytest.raises(ValueError, match="shape"):
        head(query, patches, None)


def test_head_cli_modes_and_core_import_without_optional_packages():
    import subprocess

    code = """
import runpy, sys
sys.modules['torch'] = None
sys.modules['transformers'] = None
from openskydive.providers.grounding_head import GroundingHeadProvider
for filename in ('train_grounding_head.py', 'eval_grounding_head_live.py'):
    sys.argv = ['training/' + filename, '--help']
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
    except SystemExit as e:
        assert e.code == 0, e.code
    else:
        raise AssertionError(filename)
"""
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True, timeout=30)


def test_eval_only_reads_exact_test_cache_and_never_writes_weights(tmp_path, monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import train_grounding_head as train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ckpt = tmp_path / "test.pt"
    report = tmp_path / "test.json"
    # The CLI defaults to a different architecture and pixel budget.
    head = train.make_head("v2", 4, latent=3, heads=2)
    for p in head.parameters():
        p.data.zero_()
    torch.save(dict(state_dict=head.state_dict(), arch="v2", hidden_size=4, latent=3,
                    heads=2, epoch=8, image_max_pixels=65536, model="mock"), ckpt)
    expected = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    test_file = tmp_path / "eval.jsonl"
    rec = dict(id="a", image="a.jpg", screen_size=[100, 100],
               task="Click Save", bbox=[71, 71, 79, 79])
    (tmp_path / rec["image"]).write_bytes(b"original")
    test_file.write_text(json.dumps(rec), encoding="utf-8")
    args = ["--data", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--test-file", str(test_file),
            "--output", str(ckpt), "--results", str(report), "--skip-extract"]
    cfg = SimpleNamespace(model="mock", image_max_pixels=65536)
    rows = train._prepare_records([rec], "test")
    folder = train._feature_dirs(cfg, {"test": rows}, tmp_path, tmp_path / "cache")["test"]
    folder.mkdir(parents=True)
    feature = dict(id="a", image="a.jpg", shape=[2, 2], query=torch.zeros(4), patches=torch.zeros(4, 4),
                   screen_size=rec["screen_size"], box=rows[0]["_box_norm"], box_px=rec["bbox"])
    shard = folder / "shard_00000.pt"
    torch.save([feature], shard)
    # No training file is present. Any optimizer construction would be a bug.
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("started training"))
    assert train.main(args + ["--eval-only"]) == 0
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == expected
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["eval_only"] and result["epoch"] == 8 and result["arch"] == "v2"
    assert result["image_max_pixels"] == 65536
    sample = result["test"]["samples"][0]
    assert sample["oracle_cell_center"]["bbox_hit"]
    assert not sample["top1_cell_center"]["bbox_hit"]
    assert result["test"]["strict_bbox_hit"] == 0
    assert result["test"]["predicted_cell_center_bbox_hit"] == 0
    for flags in (["--train-only", "--eval-only"], ["--extract-only"]):
        with pytest.raises(SystemExit):
            train.main(args + flags)
    with pytest.raises(ValueError, match="different files"):
        train.main(args + ["--eval-only", "--results", str(ckpt)])
    for flag in (["--image-max-pixels", "262144"], ["--model", "other"]):
        with pytest.raises(FileNotFoundError, match="matching feature cache"):
            train.main(args + ["--eval-only"] + flag)
    torch.save([dict(feature, id="other")], shard)
    with pytest.raises(ValueError, match="misaligned"):
        train.main(args + ["--eval-only"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == expected


def test_grounding_cache_keys_cover_images_prompts_order_and_targets(tmp_path):
    pytest.importorskip("torch")
    import train_grounding_head as train

    first = dict(id="A", task="save", bbox=[0, 0, 20, 20], image="a.jpg", screen_size=[80, 60])
    second = dict(first, id="B")
    image = tmp_path / "a.jpg"
    image.write_bytes(b"v1")

    def key(*records):
        return train._cache_key(train._prepare_records(list(records), "train"), tmp_path, "mock", 65536, {})

    old = key(first, second)
    assert old == key(first, second)
    assert old != key(second, first)
    assert old != key(first, dict(second, task="open"))
    assert old != key(first, dict(second, bbox=[1, 1, 10, 20]))
    image.write_bytes(b"v2")
    assert old != key(first, second)
    assert train._shards(tmp_path, 101) == [tmp_path / "shard_00000.pt", tmp_path / "shard_00100.pt"]
    with pytest.raises(ValueError, match="finite"):
        train.bbox_to_normalized([0, 0, float("nan"), 10], 10, 10)
    with pytest.raises(ValueError, match="unsupported"):
        train.make_head("typo", 4)


def test_val_split_groups_duplicate_files_by_content_and_keeps_train():
    pytest.importorskip("torch")
    import train_grounding_head as train

    rows = [{"id": i, "image": str(i), "_screen_hash": sha} for i, sha in enumerate(["same", "other", "same"])]
    fit, val = train._val_test_split(rows, 0.99, 0)
    assert fit and val
    assert not {r["_screen_hash"] for r in fit} & {r["_screen_hash"] for r in val}


def test_grounding_provider_counts_prompt_tokens_without_fake_decoding():
    import json
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from PIL import Image
    from openskydive.providers.base import PlanContext, Usage
    from openskydive.providers.grounding_head import GroundingHeadProvider

    enc = {"input_ids": torch.tensor([[1, 9, 2]]), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    provider = GroundingHeadProvider(head_path="unused")
    provider._loaded = True
    provider._torch = torch
    provider._device = torch.device("cpu")
    provider._image_id = 9
    provider._processor = SimpleNamespace(apply_chat_template=lambda *a, **kw: enc)
    provider._model = lambda **kw: SimpleNamespace(hidden_states=[torch.ones(1, 3, 4)])
    provider._head = lambda *a: (torch.zeros(1, 1), torch.full((1, 1, 2), 0.5))
    ctx = PlanContext(task="save", step=1, screen=Image.new("RGB", (100, 80)), screen_size=(100, 80))
    with pytest.raises(ValueError, match="require a screenshot"):
        provider._plan_json(ctx)
    enc["pixel_values"] = torch.ones(4, 8)
    result = json.loads(provider._plan_json(ctx))
    assert (result["action"]["x"], result["action"]["y"]) == (50, 40)
    assert provider.last_usage == Usage(input_tokens=3, output_tokens=0, total_tokens=3)


@pytest.mark.parametrize("stored,override,expected", [
    (524288, None, 524288), (524288, 65536, 65536), (None, None, 262144),
])
def test_grounding_provider_uses_checkpoint_resolution(tmp_path, monkeypatch, stored, override, expected):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import openskydive.grounding_head as gh
    from openskydive.providers.grounding_head import GroundingHeadProvider

    path = tmp_path / "mock.pt"
    ckpt = {"hidden_size": 4, "latent": 4, "state_dict": gh.make_head("v1", 4, latent=4).state_dict()}
    if stored is not None:
        ckpt["image_max_pixels"] = stored
    torch.save(ckpt, path)
    proc = SimpleNamespace(image_processor=SimpleNamespace(max_pixels=100))
    model = torch.nn.Identity()
    model.config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2), image_token_index=42)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen2_5OmniProcessor=SimpleNamespace(from_pretrained=lambda path: proc),
        Qwen2_5OmniThinkerForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
    ))
    provider = GroundingHeadProvider(head_path=str(path), device="cpu", image_max_pixels=override)
    provider._load()
    assert provider._image_id == 42 and proc.image_processor.max_pixels == expected


def test_sharded_grounding_training_weights_short_batches_by_sample_count(tmp_path, monkeypatch):
    import json

    torch = pytest.importorskip("torch")
    import train_grounding_head as train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    records = []
    features = []
    for i in range(3):
        rec = dict(id=str(i), image=f"{i}.jpg", task="save", screen_size=[80, 60],
                   bbox=[5 + 20 * i, 5, 13 + 20 * i, 16])
        records.append(rec)
        (tmp_path / rec["image"]).write_bytes(bytes([i]))
        features.append(dict(id=rec["id"], image=rec["image"], shape=[2, 2],
                             query=torch.arange(4).float() + i, patches=torch.eye(4),
                             screen_size=rec["screen_size"], box_px=rec["bbox"],
                             box=train.bbox_to_normalized(rec["bbox"], *rec["screen_size"])))
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    cache = tmp_path / "cache"
    rows = train._prepare_records(records, "train")
    folder = cache / "train" / train._cache_key(rows, tmp_path, "mock", 65536, {})
    folder.mkdir(parents=True)
    torch.save(features, folder / "shard_00000.pt")
    # A tail shard from another experiment cannot silently add a fourth record.
    torch.save([features[0]], folder / "shard_00100.pt")
    seen = []
    clip = torch.nn.utils.clip_grad_norm_

    def capture(parameters, *args, **kwargs):
        params = list(parameters)
        seen.append(torch.cat([p.grad.flatten().clone() for p in params]))
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture)
    for size in (3, 2):
        model, report = tmp_path / f"head_{size}.pt", tmp_path / f"fit_{size}.json"
        args = ["--train-only", "--skip-extract", "--model", "mock", "--data", str(tmp_path),
                "--output", str(model), "--results", str(report), "--cache-dir", str(cache),
                "--image-max-pixels", "65536", "--epochs", "1", "--val-fraction", "0",
                "--batch-size", str(size), "--grad-batches", "2", "--latent", "4"]
        assert train.main(args) == 0
        assert json.loads(report.read_text(encoding="utf-8"))["train_records"] == 3
        assert torch.load(model, map_location="cpu", weights_only=True)["epoch"] == 1
    assert len(seen) == 2 and seen[0].norm().item() > 0
    torch.testing.assert_close(seen[0], seen[1], rtol=1e-5, atol=1e-6)


def test_post_image_tokens_and_v4_instruction_attention():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3, 4, 5]])
    hidden = torch.arange(ids.numel(), dtype=torch.float32).view(1, -1, 1).expand(1, -1, 4).clone()
    tokens = gh.post_image_tokens(hidden, ids, 9, max_tokens=2)
    assert tokens.shape == (1, 2, 4)
    assert tokens[0, :, 0].tolist() == [11.0, 12.0]

    head = gh.make_head("v4", 16, latent=8, heads=4)
    assert isinstance(head, gh.GroundingHeadV4)
    q = torch.randn(2, 16)
    p = torch.randn(2, 24, 16)
    text = torch.randn(2, 5, 16)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[0, 3:] = False
    logits, offsets = head(q, p, (4, 6), text=text, text_mask=mask)
    assert logits.shape == (1 * 2, 24) or logits.shape == (2, 24)
    loss = gh.spatial_loss(logits, offsets, torch.tensor([[.1, .2, .3, .4], [.2, .3, .4, .5]]), (4, 6))
    loss.backward()
    assert all(par.grad is not None and torch.isfinite(par.grad).all() for par in head.parameters() if par.requires_grad)
    # Fallback without instruction tokens still works.
    logits2, offsets2 = head(q, p, (4, 6))
    assert logits2.shape == logits.shape and offsets2.shape == offsets.shape
    v3 = gh.make_head("v3", 16, latent=8, heads=4)
    assert torch.isfinite(gh.spatial_loss(*v3(q, p, (4, 6)), torch.tensor([[.1, .2, .3, .4], [.2, .3, .4, .5]]), (4, 6)))

def test_v5_token_cell_matching_with_masked_text():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    head = gh.make_head("v5", 16, latent=8, heads=4)
    assert isinstance(head, gh.GroundingHeadV5)
    q = torch.randn(2, 16)
    p = torch.randn(2, 24, 16)
    text = torch.randn(2, 6, 16)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1, 4:] = False
    logits, offsets = head(q, p, (4, 6), text=text, text_mask=mask)
    assert logits.shape == (2, 24) and offsets.shape == (2, 24, 2)
    loss = gh.spatial_loss(logits, offsets, torch.tensor([[.1, .2, .3, .4], [.2, .3, .4, .5]]), (4, 6))
    loss.backward()
    assert all(par.grad is not None and torch.isfinite(par.grad).all() for par in head.parameters() if par.requires_grad)
    logits2, _ = head(q, p, (4, 6), text=text, text_mask=None)
    assert torch.isfinite(logits2).all()

def test_multilayer_patch_features_and_head_widths():
    torch = pytest.importorskip("torch")
    import grounding_head as gh
    from types import SimpleNamespace

    ids = torch.tensor([[1, 9, 9, 9, 9, 3, 4]])
    h0 = torch.zeros(1, ids.numel(), 4)
    h1 = torch.ones(1, ids.numel(), 4)

    class FakeModel:
        def __call__(self, **kwargs):
            return SimpleNamespace(hidden_states=(h0, h1))

    enc = {"input_ids": ids, "image_grid_thw": torch.tensor([[1, 4, 4]]),
           "pixel_values": torch.zeros(1, 4, 4)}
    q, patches, shape, text = gh.extract_prompt_features(
        FakeModel(), enc, image_id=9, merge_size=2, patch_layers=[0, -1]
    )
    assert shape == (2, 2) and q.shape == (1, 4) and text.shape == (1, 2, 4)
    assert patches.shape == (1, 4, 8)
    assert patches[0, :, :4].eq(0).all() and patches[0, :, 4:].eq(1).all()

    head = gh.make_head("v2", 4, latent=4, heads=2, patch_hidden_size=8)
    logits, offsets = head(torch.zeros(2, 4), torch.zeros(2, 4, 8), (2, 2))
    assert logits.shape == (2, 4) and offsets.shape == (2, 4, 2)
    with pytest.raises(ValueError, match="shape"):
        head(torch.zeros(2, 4), torch.zeros(2, 4, 8), None)

    import train_grounding_head as train

    features = [{
        "query": torch.zeros(4),
        "patches": torch.cat([torch.zeros(4, 4), torch.ones(4, 4)], dim=-1),
        "patch_layers": [-1, -13],
        "shape": [2, 2], "box": [.1, .1, .2, .2], "box_px": [1, 1, 2, 2],
        "screen_size": [10, 10], "id": "x", "image": "x.jpg",
    }, {
        "query": torch.zeros(4),
        "patches": torch.cat([torch.zeros(4, 4), torch.ones(4, 4)], dim=-1),
        "patch_layers": [-1, -13],
        "shape": [2, 2], "box": [.1, .1, .2, .2], "box_px": [1, 1, 2, 2],
        "screen_size": [10, 10], "id": "y", "image": "y.jpg",
    }]
    both, layers_both = train._apply_patch_selection(features, [-1, -13])
    assert layers_both == [-1, -13] and both[0]["patches"].size(-1) == 8
    selected, layers = train._apply_patch_selection(features, [-13])
    assert layers == [-13] and selected[0]["patches"].size(-1) == 4
    assert selected[0]["patches"].eq(1).all()

def test_grounding_head_ensemble_matches_probability_weighted_heads():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    torch.manual_seed(0)
    h1 = gh.make_head("v2", 8, latent=4, heads=2)
    h2 = gh.make_head("v2", 8, latent=4, heads=2)
    for p in list(h1.parameters()) + list(h2.parameters()):
        p.data.normal_(0, 0.1)
    ens = gh.GroundingHeadEnsemble([(h1, [-1]), (h2, [-13])], [-1, -13], 8)
    ens.eval()
    q = torch.randn(2, 8)
    p1 = torch.randn(2, 24, 8)
    p2 = torch.randn(2, 24, 8)
    patches = torch.cat([p1, p2], dim=-1)
    with torch.no_grad():
        logits, offsets = ens(q, patches, (4, 6))
        l1, o1 = h1(q, p1, (4, 6))
        l2, o2 = h2(q, p2, (4, 6))
        pr1, pr2 = torch.softmax(l1, -1), torch.softmax(l2, -1)
        want_p = 0.5 * (pr1 + pr2)
        want_o = (pr1.unsqueeze(-1) * o1 + pr2.unsqueeze(-1) * o2) / (pr1 + pr2).clamp_min(1e-9).unsqueeze(-1)
        torch.testing.assert_close(logits.exp(), want_p, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(offsets, want_o, atol=1e-5, rtol=1e-5)
        # concat layers belong to one head
    h3 = gh.make_head("v2", 8, latent=4, heads=2, patch_hidden_size=16)
    ens2 = gh.GroundingHeadEnsemble([(h3, [-1, -13])], [-1, -13], 8)
    out = ens2(q, patches, (4, 6))
    assert out[0].shape == (2, 24) and out[1].shape == (2, 24, 2)
    with pytest.raises(ValueError, match="patch width"):
        ens(q, p1, (4, 6))
