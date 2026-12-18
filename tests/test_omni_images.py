"""Exercise image-size controls without loading model weights."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive.omni_images import configure_image_pixels, image_grid_info, omni_image_token_id


def test_image_token_id_supports_config_and_processor_layouts():
    p = SimpleNamespace(image_token="<|IMAGE|>")
    assert omni_image_token_id(p, SimpleNamespace(image_token_index=11)) == 11
    assert omni_image_token_id(p, SimpleNamespace(image_token_id=12)) == 12
    p.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 13, unk_token_id=0)
    assert omni_image_token_id(p, None) == 13
    p.tokenizer.unk_token_id = 13
    with pytest.raises(ValueError, match="image token"):
        omni_image_token_id(p, None)
    p.image_token_id = 14
    assert omni_image_token_id(p, None) == 14


@dataclass(frozen=True)
class Size:
    shortest_edge: int
    longest_edge: int


def test_pixel_limit_supports_size_objects_and_legacy_fields():
    shared = Size(3136, 12845056)
    image = SimpleNamespace(size=shared, max_pixels=262144)
    proc = SimpleNamespace(image_processor=image)
    configure_image_pixels(proc, 65536)
    assert shared.longest_edge == 12845056
    assert image.size == Size(3136, 65536)
    assert image.max_pixels == 65536
    image = SimpleNamespace(max_pixels=65536)
    configure_image_pixels(SimpleNamespace(image_processor=image), 262144)
    assert image.max_pixels == 262144


def test_pixel_limit_preserves_shared_mappings_and_rejects_ignored_limits():
    original = {"longest_edge": 12845056, "shortest_edge": 3136}
    image = SimpleNamespace(size=original)
    proc = SimpleNamespace(image_processor=image)
    configure_image_pixels(proc, 0)
    assert image.size is original
    configure_image_pixels(proc, 262144)
    assert image.size == {"longest_edge": 262144, "shortest_edge": 3136}
    assert original["longest_edge"] == 12845056
    with pytest.raises(ValueError, match="minimum"):
        configure_image_pixels(proc, 100)
    with pytest.raises(ValueError, match="unsupported"):
        configure_image_pixels(SimpleNamespace(image_processor=SimpleNamespace()), 65536)


def test_grid_info_preserves_image_order_and_units():
    proc = SimpleNamespace(image_processor=SimpleNamespace(patch_size=14, merge_size=2))
    grids = [[1, 14, 22], [1, 28, 46]]
    info = image_grid_info(proc, {"image_grid_thw": grids})
    assert info == {"grid_thw": grids, "sizes_wh": [[308, 196], [644, 392]], "visual_tokens": [77, 322]}
    assert image_grid_info(proc, {}) == {}


def test_actual_qwen_image_processor_respects_limit_before_and_after_reload(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    processor_class = getattr(transformers, "Qwen2VLImageProcessor", None)
    if processor_class is None:
        pytest.skip("Qwen2VLImageProcessor is unavailable")
    proc = SimpleNamespace(image_processor=processor_class(min_pixels=3136, max_pixels=262144))
    image = Image.new("RGB", (1280, 800))
    for budget, expected in ((65536, [308, 196]), (262144, [644, 392])):
        configure_image_pixels(proc, budget)
        actual = image_grid_info(proc, proc.image_processor(images=image, return_tensors="pt"))
        assert actual["sizes_wh"] == [expected]
        proc.image_processor.save_pretrained(tmp_path)
        restored = processor_class.from_pretrained(tmp_path, local_files_only=True)
        assert image_grid_info(proc, restored(images=image, return_tensors="pt")) == actual
