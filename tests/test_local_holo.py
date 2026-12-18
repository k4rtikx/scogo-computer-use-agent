"""Exercise local Holo routing and its JSON decoder without model dependencies."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.grounding import GroundingRefiner
from openskydive.holo_grounding import (
    HoloLocator, _CoordinateTokens, _Graph, _cache_argument, _generation_end_ids, location_prompt, parse_location,
)


class CharTokens:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_holo_constrained_digits_match_the_native_point_format():
    tokens = _CoordinateTokens(CharTokens())
    for x in (0, 1, 10, 51, 99, 100, 101, 543, 999, 1000):
        for y in (0, 18, 100, 999, 1000):
            raw = json.dumps({"x": x, "y": y}, separators=(",", ":"))
            received = []

            def step(token):
                received.append(chr(token))
                assert raw.startswith("".join(received))
                target = ord(raw[len(received)])
                return SimpleNamespace(tolist=lambda: [int(t == target) for t in tokens.vocab])

            expected = (x, y) if max(x, y) < 1000 else None
            assert tokens.decode(step) == parse_location(raw) == expected
            received.clear()
            for token in tokens.parts[0]:
                scores = step(token)
            assert tokens.decode(step, after_prefix=scores) == expected

    def invalid(token):
        return SimpleNamespace(tolist=lambda: [float("nan")] * len(tokens.vocab))

    with pytest.raises(ValueError, match="non-finite"):
        tokens.decode(invalid)
    for raw in ('{"x":true,"y":7}', '{"x":1,"x":1,"y":2}', '{"x":7,"y":-1}', '[1,2]', 'not JSON'):
        assert parse_location(raw) is None
    prompt = location_prompt("the Save button")
    assert "1000" in prompt and prompt.endswith("the Save button")


def test_generation_stops_at_both_checkpoint_and_chat_end_tokens():
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
    tok = SimpleNamespace(eos_token_id=248046)
    assert _generation_end_ids(model, tok) == [248044, 248046]
    model.generation_config.eos_token_id = [248044, 248046]
    assert _generation_end_ids(model, tok) == [248044, 248046]
    assert parse_location('{"x":1,"y":2}\nextra output') is None


@pytest.mark.parametrize("version, field", [("5.17.0", "past_key_values"), ("5.24.1", "cache")])
def test_graph_restores_current_request_offset_on_each_cache_layout(version, field):
    assert _cache_argument(version, "2.14.0+cu130") == field
    assert _cache_argument(version, "2.13.0") is None
    assert _cache_argument("5.25.0", "2.14.0") is None
    # Empty layer lists exercise the cache layout and position restore without a GPU.
    graph = object.__new__(_Graph)
    graph.cache_arg = field
    graph.cache = SimpleNamespace(layers=[])
    graph.kinds = []
    graph.limit = 1600
    graph.core = SimpleNamespace()
    positions, deltas = [], []
    graph.offset = SimpleNamespace(fill_=positions.append)
    graph.delta = SimpleNamespace(copy_=deltas.append)
    for length, delta in [(1001, -711), (700, -527), (1001, -711)]:
        prefill = SimpleNamespace(**{field: SimpleNamespace(layers=[])})
        source = graph.core if version == "5.24.1" else prefill
        source.rope_deltas = SimpleNamespace(reshape=lambda dim, value=delta: value)
        graph._restore(prefill, length)
    assert positions == [1001, 700, 1001]
    assert deltas == [-711, -527, -711]


def test_local_locator_busy_or_invalid_inputs_do_not_load_a_model(tmp_path):
    locator = HoloLocator(str(tmp_path))
    image = Image.new("RGB", (100, 80))
    assert locator.locate(image, "") is None
    assert locator.locate(image, "x" * 1025) is None
    with locator._lock:
        assert locator.locate(image, "Save") is None
    with pytest.raises(ValueError, match="local Holo"):
        locator.locate(image, "Save")
    assert not locator._lock.locked()


def test_local_holo_refines_full_frame_and_crop_without_http(monkeypatch):
    calls = []

    def locate(self, image, target):
        calls.append((image.size, target))
        return (916, 17)

    def fail(*args, **kwargs):
        pytest.fail("local images must not be serialized to HTTP")

    monkeypatch.setattr(HoloLocator, "locate", locate)
    monkeypatch.setattr("openskydive.grounding._encode_png_b64", fail)
    action = Action(type="double_click", x=10, y=11, label="minimize")
    screen = Image.new("RGB", (1280, 675))
    options = dict(screen=screen, screen_size=screen.size)

    async def run():
        ref = GroundingRefiner(base_url="local://holo", model="mock", zoom_crop=False)
        assert ref.has_visual_grounder and not ref.has_remote_grounder
        result = await ref.refine(action, **options)
        assert result.action.type == action.type
        assert result.refined_xy == (1172, 11)
        assert calls == [(screen.size, "minimize")]
        ref.zoom_crop = True
        result = await ref.refine(action, **options)
        assert result.crop_box == (0, 0, 576, 360)
        assert result.refined_xy == (527, 6)
        assert calls[-1] == ((576, 360), "minimize")
        current = list(calls)
        anchor = {"elements": [{"name": "minimize", "x": 10, "y": 11}]}
        assert not (await ref.refine(action, **options, runtime_metadata=anchor)).refined
        assert not (await ref.refine(Action(type="click", x=1, y=2, label="ui element"), **options)).refined
        assert calls == current
        await ref.aclose()
        assert ref._holo is None

    asyncio.run(run())


def test_embedding_offload_is_opt_in_and_propagates_to_local_holo(monkeypatch):
    from openskydive.agent import AgentEngine
    from openskydive.config import Settings

    assert not Settings().grounder_offload_embeddings
    settings = Settings(
        grounder_base_url="local://holo", grounder_model="mock", grounder_offload_embeddings="false"
    )
    engine = SimpleNamespace(settings=settings, _grounder=None)
    initial = AgentEngine._get_grounder(engine)
    assert not initial.offload_embeddings
    settings.grounder_offload_embeddings = True
    ref = AgentEngine._get_grounder(engine)
    assert ref is not initial and AgentEngine._get_grounder(engine) is ref
    monkeypatch.setattr(HoloLocator, "locate", lambda self, image, target: (1, 2))
    assert asyncio.run(ref._query_grounder(Image.new("RGB", (128, 128)), "Save")) == (1, 2)
    assert ref._holo.offload_embeddings
    assert not ref._holo.prefill_graph
    settings.grounder_prefill_graph = True
    updated = AgentEngine._get_grounder(engine)
    assert updated is not ref and updated.prefill_graph
    assert asyncio.run(updated._query_grounder(Image.new("RGB", (128, 128)), "Save")) == (1, 2)
    assert updated._holo.prefill_graph and updated._holo.offload_embeddings


def test_prompt_embeddings_refresh_in_place_without_stale_tokens():
    torch = pytest.importorskip("torch")
    from openskydive.holo_embeddings import PromptEmbeddings

    source = torch.arange(120, dtype=torch.bfloat16).view(30, 4)
    cache = PromptEmbeddings(source, [3, 3, 29], capacity=5)
    buffers = [x.data_ptr() for x in cache.buffers()]
    for values in [[0, 9, 2, 2, 9], [5], [2, 12, 3]]:
        ids = torch.tensor([values])
        cache.prepare(ids)
        assert torch.equal(cache(ids), source[ids])
        assert torch.equal(cache(torch.tensor([3, 29])), source[[3, 29]])
        assert [x.data_ptr() for x in cache.buffers()] == buffers
    assert torch.isnan(cache(torch.tensor([5, 9]))).all()
    with pytest.raises(ValueError, match="too long"):
        cache.prepare(torch.tensor([[0, 1, 2, 5]]))
    with pytest.raises(ValueError, match="CPU BF16"):
        PromptEmbeddings(source.float(), [3], 5)


def test_offload_requires_tied_weights_and_restores_them_for_generate(monkeypatch):
    torch = pytest.importorskip("torch")
    embedding = torch.nn.Embedding(64, 4, dtype=torch.bfloat16)
    head = torch.nn.Linear(4, 64, bias=False, dtype=torch.bfloat16)
    llm = SimpleNamespace(embedding=embedding)
    llm.set_input_embeddings = lambda value: setattr(llm, "embedding", value)
    loc = HoloLocator("mock", offload_embeddings=True)
    loc._model = SimpleNamespace(
        get_input_embeddings=lambda: llm.embedding, lm_head=head, model=SimpleNamespace(language_model=llm)
    )
    loc._graph = SimpleNamespace(limit=32, tokens=SimpleNamespace(digits=[3, 5], parts=[[7], [9, 11], [12]]))
    with pytest.raises(ValueError, match="tied"):
        loc._install_prompt_embeddings(loc._model, loc._graph)
    assert llm.embedding is embedding
    head.weight = embedding.weight
    loc._host_embedding = loc._install_prompt_embeddings(loc._model, loc._graph)
    llm.embedding.prepare(torch.tensor([[1, 2]]))
    needed = torch.tensor([1, 2, 3, 5, 7, 9, 11, 12])
    assert torch.equal(llm.embedding(needed), embedding(needed))
    # Emulate a device transfer that changes the parameter object.
    restored = torch.nn.Embedding.from_pretrained(embedding.weight.clone())
    monkeypatch.setattr(embedding, "to", lambda device: restored)
    loc._restore_embeddings()
    assert loc._graph is None and loc._host_embedding is None
    assert llm.embedding is restored and head.weight is restored.weight


def test_unavailable_local_holo_preserves_planner_action(tmp_path):
    ref = GroundingRefiner(base_url="local://holo", model=str(tmp_path), anchor_enabled=False)
    action = Action(type="click", x=2, y=3, label="Save")
    image = Image.new("RGB", (10, 8))
    result = asyncio.run(ref.refine(action, screen=image, screen_size=image.size))
    assert result.action is action and not result.refined
    assert ref._session is None


def test_only_a_first_explicit_click_can_supply_the_missing_local_holo_label(monkeypatch):
    image = Image.new("RGB", (400, 200))
    queries = []

    async def query(self, screen, label):
        queries.append(label)
        return 750, 250

    monkeypatch.setattr(GroundingRefiner, "_query_grounder", query)
    local = GroundingRefiner(base_url="local://holo", model="mock", zoom_crop=False)
    remote = GroundingRefiner(base_url="http://localhost:9000", model="mock")
    options = dict(screen=image, screen_size=image.size)
    action = Action(type="click", x=8, y=6, label="ui element")

    async def run():
        for task in (
            "", "Save", "click the button", "Click 23 56", "Click one, then click two",
            "click A and B", "click only if visible", "click A\npress return",
            'Click "Save" then close', 'Click Cancel, not "Save"', 'Click "Save" or 123',
            'Click "Submit" if enabled', '点击“保存”然后关闭', 'Click "Save', 'Click "Save" and "Save"',
            "点击保存然后退出", "双击文件名", "点击右键", "点击按钮再点结束", "点击按钮", "Click 10x300",
        ):
            assert (await local.refine(action, **options, first_click_task=task)).action is action
        for kind in ("annotate", "scroll", "double_click", "right_click"):
            other = Action(type=kind, x=8, y=6)
            assert (await local.refine(other, **options, first_click_task="Click Save")).action is other
        assert (await remote.refine(action, **options, first_click_task="Click Save")).action is action
        assert not queries
        for task, label in (("Click the Save icon.", "the Save icon"), ("请点击保存按钮。", "保存按钮")):
            result = await local.refine(action, **options, first_click_task=task)
            assert result.refined and result.refined_xy == (300, 50)
            assert result.action.label == label == queries[-1]
        assert len(queries) == 2
        # Explicit click instructions are authoritative over a drifting model label.
        named = Action(type="click", x=8, y=6, label="Open")
        result = await local.refine(named, **options, first_click_task='Click "Save"')
        assert result.refined and result.action.label == "Save" and queries[-1] == "Save"
        await local.refine(named, **options, first_click_task="Click the first result")
        assert queries[-1] == "Open"
        # GroundCUA-style prose with a quoted visual label extracts the label itself.
        for task, label in (
            ('Click the others labeled "Content".', "Content"),
            ("Click the element with text 'Save'.", "Save"),
            ("点击“保存”按钮。", "保存"),
        ):
            result = await local.refine(action, **options, first_click_task=task)
            assert result.refined and result.action.label == label == queries[-1]
        for task, label in (
            ('Click the menu labeled "Sort Type".', "Sort Type"),
            ('Click the others labeled "| Import vector data".', "| Import vector data"),
            ('Click the button labeled "david & c...".', "david & c..."),
            ('Click the input elements labeled "Delete cookies when Firefox is closed".',
             "Delete cookies when Firefox is closed"),
            ("Click the users \"Save\" button.", "Save"),
        ):
            result = await local.refine(action, **options, first_click_task=task)
            assert result.refined and result.action.label == label == queries[-1]
        assert (await local.refine(action, **options, first_click_task='Click "Save" then "Cancel"')).action is action

    asyncio.run(run())


def test_prefill_replaces_the_entire_left_padding_on_replay():
    torch = pytest.importorskip("torch")
    from openskydive.holo_prefill import _Window, window_for

    assert [window_for(n) for n in (0, 1, 768, 769, 1024, 1025, 1280, 1281)] == [
        None, 768, 768, 1024, 1024, 1280, 1280, None,
    ]
    window = object.__new__(_Window)
    window.embeddings = torch.ones(1, 8, 2)
    window.positions = torch.ones(3, 1, 8, dtype=torch.long)
    window.valid = torch.ones(1, 8, dtype=torch.bool)
    window.output = object()
    window.graph = SimpleNamespace(replay=lambda: None)
    for n in (7, 2, 8, 1):
        values = torch.full((1, n, 2), 2.0)
        positions = torch.full((3, 1, n), n)
        assert window.run(values, positions) is window.output
        assert window.valid[0].tolist() == [False] * (8 - n) + [True] * n
        assert not window.embeddings[:, :-n].any() and not window.positions[:, :, :-n].any()
        assert torch.equal(window.embeddings[:, -n:], values)
        assert torch.equal(window.positions[:, :, -n:], positions)


def test_failed_graph_after_prefill_generates_from_the_original_prompt():
    locator = HoloLocator("mock", prefill_graph=True)

    class FakeTensor:
        shape = (1, 20)
        dtype = None

        def is_floating_point(self):
            return False

        def to(self, *args, **kwargs):
            return self

        def all(self):
            return True

    class Completion:
        def __getitem__(self, key):
            # A prefilled JSON prefix belongs to the failed graph, never to generate.
            assert key == (0, slice(20, None))
            return list(map(ord, '{"x":45,"y":67}'))

    def unavailable(prefill, length, delta):
        assert length == 25 and delta == 1
        raise ValueError("forced failure")

    inputs = {k: FakeTensor() for k in ("input_ids", "image_grid_thw", "attention_mask")}
    locator._graph = SimpleNamespace(locate=unavailable)
    locator._prompts = SimpleNamespace(prefill=lambda *args: (object(), 25, 1))
    locator._processor = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: inputs,
        tokenizer=SimpleNamespace(
            pad_token_id=0, eos_token_id=1, decode=lambda ids, **kw: "".join(map(chr, ids)),
        ),
    )
    locator._model = SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=1), generate=lambda **kw: Completion(),
    )
    assert locator._predict(None, Image.new("RGB", (10, 10)), "Save") == (45, 67)
    assert not locator.last_prefill_graph and locator.last_decoder == "generate"
    assert locator._graph is None and locator._prompts is None


def test_local_holo_pixel_budget_is_configurable_for_1080p(monkeypatch):
    from openskydive.grounding import GroundingRefiner
    from openskydive.holo_grounding import HoloLocator

    monkeypatch.delenv("OPENSKYDIVE_HOLO_MAX_PIXELS", raising=False)
    assert HoloLocator("mock").image_max_pixels == 1_048_576
    assert GroundingRefiner(base_url="local://holo").holo_max_pixels == 1_048_576
    monkeypatch.setenv("OPENSKYDIVE_HOLO_MAX_PIXELS", "unused")
    assert GroundingRefiner().holo_max_pixels == 1_048_576
    locator = HoloLocator("mock", image_max_pixels=2359296)
    assert locator.image_max_pixels == 2359296
    ref = GroundingRefiner(base_url="local://holo", model="mock", holo_max_pixels=2097152)
    assert ref.holo_max_pixels == 2097152
    monkeypatch.setenv("OPENSKYDIVE_HOLO_MAX_PIXELS", "1769472")
    assert GroundingRefiner(base_url="local://holo", model="mock").holo_max_pixels == 1769472
