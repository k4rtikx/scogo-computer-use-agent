from PIL import Image, ImageDraw

from openskydive.streaming import ScreenDiffDetector, StreamingVideoMonitor, apply_fast_ui_hook


def frame(color=(20, 30, 40), box=None):
    img = Image.new("RGB", (640, 400), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=(240, 240, 240))
    return img


def test_initial_frame_and_settling_to_ready():
    det = ScreenDiffDetector(640, 400, stable_frames_required=2, keyframe_interval_s=100.0)
    base = frame()
    a1 = det.analyze(base, now=1.0)
    assert a1.keyframe and not a1.changed and a1.ui_state == "initial" and not a1.ui_ready
    a2 = det.analyze(base, now=1.1)
    assert not a2.changed and not a2.keyframe and not a2.ui_ready and a2.stable_frames == 1
    a3 = det.analyze(base, now=1.2)
    assert a3.ui_ready and a3.ui_state == "ready" and a3.stable_frames == 2


def test_local_change_regions_and_keyframe_threshold():
    det = ScreenDiffDetector(640, 400, stable_frames_required=2, keyframe_fraction=0.06, keyframe_interval_s=100.0)
    base = frame()
    det.analyze(base, now=1.0)
    det.analyze(base, now=1.1)
    det.analyze(base, now=1.2)
    # small local change in the lower-right area
    small = frame(box=(480, 300, 520, 330))
    a = det.analyze(small, now=1.3)
    assert a.changed and not a.keyframe  # below 6% of pixels
    assert a.regions and a.ui_state == "changing" and not a.ui_ready
    r = a.regions[0]
    assert r["x"] > 300 and r["y"] > 180 and r["w"] > 0 and r["h"] > 0
    # large change triggers a keyframe
    large = frame(color=(230, 230, 230), box=(0, 0, 300, 300))
    b = det.analyze(large, now=1.4)
    assert b.changed and b.keyframe and b.changed_fraction >= 0.06
    # unchanged frames after the change re-settle to ready
    det.analyze(large, now=1.5)
    settled = det.analyze(large, now=1.6)
    assert settled.ui_ready and settled.ui_state == "ready"


def test_periodic_keyframe_heartbeat():
    det = ScreenDiffDetector(640, 400, keyframe_interval_s=2.0)
    base = frame()
    det.analyze(base, now=10.0)
    assert not det.analyze(base, now=11.0).keyframe
    assert det.analyze(base, now=12.1).keyframe


def test_monitor_ring_buffer_is_bounded_and_tracks_snapshot():
    mon = StreamingVideoMonitor(640, 400, max_keyframes=2, keyframe_fraction=0.05, keyframe_interval_s=0.5)
    for i in range(6):
        img = frame(color=(i * 40, 20, 30))  # every frame is a large change -> keyframe
        a = mon.update(img, now=i * 1.0)
        assert a.keyframe
    assert len(mon.keyframes) == 2
    assert mon.latest_keyframe()["seq"] == 6
    imgs = mon.recent_keyframe_images(2)
    assert len(imgs) == 2 and imgs[-1].getpixel((0, 0))[0] == 200
    snap = mon.snapshot()
    assert snap["seq"] == 6 and snap["keyframes_buffered"] == 2 and snap["last"]["keyframe"] is True
    mon.reset()
    assert mon.seq == 0 and mon.last is None and len(mon.keyframes) == 0


def test_small_vlm_hook_can_override_readiness_and_errors_are_safe():
    mon = StreamingVideoMonitor(640, 400, stable_frames_required=5)
    img = frame()
    a = mon.update(img, now=1.0)
    assert apply_fast_ui_hook(a, lambda prev, cur, an: {"ui_ready": True, "ui_state": "ready", "reason": "fast-vlm says ready"}, None, img).ui_ready
    b = mon.update(img, now=1.1)
    b2 = apply_fast_ui_hook(b, lambda *_: (_ for _ in ()).throw(RuntimeError("boom")), None, img)
    assert not b2.ui_ready  # hook error ignored, heuristic verdict preserved


def test_watcher_policy_maps_probabilities_to_wait_continue_cancel():
    from openskydive.streaming import WatcherPolicy, watcher_decision

    # NightWatch soft labels are [P(no), P(yes)].
    wait = watcher_decision({"still_changing": [0.05, 0.95], "settled": [0.9, 0.1]})
    assert wait["decision"] == "wait" and wait["intervention"] == "wait"
    assert wait["signals"]["still_changing"] == 0.95

    loading = watcher_decision({"loading": [0.1, 0.9]})
    assert loading["decision"] == "wait"

    not_settled = watcher_decision({"settled": [0.7, 0.3]})
    assert not_settled["decision"] == "wait"

    done = watcher_decision({"settled": [0.056, 0.944], "effect": [0.287, 0.713]})
    assert done["decision"] == "continue" and done["intervention"] == "wake"

    dialog = watcher_decision({"dialog": [0.02, 0.98], "settled": [0.05, 0.95]})
    assert dialog["decision"] == "cancel" and dialog["intervention"] == "interrupt"

    missing = watcher_decision({"target_present": [0.9, 0.1]})
    assert missing["decision"] == "cancel" and missing["intervention"] == "void"

    moved = watcher_decision({"target_changed": True})
    assert moved["decision"] == "cancel" and moved["intervention"] == "void"

    # Booleans and scalar/dict forms work too.
    assert watcher_decision({"error": True})["decision"] == "cancel"
    assert watcher_decision({"settled": {"yes": 0.8, "no": 0.2}})["decision"] == "continue"
    assert watcher_decision({"loading": 0.7})["decision"] == "wait"

    # Stale screen beats waiting; stale target beats stale screen.
    both = watcher_decision({"dialog": True, "target_present": False, "loading": True})
    assert both["intervention"] == "void"

    # Custom threshold.
    pol = WatcherPolicy(settled_threshold=0.8)
    assert watcher_decision({"settled": [0.3, 0.7]}, policy=pol)["decision"] == "wait"


def test_watcher_policy_falls_back_to_stream_heuristic_and_hook_sets_decision():
    from openskydive.streaming import StreamingVideoMonitor, watcher_decision

    mon = StreamingVideoMonitor(640, 400, stable_frames_required=2)
    img = frame()
    a1 = mon.update(img, now=1.0)
    assert watcher_decision(None, analysis=a1)["decision"] == "wait"
    a2 = mon.update(img, now=1.1)
    a3 = mon.update(img, now=1.2)
    assert watcher_decision(None, analysis=a3)["decision"] == "continue"

    hooked = apply_fast_ui_hook(
        a1,
        lambda prev, cur, an: {"ui_ready": True, "ui_state": "ready", "reason": "watcher", "watcher": {"settled": [0.01, 0.99]}},
        None,
        img,
    )
    assert hooked.decision is not None and hooked.decision["decision"] == "continue"
    assert hooked.to_dict()["decision"]["intervention"] == "wake"


def test_detector_compare_and_commit_preserve_baseline_on_uncommitted_frame():
    det = ScreenDiffDetector(640, 400, stable_frames_required=2, keyframe_interval_s=100.0)
    base = frame()
    a1, sig1 = det.compare(base, now=1.0)
    assert a1.keyframe and a1.ui_state == "initial"
    # Without commit, baseline stays empty.
    a1_again, _ = det.compare(base, now=1.1)
    assert a1_again.ui_state == "initial" and a1_again.seq == 1
    det.commit(sig1, a1)
    # Meaningful frame compared but not committed must not advance baseline.
    changed = frame(box=(420, 260, 560, 340))
    a_chg, _ = det.compare(changed, now=1.2)
    assert a_chg.changed
    a_chg2, sig_chg = det.compare(changed, now=1.3)
    assert a_chg2.changed
    det.commit(sig_chg, a_chg2)
    # Tiny 2x2 noise should stay unchanged.
    noise = frame(box=(420, 260, 560, 340))
    ImageDraw.Draw(noise).rectangle((10, 10, 11, 11), fill=(255, 255, 255))
    a_noise, _ = det.compare(noise, now=1.4)
    assert not a_noise.changed


def test_latest_frame_mailbox_bounds_slot_and_tracks_transient_eviction():
    from openskydive.streaming import LatestFrameMailbox

    box = LatestFrameMailbox()
    assert box.take() is None
    assert not box.put("f1", meaningful=False)
    assert box.put("f2", meaningful=True)
    assert box.put("f3", meaningful=False)
    assert box.coalesced == 2 and box.transient_evictions == 1
    taken = box.take()
    assert taken == ("f3", False, True)
    assert box.take() is None
    # Epoch prevents late writes after clear().
    old_epoch = box.epoch
    new_epoch = box.clear()
    assert new_epoch > old_epoch
    assert not box.put("stale", meaningful=True, epoch=old_epoch)
    assert box.take() is None
    assert not box.put("fresh", meaningful=False, epoch=new_epoch)
    assert box.take() == ("fresh", False, False)
