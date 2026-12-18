"""Evaluate retrained 1080P compact policy on held-out desktop/GroundCUA tasks.

Measures action-type accuracy, raw click bbox hit (strict + 4px margin),
label match and key/type exact match.  Designed for 1920x1080+ eval frames.
"""
from __future__ import annotations
import argparse, collections, json, math, os, random, sys, time
from pathlib import Path
from PIL import Image

os.environ.setdefault("USE_HUB_KERNELS", "NO")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import training.evaluate_omni as eo


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def hit(pt, box, margin=0):
    if pt is None or not box:
        return False
    x, y = pt
    x1, y1, x2, y2 = box
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def label_match(pred, target):
    p = str(pred or "").strip().lower()
    t = str(target or "").strip().lower()
    if not p or not t:
        return False
    return p == t or p in t or t in p


def select_rows(args):
    data_dir = Path(args.data)
    rows = read_jsonl(data_dir / "eval.jsonl")
    rng = random.Random(args.seed)
    out = []
    for r in rows:
        if (r.get("target_kind") or "single") != "single":
            continue
        if r.get("audio") or r.get("prev_image") or r.get("history"):
            continue
        if not (r.get("target") or {}).get("action"):
            continue
        with Image.open(data_dir / r["image"]) as im:
            if im.width < args.width_min:
                continue
        out.append(dict(r))
    if args.exclude_train:
        tr = read_jsonl(Path(args.exclude_train))
        tids = {x.get("task_id") for x in tr}
        out = [r for r in out if r.get("task_id") not in tids]
    if args.kind == "groundcua":
        by_plat = collections.defaultdict(list)
        for r in out:
            if (r["target"].get("action") or {}).get("type") != "click":
                continue
            by_plat[r.get("platform", "?")].append(r)
        picked = []
        for plat in sorted(by_plat):
            pool = by_plat[plat][:]
            rng.shuffle(pool)
            picked.extend(pool[: max(1, args.max_per_platform)])
        rng.shuffle(picked)
        out = picked
    elif args.kind == "desktop":
        by_cat = collections.defaultdict(list)
        for r in out:
            by_cat[r.get("category", "?")].append(r)
        picked = []
        for cat in sorted(by_cat):
            pool = by_cat[cat][:]
            rng.shuffle(pool)
            picked.extend(pool[: args.max_per_category])
        rng.shuffle(picked)
        out = picked
    else:
        rng.shuffle(out)
    if args.max_records:
        out = out[: args.max_records]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "training/outputs/qwen25-omni-3b-compact-v2-thinker-fp16"))
    p.add_argument("--adapter", default="")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=["desktop", "groundcua", "other"], default="desktop")
    p.add_argument("--image-max-pixels", type=int, default=2359296)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--max-per-platform", type=int, default=2)
    p.add_argument("--max-per-category", type=int, default=100)
    p.add_argument("--width-min", type=int, default=1600)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--exclude-train", default="")
    p.add_argument("--early-click-stop", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data)
    rows = select_rows(args)
    print(f"selected {len(rows)} records from {data_dir}", flush=True)
    actor = eo.OmniActor(
        args.model, args.adapter or None, max_new_tokens=48,
        image_max_pixels=args.image_max_pixels, compact=True,
        early_click_stop=args.early_click_stop,
    )
    stats = collections.defaultdict(collections.Counter)
    samples = []
    t0 = time.time()
    for i, rec in enumerate(rows):
        raw, lat, pred, err = actor.predict(rec, data_dir)
        target = rec["target"]["action"]
        ta = target.get("type")
        actions = (pred or {}).get("actions") if pred else None
        if not actions and pred:
            actions = [pred.get("action") or {}]
        act = actions[0] if actions else {}
        pa = act.get("type")
        st = stats[rec.get("platform") or rec.get("category") or "?"]
        st["n"] += 1
        type_ok = pa == ta
        st["type_ok"] += int(type_ok)
        click_hit = strict = label_ok = center24 = key_ok = type_text_ok = False
        err_px = None
        if ta in ("click", "double_click", "right_click"):
            st["click_n"] += 1
            if pa == ta and act.get("x") is not None and act.get("y") is not None:
                pt = (int(act["x"]), int(act["y"]))
                box = rec.get("bbox")
                click_hit = hit(pt, box, 4)
                strict = hit(pt, box, 0)
                if box:
                    cx = (box[0] + box[2]) / 2.0
                    cy = (box[1] + box[3]) / 2.0
                    err_px = math.hypot(pt[0] - cx, pt[1] - cy)
                    center24 = err_px <= 24
                st["click_hit"] += int(click_hit)
                st["strict_hit"] += int(strict)
                st["center24"] += int(center24)
            label_ok = label_match(act.get("label"), target.get("label"))
            st["label_ok"] += int(label_ok)
        elif ta == "key":
            st["key_n"] += 1
            key_ok = pa == "key" and str(act.get("keys") or "").strip().lower() == str(target.get("keys") or "").strip().lower()
            st["key_ok"] += int(key_ok)
        elif ta == "type":
            st["type_text_n"] += 1
            type_text_ok = pa == "type" and str(act.get("text") or "") == str(target.get("text") or "")
            st["type_text_ok"] += int(type_text_ok)
        if ta in ("click", "double_click", "right_click"):
            st["full_ok"] += int(type_ok and click_hit)
        elif ta == "key":
            st["full_ok"] += int(key_ok)
        elif ta == "type":
            st["full_ok"] += int(type_text_ok)
        else:
            st["full_ok"] += int(type_ok)
        samples.append({
            "id": rec.get("id"), "platform": rec.get("platform"), "category": rec.get("category"),
            "task": rec.get("task"), "screen_size": rec.get("screen_size"), "bbox": rec.get("bbox"),
            "target": target, "pred": act, "raw": raw, "err": err,
            "type_ok": type_ok, "click_hit": click_hit, "strict_hit": strict,
            "label_ok": label_ok, "center24": center24, "center_err_px": err_px,
            "key_ok": key_ok, "type_text_ok": type_text_ok, "latency_ms": round(lat, 1),
        })
        if (i + 1) % 20 == 0:
            print(f"done {i+1}/{len(rows)} elapsed={time.time()-t0:.0f}s", flush=True)
    tot = collections.Counter()
    for v in stats.values():
        tot.update(v)
    click_n = max(1, tot["click_n"])
    n = max(1, tot["n"])
    summary = {
        "model": args.model, "adapter": args.adapter, "data": str(data_dir), "kind": args.kind,
        "records": len(rows), "elapsed_s": round(time.time() - t0, 1),
        "image_max_pixels": args.image_max_pixels,
        "type_acc": round(tot["type_ok"] / n, 4),
        "click_bbox_hit": round(tot["click_hit"] / click_n, 4),
        "click_strict_hit": round(tot["strict_hit"] / click_n, 4),
        "click_center24": round(tot["center24"] / click_n, 4),
        "label_acc": round(tot["label_ok"] / click_n, 4),
        "full_ok": round(tot["full_ok"] / n, 4),
        "click_n": tot["click_n"], "key_n": tot["key_n"], "type_text_n": tot["type_text_n"],
        "type_ok": tot["type_ok"], "click_hit": tot["click_hit"], "strict_hit": tot["strict_hit"],
        "center24": tot["center24"], "label_ok": tot["label_ok"], "key_ok": tot["key_ok"],
        "full_ok_n": tot["full_ok"],
        "overall_counts": dict(tot),
        "by_group": {k: dict(v) for k, v in sorted(stats.items())},
        "samples": samples,
    }
    errs = sorted(s["center_err_px"] for s in samples if s["center_err_px"] is not None)
    if errs:
        summary["median_center_err_px"] = round(errs[len(errs) // 2], 2)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("samples", "by_group", "overall_counts")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
