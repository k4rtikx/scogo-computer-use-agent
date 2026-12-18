"""Real-time health monitoring and automatic control for GRPO training.

Two ways to use it:

1. **In-process monitor thread** (``LiveTrainingMonitor``): ``train_grpo.py``
   calls ``publish(iteration_row)`` after every iteration.  A daemon thread
   continuously evaluates the recent training window, writes live status /
   alerts / control JSON files, and can detect a stalled trainer heartbeat.
   The trainer reads ``control()`` before the next iteration and automatically
   increases exploration / switches sampler focus when reward variance or
   optimizer updates collapse.
2. **External watcher CLI**::

       python training/train_monitor.py --watch out/grpo_log.jsonl \
           --status out/monitor_status.json --alerts out/monitor_alerts.jsonl \
           --control out/monitor_control.json

   Tails a JSONL iteration log in a concurrent process and emits the same
   alerts/control recommendations (useful when training runs in another shell).

Health rules (all configurable via ``--thresholds`` JSON or ``DEFAULT_THRESHOLDS``):
* parse rate drop,
* consecutive near-zero reward-std / no-update iterations,
* KL blow-up, non-finite gradients,
* VRAM pressure,
* curriculum starvation (no task in the learning zone),
* stale heartbeat.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
from statistics import pvariance
import tempfile
import threading
import time
from typing import Any, Iterable, Sequence

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "min_parse_rate": 0.9,
    "min_reward_std": 0.01,
    "zero_std_iters": 2,
    "max_no_update_streak": 2,
    "max_kl": 0.5,
    "max_vram_gb": 14.5,
    "stuck_ratio": 0.85,
    "stale_after_s": 900.0,
}


def _thresholds(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(DEFAULT_THRESHOLDS)
    if overrides:
        out.update(overrides)
    return out


def _grpo(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("grpo") if isinstance(row.get("grpo"), dict) else {}


def _task_status_counts(row: dict[str, Any]) -> dict[str, int]:
    sampler = row.get("sampler")
    if isinstance(sampler, dict) and isinstance(sampler.get("status_counts"), dict):
        return {str(k): int(v) for k, v in sampler["status_counts"].items()}
    counts: dict[str, int] = {}
    for item in row.get("task_stats") or []:
        status = str(item.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def within_group_std(row: dict[str, Any]) -> float:
    """RMS of per-task standard deviations. GRPO never compares different tasks."""
    variances = []
    for group in row.get("task_stats") or []:
        if group.get("reward_std") is not None:
            variances.append(float(group["reward_std"]) ** 2)
        elif group.get("rewards"):
            variances.append(pvariance(group["rewards"]))
    if not variances:
        return float(row.get("reward_std") or 0.0)  # legacy iteration log
    return math.sqrt(sum(variances) / len(variances))


def evaluate_window(
    history: Sequence[dict[str, Any]],
    *,
    thresholds: dict[str, Any] | None = None,
    stale_for_s: float | None = None,
) -> dict[str, Any]:
    """Evaluate health of a chronological list of GRPO iteration rows.

    Returns ``{"healthy", "alerts", "control", "metrics", "recommendations"}``.
    Pure function so it is easy to test and reuse from the CLI watcher.
    """
    th = _thresholds(thresholds)
    rows = [r for r in history if isinstance(r, dict)]
    if not rows:
        return {
            "healthy": True,
            "alerts": [],
            "control": {"temperature_boost": 0.0, "sampler_focus": "balanced"},
            "metrics": {},
            "recommendations": [],
        }
    latest = rows[-1]
    grpo = _grpo(latest)
    alerts: list[dict[str, Any]] = []
    recommendations: list[str] = []

    def alert(code: str, severity: str, message: str) -> None:
        alerts.append(
            {
                "code": code,
                "severity": severity,
                "message": message,
                "iteration": latest.get("iteration"),
            }
        )

    # Consecutive low-signal (near-zero reward std) iterations.
    zero_std_streak = 0
    for row in reversed(rows):
        if within_group_std(row) < float(th["min_reward_std"]):
            zero_std_streak += 1
        else:
            break
    if zero_std_streak >= int(th["zero_std_iters"]):
        alert(
            "low_reward_variance",
            "warning",
            f"{zero_std_streak} consecutive iterations with within-group reward std < {th['min_reward_std']}",
        )
        recommendations.append("increase exploration temperature and focus sampler on variance-rich tasks")

    no_update_streak = 0
    for row in reversed(rows):
        if not _grpo(row).get("updated", False):
            no_update_streak += 1
        else:
            break
    if no_update_streak >= int(th["max_no_update_streak"]):
        alert(
            "no_optimizer_updates",
            "warning",
            f"{no_update_streak} consecutive skipped optimizer updates",
        )
        recommendations.append("force higher-entropy sampling / curriculum subtasks to restore advantage variance")

    parse_rate = float(grpo.get("parse_rate", 1.0) if grpo else latest.get("parse_rate", 1.0))
    if parse_rate < float(th["min_parse_rate"]):
        alert("parse_rate_drop", "warning", f"parse rate {parse_rate:.3f} < {th['min_parse_rate']}")
        recommendations.append("reduce sampling temperature to restore valid compact/JSON actions")

    kl = float(grpo.get("kl", 0.0) or 0.0)
    if kl > float(th["max_kl"]):
        alert("kl_high", "warning", f"mean KL {kl:.4f} > {th['max_kl']}")
        recommendations.append("lower exploration temperature and consider reducing learning rate")

    skip_reason = str(grpo.get("skip_reason") or "")
    nonfinite_turns = int(grpo.get("nonfinite_turns") or 0)
    bad_metric = next((key for key in ("loss", "policy_loss", "kl", "ratio_mean", "parse_rate")
                       if not math.isfinite(float(grpo.get(key) or 0.0))), None)
    if skip_reason in {"nonfinite_gradients", "nonfinite_loss", "no_finite_loss"} or bad_metric or nonfinite_turns:
        detail = skip_reason or (f"non-finite {bad_metric}" if bad_metric else f"{nonfinite_turns} non-finite turns")
        alert("numerical_instability", "critical", f"GRPO numerical issue: {detail}")
        recommendations.append("reduce learning rate and inspect divergent rollout")

    vram = float(latest.get("max_vram_gb", 0.0) or 0.0)
    if vram > float(th["max_vram_gb"]):
        alert("vram_high", "warning", f"peak VRAM {vram:.2f} GB > {th['max_vram_gb']} GB")

    # Stuck-task ratio indicates the curriculum collapsed to all-fail tasks.
    status_counts = _task_status_counts(latest)
    total_tasks = sum(status_counts.values())
    stuck_ratio = (status_counts.get("stuck", 0) / total_tasks) if total_tasks else 0.0
    if total_tasks and stuck_ratio > float(th["stuck_ratio"]) and status_counts.get("learning", 0) == 0:
        alert(
            "curriculum_starved",
            "warning",
            f"{status_counts.get('stuck', 0)}/{total_tasks} sampled tasks stuck with zero learning-zone tasks",
        )
        recommendations.append("route to easier subtasks or teacher demonstrations")

    if stale_for_s is not None and float(stale_for_s) > float(th["stale_after_s"]):
        alert("heartbeat_stale", "warning", f"no new iteration for {float(stale_for_s):.0f}s")

    # Automatic control applied by train_grpo before the next iteration.
    temp_boost = 0.0
    sampler_focus = "balanced"
    lr_scale = 1.0
    if "low_reward_variance" in {a["code"] for a in alerts} or "no_optimizer_updates" in {
        a["code"] for a in alerts
    }:
        temp_boost += 0.25
        sampler_focus = "variance"
    if "curriculum_starved" in {a["code"] for a in alerts}:
        sampler_focus = "variance"
    if "kl_high" in {a["code"] for a in alerts}:
        temp_boost -= 0.2
        sampler_focus = "balanced"
    if "parse_rate_drop" in {a["code"] for a in alerts}:
        temp_boost -= 0.2
    if "numerical_instability" in {a["code"] for a in alerts}:
        lr_scale = 0.5
    control: dict[str, Any] = {
        "temperature_boost": round(temp_boost, 3),
        "sampler_focus": sampler_focus,
    }
    if lr_scale != 1.0:
        # Advisory only. The trainer controls exploration and task selection,
        # and never silently changes the user's learning-rate schedule.
        control["lr_scale"] = lr_scale
    if recommendations:
        control["recommendations"] = recommendations

    metrics = {
        "within_group_reward_std": round(within_group_std(latest), 6),
        "nonfinite_turns": nonfinite_turns,
        "zero_std_streak": zero_std_streak,
        "no_update_streak": no_update_streak,
        "parse_rate": round(parse_rate, 4),
        "kl": round(kl, 6) if math.isfinite(kl) else None,
        "vram_gb": round(vram, 2),
        "stuck_ratio": round(stuck_ratio, 4),
        "history_len": len(rows),
    }
    return {
        "healthy": not any(a["severity"] in {"warning", "critical"} for a in alerts),
        "alerts": alerts,
        "control": control,
        "metrics": metrics,
        "recommendations": recommendations,
    }


def read_monitor_snapshot(path: str | Path) -> dict[str, Any]:
    """Read a status or control file, retrying transient Windows sharing errors."""
    for _ in range(5):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.01)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_snapshot(path: Path, value: dict[str, Any]) -> None:
    """Readers must always see one complete JSON document, including on errors."""
    text = json.dumps(value, ensure_ascii=False, indent=2)
    stream = tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False, encoding="utf-8"
    )
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        # Windows readers may briefly hold the destination without delete sharing.
        for attempt in range(6):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.01)
    finally:
        tmp.unlink(missing_ok=True)


class LiveTrainingMonitor(threading.Thread):
    """Daemon monitor thread with live status/alerts/control files."""

    def __init__(
        self,
        *,
        status_path: str | Path,
        alerts_path: str | Path,
        control_path: str | Path,
        interval: float = 1.0,
        thresholds: dict[str, Any] | None = None,
        max_history: int = 200,
    ) -> None:
        super().__init__(name="grpo-monitor", daemon=True)
        self.status_path = Path(status_path)
        self.alerts_path = Path(alerts_path)
        self.control_path = Path(control_path)
        self.interval = max(0.05, float(interval))
        self.thresholds = _thresholds(thresholds)
        self.max_history = max(1, int(max_history))
        self._cond = threading.Condition()
        self._history: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self._latest: dict[str, Any] = {}
        self._result: dict[str, Any] = {
            "healthy": True,
            "alerts": [],
            "control": {"temperature_boost": 0.0, "sampler_focus": "balanced"},
            "metrics": {},
            "recommendations": [],
        }
        self._last_publish_at: float = 0.0
        self._last_alert_keys: set[str] = set()
        self._stop_event = threading.Event()
        self._finished = False
        for path in (self.status_path, self.alerts_path, self.control_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._last_control = copy.deepcopy(self._result["control"])
        _write_snapshot(self.control_path, self._last_control)
        self.alerts_path.write_text("", encoding="utf-8")
        _write_snapshot(self.status_path, {
            "status": "running",
            "updated_at": time.time(),
            "healthy": True,
            "iteration": None,
            "metrics": {},
            "alerts": [],
            "control": self._result["control"],
            "recommendations": [],
        })

    def publish(self, row: dict[str, Any], *, now: float | None = None) -> dict[str, Any]:
        """Record one iteration row, update files immediately, return evaluation."""
        with self._cond:
            row = copy.deepcopy(row)
            self._history.append(row)
            self._latest = row
            self._last_publish_at = time.time() if now is None else float(now)
            result = evaluate_window(list(self._history), thresholds=self.thresholds)
            self._commit(result)
            return result

    def _commit(self, result: dict[str, Any], *, status: str = "running", error: str | None = None) -> None:
        # Use the same reentrant condition as publish and the heartbeat. A
        # stale evaluation must never overwrite the result of a newer iteration.
        with self._cond:
            for alert in result.get("alerts", []):
                key = f"{alert.get('iteration')}:{alert.get('code')}"
                if key in self._last_alert_keys:
                    continue
                self._last_alert_keys.add(key)
                with self.alerts_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**alert, "timestamp": time.time()}, ensure_ascii=False) + "\n")
            control = result.get("control", {})
            if control != self._last_control or not self.control_path.exists():
                _write_snapshot(self.control_path, control)
                self._last_control = copy.deepcopy(control)
            payload = {
                "status": status,
                "updated_at": time.time(),
                "healthy": result.get("healthy"),
                "iteration": self._latest.get("iteration"),
                "metrics": result.get("metrics", {}),
                "alerts": result.get("alerts", []),
                "control": result.get("control", {}),
                "recommendations": result.get("recommendations", []),
                "history": list(self._history),
            }
            if error:
                payload["error"] = error
            _write_snapshot(self.status_path, payload)
            self._result = result
            self._cond.notify_all()

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            with self._cond:
                if self._stop_event.is_set() or not self._history:
                    continue
                stale = (time.time() - self._last_publish_at) if self._last_publish_at else None
                self._commit(evaluate_window(list(self._history), thresholds=self.thresholds, stale_for_s=stale))

    def control(self) -> dict[str, Any]:
        with self._cond:
            return dict(self._result.get("control") or {"temperature_boost": 0.0, "sampler_focus": "balanced"})

    def wait_for_result(self, timeout: float = 1.0) -> dict[str, Any]:
        deadline = time.time() + max(0.0, timeout)
        with self._cond:
            while not self._result and time.time() < deadline:
                self._cond.wait(timeout=max(0.01, deadline - time.time()))
            return dict(self._result)

    def summary(self) -> dict[str, Any]:
        with self._cond:
            return {
                "status": "finished" if self._finished else ("running" if self.is_alive() else "stopped"),
                "iterations": len(self._history),
                "healthy": self._result.get("healthy"),
                "alerts": self._result.get("alerts", []),
                "control": self._result.get("control", {}),
                "metrics": self._result.get("metrics", {}),
            }

    def stop_monitoring(self) -> None:
        """Stop thread; mark final status as finished only after a clean training exit."""
        self._finished = True
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=max(1.0, self.interval * 3))
        with self._cond:
            self._commit(evaluate_window(list(self._history), thresholds=self.thresholds), status="finished")

    def stop_if_running(self) -> None:
        if self.is_alive():
            self.stop_without_finish(error="training exited before completion")

    def stop_without_finish(self, *, error: str | None = None) -> None:
        """Stop thread for abnormal exit; leave a final status with error info."""
        self._finished = False
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=max(1.0, self.interval * 3))
        with self._cond:
            payload_result = evaluate_window(list(self._history), thresholds=self.thresholds)
            payload_result["healthy"] = False
            self._commit(payload_result, status="error", error=error)


def watch_log_file(
    watch_path: Path,
    monitor: LiveTrainingMonitor,
    *,
    poll_interval: float = 1.0,
    once: bool = False,
) -> int:
    """Tail a JSONL iteration log and feed rows into ``monitor`` until EOF."""
    offset = 0
    if not monitor.is_alive():
        monitor.start()
    try:
        while True:
            if watch_path.exists():
                with watch_path.open("r", encoding="utf-8") as f:
                    f.seek(offset)
                    chunk = f.read()
                    offset = f.tell()
                for line in chunk.splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        monitor.publish(row)
            if once:
                break
            time.sleep(poll_interval)
    finally:
        monitor.stop_monitoring()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", required=True, help="Path to training JSONL log to tail")
    parser.add_argument("--status", default="monitor_status.json")
    parser.add_argument("--alerts", default="monitor_alerts.jsonl")
    parser.add_argument("--control", default="monitor_control.json")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--thresholds", default="", help="Optional JSON string or path to threshold overrides")
    parser.add_argument("--once", action="store_true", help="Evaluate current log contents once and exit")
    args = parser.parse_args(argv)
    thresholds = None
    if args.thresholds:
        path = Path(args.thresholds)
        raw = path.read_text(encoding="utf-8") if path.exists() else args.thresholds
        thresholds = json.loads(raw)
    monitor = LiveTrainingMonitor(
        status_path=args.status,
        alerts_path=args.alerts,
        control_path=args.control,
        interval=args.interval,
        thresholds=thresholds,
    )
    return watch_log_file(Path(args.watch), monitor, poll_interval=args.interval, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
