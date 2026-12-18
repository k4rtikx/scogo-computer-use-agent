"""Adaptive task sampler for verifiable GRPO training.

Fixed random task sampling wastes most optimizer steps on all-success or
all-failure groups (zero group advantage).  ``AdaptiveTaskSampler`` tracks a
sliding window of per-task rewards/successes and prioritizes tasks in the
"learning zone" (non-trivial success rate and non-zero reward variance), while
still exploring unseen tasks and balancing categories and subtasks.

Strategies:
* ``adaptive`` (default): weighted, without-replacement selection using the
  learning-zone score plus category/staleness balancing;
* ``round_robin``: category-balanced cycling;
* ``random``: deterministic random sampling (previous behaviour).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
import random
from typing import Any, Iterable, Sequence


@dataclass
class TaskWindow:
    rewards: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    successes: deque[bool] = field(default_factory=lambda: deque(maxlen=8))
    attempts: int = 0
    last_iteration: int = -1

    def add(self, rewards: Sequence[float], successes: Sequence[bool], iteration: int) -> None:
        self.attempts += 1
        self.rewards.extend(float(r) for r in rewards)
        self.successes.extend(bool(s) for s in successes)
        self.last_iteration = int(iteration)

    @property
    def success_rate(self) -> float:
        return sum(self.successes) / len(self.successes) if self.successes else 0.0

    @property
    def reward_mean(self) -> float:
        return sum(self.rewards) / len(self.rewards) if self.rewards else 0.0

    @property
    def reward_std(self) -> float:
        if len(self.rewards) < 2:
            return 0.0
        mean = self.reward_mean
        return math.sqrt(sum((r - mean) ** 2 for r in self.rewards) / len(self.rewards))

    @property
    def advantage_signal(self) -> float:
        return self.reward_std


class AdaptiveTaskSampler:
    """Track task-level learning signal and select useful tasks per iteration."""

    def __init__(
        self,
        tasks: Sequence[Any],
        *,
        seed: int = 0,
        strategy: str = "adaptive",
        window: int = 8,
        min_signal_std: float = 0.02,
        focus: str = "balanced",
    ) -> None:
        if strategy not in {"adaptive", "round_robin", "random"}:
            raise ValueError(f"unknown sampler strategy {strategy!r}")
        if focus not in {"balanced", "variance"}:
            raise ValueError(f"unknown sampler focus {focus!r}")
        if window < 1:
            raise ValueError("window must be positive")
        self.tasks = list(tasks)
        self.strategy = strategy
        self.rng = random.Random(int(seed))
        self.window = int(window)
        self.min_signal_std = float(min_signal_std)
        self.focus = focus
        self.stats: dict[str, TaskWindow] = {
            self._task_id(t, i): TaskWindow() for i, t in enumerate(self.tasks)
        }
        self._category_cycle = 0
        self._selection_counts: Counter[str] = Counter()
        self._recent_categories: deque[str] = deque(maxlen=max(4, self.window * 2))

    @staticmethod
    def _task_id(task: Any, index: int) -> str:
        tid = getattr(task, "task_id", None)
        if tid is None and isinstance(task, dict):
            tid = task.get("task_id") or task.get("id")
        return str(tid if tid not in (None, "") else f"task_{index}")

    @staticmethod
    def _category(task: Any) -> str:
        if isinstance(task, dict):
            return str(task.get("category") or "?")
        return str(getattr(task, "category", "?"))

    def set_focus(self, focus: str) -> None:
        if focus in {"balanced", "variance"}:
            self.focus = focus

    def record(self, task_id: str, rewards: Sequence[float], successes: Sequence[bool], *, iteration: int = 0) -> None:
        if task_id not in self.stats:
            self.stats[task_id] = TaskWindow()
        self.stats[task_id].add(rewards, successes, iteration)

    def update(self, task_id: str, rewards: Sequence[float], successes: Sequence[bool], *, iteration: int = 0) -> None:
        self.record(task_id, rewards, successes, iteration=iteration)

    def status(self, task_id: str) -> str:
        st = self.stats.get(task_id)
        if st is None or st.attempts == 0:
            return "unseen"
        sr = st.success_rate
        if sr >= 0.95:
            return "mastered"
        if sr <= 0.05 and st.reward_std < self.min_signal_std:
            return "stuck"
        return "learning"

    def score(self, task_id: str, *, category: str | None = None, iteration: int = 0) -> float:
        """Priority weight for one task (higher = more likely to be sampled)."""
        st = self.stats.get(task_id) or TaskWindow()
        cat = category if category is not None else "?"
        if st.attempts == 0:
            base = 3.5
        else:
            sr = st.success_rate
            rstd = st.reward_std
            if sr >= 0.95:
                base = 0.05
            elif sr <= 0.05 and rstd < self.min_signal_std:
                base = 0.18 + 0.8 * min(1.0, rstd / max(1e-6, self.min_signal_std))
            else:
                zone = max(0.0, 1.0 - abs(2.0 * sr - 1.0))
                # Dense rewards typically produce std 0.02-0.15 on hard tasks;
                # normalize at 0.05 so every all-fail-but-varied task stays in
                # the learning zone instead of being buried under unseen tasks.
                variance_term = min(1.0, rstd / 0.05)
                base = 1.0 + 4.0 * variance_term + 2.0 * zone
                if self.focus == "variance":
                    base *= 2.0
        # Category balancing over recent selections prevents collapse to one task kind.
        recent = sum(1 for c in self._recent_categories if c == cat)
        cat_weight = 1.0 / (1.0 + 0.7 * recent)
        # Mild staleness boost for revisiting tasks not seen for a while.
        stale = 1.0
        if st.attempts > 0 and iteration > st.last_iteration:
            stale = 1.0 + min(0.5, 0.05 * (iteration - st.last_iteration))
        return max(1e-6, base * cat_weight * stale)

    def select(self, k: int = 1, *, iteration: int = 0) -> list[tuple[int, Any]]:
        """Return up to ``k`` unique ``(index, task)`` pairs for this iteration."""
        k = max(0, min(int(k), len(self.tasks)))
        if k == 0:
            return []
        if self.strategy == "random":
            indices = list(range(len(self.tasks)))
            self.rng.shuffle(indices)
            chosen = indices[:k]
        elif self.strategy == "round_robin":
            by_cat: dict[str, deque[int]] = defaultdict(deque)
            for i, t in enumerate(self.tasks):
                by_cat[self._category(t)].append(i)
            cats = sorted(by_cat)
            if not cats:
                return []
            chosen: list[int] = []
            seen: set[int] = set()
            # Rotate start category so repeated calls stay balanced.
            start = self._category_cycle % len(cats)
            self._category_cycle += 1
            while len(chosen) < k:
                progressed = False
                for offset in range(len(cats)):
                    cat = cats[(start + offset) % len(cats)]
                    queue = by_cat[cat]
                    while queue and queue[0] in seen:
                        queue.popleft()
                    if queue:
                        idx = queue.popleft()
                        seen.add(idx)
                        chosen.append(idx)
                        progressed = True
                        if len(chosen) >= k:
                            break
                if not progressed:
                    break
        else:
            # Weighted sampling without replacement (Efraimidis-Spirakis keys).
            available = list(range(len(self.tasks)))
            chosen = []
            temp_recent = Counter(self._recent_categories)
            for _ in range(k):
                if not available:
                    break
                best_idx = None
                best_key = -1.0
                for idx in available:
                    task = self.tasks[idx]
                    tid = self._task_id(task, idx)
                    cat = self._category(task)
                    weight = self.score(tid, category=cat, iteration=iteration)
                    weight /= 1.0 + 0.5 * temp_recent[cat]
                    u = max(1e-12, self.rng.random())
                    key = u ** (1.0 / weight)
                    if key > best_key:
                        best_key = key
                        best_idx = idx
                if best_idx is None:
                    break
                chosen.append(best_idx)
                available.remove(best_idx)
                temp_recent[self._category(self.tasks[best_idx])] += 1
        for idx in chosen:
            tid = self._task_id(self.tasks[idx], idx)
            cat = self._category(self.tasks[idx])
            self._selection_counts[tid] += 1
            self._recent_categories.append(cat)
        return [(idx, self.tasks[idx]) for idx in chosen]

    def summary(self) -> dict[str, Any]:
        rows = []
        status_counts: Counter[str] = Counter()
        for i, task in enumerate(self.tasks):
            tid = self._task_id(task, i)
            st = self.stats[tid]
            status = self.status(tid)
            status_counts[status] += 1
            rows.append(
                {
                    "task_id": tid,
                    "category": self._category(task),
                    "attempts": st.attempts,
                    "success_rate": round(st.success_rate, 4),
                    "reward_mean": round(st.reward_mean, 4),
                    "reward_std": round(st.reward_std, 4),
                    "status": status,
                    "score": round(self.score(tid, category=self._category(task)), 4),
                    "selected": int(self._selection_counts.get(tid, 0)),
                }
            )
        category_counts = Counter(self._category(t) for t in self.tasks)
        return {
            "strategy": self.strategy,
            "focus": self.focus,
            "tasks": len(self.tasks),
            "status_counts": dict(status_counts),
            "category_counts": dict(category_counts),
            "recent_categories": dict(Counter(self._recent_categories)),
            "task_stats": rows,
        }
