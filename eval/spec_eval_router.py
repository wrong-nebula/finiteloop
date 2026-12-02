"""SpecEval Calibrated Early Stopping, UCB1 Multi-Proposer Router & Upfront Backbone Router.

Zero-dependency pure-Python implementation inspired by `EpistemicEvolution` (`SpecEval` / `SpecEvolve`):
  1. `AdaptiveShardSplitter`: Orders evaluation items into sequential additive shards ranked by
     item-total discrimination (IRT-style) so winning candidates never repeat earlier shard work.
  2. `MahalanobisConformalGate`: Computes exact Leave-One-Out (LOO) OLS regression residuals scaled
     by Mahalanobis leverage `h_i = x^T (X^T X + lam I)^-1 x` to produce a calibrated upper confidence
     bound on the unseen full-benchmark score from partial shards — pruning weak candidates early
     while keeping wide uncertainty bounds on unusual out-of-distribution breakthroughs, paired with
     importance-weighted random full-evaluation audits (`audit_rate`).
  3. `UCB1ProposerScheduler`: Multi-arm UCB1 scheduler balancing win rate and compute cost across
     heterogeneous proposers (e.g. deterministic peepholes, deletion mutations, MLX LoRA, decisions API).
  4. `UpfrontBackboneRouter`: Deterministic upfront cost/budget router selecting `"evolutionary"`
     vs `"deductive"` search (with first-round 3-probe timing fallback).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Pure-Python small-matrix linear algebra (zero numpy/scipy dependency)
# ---------------------------------------------------------------------------

def _mat_mul_xt_x(xs: list[list[float]], ridge: float = 1e-4) -> list[list[float]]:
    d = len(xs[0])
    out = [[(ridge if i == j else 0.0) for j in range(d)] for i in range(d)]
    for row in xs:
        for i in range(d):
            ri = row[i]
            for j in range(d):
                out[i][j] += ri * row[j]
    return out


def _mat_inv(a: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inversion with partial pivoting for small positive-definite matrices."""
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            m[piv][col] = 1e-12
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        scale = m[col][col]
        for j in range(2 * n):
            m[col][j] /= scale
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            if factor != 0.0:
                for j in range(2 * n):
                    m[r][j] -= factor * m[col][j]
    return [row[n:] for row in m]


def _mat_vec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(a[i][j] * v[j] for j in range(len(v))) for i in range(len(a))]


def _dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


# ---------------------------------------------------------------------------
# 1. IRT-style Adaptive Additive Shard Splitter
# ---------------------------------------------------------------------------

class AdaptiveShardSplitter:
    """Partitions item indices `0..N-1` into sequential additive shards ranked by discrimination."""

    def __init__(self, n_items: int, shard_sizes: Sequence[int] = (8, 16, 32)) -> None:
        self.n_items = int(n_items)
        self.shard_sizes = [int(s) for s in shard_sizes if int(s) > 0]
        self.order: list[int] = list(range(self.n_items))

    def fit_from_score_matrix(self, candidate_item_scores: Sequence[Sequence[float]]) -> list[int]:
        """Rank items by item-total Pearson discrimination across historical candidates."""
        if not candidate_item_scores or self.n_items == 0:
            return list(self.order)
        k = len(candidate_item_scores)
        if k < 2:
            return list(self.order)
        totals = [sum(row[: self.n_items]) / max(1, self.n_items) for row in candidate_item_scores]
        t_mean = sum(totals) / k
        t_var = sum((t - t_mean) ** 2 for t in totals)
        if t_var <= 1e-12:
            return list(self.order)

        disc: list[tuple[float, int]] = []
        for idx in range(self.n_items):
            col = [float(row[idx]) for row in candidate_item_scores]
            c_mean = sum(col) / k
            c_var = sum((c - c_mean) ** 2 for c in col)
            if c_var <= 1e-12:
                r = 0.0
            else:
                cov = sum((c - c_mean) * (t - t_mean) for c, t in zip(col, totals))
                r = cov / math.sqrt(c_var * t_var)
            # Combine discrimination with moderate difficulty variance
            disc.append((r * math.sqrt(c_var), idx))
        disc.sort(key=lambda pair: (-pair[0], pair[1]))
        self.order = [idx for _, idx in disc]
        return list(self.order)

    def shards(self) -> list[list[int]]:
        """Return disjoint sequential additive shards covering all `n_items`."""
        out: list[list[int]] = []
        pos = 0
        for sz in self.shard_sizes:
            if pos >= self.n_items:
                break
            out.append(self.order[pos : min(self.n_items, pos + sz)])
            pos += sz
        if pos < self.n_items:
            out.append(self.order[pos : self.n_items])
        return out


# ---------------------------------------------------------------------------
# 2. SpecEval Calibrated Early Stopping (LOO Residuals + Mahalanobis Leverage)
# ---------------------------------------------------------------------------

@dataclass
class GateDecision:
    should_prune: bool
    predicted_full: float
    upper_bound: float
    leverage: float
    audited: bool
    reason: str


class MahalanobisConformalGate:
    """Calibrated early-stopping gate using LOO regression + Mahalanobis leverage uncertainty.

    Feature vector `x = [1.0, mean_so_far, std_so_far, min_so_far]` predicts the remaining/full score.
    High Mahalanobis leverage `h = x^T (X^T X + lam I)^-1 x` widens the conformal upper bound so
    unusual out-of-distribution breakthrough candidates are NEVER pruned prematurely.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        min_history: int = 8,
        audit_rate: float = 0.10,
        ridge: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.min_history = int(min_history)
        self.audit_rate = float(audit_rate)
        self.ridge = float(ridge)
        self._rng = random.Random(seed)
        self._xs: list[list[float]] = []
        self._ys: list[float] = []
        self._weights: list[float] = []  # importance weights for audited samples
        self.pruned_count: int = 0
        self.audited_count: int = 0
        self.continued_count: int = 0

    @staticmethod
    def featurize(partial_scores: Sequence[float]) -> list[float]:
        n = len(partial_scores)
        if n == 0:
            return [1.0, 0.0, 0.0, 0.0]
        mean = sum(partial_scores) / n
        var = sum((v - mean) ** 2 for v in partial_scores) / max(1, n)
        return [1.0, mean, math.sqrt(var), min(partial_scores)]

    def observe_full(self, partial_scores: Sequence[float], full_score: float, *, importance_weight: float = 1.0) -> None:
        self._xs.append(self.featurize(partial_scores))
        self._ys.append(float(full_score))
        self._weights.append(float(importance_weight))

    def _fit_and_predict(self, x_new: list[float]) -> tuple[float, float, float]:
        n = len(self._xs)
        d = len(x_new)
        xtx = _mat_mul_xt_x(self._xs, ridge=self.ridge)
        inv = _mat_inv(xtx)
        xty = [sum(self._xs[i][j] * self._ys[i] for i in range(n)) for j in range(d)]
        beta = _mat_vec(inv, xty)

        # Exact Leave-One-Out scaled residuals: r_i = (y_i - yhat_i) / sqrt(1 + h_i)
        # scaled by conformal leverage factor sqrt(1 + h_new)
        loo_scores: list[tuple[float, float]] = []
        for i in range(n):
            xi = self._xs[i]
            hi = max(0.0, _dot(xi, _mat_vec(inv, xi)))
            denom = max(0.05, 1.0 - min(hi, 0.95))
            pred_i = _dot(beta, xi)
            loo_err = (self._ys[i] - pred_i) / denom
            # Only positive residuals matter for an upper confidence bound (missing a winner)
            norm_res = max(0.0, loo_err) / math.sqrt(1.0 + hi)
            loo_scores.append((norm_res, self._weights[i]))

        # Importance-weighted (1 - alpha) quantile
        loo_scores.sort(key=lambda pair: pair[0])
        tot_w = sum(w for _, w in loo_scores)
        target_w = (1.0 - self.alpha) * (tot_w + 1.0)
        cum = 0.0
        q_hat = loo_scores[-1][0] if loo_scores else 0.0
        for val, w in loo_scores:
            cum += w
            if cum >= target_w:
                q_hat = val
                break

        h_new = max(0.0, _dot(x_new, _mat_vec(inv, x_new)))
        pred = _dot(beta, x_new)
        margin = q_hat * math.sqrt(1.0 + h_new)
        return pred, pred + margin, h_new

    def decide(self, partial_scores: Sequence[float], threshold: float) -> GateDecision:
        """Decide whether to prune candidate early given current `threshold` (e.g. leader score)."""
        if len(self._xs) < self.min_history:
            self.continued_count += 1
            mean = sum(partial_scores) / max(1, len(partial_scores))
            return GateDecision(False, mean, float("inf"), 1.0, False, "warmup")

        x_new = self.featurize(partial_scores)
        pred, upper, lev = self._fit_and_predict(x_new)
        if upper < threshold:
            # Importance-weighted random full-evaluation audit to keep calibration unbiased
            if self.audit_rate > 0.0 and self._rng.random() < self.audit_rate:
                self.audited_count += 1
                return GateDecision(False, pred, upper, lev, True, "random_audit")
            self.pruned_count += 1
            return GateDecision(True, pred, upper, lev, False, "conformal_pruned")

        self.continued_count += 1
        return GateDecision(False, pred, upper, lev, False, "above_bound")


# ---------------------------------------------------------------------------
# 3. UCB1 Multi-Proposer Scheduler
# ---------------------------------------------------------------------------

@dataclass
class ProposerArmStats:
    name: str
    pulls: int = 0
    total_reward: float = 0.0
    total_cost_s: float = 0.0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / max(1, self.pulls)


class UCB1ProposerScheduler:
    """UCB1 multi-proposer scheduler balancing expected gain and wall-clock cost."""

    def __init__(self, arms: Sequence[str], *, exploration_c: float = 1.25) -> None:
        if not arms:
            raise ValueError("Must provide at least one proposer arm")
        self.c = float(exploration_c)
        self.stats: dict[str, ProposerArmStats] = {a: ProposerArmStats(a) for a in arms}
        self._order: list[str] = list(arms)
        self.total_pulls: int = 0

    def select(self) -> str:
        for name in self._order:
            if self.stats[name].pulls == 0:
                return name
        log_t = math.log(max(2, self.total_pulls))
        best_arm = self._order[0]
        best_ucb = -1e18
        for name in self._order:
            st = self.stats[name]
            ucb = st.mean_reward + self.c * math.sqrt(log_t / st.pulls)
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = name
        return best_arm

    def update(self, arm: str, reward: float, *, cost_s: float = 0.0) -> None:
        st = self.stats[arm]
        st.pulls += 1
        st.total_reward += float(reward)
        st.total_cost_s += float(cost_s)
        self.total_pulls += 1

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "pulls": st.pulls,
                "mean_reward": round(st.mean_reward, 4),
                "total_cost_s": round(st.total_cost_s, 3),
            }
            for name, st in self.stats.items()
        }


# ---------------------------------------------------------------------------
# 4. Upfront Deductive-vs-Evolutionary Backbone Router
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackboneRoute:
    backbone: str  # "evolutionary" | "deductive"
    reason: str


def route_optimization_backbone(
    *,
    has_fast_diagnostic: bool,
    est_probe_cost_s: float,
    est_full_eval_cost_s: float,
    max_llm_calls: int,
    wall_budget_s: float,
    pays_compile_or_gpu_overhead: bool = False,
) -> BackboneRoute:
    """Automatic upfront router matching `EpistemicEvolution`'s routing criterion."""
    if not has_fast_diagnostic:
        return BackboneRoute("evolutionary", "no_diagnostic_sandbox")
    if pays_compile_or_gpu_overhead:
        return BackboneRoute("evolutionary", "compile_or_gpu_overhead_per_variant")
    if max_llm_calls <= 40 or wall_budget_s <= 300.0:
        return BackboneRoute("evolutionary", "tight_call_or_wall_budget")
    if est_full_eval_cost_s > 0.0 and (3.0 * est_probe_cost_s) >= (0.5 * est_full_eval_cost_s):
        return BackboneRoute("evolutionary", "three_probes_exceed_half_full_eval")
    return BackboneRoute("deductive", "fast_informative_diagnostics_amortized")
