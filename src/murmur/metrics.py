"""
Murmur Scientific Evaluation Metrics
Computes False-Stop Rate, Missed-Stop Rate, Stop Delay (median & p95),
with 95% Wilson Score intervals and Non-parametric Bootstrap confidence intervals.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from statsmodels.stats.proportion import proportion_confint

def compute_wilson_ci(count: int, nobs: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """
    Computes point estimate and Wilson score confidence interval.
    Returns: (rate, ci_lower, ci_upper)
    """
    if nobs == 0:
        return 0.0, 0.0, 0.0
    rate = count / nobs
    ci_low, ci_high = proportion_confint(count, nobs, alpha=alpha, method="wilson")
    return float(rate), float(ci_low), float(ci_high)

def compute_bootstrap_latency_ci(
    delays_ms: List[float],
    n_bootstraps: int = 5000,
    alpha: float = 0.05,
    random_seed: int = 42
) -> Dict[str, Tuple[float, float, float]]:
    """
    Computes non-parametric bootstrap confidence intervals for median (p50) and 95th percentile (p95).
    Returns:
      {
         "median": (point_est, ci_lower, ci_upper),
         "p95": (point_est, ci_lower, ci_upper)
      }
    """
    if not delays_ms:
        return {
            "median": (0.0, 0.0, 0.0),
            "p95": (0.0, 0.0, 0.0)
        }

    arr = np.array(delays_ms)
    n = len(arr)
    if n == 1:
        v = float(arr[0])
        return {"median": (v, v, v), "p95": (v, v, v)}

    median_point = float(np.median(arr))
    p95_point = float(np.percentile(arr, 95))

    rng = np.random.default_rng(random_seed)
    boot_medians = np.empty(n_bootstraps)
    boot_p95s = np.empty(n_bootstraps)

    for i in range(n_bootstraps):
        sample = rng.choice(arr, size=n, replace=True)
        boot_medians[i] = np.median(sample)
        boot_p95s[i] = np.percentile(sample, 95)

    low_p = (alpha / 2.0) * 100
    high_p = (1.0 - alpha / 2.0) * 100

    med_low, med_high = np.percentile(boot_medians, [low_p, high_p])
    p95_low, p95_high = np.percentile(boot_p95s, [low_p, high_p])

    return {
        "median": (median_point, float(med_low), float(med_high)),
        "p95": (p95_point, float(p95_low), float(p95_high))
    }

def evaluate_policy(
    decisions: List[Dict[str, Any]],
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Given a list of trial evaluation results for a policy:
    Each dict contains:
      - trial_type: 'listening', 'interrupt', or 'hard'
      - vad_onset_ms: float
      - stopped: bool (whether the policy stopped)
      - stop_time_ms: Optional[float]
    Computes:
      - False-Stop Rate (on listening trials) + Wilson CI
      - Missed-Stop Rate (on interrupt trials) + Wilson CI
      - Stop Delay distribution (median, p95) on true interrupt trials where agent stopped + Bootstrap CI
      - Hard Trial Stop Rate + Wilson CI
    """
    listen_trials = [d for d in decisions if d["trial_type"] == "listening"]
    interrupt_trials = [d for d in decisions if d["trial_type"] == "interrupt"]
    hard_trials = [d for d in decisions if d["trial_type"] == "hard"]

    # 1. False-Stop Rate (Listening trials where agent incorrectly yielded)
    n_listen = len(listen_trials)
    n_false_stop = sum(1 for d in listen_trials if d["stopped"])
    fs_rate, fs_low, fs_high = compute_wilson_ci(n_false_stop, n_listen, alpha=alpha)

    # 2. Missed-Stop Rate (Interrupt trials where agent failed to yield)
    n_interrupt = len(interrupt_trials)
    n_missed_stop = sum(1 for d in interrupt_trials if not d["stopped"])
    ms_rate, ms_low, ms_high = compute_wilson_ci(n_missed_stop, n_interrupt, alpha=alpha)

    # 3. Stop Delay on Interrupt Trials (ms from user speech start to agent stop)
    delays = []
    for d in interrupt_trials:
        if d["stopped"] and d.get("stop_time_ms") is not None and d.get("vad_onset_ms") is not None:
            delay = max(0.0, d["stop_time_ms"] - d["vad_onset_ms"])
            delays.append(delay)

    delay_stats = compute_bootstrap_latency_ci(delays, alpha=alpha)

    # 4. Hard trials (compound agreement + objection)
    n_hard = len(hard_trials)
    n_hard_stopped = sum(1 for d in hard_trials if d["stopped"])
    hard_rate, hard_low, hard_high = compute_wilson_ci(n_hard_stopped, n_hard, alpha=alpha)

    return {
        "n_total": len(decisions),
        "false_stop": {
            "count": n_false_stop,
            "total": n_listen,
            "rate": fs_rate,
            "ci_lower": fs_low,
            "ci_upper": fs_high,
        },
        "missed_stop": {
            "count": n_missed_stop,
            "total": n_interrupt,
            "rate": ms_rate,
            "ci_lower": ms_low,
            "ci_upper": ms_high,
        },
        "stop_delay_ms": {
            "n_measured": len(delays),
            "median": delay_stats["median"][0],
            "median_ci": (delay_stats["median"][1], delay_stats["median"][2]),
            "p95": delay_stats["p95"][0],
            "p95_ci": (delay_stats["p95"][1], delay_stats["p95"][2]),
        },
        "hard_trials_stopped": {
            "count": n_hard_stopped,
            "total": n_hard,
            "rate": hard_rate,
            "ci_lower": hard_low,
            "ci_upper": hard_high,
        }
    }
