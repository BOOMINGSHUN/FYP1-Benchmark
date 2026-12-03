"""Causal replay and hysteresis for two-zone streams."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Policy:
    kind: str
    rate: float = 0.12
    threshold: float = 0.55
    confirms: int = 1
    stale: float = 5.0
    fast: bool = False


def replay(times, segments, q, quality, prior, quality_scale, policy):
    """Return posterior, estimated zone, confirmation state and directed alerts.

    Event codes are -1 (none), 0 (B→A), and 1 (A→B). A recovery after a stale
    period reinitialises the state and is flagged separately from an alert.
    """
    n = len(times)
    probabilities = np.empty(n, dtype=float)
    estimated = np.full(n, -1, dtype=np.int8)
    confirmed = estimated.copy()
    alerts = estimated.copy()
    recovery = np.zeros(n, dtype=bool)
    ages = np.empty(n, dtype=float)
    prior = min(max(float(prior), 1e-5), 1 - 1e-5)
    odds_prior = math.log(prior / (1 - prior))
    bayes = policy.kind in {"fixed", "confidence", "reliability", "recency", "adaptive", "hmm"}
    history = deque(maxlen=policy.confirms)
    previous_segment = None
    for idx, (time, segment, observation, reliability) in enumerate(zip(times, segments, q, quality)):
        if segment != previous_segment:
            previous_segment = segment
            p, last_time, last_evidence = prior, time, -math.inf
            state = candidate = -1
            consecutive, pending_recovery = 0, False
            history.clear()
        dt = float(time - last_time)
        if dt < 0:
            raise ValueError("Times must be ordered within segment")
        gap = float(time - last_evidence)
        fresh = bool(reliability > 0 and math.isfinite(observation))
        if gap > policy.stale:
            pending_recovery = pending_recovery or state >= 0
            p, state, candidate, consecutive = prior, -1, -1, 0
            history.clear()
        if bayes:
            # Continuous-time symmetric two-state chain.
            p = 0.5 + (p - 0.5) * math.exp(-2 * policy.rate * dt)
        if fresh:
            last_evidence = time
            observation = min(max(float(observation), 1e-5), 1 - 1e-5)
            if bayes:
                weight = 1.0
                if policy.kind in {"confidence", "adaptive"}:
                    weight *= abs(2 * observation - 1)
                if policy.kind in {"reliability", "adaptive"}:
                    weight *= min(float(reliability) / max(quality_scale, 1e-6), 1.0)
                if policy.kind in {"recency", "adaptive"} and gap <= policy.stale:
                    weight *= math.exp(-0.6 * max(0.0, gap - 1.1))
                p = min(max(p, 1e-8), 1 - 1e-8)
                update = math.log(p / (1 - p)) + weight * (
                    math.log(observation / (1 - observation)) - odds_prior)
                p = 1 / (1 + math.exp(-update))
            elif policy.kind == "majority":
                history.append(observation > 0.5)
                p = sum(history) / len(history)
            else:
                p = observation

            zone = int(p > 0.5)
            certainty = max(p, 1 - p)
            if certainty < policy.threshold or p == 0.5:
                candidate, consecutive = -1, 0
            else:
                consecutive = consecutive + 1 if candidate == zone else 1
                candidate = zone
                fast = policy.fast and certainty >= 0.94
                required = 1 if policy.kind == "majority" or fast else policy.confirms
                if consecutive >= required:
                    if state >= 0 and zone != state:
                        alerts[idx] = zone
                    recovery[idx] = pending_recovery
                    pending_recovery = False
                    state = zone
        else:
            candidate, consecutive = -1, 0
            if policy.kind == "majority":
                history.clear()

        probabilities[idx] = p
        if state >= 0:
            estimated[idx] = int(p > 0.5) if p != 0.5 else state
            confirmed[idx] = state
        ages[idx] = time - last_evidence
        last_time = time
    return probabilities, estimated, confirmed, alerts, recovery, ages


def estimated_rate(meta):
    """Estimate a descriptive flip intensity from known-labelled exposure."""
    t = meta.time.to_numpy()
    z = meta.zone.to_numpy()
    s = meta.segment.to_numpy()
    eligible = (z[1:] >= 0) & (z[:-1] >= 0) & (s[1:] == s[:-1])
    count = ((z[1:] != z[:-1]) & eligible).sum()
    duration = (t[1:] - t[:-1])[eligible].sum()
    # Includes a small prior count because TRA often brackets all changes.
    return float((count + 1) / (duration + 60))
