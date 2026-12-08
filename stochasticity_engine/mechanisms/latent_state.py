from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import exprel, logsumexp


def generator(transition_rates: np.ndarray) -> np.ndarray:
    # Q_ij >= 0 for i != j; rows sum to zero.
    return (
        transition_rates
        - np.diag(transition_rates.sum(axis=1))
    )


def stationary_distribution(q: np.ndarray) -> np.ndarray:
    equations = q.T.copy()
    equations[-1] = 1.
    rhs = np.zeros(len(q))
    rhs[-1] = 1.
    return np.linalg.solve(equations, rhs)


def _constant_step(
    probabilities: np.ndarray,
    q: np.ndarray,
    hazard:np.ndarray,
    duration: float,
) -> tuple[np.ndarray, float]:
    killed = q - np.diag(hazard)
    # Remove common exponential decay before exponentiating long intervals.
    shift = -float(hazard.min())

    if duration * np.ptp(hazard) > 500:
        shift = float(np.linalg.eigvals(killed).real.max())

    mass = (
        probabilities
        @ expm(
            (killed - shift * np.eye(len(q)))
            * duration
        )
    )
    mass = np.maximum(mass, 0.)
    total = mass.sum()

    if total == 0.:
        # Reducible generators can have inaccessible, slowly decaying states.
        p, left = _constant_step(probabilities, q, hazard, duration / 2)
        p, right = _constant_step(p, q, hazard, duration / 2)
        return p, left + right

    return mass / total, float(np.log(total) + shift * duration)


def _trend_step(
    probabilities: np.ndarray,
    q: np.ndarray,
    hazard: np.ndarray,
    duration: float,
    slope: float,
) -> tuple[np.ndarray, float]:
    # Normalized forward equation: p' = pQ - p*h + p*E[h].
    # The log-survival derivative is -E[h].
    def derivative(t: float, y: np.ndarray) -> np.ndarray:
        p = y[:-1]
        h = hazard * np.exp(slope * t)
        mean = p @ h

        return np.r_[p @ q + p * (mean - h), -mean]

    result = solve_ivp(
        derivative,
        (0., duration),
        np.r_[probabilities, 0.],
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
        t_eval=[duration],
    )
    if not result.success:
        raise RuntimeError(result.message)

    p = np.maximum(result.y[:-1, -1], 0.)

    return p / p.sum(), float(result.y[-1, -1])


def filter_states(
    q: np.ndarray,
    initial: np.ndarray,
    durations: np.ndarray,
    hazards: np.ndarray,
    log_emissions: np.ndarray,
    *,
    slope: float = 0.,
    return_states: bool = False,
) -> tuple[float, np.ndarray]:
    # Row-vector filtering; emission rows correspond to boundary timestamps.
    p = initial
    likelihood = 0.
    states = np.empty_like(log_emissions) if return_states else None

    for i, emission in enumerate(log_emissions):
        if i:
            hazard = hazards[i - 1]
            duration = durations[i - 1]

            if np.all(hazard == hazard[0]):
                # A common hazard changes survival but gives no state information.
                p = p @ expm(q * duration)
                p /= p.sum()
                increment = (
                    -hazard[0] * duration * exprel(slope * duration)
                    if hazard[0] else 0.
                )

            elif slope:
                p, increment = _trend_step(p, q, hazard, duration, slope)

            else:
                p, increment = _constant_step(p, q, hazard, duration)
            likelihood += increment

        if np.any(emission):
            with np.errstate(divide="ignore"):
                weights = np.log(p) + emission
            normalizer = logsumexp(weights)

            if not np.isfinite(normalizer):
                return (
                    -np.inf,
                    np.full_like(
                        states
                        if return_states
                        else p,
                        np.nan
                    )
                )

            p = np.exp(weights - normalizer)
            likelihood += normalizer

        if return_states:
            states[i] = p

    return float(likelihood), states if return_states else p
