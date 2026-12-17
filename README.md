# Stochasticity-Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square)](https://www.python.org/downloads/)
&nbsp;
[![License](https://img.shields.io/badge/License-BSD--3--Clause-green?style=flat-square)](LICENSE)
</br>
[![Tests](https://img.shields.io/github/actions/workflow/status/mirabelleding/Stochasticity-Engine/tests.yml?branch=main&style=flat-square&label=Tests)](https://github.com/mirabelleding/Stochasticity-Engine/actions/workflows/tests.yml)
&nbsp;
[![Coverage](https://img.shields.io/badge/Coverage-%E2%89%A595%25-green?style=flat-square)](pyproject.toml)

A composable computational framework for the modelling and investigation of stochastic phenomena, encompassing statistical inference, simulation, forecasting, model configuration search and empirical studies.

*Currently supporting temporal point processes.*

## Design Philosophy

> ***Composability by design.***

Many classical stochastic process families can be conceptualized as compositions of underlying mathematical mechanisms. The architecture of Stochasticity-Engine embodies this compositional paradigm, treating mechanisms as the fundamental abstractions rather than individual process families.

Poisson, Hawkes and Markov-modulated processes consequently emerge as particular configurations within a unified modelling architecture. Rather than sharing computational utilities across distinct model implementations, the framework establishes composability at the modelling abstraction layer itself.

This architecture allows mathematical mechanisms to be composed, extended and systematically explored while retaining specialized numerical procedures where computationally appropriate.

See [Computational Implementation](https://mirabelleding.github.io/Stochasticity-Engine/docs/implementation.html) for the underlying computational design.

## Installation

*Requires Python 3.11 or later.*

```bash
pip install "git+https://github.com/mirabelleding/Stochasticity-Engine.git"
```

## Examples

[**Model Demonstration**](https://nbviewer.org/github/mirabelleding/Stochasticity-Engine/blob/main/examples/model-demonstration.ipynb) —
A comprehensive, reproducible demonstration of mechanism composition,
statistical inference, model configuration search, interactive
diagnostics, probabilistic forecasting, stochastic simulation
and visualization.

*[Source notebook](examples/model-demonstration.ipynb)*


## Mathematical Framework

### Observation Process

Let an observed occurrence be represented by

```math
(t_i,s_i,\mathbf{m}_i),
```

where $t_i$ denotes its timestamp, $s_i$ identifies its dimension, and $\mathbf{m}_i$ denotes its associated categorical marks.

A dimension may represent a subject, entity, location, event category or another discrete component of the stochastic system.

Multiple occurrences associated with the same dimension and timestamp may be represented as a single arrival of multiplicity $B_i$:

```math
(t_i,s_i,B_i,\mathbf{m}_{i1},\ldots,\mathbf{m}_{iB_i}).
```

The arrival process and occurrence process coincide when batch arrivals are disabled.

### Composable Conditional Intensity

The general dimension-specific conditional arrival intensity is
```math
\begin{aligned}
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}}=k)
&=P_s(t)\Bigg[
\mu_s\exp\left(C(t)+T(t)+D(t)+\ell_k\right)\\
&\qquad+
\sum_{i:t_i < t}
B_i\alpha_{s,s_i}
\exp\left(-\beta(t-t_i)\right)
\Bigg].
\end{aligned}
```

| Notation | Interpretation |
|---|---|
| $P_s(t)$ | Dimension-specific observation exposure indicator |
| $\mu_s$ | Dimension-specific reference arrival intensity |
| $C(t)$ | Calendar-dependent log-intensity effect |
| $T(t)$ | Deterministic temporal trend |
| $D(t)$ | Structural level and slope changes |
| $\ell_k$ | Latent-state log-intensity multiplier |
| $\alpha_{s,r}$ | Excitation amplitude from source dimension $r$ to target dimension $s$ |
| $\beta$ | Shared exponential excitation decay rate |
| $B_i$ | Number of occurrences associated with arrival $i$ |
| $\mathcal{H}_{t^{-}}$ | Observed history immediately preceding time $t$ |
| $Z_{t^{-}}$ | Latent state immediately preceding time $t$ |

Each optional mechanism may be disabled independently.

Calendar, trend, changepoint and latent baseline effects enter multiplicatively through the exponential link. Historical excitation enters additively.

The exposure indicator constrains observable intensity without suspending excitation decay or latent-state transitions during unexposed periods.

### Latent-State Dynamics

The latent process is governed by a continuous-time Markov chain with generator matrix $Q$.

```math
\Pr(Z_{t+h}=j\mid Z_t=k)
=
[e^{Qh}]_{kj}.
```

The conditional intensity given the observed history alone is obtained by marginalizing over the latent-state distribution:

```math
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}})
=
\sum_{k=1}^{K}
\Pr(Z_{t^{-}}=k\mid\mathcal{H}_{t^{-}})
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}}=k).
```

Latent states may modulate baseline intensity, categorical mark distributions or both.

### Batch Arrivals and Marks

Each arrival generates a positive integer number of occurrences:

```math
B_i\mid s_i=s\sim g_s.
```

Marks associated with individual occurrences follow dimension-specific categorical distributions, optionally conditional on the latent state.

```math
\Pr(M^{(j)}=m\mid s,Z=k)
=
p_{j,s,k}(m).
```

Under the conditional independence assumptions, the marked arrival intensity is

```math
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}}=k)
g_s(b)
\prod_{r=1}^{b}
\prod_{j=1}^{J}
p_{j,s,k}(m_{rj}).
```

Arrival intensity and occurrence intensity are related by

```math
\lambda_s^{\mathrm{occ}}(t)
=
\mathbb{E}[B\mid s]
\lambda_s^{\mathrm{arr}}(t).
```

*Intensity is a rate, not a probability.*

### Model Composition

Classical stochastic process families emerge as particular mechanism configurations.

| Process | Periodicity / Trend | Excitation | Latent Baseline |
|---|---|---|---|
| Homogeneous Poisson | — | — | — |
| Nonhomogeneous Poisson | ✓ | — | — |
| Hawkes | — | ✓ | — |
| Nonhomogeneous Hawkes | ✓ | ✓ | — |
| Markov-Modulated Poisson | — | — | ✓ |
| Markov-Modulated Hawkes | — | ✓ | ✓ |
| Nonhomogeneous Markov-Modulated Hawkes | ✓ | ✓ | ✓ |

Exposure constraints, structural changes, batch arrivals and categorical marks may be incorporated into these configurations.

See [Mathematical Methodology](https://mirabelleding.github.io/Stochasticity-Engine/docs/mathematics.html) for the mathematical foundations and statistical formulations.

## Modelling Interface

### Data Structures

The model accepts occurrence records and optional exposure records as Polars/Pandas DataFrames, column-oriented mappings or sequences of record mappings.

#### Occurrences

```python
occurrences = [
    {
        "timestamp": "2026-01-05 10:00:00",
        "subject": "A",
        "severity": 3,
    },
    {
        "timestamp": "2026-01-05 14:00:00",
        "subject": "B",
        "severity": 2,
    },
    {
        "timestamp": "2026-01-06 11:00:00",
        "subject": "A",
        "severity": 4,
    },
    {
        "timestamp": "2026-01-06 15:00:00",
        "subject": "B",
        "severity": 3,
    },
    {
        "timestamp": "2026-01-07 10:00:00",
        "subject": "A",
        "severity": 2,
    },
    {
        "timestamp": "2026-01-07 14:00:00",
        "subject": "B",
        "severity": 4,
    },
]
```

| Attribute | Description |
|---|---|
| Timestamp | Timestamp of the occurrence |
| Dimension | Discrete component associated with the occurrence; optional |
| Marks | One or more categorical attributes associated with the occurrence; optional |

Timestamp, dimension and mark column names are configurable.

#### Exposure

```python
exposure = [
    {
        "subject": "A",
        "start": "2026-01-05 09:00:00",
        "end": "2026-01-07 18:00:00",
    },
    {
        "subject": "B",
        "start": "2026-01-05 09:00:00",
        "end": "2026-01-07 18:00:00",
    },
    {
        "subject": "A",
        "start": "2026-01-09 09:00:00",
        "end": "2026-01-11 18:00:00",
    },
    {
        "subject": "B",
        "start": "2026-01-10 09:00:00",
        "end": "2026-01-12 18:00:00",
    },
]
```

| Attribute | Description |
|---|---|
| Dimension | Identifier corresponding to the occurrence dimension |
| `start` | Beginning of the exposure interval (inclusive) |
| `end` | End of the exposure interval (exclusive) |

Exposure intervals must not overlap within the same dimension. Multiple disjoint exposure intervals may be specified for each dimension.

*When provided, exposure defines the complete observation intervals, preventing unexposed periods from being misinterpreted as reduced occurrence intensity. All occurrences must fall within their corresponding exposure intervals.*

When `exposure=None`, continuous historical exposure is inferred from the earliest occurrence to the latest occurrence, with a one-second extension to the final boundary.

All timestamps must be timezone-naive and use a consistent time basis.

### Instantiation and Model Fitting

```python
from stochasticity_engine import (
    TemporalPointProcess,
    Calendar,
    LinearTrend,
    ExponentialKernel,
    MarkovChain,
    BatchArrival,
)

model = TemporalPointProcess(
    occurrences=occurrences,
    exposure=exposure,
    timestamp="timestamp",
    dimension="subject",
    marks="severity",
    mark_support={"severity": range(1, 6)},
    mark_smoothing=.5,
    periodicity=Calendar(components=("weekday",)),
    trend=LinearTrend(regularization=1.),
)

model.fit()
```

#### Input Configuration

| Argument | Default | Description |
|---|---|---|
| `occurrences` | Required | Occurrence records |
| `exposure` | `None` | Historical exposure intervals |
| `timestamp` | Required | Timestamp column name |
| `dimension` | `None` | Dimension column name |
| `marks` | `None` | Mark column name or sequence of mark column names |
| `mark_support` | `None` | Mapping of mark names to permitted categories |
| `mark_smoothing` | `0.` | Additive smoothing for independent categorical mark distributions |

Explicit mark support may include categories absent from the training observations.

### Mechanism Specifications

| Argument | Specification | Description |
|---|---|---|
| `periodicity` | `Calendar` | Deterministic calendar effects |
| `trend` | `LinearTrend` and subclasses | Temporal variation in baseline intensity |
| `excitation` | `ExponentialKernel` | Historical self-excitation or cross-excitation |
| `latent` | `MarkovChain` | Continuous-time latent-state modulation |
| `batch` | `BatchArrival` | Multiple occurrences per arrival |
| `changepoints` | `ChangePoint` | Structural level and slope changes |

All mechanism arguments default to `None`.

Omitting all optional mechanisms produces a homogeneous Poisson process with dimension-specific reference rates.

#### Periodicity

```python
Calendar(
    components=("weekday", "hour"),
    regularization=1.,
    smoothing=0.,
)
```

| Argument | Default | Description |
|---|---|---|
| `components` | `("weekday", "hour")` | Calendar components |
| `regularization` | `1.` | Coefficient shrinkage penalty |
| `smoothing` | `0.` | Cyclic adjacent-category smoothing penalty |

Available calendar components:

| Component | Categories | Description |
|---|---:|---|
| `"weekday"` | 7 | Day-of-week effects |
| `"hour"` | 24 | Hour-of-day effects |
| `"weekhour"` | 168 | Weekday–hour interaction effects |
| `"month"` | 12 | Month-of-year effects |

`"weekhour"` cannot be combined with separate `"weekday"` or `"hour"` components.

#### Temporal Trends

Let $u(t)$ denote normalized elapsed time relative to the training observation span.

| Specification | Log-intensity effect |
|---|---|
| `LinearTrend` | $\gamma u(t)$ |
| `PiecewiseLinearTrend` | $\gamma_0u(t)+\sum_j\gamma_j(u(t)-\kappa_j)_+$ |
| `CappedLinearTrend` | $\gamma\min(u(t),\kappa)$ |
| `PolynomialTrend` | $\sum_{j=1}^{d}\gamma_j u(t)^j$ |
| `LogarithmicTrend` | $\gamma\log(1+ru(t))$ |
| `SaturatingTrend` | $\gamma(1-e^{-ru(t)})$ |

```python
from stochasticity_engine import (
    LinearTrend,
    PiecewiseLinearTrend,
    CappedLinearTrend,
    PolynomialTrend,
    LogarithmicTrend,
    SaturatingTrend,
)

LinearTrend(regularization=1.)

PiecewiseLinearTrend(
    knots=["2026-02-01", "2026-03-01"],
    regularization=1.,
)

CappedLinearTrend(
    cap="2026-03-01",
    regularization=1.,
)

PolynomialTrend(
    degree=2,
    regularization=1.,
)

LogarithmicTrend(
    rate=1.,
    regularization=1.,
)

SaturatingTrend(
    rate=3.,
    regularization=1.,
)
```

| Argument | Default | Description |
|---|---|---|
| `regularization` | `0.` | Trend coefficient shrinkage penalty |
| `knots` | Required | Piecewise-linear slope-change timestamps |
| `cap` | Required | Timestamp after which a capped trend becomes constant |
| `degree` | `2` | Polynomial degree (2–5) |
| `rate` | `1.` / `3.` | Shape parameter for logarithmic / saturating trends |
| `tolerance` | `1e-4` | Numerical approximation tolerance for nonlinear trend bases |

Trend knots and caps must lie within the training observation span. The `rate` argument is a specified hyperparameter rather than an estimated coefficient.

#### Excitation

```python
ExponentialKernel(cross_excitation=False)
```

The excitation kernel is

```math
\phi_{sr}(h)=\alpha_{sr}e^{-\beta h},
\qquad h>0.
```

| Argument | Default | Description |
|---|---|---|
| `cross_excitation` | `False` | Enable excitation between different dimensions |

With `cross_excitation=False`, each dimension maintains an independent excitation history.

With `cross_excitation=True`, occurrences associated with one dimension may affect subsequent arrival intensities associated with other dimensions.

Excitation depends on historical occurrence counts and elapsed time, not on categorical mark values. The excitation decay rate is shared across dimensions.

#### Latent States

```python
MarkovChain(
    kind="ctmc",
    states=2,
    modulates=("baseline",),
    mark_regularization=1.,
    maxiter=1000,
)
```

| Argument | Default | Description |
|---|---|---|
| `kind` | `"ctmc"` | Latent-state transition mechanism |
| `states` | `2` | Number of latent states |
| `modulates` | `("baseline",)` | Mechanisms modulated by the latent state |
| `mark_regularization` | `1.` | State-dependent mark distribution regularization |
| `maxiter` | `1000` | Maximum optimization iterations per initialization |

Continuous-time Markov chains with at least two states are supported.

Available modulation targets:

| Target | Description |
|---|---|
| `"baseline"` | State-dependent baseline intensity multipliers |
| `"marks"` | State-dependent categorical mark distributions |

The latent process is shared across dimensions.

```python
MarkovChain(
    states=3,
    modulates=("baseline", "marks"),
)
```

#### Batch Arrivals

```python
BatchArrival(
    distribution="empirical",
    support=None,
    smoothing=None,
)
```

| Argument | Default | Description |
|---|---|---|
| `distribution` | `"empirical"` | Batch-size distribution |
| `support` | `None` | Explicit positive integer support for empirical distributions |
| `smoothing` | `None` | Distribution-specific smoothing parameter |

Available batch-size distributions:

| Distribution | Support | Expected Batch Size |
|---|---|---|
| `"empirical"` | Observed or specified positive integers | $\sum_b b\thinspace g_s(b)$ |
| `"geometric"` | Positive integers | $1/p_s$ |
| `"shifted_poisson"` | One plus a Poisson-distributed count | $1+\xi_s$ |

Empirical distributions default to zero smoothing; parametric distributions default to `.5`.

```python
BatchArrival(
    distribution="empirical",
    support=range(1, 6),
    smoothing=.5,
)
```

#### Changepoints

```python
from stochasticity_engine import ChangePoint

ChangePoint(
    dates=["2026-02-01", "2026-03-01"],
    effect="both",
    regularization=1.,
)
```

| Argument | Default | Description |
|---|---|---|
| `dates` | Required | Chronologically ordered changepoint timestamps |
| `effect` | `"level"` | Structural-change mechanism |
| `regularization` | `0.` | Changepoint coefficient shrinkage penalty |

Available effects:

| Effect | Log-intensity contribution |
|---|---|
| `"level"` | $\delta_j\mathbf{1}_{\lbrace t\geq c_j\rbrace }$ |
| `"slope"` | $\zeta_j(u(t)-\kappa_j)_+$ |
| `"both"` | Combined level and slope effects |

Changepoint locations are specified explicitly rather than estimated and must lie within the training observation span.

## Model Analysis

### Model Summary

```python
summary = model.summary()
```

Displays fitted parameters, likelihood statistics, information criteria and optimization diagnostics.

| Attribute | Description |
|---|---|
| `sections` | Mechanism-specific summary sections |
| `tables` | Summary sections represented as Polars DataFrames |
| `filtered_states` | Filtered latent-state probabilities, where applicable |

Both textual and HTML representations are supported.

#### Visualization

```python
summary.plot()
```
*Requires the optional `plot` dependency group.*

Individual figures may be returned without immediate display using `show=False`.

### Model Evaluation

```python
evaluation = model.evaluate()
```

Returns an `Evaluation` object containing statistical metrics for the fitted model.

| Attribute | Description |
|---|---|
| `n_parameters` | Nominal number of fitted parameters |
| `n_occurrences` | Number of individual occurrences |
| `n_arrivals` | Number of arrivals |
| `exposure_hours` | Total exposure across dimensions |
| `temporal_log_likelihood` | Temporal log-likelihood |
| `mark_log_likelihood` | Categorical mark log-likelihood contribution |
| `batch_log_likelihood` | Batch-size log-likelihood contribution |
| `log_likelihood` | Joint log-likelihood |
| `aic` | Akaike Information Criterion |
| `bic` | Bayesian Information Criterion |

#### Log-Likelihood

The temporal log-likelihood for a nonlatent process is

```math
\ell_T(\theta)
=
\sum_{i=1}^{n}
\log\lambda_{s_i}^{\ast}(t_i\mid\mathcal{H}_{t_i^{-}})
-
\sum_{s=1}^{S}
\int_a^b\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}})\thinspace dt.
```

For latent processes, the likelihood is obtained by marginalizing over the unobserved state trajectory.

The joint log-likelihood combines temporal, mark and batch contributions:

```math
\ell
=
\ell_{\mathrm{temporal}}
+
\ell_{\mathrm{marks}}
+
\ell_{\mathrm{batch}}.
```

#### Information Criteria

```math
\mathrm{AIC}=2p-2\ell
```

```math
\mathrm{BIC}=p\log(n)-2\ell
```

where $p$ denotes the nominal number of fitted parameters and $n$ denotes the number of arrivals.

Information criteria use the unpenalized likelihood evaluated at the fitted parameter estimates. Nominal parameter counts are not adjusted for effective degrees of freedom under regularization.

### Out-of-Sample Evaluation

#### Chronological Partitioning

```python
from stochasticity_engine import chronological_split

split = chronological_split(
    occurrences,
    exposure,
    timestamp="timestamp",
    dimension="subject",
    marks="severity",
    test_size=.2,
)
```

| Attribute | Description |
|---|---|
| `train_occurrences` | Historical training occurrences |
| `train_exposure` | Corresponding training exposure |
| `test_occurrences` | Subsequent held-out occurrences |
| `test_exposure` | Corresponding held-out exposure |

The partition may be defined through either an approximate occurrence-count fraction (`test_size`) or an explicit timestamp (`cutoff`).

Observations sharing the same timestamp are retained within the same partition.

#### Predictive Log-Likelihood

```python
model = TemporalPointProcess(
    split.train_occurrences,
    split.train_exposure,
    timestamp="timestamp",
    dimension="subject",
    marks="severity",
    mark_support={"severity": range(1, 6)},
    mark_smoothing=.5,
).fit()

evaluation = model.evaluate(
    split.test_occurrences,
    split.test_exposure,
)
```

Predictive evaluation preserves the fitted parameters and evaluates subsequent observations conditional on the training history.

```math
\begin{aligned}
\ell_{\mathrm{OOS}}
&=
\log p_{\hat{\theta}}
(\mathcal{D}_{\mathrm{test}}\mid\mathcal{D}_{\mathrm{train}})\cr
&=
\ell_{\hat{\theta}}
(\mathcal{D}_{\mathrm{train}}\cup\mathcal{D}_{\mathrm{test}})
-
\ell_{\hat{\theta}}
(\mathcal{D}_{\mathrm{train}}).
\end{aligned}
```

Historical excitation and latent-state information are preserved across the observation cutoff.

AIC and BIC are not calculated for the held-out sample.

## Probabilistic Forecasting

```python
forecast = model.predict(
    start="2026-01-08 09:00:00",
    end="2026-01-08 18:00:00",
    n_simulations=10_000,
    seed=7,
)
```

Forecasting accounts for uncertainty in future arrival times, batch sizes, excitation histories and latent-state trajectories.

| Argument | Default | Description |
|---|---|---|
| `start` | Required | Beginning of the forecast interval |
| `end` | Required | End of the forecast interval (exclusive) |
| `n_simulations` | `1000` | Number of simulated trajectories |
| `seed` | `None` | Random seed |
| `max_arrivals` | `100_000` | Maximum simulated arrivals per trajectory |

The forecast interval must begin at or after the historical observation endpoint.

*Future dimensions are assumed continuously exposed. Explicit future exposure schedules are not currently supported.*

### Outputs

```python
forecast.pmf
forecast.hourly_pmf
forecast.cdf
forecast.arrival_intensity
forecast.intensity
forecast.mark_distribution
```

| Attribute | Dimensions | Description |
|---|---|---|
| `pmf` | `count` | Probability mass function of occurrence counts over the entire forecast horizon |
| `hourly_pmf` | `hour × count` | Probability mass functions of occurrence counts within individual forecast intervals |
| `cdf` | `time` | Cumulative distribution function of the next arrival time within the forecast horizon |
| `arrival_intensity` | `time × dimension` | Forecasted expected arrival intensity |
| `intensity` | `time × dimension` | Forecasted expected occurrence intensity |
| `mark_distribution` | `dimension × category`, per mark | Joint dimension and mark distribution for the next arrival's occurrence, conditional on an arrival within the forecast horizon |
| `n_simulations` | Scalar | Number of simulated trajectories |

Forecast arrays are represented as xarray DataArrays.

#### Occurrence Count Distribution

```math
p_{a,b}(n)
=
\Pr(N(b)-N(a)=n\mid\mathcal{H}_a).
```

The probability of at least one occurrence is

```math
\Pr(N(b)-N(a)\geq1\mid\mathcal{H}_a)
=
1-p_{a,b}(0).
```

#### Forecasted Intensity

The forecasted arrival intensity represents the conditional expectation over possible future stochastic histories:

```math
\bar{\lambda}_s(t\mid\mathcal{H}_a)
=
\mathbb{E}[
\lambda_s(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}})
\mid\mathcal{H}_a
].
```

Expected occurrence counts may be obtained by integrating the expected occurrence intensity:

```math
\mathbb{E}[N(b)-N(a)\mid\mathcal{H}_a]
=
\sum_s
\int_a^b
\bar{\lambda}_s^{\mathrm{occ}}(t\mid\mathcal{H}_a)\thinspace dt.
```

Probability distributions are estimated through Monte Carlo simulation, while expected intensities are calculated through deterministic expectation equations.

### Visualization

```python
forecast.plot()
```

Individual forecast outputs may be selected:

```python
forecast.plot(
    output=("pmf", "cdf", "intensity"),
)
```

```python
figures = forecast.plot(show=False)
```

## Stochastic Simulation

```python
simulated = model.simulate(
    start="2026-01-08 09:00:00",
    end="2026-01-08 18:00:00",
    seed=7,
)
```

Generates a single realization of the fitted stochastic process, returned as a Polars DataFrame with the original occurrence column names.

Historical excitation and latent-state information are propagated from the end of the training observation period. Batch arrivals are expanded into individual occurrence records with corresponding categorical marks.

## Model Configuration Search

`ModelOptimizer` searches over alternative mechanism configurations according to a specified statistical objective.

### Search Space

```python
from stochasticity_engine import ModelOptimizer

search_space = {
    "periodicity": [
        None,
        Calendar(components=("weekday",)),
        Calendar(components=("hour",)),
    ],
    "trend": [
        None,
        LinearTrend(regularization=1.),
    ],
    "excitation": [
        None,
        ExponentialKernel(),
    ],
    "latent": [
        None,
        MarkovChain(states=2),
    ],
    "batch": [
        BatchArrival(distribution="geometric"),
    ],
}
```

Candidate configurations are constructed from the Cartesian product of the specified mechanism alternatives.

```python
optimizer = ModelOptimizer(
    occurrences=occurrences,
    exposure=exposure,
    timestamp="timestamp",
    dimension="subject",
    marks="severity",
    mark_support={"severity": range(1, 6)},
    mark_smoothing=.5,
    search_space=search_space,
    method="grid",
    objective="bic",
    verbose=True,
    seed=7,
)

optimizer.run()
```

### Explicit Configurations

Individual model specifications may alternatively be supplied through `configurations`.

```python
configurations = {
    "Poisson": {},
    "Calendar Poisson": {
        "periodicity": Calendar(),
    },
    "Hawkes": {
        "excitation": ExponentialKernel(),
    },
    "Calendar Hawkes": {
        "periodicity": Calendar(),
        "excitation": ExponentialKernel(),
    },
    "Markov Poisson": {
        "latent": MarkovChain(states=2),
    },
    "Markov Hawkes": {
        "excitation": ExponentialKernel(),
        "latent": MarkovChain(states=2),
    },
}
```
Unlike `search_space`, which constructs candidate configurations through the Cartesian product of mechanism alternatives, `configurations` specifies the individual models to be evaluated.

*Supply either `configurations` or `search_space`.*

### Search Methods

| Method | Description |
|---|---|
| `"grid"` | Deterministic enumeration of candidate configurations |
| `"random"` | Random candidate sampling without replacement |
| `"bayesian"` | Sequential Gaussian-process-guided categorical optimization |

### Optimization Objectives

| Objective | Direction |
|---|---|
| `"log_likelihood"` | Maximize |
| `"temporal_log_likelihood"` | Maximize |
| `"mark_log_likelihood"` | Maximize |
| `"batch_log_likelihood"` | Maximize |
| `"aic"` | Minimize |
| `"bic"` | Minimize |
| `"out_of_sample_log_likelihood"` | Maximize |
| `"out_of_sample_temporal_log_likelihood"` | Maximize |
| `"out_of_sample_mark_log_likelihood"` | Maximize |
| `"out_of_sample_batch_log_likelihood"` | Maximize |

Out-of-sample objectives require a chronological partition defined through `test_size` or `cutoff`.

### Search Configuration

| Argument | Default | Description |
|---|---|---|
| `configurations` | `None` | Explicit candidate configurations |
| `search_space` | `None` | Mechanism alternatives |
| `method` | `"grid"` | Candidate search strategy |
| `objective` | `"bic"` | Model comparison criterion |
| `cutoff` | `None` | Explicit chronological partition timestamp |
| `test_size` | `None` | Approximate held-out occurrence fraction |
| `max_trials` | `None` | Maximum number of candidate evaluations |
| `trial_timeout` | `120.` | Per-trial execution budget in seconds |
| `seed` | `None` | Random seed |
| `verbose` | `False` | Live optimization progress |

Setting `trial_timeout=None` disables timeout enforcement and executes candidate trials directly within the calling process.

With timeout enforcement enabled, standalone scripts should protect their executable entry point using `if __name__ == "__main__":`.

### Results

```python
optimizer.results
optimizer.model
```

| Attribute | Description |
|---|---|
| `results` | Polars DataFrame containing evaluated configurations, statistical metrics, convergence diagnostics, execution times and trial status |
| `model` | Best valid fitted model according to the specified objective |

Results are maintained incrementally throughout execution. Failed and timed-out trials remain visible in the results.

#### Interactive Optimization Dashboard

With `verbose=True`, notebook environments display an interactive dashboard providing real-time optimization progress, the best observed objective value, active mechanism configurations, trial execution times, estimated remaining duration and trial timeout countdowns.

Individual entries in the trial history can be expanded to inspect their complete mechanism configurations throughout the optimization process.

<p align="center">
  <img
    src="examples/optimizer-dashboard.png"
    alt="Interactive model optimization dashboard"
    width="100%"
  />
</p>

Explore the completed dashboard and its expandable trial history
in the [interactive demonstration notebook](https://nbviewer.org/github/mirabelleding/Stochasticity-Engine/blob/main/examples/model-demonstration.ipynb).

## Advent

*The increasing prevalence of Kafkaesque occurrences in the circumambient environments has culminated in substantial frustration and exasperation, along with occasional existential reflection; perhaps knowing the probability of their happenstance and underlying dynamics might offer some degree of “certainty” and psychological consolation.*

>і смішно, і грішно.

The quest toward apprehending the unfathomable nature of such occurrences inadvertently transcended into an appreciation of the intrinsic elegance of mathematical architecture and their computational manifestations.

The empirical inqury continues through [Kafkaesque Stochasticity](https://github.com/mirabelleding/Stochasticity-Web/tree/main/studies/kafkaesque).


## Application Integration

Stochasticity-Engine serves as the computational foundation of [Stochasticity-Web](https://github.com/mirabelleding/Stochasticity-Web), an interactive platform for stochastic modelling and statistical analysis.

## Documentation

[**Mathematical Methodology**](https://mirabelleding.github.io/Stochasticity-Engine/docs/mathematics.html) — Stochastic formulation, likelihood construction, statistical estimation, model evaluation and probabilistic forecasting.

[**Computational Implementation**](https://mirabelleding.github.io/Stochasticity-Engine/docs/implementation.html) — Mechanism composition, numerical inference, optimization algorithms and computational design.


## License

BSD 3-Clause License © MI77-LAB