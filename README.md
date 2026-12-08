# Stochasticity-Engine
A computational framework for the modelling and investigation of stochastic phenomena, encompassing a composable modelling engine, interactive analytical tools and empirical studies.

*Currently supporting temporal point process models.*

# Models
The model accepts occurrence records and optional subject-presence data as `mappings` or Pandas/Polars `DataFrame` objects.

### Instantiation and Model Fitting

```python
model = ...

model.fit()
```

*`presence` is optional.*

#### Model Summary

```python
model.summary()
```

Displays fitted parameters, likelihood statistics, information criteria, and optimization diagnostics.

### Forecasting

```python
forecasts = model.predict(
    start="2026-11-24 10:00:00",
    end="2026-11-24 18:00:00",
)
```

#### Outputs

```python
forecasts.pmf
forecasts.hourly_pmf
forecasts.cdf
forecasts.mark_distribution
forecasts.intensity
```

| Attribute | Dimensions | Description |
|---|---|---|
| `pmf` | `count` | Probability mass function of occurrence counts over the entire forecast horizon. |
| `hourly_pmf` | `hour × count` | Probability mass function of occurrence counts within each forecast hour. |
| `cdf` | `time` | Cumulative distribution function of the next occurrence time. |
| `mark_distribution` | `subject × ka_score` | Joint subject and Kafkaesque Absurdity Score distribution for the next occurrence, conditional on at least one occurrence within the forecast horizon. |
| `intensity` | `time × subject` | Forecasted expected instantaneous occurrence intensity by subject. |


#### Visualization

```python
forecasts.plot()
```

Displays graphs of forecast distributions and expected occurrence intensities.

## Stochastic Process Models

### Notation

Let:

- $N(t)$: Number of occurrences observed up to time $t$.
- $N_s(t)$: Number of occurrences associated with subject $s$ up to time $t$.
- $\lambda(t)$: Occurrence intensity (expected instantaneous event rate) at time $t$.
- $\mathcal{H}_t$: History of occurrences before time $t$.
- $t_i$: Timestamp of occurrence $i$.
- $M_i$: `ka_score` associated with occurrence $i$, treated as a discrete random mark; $m_i$ is its observed value.
- $\mathcal M$: Set of permitted `ka_score` values.
- $s$: Subject associated with an occurrence.

*Intensity is a rate, not a probability.*

### Marked Occurrences

Each observation consists of an occurrence timestamp, a subject, and a `ka_score`. The marked conditional intensity can be expressed as:

```math
\lambda_s(t,m\mid\mathcal H_t)
=
\lambda_s(t\mid\mathcal H_t)
 f_s(m\mid t,\mathcal H_t)
```

Here, $f_s(m\mid t,\mathcal H_t)$ is the probability of score $m$ **given that an occurrence associated with subject $s$ happens at time $t$**. The probabilities across permitted scores sum to one:

```math
\sum_{m\in\mathcal M}f_s(m\mid t,\mathcal H_t)=1
```

This separates two forecasting objectives: **occurrence timing** and **occurrence magnitude, measured by `ka_score`**.
The three process families differ in how event history, calendar effects, and latent states enter these calculations.

### Model 1 — Poisson Process

With `process="poisson"`, the process is homogeneous, with constant intensity:

```math
\lambda(t)=\lambda_0
```

**Properties:**
- Constant event rate.
- Independent and stationary increments.
- Exponentially distributed interarrival times.

```math
\Delta T_i\sim\mathrm{Exponential}(\lambda_0)
```

For an interval of duration $h$:

```math
N(t+h)-N(t)\sim\mathrm{Poisson}(\lambda_0h)
```

With `process="calendar_poisson"`, the process becomes a nonhomogeneous Poisson process (NHPP). Subject-specific calendar-dependent intensity is expressed as:

```math
\lambda_s(t)=
\exp\left(
\beta_{0,s}
+\beta_{\mathrm{day\_of\_week}(t)}
+\beta_{\mathrm{hour}(t)}
\right)
```

Equivalently:

```math
\lambda_s(t)=
\mu_s
\exp\left(
\beta_{\mathrm{day\_of\_week}(t)}
+\beta_{\mathrm{hour}(t)}
\right)
```

Where $\mu_s=e^{\beta_{0,s}}$ represents the subject-specific
baseline intensity.

The model estimates subject-specific baseline intensities with
shared calendar coefficients across subjects.

Calendar dependence allows occurrence rates to differ across days of week and hours. Increments remain independent but are generally nonstationary.

**Marks:** The standard marked Poisson model also estimates a distribution of `ka_score`, such as $f_s(m)$ for each subject. Under independent marking, previous scores do not affect future event intensity. Calendar differences in the score distribution can be examined separately; selecting `"calendar_poisson"` specifies calendar effects in event intensity, not automatically in the `ka_score` distribution.

### Model 2 — Hawkes Process

With `process="hawkes"`, a self-exciting Hawkes process has a subject-specific constant baseline intensity:

```math
\lambda_s(t\mid\mathcal H_t)
=
\mu_s+
\sum_{t_i\lt t,\ s_i=s}
\alpha_s e^{-\kappa(t-t_i)}
```

**Parameters:**
- $\mu_s$: Subject-specific baseline intensity.
- $\alpha_s$: Subject-specific excitation amplitude.
- $\kappa$: Shared exponential decay rate (`_beta` in the implementation).
- $\eta_s=\alpha_s/\kappa$: Subject-specific branching ratio.

The model estimates $\eta_s$ and $\kappa$, with $\alpha_s=\eta_s\kappa$ and $0\leq\eta_s\lt1$. Each subject has its own excitation history; occurrences do not excite other subjects' processes.

**Properties:**
- History-dependent intensity and event clustering through self-excitation.
- Subject-specific excitation magnitude with a common kernel half-life $\log 2/\kappa$.
- Subject-specific expected cluster size $1/(1-\eta_s)$ under continuous presence.
- Subcritical excitation when every branching ratio is below one.

With `process="calendar_hawkes"`, the baseline becomes time-dependent while the excitation mechanism remains unchanged:

```math
\lambda_s(t\mid\mathcal H_t)
=
\mu_s C(t)+
\sum_{t_i\lt t,\ s_i=s}
\alpha_s e^{-\kappa(t-t_i)}
```

where

```math
C(t)=\exp\left(
\beta_{\mathrm{day\_of\_week}(t)}+
\beta_{\mathrm{hour}(t)}
\right).
```

Calendar coefficients are shared across subjects and affect only baseline intensity. This allows comparisons between clustering explained by calendar effects and additional clustering associated with event history.

**Marks:** Both Hawkes specifications estimate subject-specific severity distributions $f_s(m)$. Previous scores do not affect future excitation. Mark-dependent excitation, in which the kernel amplitude depends on the severity of a preceding occurrence, is a distinct alternative specification.

### Model 3 — Markov-Modulated Poisson Process (MMPP)

```math
\lambda(t\mid Z(t))=\lambda_{Z(t)}
```

Where $Z(t)$ is a latent state governed by a continuous-time Markov chain.

For a two-state model:

```math
Z(t)\in\{0,1\}
```

With state-dependent intensities:

```math
\lambda(t\mid Z(t))=
\begin{cases}
\lambda_0,&Z(t)=0\\
\lambda_1,&Z(t)=1
\end{cases}
```

Where:
- $Z(t)=0$: Low-intensity state.
- $Z(t)=1$: High-intensity state.
- $\lambda_0$: Occurrence intensity in the low-intensity state.
- $\lambda_1$: Occurrence intensity in the high-intensity state.
- $\lambda_1\geq\lambda_0\geq0$.

The transition-rate matrix is:

```math
Q=
\begin{pmatrix}
-q_{01}&q_{01}\\
q_{10}&-q_{10}
\end{pmatrix}
```

Where:
- $q_{01}$: Transition rate from state 0 to state 1.
- $q_{10}$: Transition rate from state 1 to state 0.

The expected duration of each state, assuming positive transition rates, is:

```math
E[D_0]=\frac{1}{q_{01}}
```

```math
E[D_1]=\frac{1}{q_{10}}
```

The probability of remaining in a state for at least duration $t$ is:

```math
P(D_0\gt t)=e^{-q_{01}t}
```

```math
P(D_1\gt t)=e^{-q_{10}t}
```

**Properties:**
- Event intensity depends on an underlying latent state.
- The latent state evolves according to a continuous-time Markov chain.
- The system may remain in the same state for an extended period.
- Conditional on the complete latent state trajectory, event arrivals follow a nonhomogeneous Poisson process.
- Observed occurrences can cluster during persistent high-intensity periods.
- Clustering does not require individual events to excite subsequent events.
- The model can infer probabilities of latent states from observed occurrence history.
- The number of latent states can be extended beyond two.

**Hypothesis:** Observed clustering may arise from persistent shifts in latent intensity states rather than direct self-excitation between occurrences.

```math
P(M_i=m\mid s_i=s,Z(t_i)=k)=f_{s,k}(m).
```

The subject- and state-conditional severity probabilities use a softmax function with subject-specific baseline logits and a shared state effect:

```math
f_{s,k}(m)
=
\mathrm{softmax}_m(\mathbf a_s+k\mathbf b)
=
\frac{\exp(a_{s,m}+kb_m)}
{\sum_{m'\in\mathcal M}\exp(a_{s,m'}+kb_{m'})}.
```

Here, $a_{s,m}$ represents the subject-specific baseline severity logit, and $b_m$ represents the shared high-state severity effect. The reference category (`inf`) has zero baseline and state-effect logits. For $S$ subjects and $K$ severity categories, the model estimates $(S+1)(K-1)$ independent mark parameters.

The latent state is common to all subjects, but their severity distributions remain distinct. The common effect modifies relative odds rather than absolute probabilities. Observed `ka_score` values inform latent-state inference conditional on subject identity.

With `process="mmpp"`, subject-specific occurrence intensity is
modulated by a shared latent state:

```math
\lambda_s(t\mid Z(t)=k)=\mu_s c_k
```

Where:
- $\mu_s$: Subject-specific baseline intensity.
- $c_0=1$: Low-state intensity multiplier.
- $c_1=e^\delta\geq1$: High-state intensity multiplier.
- $\delta$: Log-intensity contrast between the two latent states.

With `process="calendar_mmpp"`, deterministic calendar dependence
is introduced into the state-dependent intensity:

```math
\lambda_s(t\mid Z(t)=k)
=
\mu_s c_k
\exp\left(
\beta_{\mathrm{day\_of\_week}(t)}
+\beta_{\mathrm{hour}(t)}
\right)
```

Calendar coefficients are shared across subjects and latent states.
The transition-rate matrix $Q$ remains time-homogeneous.

This specification allows predictable calendar variation to be
distinguished from persistent changes in latent intensity regimes.

Both specifications estimate subject- and state-dependent `ka_score`
distributions with a shared severity effect. Observed severity informs
latent-state inference without directly triggering state transitions.


## Probabilistic Forecasting

The objective is to forecast **occurrences timing, subjects involved, and the `ka_score` magnitude**, together with the evolution of occurrence probabilities and intensities over time.

### 1. Observations and Forecast Intervals

Let $[a,b]$ denote the forecast interval. Historical observations are assumed complete within the observation period; **presence intervals without recorded occurrences are treated as having zero occurrences.**

Subjects without any recorded occurrences throughout the observation period are excluded from modelling.

All timestamps and presence intervals must use a consistent time basis.

### 2. Subject Presence Constraint

Let $P_s(t)$ indicate whether subject $s$ is present:

```math
P_s(t)=
\begin{cases}
1,&\text{Subject is present}\\
0,&\text{Subject is non-present}
\end{cases}
```

Apply the presence constraint to the subject-specific intensity:

```math
\lambda_s^*(t)=P_s(t)\lambda_s(t)
```

Under an event definition requiring the subject's presence:

```math
P_s(t)=0\implies\lambda_s^*(t)=0
```

For an observation interval $[a,b)$, define the subject's total
exposure duration:

```math
\tau_s(a,b)=\int_a^b P_s(t)\,dt
```

Exposure duration excludes periods of subject non-presence, distinguishing
elapsed time from time at risk of occurrences.

When provided, `presence` represents the complete historical exposure
record. All occurrences must fall within the corresponding subjects'
presence intervals.

For ongoing presence intervals (`end=None`), the end timestamp is imputed as:

```math
t_{\mathrm{end}}=\max(t_{\mathrm{now}},t_{\mathrm{latest}}+1\mathrm{s})
```

where $t_{\mathrm{now}}$ is the system time and $t_{\mathrm{latest}}$ is the latest observed occurrence timestamp.

When `presence=None`, continuous historical exposure is assumed for
all observed subjects, from the earliest to the latest occurrence
timestamp, with a minimal extension to the final boundary.

The presence constraint applies across all three process families.
Historical non-presence suppresses observable occurrence intensity but
does not suspend the underlying stochastic dynamics:

- **Poisson:** Non-presence excludes the corresponding period from
  observation exposure.
- **Hawkes:** Excitation from previous occurrences continues to decay
  in elapsed time during non-presence.
- **MMPP:** The underlying latent state continues to evolve during
  non-presence according to its transition-rate matrix.

**Forecasting assumption:** All modelled subjects are assumed
continuously present after the historical observation cutoff.
Explicit future presence schedules are not currently supported.

Consequently, for a future forecast interval $[a,b)$:

```math
P_s(t)=1,\qquad t\in[a,b)
```

```math
\tau_s(a,b)=b-a
```


### 3. Hourly Occurrence Count Distribution

Let $N(t)$ denote the number of occurrences observed up to time $t$, and let $\mathcal H_a$ represent the historical information available at forecast time $a$.

The **probability mass function (PMF)** of the number of occurrences during an hour beginning at $t$ is:

```math
p_t(n)=P(N(t+1\mathrm{h})-N(t)=n\mid\mathcal H_a)
```

where $n\in\{0,1,2,\ldots\}$.

Each hourly timestamp identifies the beginning of a half-open interval. For example, `2026-11-24 10:00:00` represents 10:00 AM to 11:00 AM.

The probabilities across all possible counts sum to one:

```math
\sum_{n=0}^{\infty}p_t(n)=1
```

Several quantities can be derived from the PMF.

**Probability of at least one occurrence:**

```math
P(N_t\geq1)=1-p_t(0)
```

**Expected occurrence count:**

```math
E[N_t]=\sum_{n=0}^{\infty}n\,p_t(n)
```

**Cumulative count probability:**

```math
P(N_t\leq n)=\sum_{k=0}^{n}p_t(k)
```

For a homogeneous Poisson process with intensity $\lambda$, the hourly count distribution is:

```math
p_t(n)=\frac{\lambda^n e^{-\lambda}}{n!}
```

when $\lambda$ is expressed in occurrences per hour.

Calendar Poisson, Hawkes, and MMPP models calculate the same forecast quantity using their respective intensity dynamics.

For history-dependent or latent-state processes, hourly counts may be statistically dependent. Each hourly PMF is therefore calculated conditional on the observed history at the forecast origin, accounting for uncertainty about future occurrences and latent-state transitions.

### 4. Individual Occurrence Distributions

For the forecast period $[a,b)$, let $S_k$ and $M_k$ denote the subject and Kafkaesque Absurdity Score associated with the $k$-th occurrence in chronological order.

The joint probability distribution is:

```math
q_k(s,m)=P(S_k=s,M_k=m\mid N(b)-N(a)\geq k,\mathcal H_a)
```

where $s$ denotes a subject and $m\in\mathcal M$, with:

```math
\mathcal M=\{1,2,\ldots,10,\infty\}
```

Each occurrence distribution is conditional on that occurrence existing within the forecast period:

```math
\sum_s\sum_{m\in\mathcal M}q_k(s,m)=1
```

The marginal distributions are obtained by summation.

**Subject distribution:**

```math
P(S_k=s\mid N(b)-N(a)\geq k,\mathcal H_a)
=\sum_m q_k(s,m)
```

**KA score distribution:**

```math
P(M_k=m\mid N(b)-N(a)\geq k,\mathcal H_a)
=\sum_s q_k(s,m)
```

The `"inf"` category represents severity beyond the finite ordinal scale, not a numerical infinity.

These distributions describe individual occurrence positions without assuming that the corresponding occurrences will necessarily happen. They preserve subject–severity associations but do not constitute the full joint distribution of an entire future occurrence sequence.

### 5. Historical and Forecasted Intensity

The instantaneous occurrence intensity describes the rate at which events arise over time. For a stochastic point process, the conditional intensity is defined as:

```math
\lambda(t\mid\mathcal H_t)
=
\lim_{\Delta t\to0^+}
\frac{
P(N(t+\Delta t)-N(t)\geq1\mid\mathcal H_t)
}{
\Delta t
}
```

where $\mathcal H_t$ denotes the observed event history available immediately before time $t$.

*Intensity is an instantaneous rate, not a probability.* It is expressed in units such as occurrences per hour.

**Historical Intensity**

For historical timestamps, the fitted conditional intensity incorporates the observed occurrence history:

```math
\lambda_{\mathrm{historical}}(t)
=
\hat{\lambda}(t\mid\mathcal H_t)
```

where $\hat{\lambda}$ denotes the intensity evaluated using the estimated model parameters.

Its temporal behaviour depends on the selected stochastic process:

- **Poisson:** Constant intensity.
- **Calendar Poisson:** Intensity varies according to calendar effects.
- **Hawkes:** Observed occurrences increase intensity through self-excitation, followed by decay.
- **Calendar Hawkes:** Combines calendar-dependent baseline intensity with self-excitation.
- **MMPP:** Intensity varies according to the inferred probabilities of latent intensity states.
- **Calendar MMPP:** Combines deterministic calendar effects with latent-state intensity modulation.

**Forecasted Intensity**

For future timestamps $t\geq a$, the occurrence history beyond the forecast origin $a$ is unknown. The forecasted intensity therefore represents the conditional expectation over possible future event histories:

```math
\bar{\lambda}(t\mid\mathcal H_a)
=
E\left[
\lambda(t\mid\mathcal H_t)
\mid\mathcal H_a
\right]
```

For history-dependent and latent-state models, this expectation accounts for uncertainty about future occurrences and latent-state transitions.

The `intensity` forecast represents expected future intensity over the forecast horizon, with dimensions `time × subject`.

**Relationship to Occurrence Count Probability**

The expected number of occurrences within a forecast interval $[a,b)$ is obtained by integrating the forecasted intensity:

```math
E[N(b)-N(a)\mid\mathcal H_a]
=
\int_a^b
\bar{\lambda}(t\mid\mathcal H_a)\,dt
```

The same expected count can be obtained from the corresponding count probability mass function:

```math
E[N(b)-N(a)\mid\mathcal H_a]
=
\sum_{n=0}^{\infty}n\,P(N(b)-N(a)=n\mid\mathcal H_a)
```

Thus, the intensity curve describes the temporal evolution of the occurrence rate, while the probability mass function describes the distribution of occurrence counts over an interval.

The two representations are complementary: hourly count distributions do not generally recover variations in instantaneous intensity within an hour.


## Model Evaluation

The stochastic process models may be evaluated and compared using the following statistical metrics:

| Metric | Description |
|---|---|
| **Log-likelihood** | Measures how well a fitted model explains observed occurrences; higher values indicate better fit. |
| **Akaike Information Criterion (AIC)** | Balances goodness of fit against model complexity; lower values are preferred. |
| **Forecast log loss** | Evaluates predicted probabilities against observed outcomes; lower values indicate better predictive performance. |

Log-likelihood and AIC assess historical model fit, while forecast log loss evaluates out-of-sample predictive performance.


## Documentation

[**Model Implementation**](docs/implementation.md) — Mathematical
  specifications, parameter estimation, numerical optimization,
  and probabilistic forecasting.

[**Statistical Analysis Methodology**](docs/methodology.md) —
  Statistical inference, model diagnostics, comparison, and
  out-of-sample validation.

## Advent

> The increasing prevalence of Kafkaesque occurrences in the surrounding environments has culminated in considerable frustration and exasperation, along with occasional existential reflection; perhaps knowing the probability of their happenstance and underlying dynamics might offer some degree of "certainty" and psychological consolation.

## License
BSD 3-Clause License © MI77-LAB