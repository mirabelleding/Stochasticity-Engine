# Computational Implementation

### *Design Philosophy*

The implementation is centred around the composition of stochastic mechanisms and the reuse of their underlying mathematical and computational structures.

Mechanism specifications describe the structural characteristics of a stochastic process independently of its fitted parameters. Their composition determines the appropriate inference procedure, while estimation, evaluation and forecasting operate on a common fitted representation.

Computational efficiency is pursued through analytical simplification where available, recursive formulations of history-dependent quantities, specialized numerical procedures and compiled numerical kernels. More general numerical representations accommodate increasingly expressive model specifications while preserving efficient procedures for simpler configurations.

The modelling framework remains independent of application infrastructure and the particular phenomena under investigation.

## 1. Mechanism Composition

### Computational Architecture

The public modelling interface combines prepared observations with mechanism specifications. The selected numerical inference procedure produces a common fitted representation, which supports subsequent statistical evaluation, probabilistic forecasting, stochastic simulation and model summarization.

```mermaid
flowchart TD
    subgraph Input["Model Specification"]
        A["Occurrence Records"]
        B["Exposure Intervals"]
        C["Mechanism Specifications"]
    end

    A --> D["TemporalPointProcess"]
    B --> D
    C --> D

    D --> E["Observation Preparation"]
    D --> F["Mechanism Composition"]

    E --> G["fit_process"]
    F --> G

    subgraph Inference["Numerical Inference"]
        H["Deterministic"]
        I["Hawkes"]
        J["Latent-State"]
    end

    G -->|Selected procedure| H
    G -->|Selected procedure| I
    G -->|Selected procedure| J

    H --> K["ProcessFit"]
    I --> K
    J --> K

    subgraph Operations["Post-Estimation Operations"]
        L["Statistical Evaluation"]
        M["Probabilistic Forecasting"]
        N["Stochastic Simulation"]
        O["Model Summarization"]
    end

    K --> L
    K --> M
    K --> N
    K --> O
    E -.->|Historical observations| L
    E -.->|Original column mapping| N

    L --> P["Evaluation"]
    M --> Q["Forecast"]
    N --> R["Polars DataFrame"]
    O --> S["ModelSummary"]

    classDef fitted fill:#ede0f5,stroke:#9362b5,color:#43265c
    class K fitted
```

The diagram represents the principal computational dependencies rather than an exhaustive function-call graph. The inference selection is described below.

### Mechanism Specifications

Individual mechanisms are represented through immutable dataclass specifications containing structural choices, regularization parameters and numerical hyperparameters.

```python
model = TemporalPointProcess(
    occurrences,
    exposure,
    timestamp="timestamp",
    dimension="subject",
    periodicity=Calendar(),
    trend=PolynomialTrend(degree=2),
    excitation=ExponentialKernel(),
    latent=MarkovChain(states=2),
)
```

Specifications describe the model configuration rather than its estimation state. Estimated parameters and associated numerical quantities are retained separately in the fitted model.

This distinction facilitates mechanism composition, configuration comparison and automated exploration of alternative stochastic structures.

### Inference Selection

The inference procedure is determined primarily by the presence of historical excitation and latent-state mechanisms.

```mermaid
flowchart TD
    A[Model Configuration] --> B{Latent States}
    B -- Enabled --> C[Latent-State Inference]
    B -- Disabled --> D{Excitation}
    D -- Enabled --> E[Hawkes Inference]
    D -- Disabled --> F[Deterministic Inference]
    C --> G[ProcessFit]
    E --> G
    F --> G
    G --> H[Statistical Evaluation]
    G --> I[Probabilistic Forecasting]
    G --> J[Stochastic Simulation]
```

Calendar periodicity, temporal trends and structural changes enter through the deterministic baseline representation.

Batch arrivals and categorical marks are incorporated according to their conditional dependencies. Dimension-dependent mark and batch-size distributions admit separate estimation, whereas latent-state-dependent mark distributions are estimated jointly with the latent temporal process.

### Fitted Representation

`ProcessFit` provides a common fitted representation across inference procedures, encompassing temporal parameters, categorical mark distributions, batch-size distributions, likelihood contributions and the fitted baseline design where applicable.

The fitted representation also retains historical quantities required for subsequent evaluation and forecasting, including terminal excitation and filtered latent-state probabilities.

## 2. Observation Representation

### Notation

| Notation | Description |
|---|---|
| $t$ | Continuous time, measured in hours |
| $t_i$ | Timestamp of arrival $i$ |
| $t_0$ | Training observation origin |
| $t_{\mathrm{end}}$ | Training observation endpoint |
| $[a,b)$ | Observation or evaluation interval |
| $L$ | Duration of the training observation span |
| $u(t)$ | Normalized elapsed time |
| $\Delta$ | Duration of a temporal integration or propagation interval |
| $s$ | Dimension index |
| $s_i$ | Dimension associated with arrival $i$ |
| $S$ | Number of dimensions |
| $N$ | Number of individual occurrences |
| $n$ | Number of arrivals |
| $n_s$ | Number of arrivals associated with dimension $s$ |
| $B_i$ | Multiplicity of arrival $i$ |
| $P_s(t)$ | Dimension-specific exposure indicator |
| $\mathcal{H}_{t^{-}}$ | Observed history strictly preceding time $t$ |

Superscripts $t^{-}$ and $t^{+}$ distinguish quantities immediately before and after an occurrence boundary.

### Tabular Data

Occurrence and exposure records are normalized into Polars DataFrames for validation and preparation. Numerical inference operates primarily on NumPy arrays.

Dimensions and categorical marks are encoded into integer indices while retaining their original labels. Explicit categorical support permits the representation of possible mark values independently of their occurrence within the training sample.

The original column mapping is preserved for the reconstruction of simulated occurrence records.

### Temporal Representation

Timestamps are represented internally using NumPy datetime arrays. Numerical calculations use elapsed hours relative to an appropriate temporal origin.

For deterministic trend mechanisms, normalized elapsed time is defined as

```math
u(t)=\frac{t-t_0}{L},
\qquad
L=t_{\mathrm{end}}-t_0.
```

The normalization remains anchored to the training period during out-of-sample evaluation and forecasting.

Timestamp precision is retained during exposure segmentation, chronological partitioning and changepoint construction. Continuous simulated arrival times are converted to nanosecond timestamps when constructing tabular output.

### Exposure Representation

Exposure intervals are represented separately from occurrence records, distinguishing observable periods without occurrences from periods during which occurrences cannot be observed.

Each dimension may have multiple non-overlapping exposure intervals.

For dimension $s$, the exposure indicator is

```math
P_s(t)=
\begin{cases}
1,&t\text{ lies within an exposure interval},\cr
0,&\text{otherwise}.
\end{cases}
```

The corresponding exposure duration is

```math
\tau_s(a,b)
=
\int_a^b P_s(t)\thinspace dt.
```

When explicit exposure is unavailable, continuous exposure is inferred from the earliest occurrence through one second after the latest occurrence.

For open-ended exposure intervals, the terminal boundary is resolved as

```math
t_{\mathrm{end}}
=
\max(t_{\mathrm{now}},t_{\mathrm{latest}}+1\mathrm{s}),
```

where $t_{\mathrm{now}}$ denotes the current system time and $t_{\mathrm{latest}}$ denotes the latest observed occurrence timestamp.

Explicit exposure is preferable when the observation boundaries are known independently of occurrence timestamps.

### Batch Construction

Occurrences sharing an identical timestamp and dimension are grouped when batch arrivals are enabled.

The preparation procedure constructs an arrival mask and corresponding batch multiplicities.

The arrival mask identifies representative occurrences contributing to the temporal likelihood. Individual occurrence records are retained for historical excitation and categorical mark likelihood calculations.

The relationship between arrival and occurrence counts is

```math
N=\sum_{i=1}^{n}B_i.
```

Consequently, batch grouping modifies the representation of arrival frequency without discarding information associated with individual occurrences.

## 3. Deterministic Baseline

### Notation

| Notation | Description |
|---|---|
| $\mu_s$ | Dimension-specific reference arrival intensity |
| $\nu_s(t)$ | Deterministic baseline intensity |
| $f(t)$ | Combined deterministic log-intensity effect |
| $\mathbf{x}(t)$ | Deterministic basis vector |
| $\boldsymbol\theta$ | Deterministic mechanism coefficient vector |
| $v_s$ | Baseline intensity at the beginning of a segment |
| $g$ | Local slope of the log-intensity function, measured per hour |
| $I_s$ | Integrated baseline intensity over a segment |
| $\mathcal{R}(\boldsymbol\theta)$ | Regularization penalty |
| $\Omega$ | Regularization precision matrix |
| $\rho_c$ | Calendar coefficient shrinkage strength |
| $\omega_c$ | Cyclic calendar smoothing strength |
| $K_c$ | Number of categories within calendar component $c$ |
| $D_{K_c}$ | Cyclic first-difference matrix |

### Baseline Design

Deterministic intensity mechanisms are represented through a shared log-intensity function:

```math
f(t)=\mathbf{x}(t)^\top\boldsymbol\theta.
```

The dimension-specific baseline intensity is

```math
\nu_s(t)
=
\mu_s\exp\left(\mathbf{x}(t)^\top\boldsymbol\theta\right).
```

The design vector $\mathbf{x}(t)$ may incorporate calendar indicators, normalized temporal functions, structural level changes and slope-change functions.

The same fitted representation is reused throughout estimation, evaluation and forecasting.

Common configurations involving weekday–hour periodicity, unregularized linear trends and simple level changepoints retain specialized computational procedures. More general configurations utilize `BaselineDesign`, which provides a common representation for deterministic mechanisms with increasingly varied functional forms.

The baseline representation separates deterministic mechanism specifications from their numerical evaluation. Specialized computational paths are retained for simpler configurations, while the extended representation provides sparse basis matrices, temporal segmentation and a common regularization structure.

```mermaid
flowchart TD
    subgraph Mechanisms["Deterministic Mechanisms"]
        A["Calendar Periodicity"]
        B["Temporal Trend"]
        C["Structural Changepoints"]
    end

    A --> D{"Extended baseline required?"}
    B --> D
    C --> D

    D -->|No| E["Specialized Baseline Procedures"]
    D -->|Yes| F["BaselineDesign"]

    subgraph Representation["Extended Numerical Representation"]
        G["Sparse Basis Matrices"]
        H["Temporal Segmentation"]
        I["Regularization Precision"]
    end

    F --> G
    F --> H
    F --> I

    E --> J["Baseline Evaluation and Integration"]
    G --> J
    H --> J

    J --> K["Deterministic Inference"]
    J --> L["Hawkes Inference"]
    J --> M["Latent-State Inference"]

    I -.->|Penalty and gradient| K
    I -.->|Penalty and gradient| L
    I -.->|Penalty and gradient| M

    classDef shared fill:#ede0f5,stroke:#9362b5,color:#43265c
    class F,J shared
```

These numerical representations are selected independently of the temporal inference family, allowing the corresponding computational procedures to be reused across model configurations.

### Sparse Basis Representation

Calendar effects are naturally sparse: only one category within each calendar component is active at a particular timestamp.

Within the extended baseline design, basis values and their temporal derivatives are represented using compressed sparse row (CSR) matrices.

For example, a weekhour component contains 168 possible coefficients but contributes only one nonzero basis value at each timestamp.

Sparse representation reduces unnecessary storage and arithmetic, particularly for high-dimensional periodicity specifications.

Compiled numerical procedures operate directly on the CSR data, column indices and row pointers.

### Temporal Segmentation

The observation period is partitioned at boundaries where the deterministic basis changes value or derivative, including calendar transitions, trend knots, changepoints and numerical approximation knots.

Exposure boundaries are incorporated into the segmentation for likelihood integration.

Within each resulting segment, the deterministic log-intensity is constant or linear in elapsed time.

For latent-state models, the propagation timeline additionally includes occurrence timestamps and unexposed intervals, preserving the continuous evolution of the latent process.

### Integration of Log-Linear Intensity

Consider an exposed interval beginning at $t$ with duration $\Delta$, over which the baseline intensity is

```math
\nu_s(t+h)=v_s e^{gh},
\qquad 0\leq h<\Delta.
```

Its integrated intensity admits the analytical expression

```math
\begin{aligned}
I_s
&=\int_0^\Delta v_s e^{gh}\thinspace dh\cr
&=v_s\Delta\mathrm{exprel}(g\Delta),
\end{aligned}
```

where

```math
\mathrm{exprel}(x)
=
\begin{cases}
\dfrac{e^x-1}{x},&x\neq0,\cr
1,&x=0.
\end{cases}
```

The expression accommodates constant and varying intensity segments without separate integration procedures.

Numerically stable evaluations of $\log\mathrm{exprel}(x)$ and its derivatives reduce cancellation near zero and improve behaviour for large-magnitude arguments.

For small $x$, the logarithmic derivative can be evaluated through its series expansion:

```math
\frac{d}{dx}\log\mathrm{exprel}(x)
=
\frac12+\frac{x}{12}
-\frac{x^3}{720}
+\frac{x^5}{30240}
+\mathcal{O}(x^7).
```

Segment contributions are accumulated using stable logarithmic representations where appropriate.

### Nonlinear Trend Approximation

Polynomial, logarithmic and saturating trend functions are approximated through piecewise-linear representations of their respective basis functions.

The approximation grid is constructed according to the curvature of the underlying function and the specified numerical tolerance.

Let $t_j$ denote an approximation knot and $g_j$ denote the corresponding local log-intensity slope.

```math
f(t)\approx
f(t_j)+g_j(t-t_j),
\qquad t\in[t_j,t_{j+1}).
```

The corresponding intensity within each segment is log-linear and can therefore be integrated using the analytical procedure described above.

This provides a common computational treatment for linear, piecewise-linear and nonlinear trend specifications.

The approximation tolerance applies to the underlying trend basis rather than directly establishing a universal bound on likelihood or forecast error. Computational cost may increase with function curvature and extrapolation horizon.

### Regularization

Deterministic mechanism penalties are assembled into a quadratic representation:

```math
\mathcal{R}(\boldsymbol\theta)
=
\frac12\boldsymbol\theta^\top
\Omega
\boldsymbol\theta.
```

The corresponding gradient is

```math
\nabla\mathcal{R}(\boldsymbol\theta)
=
\Omega\boldsymbol\theta.
```

The precision matrix $\Omega$ incorporates mechanism-specific coefficient shrinkage and cyclic calendar smoothing.

For a calendar component $c$ containing $K_c$ categories, its regularization block is

```math
\Omega_c
=
\rho_c I_{K_c}
+
\omega_c D_{K_c}^\top D_{K_c},
```

where $I_{K_c}$ denotes the identity matrix and $D_{K_c}$ denotes the cyclic first-difference matrix.

For a calendar coefficient vector $\boldsymbol\theta_c$, the corresponding penalty is

```math
\begin{aligned}
\mathcal{R}_c(\boldsymbol\theta_c)
&=
\frac{\rho_c}{2}
\sum_{j=1}^{K_c}\theta_{c,j}^2\cr
&\quad+
\frac{\omega_c}{2}
\sum_{j=1}^{K_c}
(\theta_{c,j}-\theta_{c,j-1})^2,
\end{aligned}
```

with cyclic indexing $\theta_{c,0}=\theta_{c,K_c}$.

This representation permits different regularization structures to be combined within the same numerical objective.

## 4. Deterministic Inference

### Notation

| Notation | Description |
|---|---|
| $\lambda_s^{\ast}(t)$ | Exposure-adjusted arrival intensity |
| $I_s(\boldsymbol\theta)$ | Integrated deterministic intensity factor over the observation exposure |
| $\hat\mu_s(\boldsymbol\theta)$ | Conditional maximum-likelihood estimate of the reference intensity |
| $\ell_T$ | Temporal log-likelihood |
| $\mathcal{J}(\boldsymbol\theta)$ | Penalized numerical optimization objective |
| $\nabla$ | Gradient with respect to the applicable parameter vector |

Deterministic inference applies when neither historical excitation nor latent-state mechanisms are enabled.

The observable arrival intensity is

```math
\lambda_s^{\ast}(t)
=
P_s(t)\mu_s\exp(f(t;\boldsymbol\theta)).
```

For a given deterministic log-intensity function, define

```math
I_s(\boldsymbol\theta)
=
\int_a^b P_s(t)
\exp(f(t;\boldsymbol\theta))\thinspace dt.
```

The temporal log-likelihood is

```math
\begin{aligned}
\ell_T(\boldsymbol\mu,\boldsymbol\theta)
&=
\sum_{s=1}^{S}n_s\log\mu_s\cr
&\quad+
\sum_{i=1}^{n}f(t_i;\boldsymbol\theta)\cr
&\quad-
\sum_{s=1}^{S}\mu_s I_s(\boldsymbol\theta).
\end{aligned}
```

The conditional maximum-likelihood estimate of the dimension-specific reference intensity is

```math
\hat\mu_s(\boldsymbol\theta)
=
\frac{n_s}{I_s(\boldsymbol\theta)}.
```

### Profile Likelihood

Substitution of the analytical reference-rate estimates yields the profiled negative log-likelihood, up to parameter-independent constants:

```math
\mathcal{J}(\boldsymbol\theta)
=
\sum_{s:n_s>0}
n_s\log I_s(\boldsymbol\theta)
-
\sum_{i=1}^{n}
f(t_i;\boldsymbol\theta)
+
\mathcal{R}(\boldsymbol\theta).
```

Profiling removes the reference rates from the numerical optimization problem, reducing its dimensionality.

The gradient is

```math
\begin{aligned}
\nabla\mathcal{J}(\boldsymbol\theta)
&=
\sum_{s:n_s>0}
\frac{n_s}{I_s(\boldsymbol\theta)}
\nabla I_s(\boldsymbol\theta)\cr
&\quad-
\sum_{i=1}^{n}
\nabla f(t_i;\boldsymbol\theta)\cr
&\quad+
\nabla\mathcal{R}(\boldsymbol\theta).
\end{aligned}
```

Integrated intensity and its derivatives are evaluated jointly.

Where numerical optimization is required, the profiled objective is minimized using L-BFGS-B. Homogeneous configurations without additional deterministic effects admit direct analytical estimation.

During likelihood-only evaluation, derivative construction is bypassed.

## 5. Hawkes Inference

### Notation

| Notation | Description |
|---|---|
| $s,r$ | Target and source dimension indices |
| $H_s(t)$ | Accumulated historical excitation |
| $\alpha_{sr}$ | Excitation amplitude from dimension $r$ to dimension $s$ |
| $\beta$ | Shared exponential excitation decay rate |
| $A$ | Excitation amplitude matrix |
| $G$ | Integrated excitation kernel matrix |
| $b_s$ | Expected batch size associated with dimension $s$ |
| $\mathbf{b}$ | Vector of dimension-specific expected batch sizes |
| $\mathsf{R}$ | Batch-adjusted branching matrix |
| $\rho(\mathsf{R})$ | Spectral radius of the branching matrix |

### Recursive Excitation

The exponential excitation kernel permits historical excitation to be represented recursively rather than repeatedly summing the complete occurrence history.

The conditional arrival intensity is

```math
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}})
=
P_s(t)\left[\nu_s(t)+H_s(t)\right].
```

Historical excitation is given by

```math
H_s(t)
=
\sum_{i:t_i\lt t}
B_i\alpha_{s,s_i}e^{-\beta(t-t_i)}.
```

Between successive occurrence boundaries,

```math
H_s(t+\Delta^{-})
=
H_s(t^{+})e^{-\beta\Delta}.
```

At an isolated arrival timestamp,

```math
H_s(t_i^{+})
=
H_s(t_i^{-})
+
B_i\alpha_{s,s_i}.
```

For self-excitation, the recursion is dimension-specific. Cross-excitation applies increments to each affected target dimension.

Simultaneous occurrences share the same pre-jump excitation state. Excitation increments are accumulated only after evaluating all occurrence intensities at the corresponding timestamp.

This avoids introducing an artificial ordering among tied observations.

### Exposure-Adjusted Excitation Integral

Within an exposed interval containing no internal excitation jumps,

```math
\int_t^{t+\Delta}H_s(u)\thinspace du
=
H_s(t^{+})
\frac{1-e^{-\beta\Delta}}{\beta}.
```

The computational timeline combines occurrence timestamps and exposure boundaries.

Excitation is propagated through the entire timeline, while its integrated intensity is accumulated only over exposed intervals.

The terminal excitation state is retained at the global observation endpoint, including any decay following the final occurrence or dimension-specific exposure interval.

### Recursive Differentiation

The same recursive structure is exploited during gradient evaluation.

Forward propagation computes excitation states, occurrence-level excitation contributions and integrated excitation.

A reverse pass accumulates derivatives of the objective with respect to excitation amplitudes and the shared decay rate.

This formulation avoids constructing dense pairwise matrices of interoccurrence durations and historical excitation contributions.

### Branching Parameterization

Excitation amplitudes are expressed through branching coefficients:

```math
A=\beta G.
```

The integrated excitation kernel matrix is

```math
G
=
\int_0^\infty Ae^{-\beta h}\thinspace dh
=
\frac{A}{\beta}.
```

With batch arrivals, the effective branching matrix becomes

```math
\mathsf{R}
=
G\mathrm{diag}(\mathbf{b}),
```

where $b_s=\mathbb{E}[B\mid s]$.

Subcritical excitation is imposed through

```math
\rho(\mathsf{R})<1.
```

The numerical implementation maintains a small margin below the critical boundary.

For self-excitation, stability constraints reduce to dimension-specific bounds:

```math
\frac{\alpha_{ss}b_s}{\beta}<1,
\qquad s=1,\ldots,S.
```

Cross-excitation introduces a joint constraint on the spectral radius of the branching matrix.

For a simple dominant eigenvalue, let $\mathbf{u}$ and $\mathbf{v}$ denote its corresponding left and right eigenvectors. The derivative of the spectral radius is

```math
\frac{\partial\rho(\mathsf{R})}
{\partial\mathsf{R}_{ij}}
=
\frac{u_i v_j}{\mathbf{u}^\top\mathbf{v}}.
```

A numerical derivative is used where the analytical expression is unsuitable, such as repeated dominant eigenvalues.

### Numerical Estimation

Self-exciting models utilize L-BFGS-B optimization, whereas cross-exciting models utilize SLSQP to accommodate the joint stability constraint.

Multiple initializations with differing excitation decay rates are evaluated to reduce sensitivity to local optima.

Candidate estimates are assessed according to convergence, objective finiteness and satisfaction of the applicable numerical constraints.

## 6. Latent-State Inference

Latent-state inference combines continuous-time Markov dynamics with deterministic baseline intensity, optional historical excitation and optional categorical mark emissions.

### Notation

| Notation | Description |
|---|---|
| $Z_t$ | Latent state at time $t$ |
| $K$ | Number of latent states |
| $k$ | Latent-state index |
| $Q$ | Continuous-time Markov chain generator matrix |
| $q_{ij}$ | Transition rate from latent state $i$ to state $j$ |
| $\vartheta_{ij}$ | Logarithmic parameterization of a transition rate |
| $c_k$ | Baseline intensity multiplier associated with state $k$ |
| $\mathbf{c}$ | Column vector of latent intensity multipliers |
| $\boldsymbol\pi$ | Stationary latent-state distribution |
| $\mathbf{p}(t)$ | Row vector of latent-state probabilities |
| $\mathbf{v}(t)$ | Unnormalized forward probability vector |
| $h_k(t)$ | Aggregate observable baseline hazard associated with state $k$ |
| $\mathbf{h}(t)$ | Vector of state-dependent baseline hazards |
| $h_H(t)$ | Aggregate observable excitation hazard |
| $\mathsf{K}(t)$ | Survival-adjusted generator matrix |
| $\mathbf{w}_i$ | State-dependent emission vector associated with arrival $i$ |
| $J$ | Number of categorical mark variables |
| $m_{ivj}$ | Observed value of mark $j$ for occurrence $v$ within arrival $i$ |
| $p_{j,s,k}(m)$ | State- and dimension-conditional probability of mark $j$ |

### Parameterization

Positive reference intensities for active dimensions, transition rates and latent intensity multipliers are represented through exponential transformations.

The generator matrix is constructed from its off-diagonal transition rates:

```math
q_{ij}=\exp(\vartheta_{ij}),
\qquad i\neq j,
```

```math
q_{ii}=-\sum_{j\neq i}q_{ij}.
```

When latent baseline modulation is enabled, the reference intensity multiplier is fixed at one, with additional multipliers represented relative to the reference state:

```math
c_1=1,
\qquad
c_k=e^{\ell_k},
\qquad \ell_k\geq0,\quad k>1.
```

When baseline modulation is disabled, all state multipliers are equal to one.

State-dependent categorical mark distributions are parameterized through reference-category logits and the softmax transformation.

The initial latent-state distribution is the stationary distribution associated with the fitted generator matrix:

```math
\boldsymbol\pi Q=0,
\qquad
\boldsymbol\pi\mathbf{1}=1.
```

### Observation Timeline

The latent inference timeline incorporates occurrence timestamps, exposure boundaries and deterministic baseline boundaries.

Exposure changes are represented through sparse boundary updates. The active dimension rates are aggregated whenever the exposure configuration changes, rather than constructing a dense dimension-by-time exposure matrix.

This representation separates exposure-dependent hazards from the continuous evolution of the latent process.

### Survival Propagation

Let the total observable baseline hazard associated with state $k$ be

```math
h_k(t)
=
c_k\sum_s P_s(t)\nu_s(t).
```

The survival-adjusted generator is

```math
\mathsf{K}(t)
=
Q-\mathrm{diag}(\mathbf{h}(t)).
```

Between observed arrivals, an unnormalized state probability vector evolves according to

```math
\frac{d\mathbf{v}(t)}{dt}
=
\mathbf{v}(t)\mathsf{K}(t).
```

For constant hazards, the propagation admits the matrix-exponential solution

```math
\mathbf{v}(t+\Delta)
=
\mathbf{v}(t)
\exp\left[
\left(Q-\mathrm{diag}(\mathbf{h})\right)\Delta
\right].
```

When no dimensions are exposed, the observable hazard vanishes and propagation reduces to the ordinary CTMC transition operator:

```math
\mathbf{v}(t+\Delta)
=
\mathbf{v}(t)e^{Q\Delta}.
```

### State-Independent Excitation

Historical excitation does not depend directly on the latent state.

Its aggregate observable hazard is

```math
h_H(t)=\sum_s P_s(t)H_s(t).
```

The full survival generator can be expressed as

```math
Q-\mathrm{diag}(\mathbf{h}(t))-h_H(t)I.
```

Since the excitation term is proportional to the identity matrix, its survival contribution separates into a common scalar factor:

```math
\exp\left(
-\int_t^{t+\Delta}h_H(u)\thinspace du
\right).
```

The latent-state propagation procedure therefore evaluates only the state-dependent baseline survival system, while integrated excitation contributes separately to the log-likelihood.

Excitation remains present in the state-dependent arrival emissions.

### Arrival and Mark Emissions

At an observed arrival, the forward probability vector is updated through element-wise multiplication by the corresponding emission vector:

```math
\mathbf{v}(t_i)
=
\mathbf{v}(t_i^{-})\odot\mathbf{w}_i,
```

where $\odot$ denotes the Hadamard product.

For a batch arrival, the state-dependent emission is

```math
w_{i,k}
=
\left(c_k\nu_{s_i}(t_i)+H_{s_i}(t_i)\right)
\prod_{v=1}^{B_i}
\prod_{j=1}^{J}
p_{j,s_i,k}(m_{ivj}).
```

Every occurrence contributes its categorical mark emissions, while the temporal intensity is evaluated once per arrival.

Simultaneous observations are incorporated at a common temporal boundary by combining their respective emission contributions.

The batch-size likelihood is independent of the latent state and is evaluated separately.

### Normalized Forward Filtering

Repeated survival propagation and emission multiplication may cause numerical underflow over long observation histories.

The forward vector is therefore normalized throughout the filtering procedure:

```math
\mathbf{p}_i
=
\frac{\tilde{\mathbf{p}}_i}
{\tilde{\mathbf{p}}_i\mathbf{1}},
```

where $\tilde{\mathbf{p}}_i$ denotes the unnormalized forward vector at the corresponding propagation or emission boundary.

Let

```math
z_i=\tilde{\mathbf{p}}_i\mathbf{1}
```

denote its normalization constant.

The marginal temporal-mark log-likelihood is accumulated through

```math
\ell_{T,M}
=
\sum_i\log z_i
-
\int_a^b h_H(t)\thinspace dt.
```

This representation retains filtered latent-state probabilities without requiring explicit enumeration of possible state trajectories.

### Time-Varying Hazard Propagation

When deterministic trends are present, the survival-adjusted generator varies continuously within log-linear baseline segments.

```math
\mathsf{K}(t+h)
=
Q-\mathrm{diag}
\left(\mathbf{h}(t)e^{gh}\right).
```

The corresponding propagation cannot generally be reduced to a single matrix exponential of the integrated generator, since generator matrices evaluated at different times need not commute.

In particular,

```math
\mathsf{K}(t_1)\mathsf{K}(t_2)
\neq
\mathsf{K}(t_2)\mathsf{K}(t_1)
```

in the general case.

Likelihood-only filtering uses numerical integration for time-varying propagation where required.

The differentiable inference procedure uses adaptive matrix-exponential propagation with interval subdivision.

Coarse and subdivided propagation steps are compared to assess numerical agreement. Intervals are refined until the applicable numerical tolerances are satisfied, subject to computational limits.

This treatment accommodates time-varying deterministic intensities while retaining the matrix structure of the latent-state system.

### Forward–Backward Differentiation

Likelihood derivatives are obtained through forward and backward propagation of survival and emission contributions.

The gradient incorporates reference intensities, deterministic baseline coefficients, latent intensity multipliers, transition rates, state-dependent categorical logits and optional excitation parameters.

Derivatives with respect to the physical model parameters are subsequently transformed into the numerical parameterization used during optimization.

This avoids repeated full likelihood evaluations for finite-difference approximation across the entire parameter vector.

### Specialized Matrix Exponentials

Repeated exponentiation of small matrices constitutes a substantial computational component of latent-state inference.

Specialized numerical procedures include an analytical two-state matrix exponential and compiled Taylor-series and scaling methods for supported small matrices.

General-purpose matrix exponential routines provide fallback paths where specialized evaluation is unsuitable.

The specialized procedures reduce repeated overhead in survival and derivative propagation without restricting the number of latent states to two.

### Numerical Estimation

Latent-state parameters are estimated jointly with the applicable deterministic, excitation and categorical mark parameters.

Multiple initializations employ different latent intensity contrasts, characteristic dwell times and excitation decay rates.

L-BFGS-B is used for bounded configurations without cross-excitation. SLSQP is used when cross-excitation introduces the joint spectral-radius constraint.

Where baseline modulation is enabled, fitted states are ordered according to their intensity multipliers for interpretation.

This ordering provides a consistent presentation of intensity regimes but does not eliminate the more general identifiability considerations associated with latent-state models.

## 7. Categorical Marks and Batch Sizes

### Notation

| Notation | Description |
|---|---|
| $\mathcal{M}_j$ | Categorical support of mark variable $j$ |
| $m$ | Individual categorical mark value |
| $m_{\mathrm{ref}}$ | Reference category |
| $n_{j,s,m}$ | Observed frequency of mark category $m$ for dimension $s$ and mark variable $j$ |
| $p_{j,s}(m)$ | Dimension-specific categorical probability |
| $\mathbf{a}_{j,s,k}$ | State-dependent categorical logit vector |
| $\mathbf{a}_{j,s}^{(0)}$ | Dimension-specific reference logit vector |
| $\eta$ | Additive smoothing parameter |
| $\rho_M$ | Latent mark regularization strength |
| $g_s(b)$ | Probability of batch size $b$ for dimension $s$ |

### Independent Categorical Distributions

Independent mark distributions are estimated from dimension-specific categorical frequencies.

Given category counts $n_{j,s,m}$ and smoothing parameter $\eta$,

```math
\hat p_{j,s}(m)
=
\frac{n_{j,s,m}+\eta}
{\sum_{v\in\mathcal{M}_j}n_{j,s,v}
+\eta|\mathcal{M}_j|}.
```

Explicit categorical support permits positive probability to be assigned to previously unobserved supported categories when smoothing is enabled.

Without smoothing, categories absent from the corresponding training observations may receive zero probability.

### State-Dependent Categorical Distributions

Latent mark distributions are estimated jointly with the latent temporal process.

For each active dimension, latent state and mark variable, categorical probabilities are represented by a separate reference-category logit vector:

```math
p_{j,s,k}(m)
=
\frac{\exp(a_{j,s,k,m})}
{\sum_{v\in\mathcal{M}_j}
\exp(a_{j,s,k,v})}.
```

The reference-category logit is fixed at zero.

The regularization reference is constructed from empirical categorical frequencies with additive pseudocounts.

```math
a_{j,s,m}^{(0)}
=
\log
\left(
\frac{n_{j,s,m}+0.5}
{n_{j,s,m_{\mathrm{ref}}}+0.5}
\right).
```

State-specific logit vectors are penalized according to their deviation from the corresponding dimension-specific reference:

```math
\mathcal{R}_M
=
\frac{\rho_M}{2}
\sum_{j,s,k}
\left\Vert
\mathbf{a}_{j,s,k}
-
\mathbf{a}_{j,s}^{(0)}
\right\Vert _2^2.
```

Latent mark regularization therefore differs from independent categorical smoothing: the former constrains estimated logits relative to a reference distribution, while the latter modifies empirical category counts directly.

### Batch-Size Distributions

Empirical batch distributions utilize categorical frequency estimation. Geometric and shifted Poisson distributions admit closed-form smoothed parameter estimates.

For parametric distributions, reported probability arrays contain selected batch sizes for descriptive purposes. Likelihood evaluation and stochastic simulation operate on the full parametric distribution rather than truncating its support to previously observed multiplicities.

The corresponding expected batch sizes are

```math
b_s=
\begin{cases}
\displaystyle\sum_{b\in\mathcal{B}}b\thinspace g_s(b),
&\text{empirical},\cr
\displaystyle\frac{1}{p_s^{(B)}},
&\text{geometric},\cr
1+\xi_s,
&\text{shifted Poisson},
\end{cases}
```

where $\mathcal{B}$ denotes the empirical batch support, $p_s^{(B)}$ denotes the geometric success probability and $\xi_s$ denotes the Poisson excess-count parameter.

Expected batch sizes are retained for excitation stability assessment and the conversion between arrival and occurrence intensities.

## 8. Statistical Evaluation

### Notation

| Notation | Description |
|---|---|
| $\mathcal{D}_{\mathrm{train}}$ | Training occurrence and exposure history |
| $\mathcal{D}_{\mathrm{test}}$ | Subsequent held-out occurrence and exposure history |
| $t_c$ | Chronological partition cutoff |
| $\hat{\boldsymbol\theta}$ | Complete fitted parameter vector |
| $\ell_{\hat{\boldsymbol\theta}}(\mathcal{D})$ | Log-likelihood of history $\mathcal{D}$ evaluated at the fitted parameters |
| $\ell_T$ | Temporal log-likelihood contribution |
| $\ell_M$ | Categorical mark log-likelihood contribution |
| $\ell_B$ | Batch-size log-likelihood contribution |
| $\ell_{\mathrm{OOS}}$ | Out-of-sample predictive log-likelihood |
| $p$ | Nominal number of fitted parameters |

### In-Sample Evaluation

Fitted temporal, mark and batch likelihood contributions are retained within `ProcessFit`.

The joint log-likelihood is

```math
\ell
=
\ell_T+\ell_M+\ell_B.
```

In-sample evaluation reuses these quantities rather than repeating historical likelihood integration.

Nominal parameter counts are determined according to the active mechanisms and their parameter dimensionality.

Information criteria are calculated using the unpenalized fitted likelihood:

```math
\mathrm{AIC}=2p-2\ell,
```

```math
\mathrm{BIC}=p\log(n)-2\ell.
```

The BIC sample-size convention uses the number of arrivals rather than the number of individual occurrences.

Nominal parameter counts are not adjusted for effective degrees of freedom under regularization.

### Chronological Partitioning

Chronological partitioning may be specified through an explicit cutoff timestamp or an approximate held-out occurrence fraction.

Occurrence records are partitioned according to

```math
\mathcal{D}_{\mathrm{train}}^{\mathrm{occ}}
=
\lbrace i:t_i<t_c\rbrace ,
```

```math
\mathcal{D}_{\mathrm{test}}^{\mathrm{occ}}
=
\lbrace i:t_i\geq t_c\rbrace .
```

Fraction-based partitioning identifies a suitable boundary using cumulative occurrence counts while preserving groups of observations sharing identical timestamps.

Exposure intervals crossing the cutoff are divided into corresponding training and test intervals.

For an exposure interval $[a_s,b_s)$ crossing $t_c$, the resulting intervals are

```math
[a_s,t_c)
\qquad\text{and}\qquad
[t_c,b_s).
```

This maintains the temporal relationship between occurrence histories and their associated exposure schedules.

### Fixed-Parameter Historical Replay

Out-of-sample evaluation preserves the fitted parameter estimates and evaluates subsequent observations conditional on the training history.

```math
\begin{aligned}
\ell_{\mathrm{OOS}}
&=
\log p_{\hat{\boldsymbol\theta}}
(\mathcal{D}_{\mathrm{test}}
\mid\mathcal{D}_{\mathrm{train}})\cr
&=
\ell_{\hat{\boldsymbol\theta}}
(\mathcal{D}_{\mathrm{train}}\cup\mathcal{D}_{\mathrm{test}})\cr
&\quad-
\ell_{\hat{\boldsymbol\theta}}
(\mathcal{D}_{\mathrm{train}}).
\end{aligned}
```

The historical replay preserves the temporal origin, fitted trend normalization, historical excitation and latent-state information.

Likelihood-only procedures omit gradient calculations required exclusively during numerical estimation.

Stored training likelihood contributions are reused where applicable.

### Latent Mark Marginalization

For models with state-dependent marks, training mark observations contain information about the terminal latent-state distribution.

Predictive temporal likelihood must therefore retain the information supplied by training marks while marginalizing over held-out mark values.

During historical replay, held-out marks may be represented through neutral emissions:

```math
\sum_{m\in\mathcal{M}_j}p_{j,s,k}(m)=1.
```

Their logarithmic contribution is consequently zero.

The difference between the joint predictive temporal-mark likelihood and the corresponding mark-marginalized likelihood determines the predictive mark contribution:

```math
\ell_{M,\mathrm{OOS}}
=
\ell_{T,M,\mathrm{OOS}}
-
\ell_{T,\mathrm{OOS}}.
```

This preserves the distinction between predicting arrival dynamics and predicting categorical attributes.

## 9. Model Configuration Search

### Notation

| Notation | Description |
|---|---|
| $J_{\mathrm{mech}}$ | Number of configurable mechanism categories |
| $\mathcal{S}_j$ | Available specifications for mechanism $j$ |
| $\mathcal{X}$ | Finite model configuration search space |
| $\mathbf{z}$ | Categorically encoded model configuration |
| $F(\mathbf{z})$ | Statistical objective associated with a configuration |
| $y_i$ | Maximization utility of evaluated configuration $i$ |
| $d_H(\mathbf{z},\mathbf{z}')$ | Hamming distance between encoded configurations |
| $k_{\mathrm{GP}}(\mathbf{z},\mathbf{z}')$ | Gaussian-process covariance kernel |
| $\hat\mu_{\mathrm{GP}}(\mathbf{z})$ | Surrogate predictive mean |
| $\hat\sigma_{\mathrm{GP}}(\mathbf{z})$ | Surrogate predictive standard deviation |
| $a_{\mathrm{UCB}}(\mathbf{z})$ | Upper confidence bound acquisition function |
| $\kappa$ | Exploration coefficient |

### Candidate Representation

Explicit configurations and mechanism search spaces are normalized into a common candidate representation.

For mechanism search spaces, the complete candidate space is represented by the Cartesian product

```math
\mathcal{X}
=
\mathcal{S}_1\times\mathcal{S}_2
\times\cdots\times\mathcal{S}_{J_{\mathrm{mech}}}.
```

Equivalent configurations are deduplicated. Unspecified mechanisms are represented as disabled.

Each distinct specification within a mechanism is assigned a categorical index, producing a finite encoded representation of the candidate space.

```math
\mathbf{z}
=
(z_1,\ldots,z_{J_{\mathrm{mech}}}),
```

where $z_j$ identifies the selected specification for mechanism $j$.

Models evaluated within the same search use consistent batch-grouping conventions.

### Search Strategies

| Strategy | Candidate selection |
|---|---|
| Grid | Deterministic enumeration of candidate configurations |
| Random | Random sampling without replacement |
| Bayesian | Sequential selection guided by a Gaussian-process surrogate |

Grid search provides systematic evaluation of a finite candidate space.

Random search permits exploration of larger configuration spaces without evaluating every possible combination.

Bayesian search incorporates information from previously evaluated configurations to guide subsequent candidate selection.

### Configuration Search Architecture

Candidate selection is separated from numerical estimation and objective-aware evaluation. Each completed or failed trial contributes to the incremental result history, while only valid fitted models with finite objective values are eligible for selection. Bayesian acquisition additionally uses the history of finite observed utilities to guide subsequent candidate selection.

```mermaid
flowchart TD
    A["Search Space or Explicit Configurations"]
    A --> B["Candidate Configurations"]
    B --> C{"Search Strategy"}

    C --> D["Grid"]
    C --> E["Random"]
    C --> F["Bayesian Acquisition"]

    D --> G["Selected Configuration"]
    E --> G
    F --> G

    G --> H["Trial Execution"]
    H --> I["TemporalPointProcess.fit"]
    I --> J{"Estimation Successful?"}

    J -->|Yes| K["In-Sample Evaluation"]
    J -->|Convergence failure| L["Failure Diagnostics"]
    H -.->|Trial timeout| L

    K --> M{"Predictive Objective?"}
    M -->|Yes| N["Out-of-Sample Evaluation"]
    M -->|No| O["Statistical Objective"]
    N --> O

    O --> P["Incremental Trial Results"]
    L --> P
    O -->|Finite utility improves incumbent| Q["Best Valid Fitted Model"]

    P --> R{"Trial Budget Remaining?"}
    R -->|Yes| C
    R -->|No| S["Optimization Results"]

    P -.->|Finite observed utilities| F
    Q --> S

    classDef output fill:#ede0f5,stroke:#9362b5,color:#43265c
    class P,Q,S output
```

Trial execution is sequential; optional subprocess isolation enforces individual trial timeouts. Unexpected errors propagate rather than being treated as ordinary convergence failures. If no valid model is obtained, the search raises an error while retaining the trial results.

### Categorical Gaussian Process

The Bayesian search represents each candidate configuration through its categorical mechanism indices.

For two configurations $\mathbf{z}$ and $\mathbf{z}'$, the Hamming distance is

```math
d_H(\mathbf{z},\mathbf{z}')
=
\sum_{j=1}^{J_{\mathrm{mech}}}
\mathbf{1}_{\lbrace z_j\neq z_j'\rbrace }.
```

The covariance kernel is

```math
k_{\mathrm{GP}}(\mathbf{z},\mathbf{z}')
=
2^{-d_H(\mathbf{z},\mathbf{z}')}.
```

Each differing mechanism specification halves the prior covariance between the two configurations.

The kernel treats complete mechanism specifications as categorical alternatives. It does not explicitly encode numerical proximity between hyperparameter values.

### Surrogate Estimation

Observed objective values are transformed into maximization utilities:

```math
y_i=
\begin{cases}
F(\mathbf{z}_i),&\text{maximization},\cr
-F(\mathbf{z}_i),&\text{minimization}.
\end{cases}
```

Utilities are standardized before surrogate estimation.

Let $\tilde{\mathbf{y}}$ denote the standardized utility vector, $\mathbf{K}$ denote the covariance matrix of evaluated configurations and $\mathbf{k}_{\mathbf{z}}$ denote the covariance vector between an unevaluated candidate $\mathbf{z}$ and the evaluated configurations.

A small diagonal regularization term is introduced:

```math
\mathbf{K}_\epsilon
=
\mathbf{K}+\epsilon I,
\qquad \epsilon=10^{-6}.
```

The surrogate predictive mean is

```math
\hat\mu_{\mathrm{GP}}(\mathbf{z})
=
\mathbf{k}_{\mathbf{z}}^{\top}
\mathbf{K}_\epsilon^{-1}
\tilde{\mathbf{y}}.
```

The predictive variance is

```math
\hat\sigma_{\mathrm{GP}}^2(\mathbf{z})
=
k_{\mathrm{GP}}(\mathbf{z},\mathbf{z})
-
\mathbf{k}_{\mathbf{z}}^{\top}
\mathbf{K}_\epsilon^{-1}
\mathbf{k}_{\mathbf{z}}.
```

The corresponding linear systems are solved through Cholesky factorization rather than explicitly constructing the inverse covariance matrix.

### Acquisition Function

Candidate selection utilizes the upper confidence bound acquisition function:

```math
a_{\mathrm{UCB}}(\mathbf{z})
=
\hat\mu_{\mathrm{GP}}(\mathbf{z})
+
\kappa\hat\sigma_{\mathrm{GP}}(\mathbf{z}).
```

The implementation uses $\kappa=2.6$.

The first term favours configurations associated with promising expected utility, while the second encourages exploration of less certain configurations.

An initial random exploration phase establishes observations for the surrogate. Subsequent candidates are selected according to their acquisition values over the remaining candidate space.

Non-finite objective observations are excluded from surrogate estimation.

### Mechanism and Objective Discovery

Available mechanism arguments are derived from the type annotations of the public modelling interface.

Supported statistical objectives and their optimization directions are derived from metadata associated with the evaluation representation.

This allows the configuration search to remain aligned with the modelling interface and statistical evaluation framework without maintaining separate lists of supported mechanisms and objectives.

### Objective-Aware Evaluation

All candidate models receive in-sample statistical evaluation.

Out-of-sample likelihood is additionally calculated when the selected objective requires predictive evaluation.

Supplying a chronological split with an AIC or BIC objective consequently restricts estimation to the training partition without introducing unnecessary held-out likelihood calculations.

### Incremental Results and Execution Control

Candidate results are accumulated incrementally within a Polars DataFrame, retaining configuration specifications, statistical metrics, execution times and convergence diagnostics.

The best valid fitted model is updated as improved objective values are obtained.

When a trial timeout is configured, individual candidate evaluations execute in isolated subprocesses using the multiprocessing spawn context. This permits numerical computations exceeding their execution budgets to be terminated without terminating the entire search.

Setting `trial_timeout=None` permits direct execution within the calling process.

Subprocess isolation introduces initialization and communication overhead, particularly for computationally inexpensive configurations. Its purpose is execution control rather than concurrent candidate evaluation.

### Convergence and Numerical Failures

Numerical estimation may encounter poorly identified parameter regions, unstable intermediate evaluations or unsuccessful convergence.

Where multiple initializations are evaluated, successfully converged finite solutions satisfying the applicable constraints are considered for selection.

Convergence failures and timeout conditions remain represented in the accumulated results. Non-finite statistical objective values are excluded from optimal-model selection.

The numerical outcome of an individual candidate therefore remains distinguishable from its statistical performance.

## 10. Probabilistic Forecasting

### Notation

| Notation | Description |
|---|---|
| $[a,b)$ | Requested forecast interval |
| $N_{\mathrm{sim}}$ | Number of simulated trajectories |
| $N^{(r)}_{a,b}$ | Occurrence count within forecast trajectory $r$ |
| $N(t)$ | Aggregate occurrence counting process |
| $T_1$ | First arrival timestamp within the requested forecast interval |
| $S_1$ | Dimension associated with the first forecast arrival |
| $Z_1$ | Latent state associated with the first forecast arrival |
| $\hat p(n)$ | Estimated probability of observing $n$ occurrences |
| $\bar\lambda_s^{\mathrm{arr}}(t)$ | Expected future arrival intensity |
| $\bar\lambda_s^{\mathrm{occ}}(t)$ | Expected future occurrence intensity |
| $\boldsymbol\nu(t)$ | Column vector of deterministic baseline intensities |
| $\bar{\boldsymbol\nu}(t)$ | Column vector of expected latent-modulated baseline intensities |
| $\bar{\mathbf{H}}(t)$ | Column vector of expected historical and future excitation |
| $W$ | Batch-adjusted excitation amplitude matrix |

All predictive quantities are conditional on the fitted parameters and historical observations available at $t_{\mathrm{end}}$.

### Forecast Initialization

Forecasts are initialized from the terminal fitted observation state, incorporating historical excitation, filtered latent-state probabilities, deterministic intensity parameters and fitted mark and batch-size distributions.

If the requested forecast begins after the observation endpoint, the intervening stochastic dynamics are propagated before collecting forecast quantities.

Future exposure is assumed continuous across modelled dimensions.

Consequently,

```math
P_s(t)=1,
\qquad t\geq t_{\mathrm{end}}.
```

### Forecasting Architecture

Forecast computation separates the estimation of probability distributions through stochastic simulation from the deterministic propagation of expected intensities. Both pathways are initialized from the same fitted process representation.

```mermaid
flowchart TD
    A["ProcessFit"] --> B["prepare_future"]

    subgraph State["Future Process Representation"]
        C["Fitted Baseline"]
        D["Terminal Excitation"]
        E["Filtered Latent-State Probabilities"]
        F["Mark and Batch Distributions"]
    end

    B --> C
    B --> D
    B --> E
    B --> F

    State --> G["Monte Carlo Simulation"]
    State --> H["Deterministic Expectation Propagation"]

    subgraph Simulation["Stochastic Computation"]
        I["Joint Arrival and State Simulation"]
        J["Occurrence Count Aggregation"]
        K["First-Arrival Statistics"]
    end

    G --> I
    I --> J
    I --> K

    J --> L["Count PMF"]
    J --> M["Hourly PMF"]
    K --> N["Next-Arrival CDF"]
    K --> O["Predictive Mark Distribution"]
    F -.->|Fitted categorical probabilities| O

    subgraph Expectation["Deterministic Computation"]
        P["Latent-State Probability Evolution"]
        Q["Expected Excitation Propagation"]
        P --> Q
    end

    H --> P
    P --> R["Expected Arrival Intensity"]
    Q --> R
    R --> S["Expected Occurrence Intensity"]
    F -.->|Expected batch sizes| S

    L --> T["Forecast"]
    M --> T
    N --> T
    O --> T
    R --> T
    S --> T

    classDef output fill:#ede0f5,stroke:#9362b5,color:#43265c
    class T output
```

Predictive mark distributions combine simulated first-arrival frequencies with fitted categorical probabilities. Expected arrival and occurrence intensities do not depend on the Monte Carlo sample size. The respective numerical procedures are described below.

### Joint Simulation

Future arrival times and latent-state transitions are simulated jointly through a thinning-based procedure.

Within each deterministic baseline segment, an intensity envelope bounds the combined rate of possible arrivals and latent-state transitions.

For latent state $k$, the instantaneous combined transition intensity is

```math
\Lambda(t,k)
=
\sum_s\lambda_s(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}}=k)
+
\sum_{j\neq k}q_{kj}.
```

Let $\overline\Lambda$ denote an upper bound on the combined intensity within the applicable simulation interval.

Candidate intertransition durations are generated according to

```math
\Delta T
\sim
\mathrm{Exponential}(\overline\Lambda).
```

A candidate transition occurring within the interval is accepted with probability

```math
\frac{\Lambda(t,k)}{\overline\Lambda}.
```

Conditional on acceptance, an arrival or latent-state transition is selected according to its contribution to the combined intensity.

Accepted arrivals generate batch multiplicities and historical excitation increments. Accepted latent transitions modify the applicable baseline multipliers and categorical mark distributions.

Deterministic segment boundaries are incorporated into the simulation procedure, allowing the intensity envelope to be updated as necessary.

### Monte Carlo Probability Distributions

Simulated trajectories are aggregated into full-horizon and interval-specific occurrence count distributions.

Given $N_{\mathrm{sim}}$ simulated future trajectories, the estimated occurrence count probability mass function is

```math
\hat p(n)
=
\frac{1}{N_{\mathrm{sim}}}
\sum_{r=1}^{N_{\mathrm{sim}}}
\mathbf{1}_{\lbrace N^{(r)}_{a,b}=n\rbrace }.
```

Count support is represented sparsely through observed simulated counts, avoiding array allocation proportional to potentially large batch multiplicities.

The next-arrival cumulative distribution is calculated from simulated first-arrival timestamps:

```math
\hat F(t)
=
\frac{1}{N_{\mathrm{sim}}}
\sum_{r=1}^{N_{\mathrm{sim}}}
\mathbf{1}_{\lbrace T_1^{(r)}\lt t\rbrace},
\qquad t\in[a,b].
```

Trajectories without arrivals within the forecast interval contribute zero to the cumulative arrival probability throughout that interval.

### Predictive Mark Distributions

Predictive mark distributions are obtained by combining simulated first-arrival dimension and latent-state frequencies with the corresponding fitted categorical probabilities.

Let $q_j(s,m)$ denote the joint predictive dimension-mark distribution for mark variable $j$:

```math
q_j(s,m)
=
\sum_k
\Pr(S_1=s,Z_1=k\mid T_1<b)
p_{j,s,k}(m).
```

The first-arrival dimension and latent-state probabilities are estimated from trajectories containing at least one arrival within the requested forecast interval.

The fitted categorical probabilities are then incorporated analytically.

This avoids additional simulation of mark values when calculating their marginal predictive distributions and reduces the corresponding Monte Carlo variability.

### Expected Intensity

Expected intensities are calculated independently of Monte Carlo count aggregation.

Let $\mathbf{p}(t)$ denote the marginal future latent-state probability vector.

Its evolution is determined by the CTMC transition operator:

```math
\mathbf{p}(t)
=
\mathbf{p}(t_{\mathrm{end}})
e^{Q(t-t_{\mathrm{end}})}.
```

The expected baseline intensity vector is

```math
\bar{\boldsymbol\nu}(t)
=
\boldsymbol\nu(t)
\left(\mathbf{p}(t)\mathbf{c}\right).
```

For continuous future exposure, expected excitation satisfies

```math
\begin{aligned}
\frac{d\bar{\mathbf{H}}(t)}{dt}
&=
\left(
A\mathrm{diag}(\mathbf{b})-\beta I
\right)
\bar{\mathbf{H}}(t)\cr
&\quad+
A\mathrm{diag}(\mathbf{b})
\bar{\boldsymbol\nu}(t).
\end{aligned}
```

The expected arrival intensity is consequently

```math
\bar{\boldsymbol\lambda}^{\mathrm{arr}}(t)
=
\bar{\boldsymbol\nu}(t)+\bar{\mathbf{H}}(t).
```

### Augmented Matrix Propagation

Within a log-linear baseline segment,

```math
\boldsymbol\nu(t+h)
=
\boldsymbol\nu(t)e^{gh}.
```

Introduce the scaled latent-state vector

```math
\mathbf{z}(h)
=
e^{gh}\mathbf{p}(t+h)^\top.
```

Its evolution is

```math
\frac{d\mathbf{z}(h)}{dh}
=
(Q^\top+gI)\mathbf{z}(h).
```

Define the batch-adjusted excitation amplitude matrix

```math
W=A\mathrm{diag}(\mathbf{b}).
```

The latent-state and expected-excitation systems can be combined into an augmented linear system:

```math
\frac{d}{dh}
\begin{pmatrix}
\mathbf{z}(h)\cr
\bar{\mathbf{H}}(t+h)
\end{pmatrix}
=
\begin{pmatrix}
Q^\top+gI & 0\cr
W\boldsymbol\nu(t)\mathbf{c}^\top & W-\beta I
\end{pmatrix}
\begin{pmatrix}
\mathbf{z}(h)\cr
\bar{\mathbf{H}}(t+h)
\end{pmatrix}.
```

Let $\mathsf{M}_t$ denote the augmented system matrix associated with the segment beginning at $t$.

The system is propagated over the segment duration through

```math
\begin{pmatrix}
\mathbf{z}(\Delta)\cr
\bar{\mathbf{H}}(t+\Delta)
\end{pmatrix}
=
e^{\mathsf{M}_t\Delta}
\begin{pmatrix}
\mathbf{p}(t)^\top\cr
\bar{\mathbf{H}}(t)
\end{pmatrix}.
```

Self-exciting configurations permit independent expectation systems of dimension $K+1$ for individual dimensions, whereas cross-excitation requires joint propagation through a system of dimension $K+S$.

Expected occurrence intensities follow from

```math
\bar\lambda_s^{\mathrm{occ}}(t)
=
b_s\bar\lambda_s^{\mathrm{arr}}(t).
```

The expected aggregate occurrence count over the forecast horizon is

```math
\mathbb{E}[N(b)-N(a)]
=
\sum_s
\int_a^b
\bar\lambda_s^{\mathrm{occ}}(t)\thinspace dt.
```

### Forecast Representation

Forecast quantities are represented using xarray DataArrays with named dimensions and coordinate labels, preserving associations between timestamps, model dimensions, count support and categorical mark values.

Numerical approximation knots and internal propagation boundaries remain distinct from the requested forecast output intervals.

Single-trajectory simulation instead returns individual occurrence records, expanding batch arrivals and sampling the corresponding categorical marks.

## 11. Computational Considerations

### Numerical Libraries

| Library | Computational role |
|---|---|
| NumPy | Numerical arrays and vectorized operations |
| SciPy | Numerical optimization, matrix operations, integration and statistical distributions |
| Numba | Compilation of repeatedly evaluated numerical procedures |
| Polars | Tabular data preparation, simulation outputs and optimization results |
| Pandas | Alternative tabular input compatibility |
| PyArrow | Arrow-based tabular interoperability |
| xarray | Labelled multidimensional forecast representations |
| Plotly | Optional interactive visualization |

### Computational Optimizations

The principal computational strategies arise from the mathematical structure of the respective stochastic mechanisms.

| Strategy | Rationale |
|---|---|
| Profile likelihood | Reduce numerical optimization dimensionality through analytical parameter elimination |
| Recursive excitation | Avoid repeated summation over occurrence histories |
| Sparse baseline design | Exploit the sparsity of categorical and calendar basis functions |
| Piecewise log-linear integration | Reuse analytical integration across deterministic functional forms |
| Analytical and recursive differentiation | Reduce repeated likelihood evaluations for numerical gradients |
| State-independent survival factorization | Separate excitation from latent-state survival propagation |
| Specialized matrix exponentials | Reduce overhead in repeated small-matrix operations |
| Compiled numerical kernels | Reduce Python-level overhead in numerical recursions and simulation |
| Likelihood-only evaluation | Omit derivative computations during fixed-parameter evaluation |
| Fitted likelihood reuse | Avoid redundant evaluation of previously calculated likelihood contributions |
| Objective-aware evaluation | Avoid predictive computations unrelated to the selected search objective |
| Deterministic intensity propagation | Calculate expected intensities independently of Monte Carlo variability |

These strategies are applied selectively according to the active model configuration.

### Computational Complexity

Computational requirements depend on both the size of the observed history and the composition of the model.

| Component | Principal computational considerations |
|---|---|
| Calendar periodicity | Number of categories and temporal segmentation boundaries |
| Nonlinear trends | Function curvature, approximation tolerance and extrapolation horizon |
| Self-excitation | Number of occurrences and exposure boundaries |
| Cross-excitation | Number of dimensions and joint stability constraints |
| Latent states | Number of states, propagation boundaries and matrix operations |
| Latent mark modulation | Number of states, active dimensions and categorical parameters |
| Batch arrivals | Batch multiplicities and effective excitation branching |
| Probabilistic forecasting | Number of simulated trajectories and forecast duration |
| Configuration search | Number and composition of candidate configurations |

Model expressiveness and computational requirements are not necessarily proportional to nominal parameter counts. Models with similar parameter dimensionality may differ substantially in likelihood evaluation cost due to their underlying numerical structures.

### Computational Diagnostics

Model configuration search retains timing information for initialization, parameter fitting, statistical evaluation, predictive evaluation and overall trial execution.

Numerical optimization diagnostics include iteration counts, objective evaluations, gradient evaluations and termination information where available.

These quantities distinguish statistical model complexity from computational effort and numerical convergence behaviour.

### Numerical Accuracy

The implementation incorporates several distinct sources of numerical approximation:

| Component | Source of approximation |
|---|---|
| Nonlinear baseline functions | Piecewise-linear approximation of deterministic trend bases |
| Numerical estimation | Optimization convergence tolerances and finite iteration budgets |
| Latent-state propagation | Numerical integration and adaptive matrix-exponential approximation |
| Small-matrix operations | Floating-point arithmetic and numerical exponential evaluation |
| Forecast probability distributions | Finite Monte Carlo sample size |
| Simulated timestamps | Conversion of continuous arrival times to nanosecond timestamps |

These sources of approximation affect different computational quantities and should not be interpreted as interchangeable measures of numerical accuracy.

For a probability estimated from independent simulated trajectories, the approximate Monte Carlo standard error is

```math
\mathrm{SE}(\hat p)
\approx
\sqrt{
\frac{\hat p(1-\hat p)}
{N_{\mathrm{sim}}}
}.
```

Increasing the number of simulated trajectories reduces Monte Carlo variability but does not resolve uncertainty arising from model specification, parameter estimation or numerical approximation of the underlying intensity function.

## 12. Limitations and Extensions

The present implementation encompasses finite-dimensional temporal point processes with composable deterministic and stochastic intensity mechanisms, categorical marks and batch arrivals.

| Component | Current formulation |
|---|---|
| Excitation | Exponential kernels with a shared decay rate; no direct mark-dependent excitation |
| Latent dynamics | Time-homogeneous continuous-time Markov chains |
| Mark distributions | Categorical distributions only |
| Mark dependence | Conditional independence given dimension and latent state |
| Batch distributions | Dimension-specific distributions without latent-state modulation |
| Changepoints | Explicitly specified rather than inferred temporal boundaries |
| Future exposure | Continuous exposure without explicit future schedules |
| Forecast uncertainty | Conditional on fitted parameters, excluding parameter estimation uncertainty |
| Configuration search | Sequential evaluation of finite candidate spaces |
| Predictive validation | Single chronological holdout |

These limitations reflect the present mathematical and computational formulations rather than inherent restrictions of the composable architecture. Alternative excitation kernels, richer latent dynamics, mark dependencies and exposure representations may be incorporated through further extensions of the framework.

The mathematical formulation and statistical interpretation of the implemented mechanisms are described in [Mathematical Methodology](https://mirabelleding.github.io/Stochasticity-Engine/docs/mathematics.html).