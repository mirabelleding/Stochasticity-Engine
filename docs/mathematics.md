# Mathematical Methodology

## 1. Observation Framework

### 1.1. Temporal Point Processes

Let the observation history consist of $N$ occurrences across $S$ dimensions over an observation interval $[a,b)$.

Each occurrence is represented by

```math
(t_i,s_i,\mathbf{m}_i),
\qquad i=1,\ldots,N,
```

where

- $t_i$ denotes the occurrence timestamp.
- $s_i\in\lbrace 1,\ldots,S\rbrace $ denotes its dimension.
- $\mathbf{m}_i=(m_{i1},\ldots,m_{iJ})$ denotes its categorical marks.

Let $\mathcal{H}_{t^{-}}$ denote the observed history immediately preceding time $t$.

The conditional arrival intensity is defined as

```math
\lambda_s(t\mid\mathcal{H}_{t^{-}})
=
\lim_{h\to0^{+}}
\frac{
\Pr(A_s(t+h)-A_s(t)\geq1\mid\mathcal{H}_{t^{-}})
}{h},
```

where $A_s(t)$ denotes the number of arrivals associated with dimension $s$ up to time $t$.

### 1.2. Arrivals and Occurrences

When batch arrivals are enabled, occurrences sharing an identical timestamp and dimension are grouped into a single arrival.

Let $B_i$ denote the multiplicity of arrival $i$.

```math
N_s(t)
=
\sum_{\substack{i:t_i\leq t\cr s_i=s}}B_i.
```

Consequently, the total number of individual occurrences is

```math
N=\sum_{i=1}^{n}B_i,
```

where $n$ denotes the number of arrivals.

When batch arrivals are disabled, every occurrence contributes a separate arrival likelihood term, including observations with tied timestamps.

### 1.3. Exposure

Define the dimension-specific exposure indicator

```math
P_s(t)
=
\begin{cases}
1,&t\text{ lies within an exposure interval},\cr
0,&\text{otherwise}.
\end{cases}
```

The total exposure associated with dimension $s$ is

```math
\tau_s
=
\int_a^b P_s(t)\thinspace dt.
```

Observable intensity is constrained by exposure:

```math
\lambda_s^{\ast}(t)=P_s(t)\lambda_s(t).
```

Periods without exposure contribute no arrival hazard. However, the underlying stochastic dynamics remain active: historical excitation continues to decay, and the latent-state process continues to evolve.

## 2. Composable Intensity Model

The general state-conditional arrival intensity is

```math
\boxed{
\lambda_s^{\ast}(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}}=k)
=
P_s(t)
\left[
\mu_s
\exp\left(C(t)+T(t)+D(t)+\ell_k\right)
+
H_s(t)
\right].
}
```

The deterministic baseline is denoted by

```math
\nu_s(t)
=
\mu_s\exp\left(C(t)+T(t)+D(t)\right).
```

Let $c_k=e^{\ell_k}$ denote the latent-state intensity multiplier. The intensity may equivalently be written as

```math
\lambda_s^{\ast}(t\mid Z_{t^{-}}=k)
=
P_s(t)\left[c_k\nu_s(t)+H_s(t)\right].
```

Baseline effects are shared across dimensions except for the reference rates $\mu_s$.

## 3. Deterministic Baseline Mechanisms

### 3.1. Reference Intensities

Each dimension has a nonnegative reference arrival rate $\mu_s$.

In the absence of additional mechanisms,

```math
\lambda_s^{\ast}(t)=P_s(t)\mu_s.
```

The maximum-likelihood estimate under a homogeneous Poisson model is

```math
\hat{\mu}_s=\frac{n_s}{\tau_s},
```

where $n_s$ denotes the number of arrivals associated with dimension $s$.

### 3.2. Calendar Periodicity

Let $\mathcal{C}$ denote the selected calendar components.

For component $c$, let $j_c(t)$ denote its category at time $t$ and $\beta^{(c)}_j$ its corresponding log-intensity effect.

```math
C(t)
=
\sum_{c\in\mathcal{C}}
\beta^{(c)}_{j_c(t)}.
```

The available calendar components have the following category counts:

| Component | Categories | Nominal independent effects |
|---|---:|---:|
| Weekday | 7 | 6 |
| Hour | 24 | 23 |
| Weekhour | 168 | 167 |
| Month | 12 | 11 |

Weekhour represents a weekday–hour interaction rather than separate additive effects.

One redundant offset per calendar component is excluded from nominal parameter counting because its constant contribution can be absorbed into the reference intensities.

#### Calendar Regularization

Let $\boldsymbol\beta_c$ denote the coefficients of a calendar component with $K_c$ categories.

The regularization penalty is

```math
R_c(\boldsymbol\beta_c)
=
\frac{\rho_c}{2}
\sum_{j=1}^{K_c}\beta_{c,j}^2
+
\frac{\omega_c}{2}
\sum_{j=1}^{K_c}
(\beta_{c,j}-\beta_{c,j-1})^2,
```

with cyclic indexing

```math
\beta_{c,0}=\beta_{c,K_c}.
```

The first term shrinks coefficient magnitudes; the second encourages smooth transitions between adjacent calendar categories.

### 3.3. Temporal Trends

Time is normalized relative to the training observation span:

```math
u(t)=\frac{t-t_0}{L},
\qquad
L=t_{\mathrm{end}}-t_0.
```

The normalization is retained during out-of-sample evaluation and forecasting.

Temporal trends operate on the log-intensity scale.

#### Linear Trend

```math
T(t)=\gamma_1u(t).
```

A positive coefficient implies exponential growth in baseline intensity, while a negative coefficient implies exponential decay.

#### Piecewise-Linear Trend

Given normalized knots $\kappa_1,\ldots,\kappa_J$,

```math
T(t)
=
\gamma_0u(t)
+
\sum_{j=1}^{J}
\gamma_j(u(t)-\kappa_j)_+,
```

where $(x)_+=\max(x,0)$.

The trend remains continuous at each knot, while its derivative may change.

#### Capped Linear Trend

```math
T(t)=\gamma\min(u(t),\kappa).
```

The trend ceases to evolve after the cap timestamp.

#### Polynomial Trend

```math
T(t)=\sum_{j=1}^{d}\gamma_j u(t)^j,
\qquad 2\leq d\leq5.
```

Higher-order terms permit nonlinear acceleration, deceleration and changes in direction.

#### Logarithmic Trend

```math
T(t)=\gamma\log(1+r u(t)),
\qquad r>0.
```

The rate hyperparameter $r$ controls the curvature of the trend.

#### Saturating Trend

```math
T(t)=\gamma\left(1-e^{-r u(t)}\right),
\qquad r>0.
```

The log-intensity effect converges towards $\gamma$ as elapsed time increases.

#### Trend Regularization

Trend coefficients are subject to an optional quadratic penalty:

```math
R_T(\boldsymbol\gamma)
=
\frac{\rho_T}{2}
\Vert \boldsymbol\gamma\Vert _2^2.
```

Nonlinear trend bases are approximated numerically by piecewise-linear functions on the log-intensity scale.

### 3.4. Structural Changes

Let $c_1,\ldots,c_J$ denote specified changepoint timestamps and $\kappa_j=u(c_j)$ their normalized locations.

A general structural effect is expressed as

```math
D(t)
=
\sum_{j=1}^{J}
\left[
\delta_j\mathbf{1}_{\lbrace t\geq c_j\rbrace }
+
\zeta_j(u(t)-\kappa_j)_+
\right].
```

The level component permits discontinuities in log-intensity. The slope component changes its subsequent derivative.

For a level-only specification, an equivalent representation uses a separate offset for each successive regime. The reference regime has zero offset.

The current implementation uses direct regime offsets for the simpler unregularized level-only case and indicator-based effects in the extended baseline design.

Changepoint locations are fixed hyperparameters rather than estimated timestamps.

## 4. Historical Excitation

### 4.1. Exponential Excitation Kernel

The effect of an occurrence associated with source dimension $r$ on target dimension $s$ is

```math
\phi_{sr}(h)
=
\alpha_{sr}e^{-\beta h}\mathbf{1}_{\lbrace h>0\rbrace },
```

where $\alpha_{sr}\geq0$ and $\beta>0$.

The accumulated excitation is

```math
H_s(t)
=
\sum_{i:t_i\lt t}
B_i\alpha_{s,s_i}e^{-\beta(t-t_i)}.
```

Every individual occurrence contributes excitation, including members of a batch.

The multiplicity factor $B_i$ is therefore retained even though temporal likelihood contributions are calculated once per arrival.

Simultaneous observations share the same pre-jump excitation history. Their excitation increments are applied only after the intensities at that timestamp have been evaluated.

### 4.2. Self-Excitation

Under self-excitation,

```math
\alpha_{sr}=0
\quad\text{for }s\neq r.
```

Each dimension possesses its own excitation amplitude, while the exponential decay rate is shared.

### 4.3. Cross-Excitation

Under cross-excitation, the amplitude matrix is

```math
A=
\begin{pmatrix}
\alpha_{11}&\cdots&\alpha_{1S}\cr
\vdots&\ddots&\vdots\cr
\alpha_{S1}&\cdots&\alpha_{SS}
\end{pmatrix}.
```

Columns identify source dimensions and rows identify target dimensions.

The integrated excitation kernel is

```math
G=\int_0^\infty Ae^{-\beta h}\thinspace dh
=\frac{A}{\beta}.
```

### 4.4. Batch-Adjusted Branching and Stability

Let

```math
b_s=\mathbb{E}[B\mid s].
```

The expected number of child arrivals per parent arrival is represented by the batch-adjusted branching matrix

```math
R
=
\frac{A}{\beta}
\mathrm{diag}(b_1,\ldots,b_S).
```

The excitation mechanism is constrained to be subcritical:

```math
\rho(R)<1,
```

where $\rho(R)$ denotes the spectral radius.

For self-excitation, this reduces to

```math
\frac{\alpha_{ss}b_s}{\beta}<1
\qquad\forall s.
```

The excitation half-life is

```math
h_{1/2}=\frac{\log2}{\beta}.
```

Subcritical excitation limits endogenous amplification but does not imply stationarity of a process with nonstationary deterministic baseline mechanisms.

## 5. Latent-State Modulation

### 5.1. Continuous-Time Markov Chain

Let

```math
Z_t\in\lbrace 1,\ldots,K\rbrace
```

denote a latent process governed by a time-homogeneous generator matrix $Q$.

For $i\neq j$,

```math
q_{ij}\geq0,
```

and

```math
q_{ii}=-\sum_{j\neq i}q_{ij}.
```

The transition probability matrix over an interval of duration $h$ is

```math
P(h)=e^{Qh}.
```

The stationary distribution satisfies

```math
\boldsymbol\pi Q=0,
\qquad
\boldsymbol\pi\mathbf{1}=1.
```

The expected dwell time in state $k$ is

```math
\mathbb{E}[D_k]=-\frac{1}{q_{kk}}.
```

### 5.2. Baseline Modulation

When baseline modulation is enabled,

```math
\nu_{s,k}(t)=c_k\nu_s(t),
```

where

```math
c_1=1,
\qquad
c_k=e^{\ell_k}\quad(k>1).
```

The reference state fixes the intensity scale. Other state multipliers are constrained relative to that reference, and fitted states are ordered according to their multipliers.

When baseline modulation is disabled, all $c_k=1$.

Excitation is not directly modulated by the latent state.

### 5.3. Conditional Mark Distributions

For mark variable $j$ with categorical support $\mathcal{M}_j$, independent marking uses

```math
p_{j,s}(m)
=
\Pr(M^{(j)}=m\mid s).
```

Latent modulation instead uses

```math
p_{j,s,k}(m)
=
\Pr(M^{(j)}=m\mid s,Z=k).
```

State-conditional categorical probabilities are parameterized through a reference-category softmax:

```math
p_{j,s,k}(m)
=
\frac{\exp(a_{j,s,k,m})}
{\sum_{v\in\mathcal{M}_j}\exp(a_{j,s,k,v})}.
```

The reference-category logit is fixed at zero.

The latent mark model estimates separate categorical distributions for each active dimension and state. The regularization penalty shrinks state-specific logits towards dimension-specific reference distributions constructed from smoothed empirical counts.

```math
R_M
=
\frac{\rho_M}{2}
\sum_{j,s,k}
\Vert \mathbf{a}_{j,s,k}-\mathbf{a}_{j,s}^{(0)}\Vert _2^2.
```

Multiple mark variables are conditionally independent given dimension and latent state, although marginal dependence may arise through the shared latent process.

## 6. Batch-Size Distributions

Batch-size distributions are dimension-specific and do not depend directly on latent state.

### 6.1. Empirical Distribution

Given support $\mathcal{B}$ and observed batch counts $n_{s,b}$,

```math
\hat g_s(b)
=
\frac{n_{s,b}+\eta}
{n_s+\eta|\mathcal{B}|},
```

where $\eta$ is the smoothing parameter.

Without smoothing, an unobserved supported category may receive zero probability.

### 6.2. Geometric Distribution

```math
g_s(b)=p_s(1-p_s)^{b-1},
\qquad b\geq1.
```

The expected batch size is

```math
\mathbb{E}[B\mid s]=\frac1{p_s}.
```

Define the total excess occurrences associated with dimension $s$ as

```math
e_s=\sum_{i:s_i=s}(B_i-1).
```

The smoothed estimate is

```math
\hat p_s
=
\frac{n_s+\eta}
{n_s+e_s+2\eta}.
```

### 6.3. Shifted Poisson Distribution

```math
B-1\sim\mathrm{Poisson}(\xi_s).
```

Thus,

```math
g_s(b)
=
\frac{e^{-\xi_s}\xi_s^{b-1}}{(b-1)!},
\qquad b\geq1,
```

and

```math
\mathbb{E}[B\mid s]=1+\xi_s.
```

The smoothed estimate is

```math
\hat\xi_s
=
\frac{e_s+\eta}{n_s+\eta}.
```

## 7. Likelihood Construction

### 7.1. Nonlatent Temporal Likelihood

For an observed arrival history, the temporal log-likelihood is

```math
\ell_T(\theta)
=
\sum_{i=1}^{n}
\log\lambda_{s_i}(t_i\mid\mathcal{H}_{t_i^{-}})
-
\sum_{s=1}^{S}
\int_a^b
P_s(t)\lambda_s(t\mid\mathcal{H}_{t^{-}})\thinspace dt.
```

The first term rewards intensity assigned to observed arrivals.

The second term penalizes integrated intensity across the observation exposure, including exposed periods containing no arrivals.

The integrated intensity is also referred to as the compensator.

### 7.2. Independent Mark Likelihood

For dimension-dependent marks without latent modulation,

```math
\ell_M
=
\sum_{i=1}^{n}
\sum_{r=1}^{B_i}
\sum_{j=1}^{J}
\log p_{j,s_i}(m_{irj}).
```

Every occurrence contributes its mark likelihood, including nonrepresentative members of a batch.

### 7.3. Batch Likelihood

```math
\ell_B
=
\sum_{i=1}^{n}
\log g_{s_i}(B_i).
```

### 7.4. Latent-State Likelihood

For models containing latent states, the likelihood must marginalize over the unobserved state trajectory.

Define the total baseline hazard associated with state $k$:

```math
h_k(t)
=
\sum_{s=1}^{S}
P_s(t)c_k\nu_s(t).
```

The state-dependent survival generator is

```math
K(t)
=
Q-\mathrm{diag}(h_1(t),\ldots,h_K(t)).
```

Let $\mathbf{v}(t)$ denote an unnormalized forward probability vector.

Between arrival boundaries,

```math
\frac{d\mathbf{v}(t)}{dt}
=
\mathbf{v}(t)K(t).
```

For constant hazards over an interval of duration $\Delta$,

```math
\mathbf{v}(t+\Delta)
=
\mathbf{v}(t)e^{K\Delta}.
```

State-independent excitation survival contributes a common scalar factor:

```math
\exp\left(
-\int_t^{t+\Delta}
\sum_s P_s(u)H_s(u)\thinspace du
\right).
```

At an arrival associated with dimension $s_i$, the state-dependent emission is

```math
w_{i,k}
=
\left(c_k\nu_{s_i}(t_i)+H_{s_i}(t_i)\right)
\prod_{r=1}^{B_i}
\prod_{j=1}^{J}
p_{j,s_i,k}(m_{irj}).
```

The forward vector is updated through element-wise multiplication:

```math
\mathbf{v}(t_i)
=
\mathbf{v}(t_i^{-})\odot\mathbf{w}_i.
```

Simultaneous arrivals and mark emissions are combined before normalizing the state probabilities.

The filtered probabilities are

```math
\mathbf{p}(t_i)
=
\frac{\mathbf{v}(t_i)}
{\mathbf{v}(t_i)\mathbf{1}}.
```

The marginal likelihood is accumulated from the normalization constants and survival contributions.

The latent temporal likelihood is calculated separately by marginalizing over marks. The in-sample mark contribution is the difference between the joint temporal-mark likelihood and the temporal-only likelihood.

## 8. Statistical Estimation

Model parameters are estimated by minimizing a penalized negative log-likelihood:

```math
\hat\theta
=
\arg\min_{\theta\in\Theta}
\left[
-\ell(\theta)+R(\theta)
\right].
```

The regularization function may contain calendar, temporal trend, structural-change and latent mark penalties.

The feasible parameter space imposes nonnegative baseline and excitation rates, positive decay and transition rates, normalized categorical probabilities and subcritical excitation.

Independent categorical and batch-size distributions can be estimated separately from temporal parameters. State-dependent mark distributions are estimated jointly with latent-state parameters.

### 8.1. Profile Likelihood

For a deterministic baseline model, define

```math
I_s(\boldsymbol\beta)
=
\int_a^b
P_s(t)\exp(f(t;\boldsymbol\beta))\thinspace dt,
```

where $f$ contains the deterministic log-intensity mechanisms.

Conditional on $\boldsymbol\beta$, the reference rate estimate is

```math
\hat\mu_s(\boldsymbol\beta)
=
\frac{n_s}{I_s(\boldsymbol\beta)}.
```

Substituting this expression into the likelihood removes the reference rates from the numerical optimization problem.

The profiled temporal log-likelihood, up to constants independent of $\boldsymbol\beta$, is

```math
\ell_{\mathrm{profile}}(\boldsymbol\beta)
=
\sum_{i=1}^{n}f(t_i;\boldsymbol\beta)
-
\sum_{s:n_s>0}
n_s\log I_s(\boldsymbol\beta).
```

### 8.2. Parameter Identifiability

Several mechanisms may explain similar observed patterns.

Calendar periodicity, temporal trends, historical excitation and persistent latent regimes can all introduce clustering or temporal variation.

A more flexible model does not necessarily provide a more reliable explanation of the underlying phenomenon.

Regularization, constrained parameterizations, parsimonious model specifications and chronological validation are therefore important, particularly for sparse observation histories.

## 9. Model Evaluation and Selection

### 9.1. Joint Likelihood

The total unpenalized log-likelihood is

```math
\ell
=
\ell_T+\ell_M+\ell_B.
```

Likelihood components permit separate examination of temporal dynamics, categorical mark predictions and batch-size predictions.

### 9.2. Information Criteria

```math
\mathrm{AIC}=2p-2\ell.
```

```math
\mathrm{BIC}=p\log(n)-2\ell.
```

The current implementation uses the number of arrivals $n$ as the BIC sample-size convention.

The parameter count $p$ includes active reference rates, identifiable deterministic effects, excitation amplitudes and decay, latent-state transition and intensity parameters, and categorical and batch distribution parameters.

For $S_a$ active dimensions and $K$ latent states, representative parameter contributions include:

| Mechanism | Nominal parameter count |
|---|---:|
| Reference rates | $S_a$ |
| Self-excitation | $S_a+1$ |
| Cross-excitation | $S_a^2+1$ |
| Markov transition rates | $K(K-1)$ |
| Latent baseline modulation | $K-1$ |
| Independent categorical mark with $M$ categories | $S_a(M-1)$ |
| State-dependent categorical mark | $S_aK(M-1)$ |
| Empirical batch distribution with $B$ categories | $S_a(B-1)$ |
| Parametric batch distribution | $S_a$ |

Calendar components contribute their category counts less one redundant offset per component.

These are nominal parameter counts rather than effective degrees of freedom adjusted for regularization.

Standard AIC and BIC interpretations should be treated cautiously for heavily regularized, weakly identified and latent-state models. Their conventional asymptotic assumptions may not hold.

### 9.3. Chronological Validation

Let $\mathcal{D}_1$ denote the training history and $\mathcal{D}_2$ a subsequent observation period.

Predictive evaluation uses fixed fitted parameters:

```math
\ell_{\mathrm{OOS}}
=
\log p_{\hat\theta}(\mathcal{D}_2\mid\mathcal{D}_1).
```

Equivalently,

```math
\ell_{\mathrm{OOS}}
=
\ell_{\hat\theta}(\mathcal{D}_1\cup\mathcal{D}_2)
-
\ell_{\hat\theta}(\mathcal{D}_1).
```

Historical excitation and latent-state information are preserved across the partition.

For latent mark models, predictive temporal likelihood conditions on the observed training marks while marginalizing over held-out marks. The remaining likelihood contribution measures the predictive information supplied by those held-out marks.

Zero-probability held-out categories or batch sizes may produce negative-infinite log-likelihoods.

### 9.4. Model Selection Considerations

Information criteria assess goodness of fit relative to nominal complexity. Out-of-sample likelihood assesses predictive performance on subsequent observations.

Temporal likelihood is especially useful when the investigation concerns arrival dynamics rather than mark and batch distributions.

No individual criterion establishes the physical or causal validity of a stochastic mechanism.

## 10. Probabilistic Forecasting

Let $\mathcal{H}_a$ denote the available observation history at the forecast origin.

### 10.1. Count Distribution

The occurrence count probability mass function over a forecast interval is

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

### 10.2. Waiting-Time Distribution

Let $T_1$ denote the next arrival timestamp within the forecast process.

```math
F(t)=\Pr(T_1<t\mid\mathcal{H}_a).
```

The corresponding survival function is

```math
S(t)=1-F(t).
```

### 10.3. Expected Arrival and Occurrence Intensities

The forecasted arrival intensity marginalizes over future stochastic histories:

```math
\bar\lambda_s^{\mathrm{arr}}(t)
=
\mathbb{E}[
\lambda_s(t\mid\mathcal{H}_{t^{-}},Z_{t^{-}})
\mid\mathcal{H}_a
].
```

The expected occurrence intensity is

```math
\bar\lambda_s^{\mathrm{occ}}(t)
=
b_s\bar\lambda_s^{\mathrm{arr}}(t).
```

Expected occurrence counts follow from

```math
\mathbb{E}[N(b)-N(a)\mid\mathcal{H}_a]
=
\sum_s\int_a^b
\bar\lambda_s^{\mathrm{occ}}(t)\thinspace dt.
```

### 10.4. Expected Excitation Dynamics

Let

```math
\mathbf{p}(t)=\mathbf{p}(a)e^{Q(t-a)}
```

denote the future latent-state probabilities.

The expected baseline vector is

```math
\bar{\boldsymbol\nu}(t)
=
\boldsymbol\nu(t)
\left(\sum_k p_k(t)c_k\right).
```

With $\bar{\mathbf{H}}(t)$ denoting expected excitation,

```math
\frac{d\bar{\mathbf{H}}(t)}{dt}
=
-\beta\bar{\mathbf{H}}(t)
+
A\mathrm{diag}(\mathbf{b})
\left(
\bar{\boldsymbol\nu}(t)+\bar{\mathbf{H}}(t)
\right).
```

The expected arrival intensity is then

```math
\bar{\boldsymbol\lambda}^{\mathrm{arr}}(t)
=
\bar{\boldsymbol\nu}(t)+\bar{\mathbf{H}}(t).
```

This system allows expected intensities to be calculated without relying on simulated arrival counts.

### 10.5. Predictive Mark Distributions

Let $S_1$ and $Z_1$ denote the dimension and latent state associated with the first future arrival.

The joint predictive dimension-mark distribution for mark variable $j$ is

```math
q_j(s,m)
=
\sum_k
\Pr(S_1=s,Z_1=k\mid T_1<b,\mathcal{H}_a)
p_{j,s,k}(m).
```

The distribution is conditional on at least one arrival within the forecast horizon.

### 10.6. Monte Carlo Estimation

Given $R$ simulated future trajectories with occurrence counts $N^{(r)}$,

```math
\hat p(n)
=
\frac1R
\sum_{r=1}^{R}
\mathbf{1}_{\lbrace N^{(r)}=n\rbrace }.
```

The approximate Monte Carlo standard error for an estimated probability is

```math
\mathrm{SE}(\hat p)
\approx
\sqrt{\frac{\hat p(1-\hat p)}{R}}.
```

Simulation estimates uncertainty in future stochastic realizations conditional on the fitted parameters. It does not currently incorporate uncertainty in the parameter estimates themselves.

## 11. Model Relationships

Classical process families are obtained by disabling particular mechanisms:

| Configuration | Resulting process |
|---|---|
| Constant baseline | Homogeneous Poisson |
| Deterministic time-varying baseline | Nonhomogeneous Poisson |
| Baseline with historical excitation | Hawkes |
| Baseline with latent intensity modulation | Markov-modulated Poisson |
| Baseline with excitation and latent modulation | Markov-modulated Hawkes |
| Any of the above with batch arrivals | Corresponding compound arrival process |

Marks, exposure restrictions, calendar effects, temporal trends and structural changes extend these configurations without requiring separate model implementations.

See [Computational Implementation](implementation.md) for the
algorithms, computational abstractions and architectural design
derived from these mathematical formulations.