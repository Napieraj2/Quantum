# Script analysis

## Index

1. [`alarm_statistics.py`](#alarm-statistics)
2. [`bb84_calibration.py`](#bb84-calibration)
3. [`bb84.py`](#bb84-detector-study)
4. [`qft_alarm.py`](#qft-alarm-response)
5. [`qft_calibration.py`](#qft-finite-calibration)
6. [`qft_decoder.py`](#known-word-qft-decoder)
7. [`qft_exchange.py`](#qft-exchange-simulation)
8. [`qft_study.py`](#focused-qft-study)
9. [`qft_sweep_grid.py`](#qft-sweep-grid)
10. [`qft_sweep_scoring.py`](#qft-sweep-scoring)
11. [`qft_sweep.py`](#resumable-qft-sweep)

[Project-wide definition comparison](#project-wide-definition-comparison)

## Review process

1. **Inventory the selected script.** Read the whole file and list its dependencies, functions, classes, and entry points. Trace imports and callers to establish its role in the project.
2. **Check dependency overlap.** Compare project helpers with equivalent routines in sibling modules, the standard library, and installed third-party modules already declared by the project. Identify exact duplication and where a helper adds project-specific behavior. Check caller contracts, edge cases, and seeded behavior before recommending reuse or removal.
3. **Trace the data flow.** Follow each function from its inputs through its return value or saved artifact. Explain what the outputs measure and give the denominator for each reported rate.
4. **Locate every setting.** Record defaults and where they come from, including notebook cells, presets, module constants, or command-line options. Distinguish inputs used to generate data from assumptions used to score them. For random steps, record the seed and which inputs the comparisons share.
5. **Write the equations.** Define the symbols and units, number the equations, and include boundary cases that change the result. Cite borrowed methods and link to the code that implements them. Refer to equations already covered in this guide when a script reuses them.
6. **Verify one example.** Check a representative output against the saved data or an in-memory run. Use temporary output for verification when the script normally writes a tracked file. Record what reproduced and the limits of the comparison.
7. **Review simplification opportunities.** Identify specific redundant operations and why they are redundant. Check output values, shapes, row order, and seeded behavior before treating a change as equivalent.
8. **Update the index.** Add the script's entry below with the same headings for functions, equations, configuration, and simplification. Link the source, callers, and result artifacts.

## Project-wide definition comparison

The audit started with 127 function, class, and method definitions in 11 `quantum_study` files and compared them against the 297 definitions in 28 project Python files, including validation and future work. The three notebooks contained no function or class definitions. The comparison used a syntax-tree inventory to find exact matches and identify similar bodies, then checked caller contracts, numeric edge cases, and validation independence.

The QFT tests had an exact copy of the integer-to-bit table generator. They now call the exchange's `_bits()` directly, with an explicit check of most-significant-bit ordering. [Shared bit generator](qft_exchange.py#L43) · [Bit-order check](../validation/test_qft_study.py#L423)

### Definitions with shared implementations

- BB84 and the QFT plot use the same Wilson interval calculation. The QFT plot still encloses the observed rate at the endpoints. [Wilson interval](alarm_statistics.py#L61)
- BB84 and QFT use the same Jeffreys point estimate and Bernoulli interval routines. The calibration studies keep their separate sample draws, rate scenarios, and metadata. [Point estimate](alarm_statistics.py#L12) · [Confidence bounds](alarm_statistics.py#L73)
- BB84 and QFT round schedule percentages with the same function. QFT clips and deduplicates positions, while BB84 keeps the requested positions for sampling. [Percentage rounding](alarm_statistics.py#L7)
- BB84, QFT, and the channel-drift demonstration use the same exact-tie alarm test. Each caller decides when to evaluate it, which tie draw to use, and whether to reset. [Alarm test](alarm_statistics.py#L55)
- BB84 and QFT compute the same check-error weights. BB84 uses exact endpoint rates when grouping checks. QFT applies a numerical tolerance when scoring individual checks. [Weight calculation](alarm_statistics.py#L18)
- The QFT sweep and the two analyses of the confirmation settings share the physical path generator and batch seeds. The sweep and declaration-threshold analysis also share cohort assembly. The conditional-information analysis retains the full posterior for scoring at Bob's stopping point. [Paired paths](qft_sweep.py#L51) · [Batch seeds](qft_sweep.py#L86) · [Threshold analysis](../validation/qft_confidence_sensitivity.py#L176) · [Conditional information](../validation/qft_conditional_information.py#L43)

### Reviewed definitions with distinct behavior

| Overlap | Reason to keep separate |
| --- | --- |
| BB84 intercept–resend rates and sampling in the main model and independent validation | Both use the independent-flip probability. The reference validates inputs and simulates individual preparations and basis choices. The main study uses multinomial and binomial draws for already-sifted checks. Reuse at this boundary would reduce the independence of the validation. [Main BB84 sampler](bb84.py#L111) · [Independent simulation](../validation/independent_bb84_validation.py#L76) · [Independent rates](../validation/independent_bb84_validation.py#L228) |
| BB84 normal approximation and cutoff selection in the main and independent studies | The main study fits an empirical cutoff with randomized ties and includes variation in prepared-state composition. The reference enumerates states with fixed counts and offers a strict weighted-distribution cutoff. Their reported tail probabilities use those different assumptions. [Empirical cutoff](alarm_statistics.py#L40) · [Main BB84 moments](bb84.py#L155) · [Exact cutoff and tail approximation](../validation/independent_bb84_validation.py#L283) |
| Cumulative evidence for the focused QFT study and the sweep | The focused study converts pooled counts into rates and sums its other scores directly. The sweep separately tracks finite evidence and impossible events for reset windows. Previous tie checks showed that changing between rates and counts can affect exact replay. [Focused statistics](qft_study.py#L55) · [Sweep prefixes](qft_sweep_scoring.py#L164) |
| QFT study and sweep outcome summaries | Both classify the first event and use shared transmission-cost logic. The focused study returns rates and posterior curves. The sweep returns counts, accounts for resets, and can omit acceptance for partial check budgets. [Focused outcomes](qft_study.py#L74) · [Sweep masks](qft_sweep_scoring.py#L312) |
| QFT sweep and finite-calibration path configuration | Both call the same simulator and scorer adapter. Finite calibration draws one ideal-readout path bank with several assumed-rate cases and uses a separate seed layout for those cases. [Sweep paths](qft_sweep.py#L71) · [Finite-calibration paths](qft_calibration.py#L92) |
| Seed derivation in the QFT sweep and information bootstrap | Both hash purpose or case identifiers. The sweep uses four little-endian words as seed-sequence inputs, while the bootstrap uses one little-endian integer. A shared utility would need to preserve both stream derivations. [Sweep seed](qft_sweep.py#L46) · [Bootstrap seed](../validation/qft_conditional_information.py#L76) |
| QFT phase factors and decoder circuits | The decoder uses modular gate angles in reversed wire order. The exchange evaluates complex phase factors directly. Substituting the gate-angle calculation changes some floating-point values in the simulated phase table. [Exchange phases](qft_exchange.py#L48) · [Decoder circuits](qft_decoder.py#L16) |
| Pauli-channel composition in the exchange and drift demonstration | The exchange applies a coherence map to complex arrays. The drift demonstration composes rates for a changing channel before calling the shared null decoder. Only the expression for the attenuation coefficient repeats. [Exchange coherence](qft_exchange.py#L157) · [Drift channel composition](../future_work/qft_channel_drift.py#L59) |

## Alarm statistics

[`alarm_statistics.py`](alarm_statistics.py) supplies the shared statistics for QFT and BB84 alarm calibration. Callers use it to put scores on a common scale, fit alarm cutoffs, and calculate confidence bounds for measured rates. NumPy handles arrays and order statistics. SciPy supplies `betainc` and `betaincinv` for the confidence bounds.

### Functions and outputs

| Function | What it does | Output |
| --- | --- | --- |
| [`round_percentage_looks(horizon, fractions)`](alarm_statistics.py#L7) | Rounds each requested fractional position up to the next whole count, as in Equation (44) before clipping and deduplication. | Integer decision positions in the supplied order. |
| [`jeffreys_rate(errors, trials)`](alarm_statistics.py#L12) | Applies the smoothed point estimate in Equation (6). | A scoring rate for each error count. |
| [`check_error_weights(rates, out=None, where=True)`](alarm_statistics.py#L18) | Computes the weight in Equation (8) at the rates selected by the caller. | Weights for check scores and their normal moments. |
| [`standardize(values, centers, scales)`](alarm_statistics.py#L24) | Measures the distance from the noise baseline in standard deviations. The center and scale can vary by detector and decision point. | A standardized score for each input value. |
| [`randomized_cutoff(samples, target)`](alarm_statistics.py#L40) | Chooses a cutoff on noise-only fitting scores and calculates the alarm probability at an exact tie. It fits each column independently along the trial axis. | The cutoff and tie probability for each detector or input column. The caller uses them to raise alarms. |
| [`exceeds_cutoff(scores, cutoff, tie_draws, tie_probability)`](alarm_statistics.py#L55) | Applies the strict cutoff and alarms on a tied score when its draw is below the tie probability. | Boolean alarm decision for each score. |
| [`wilson_interval(events, trials)`](alarm_statistics.py#L61) | Calculates the fixed 95% binomial score interval in Equation (13). | Lower and upper confidence endpoints. |
| [`bernoulli_interval(errors, trials, tail_probability=0.025)`](alarm_statistics.py#L73) | Bounds the mean event probability from a count and trial total. The events can be check errors, alarms, or recoveries. | The lower and upper confidence endpoints for each count. |
| [`lower(counts)`](alarm_statistics.py#L83) | Internal helper that evaluates the one-sided bound. The outer function calls it on the event count and its complement. | The lower endpoint for each supplied count. |

### Equations

Let $x$ be the raw score, $\mu$ the noise-only center, and $\sigma$ the noise-only standard deviation. The function accepts finite centers, finite nonnegative scales, and scores that may include infinities.

$$
z(x;\mu,\sigma)=
\begin{cases}
(x-\mu)/\sigma & \sigma>0,\\
0 & \sigma=0,\ x=\mu,\\
+\infty & \sigma=0,\ x>\mu,\\
-\infty & \sigma=0,\ x<\mu.
\end{cases}
\tag{1}
$$

For scheduled checks, the callers fit to the highest standardized score per noise-only session, $S_i=\max_\ell z(x_{i\ell};\mu_\ell,\sigma_\ell)$, where $\ell$ indexes decisions. For a single BB84 decision the fitting sample uses raw final scores. Given $m$ fitting scores and a target $\alpha\in(0,1)$, the cutoff is the following order statistic.

$$
c=S_{(\lceil(1-\alpha)m\rceil)},
\qquad S_{(1)}\le\cdots\le S_{(m)}.
\tag{2}
$$

Let $p_{>}$ and $p_{=}$ be the fractions of fitting scores above and exactly equal to $c$. The tie probability is

$$
r=\operatorname{clip}_{[0,1]}\!\left(\frac{\alpha-p_{>}}{p_{=}}\right).
\tag{3}
$$

The caller alarms above $c$ or at $c$ when a uniform draw falls below $r$. For example, with 2% of the fitting scores above $c$ and 8% equal to it, a 37.5% chance of alarming on a tie gives a 5% fitting rate in expectation. Held-out noise trials measure the achieved rate. [QFT fitting](qft_sweep_scoring.py#L193) · [BB84 fitting](bb84.py#L303)

For the confidence bounds, let $K=\sum_{i=1}^n B_i$ count events across independent Bernoulli trials with probabilities $p_i$. The interval targets $\bar p=n^{-1}\sum_i p_i$. For observed count $k>0$, define $\tau_k=I_{(k-1)/n}(k,n-k+1)$, where $I_x(a,b)$ is the regularized incomplete beta function. Let $\delta$ be the error probability allowed for each endpoint.

$$
L_n(k;\delta)=
\begin{cases}
0 & k=0,\\[2pt]
I^{-1}_{\delta}(k,n-k+1) & k>0,\ \delta\le\tau_k,\\[3pt]
\dfrac{k}{n}-\dfrac{1-\delta}{n(1-\tau_k)} & k>0,\ \delta>\tau_k.
\end{cases}
\tag{4}
$$

Here $I^{-1}_{\delta}(a,b)$ is the value of $x$ for which $I_x(a,b)=\delta$. The two-sided interval is

$$
\bigl[L_n(k;\delta),\ 1-L_n(n-k;\delta)\bigr],
\qquad \Pr\!\left(L_n(K;\delta)\le\bar p\le 1-L_n(n-K;\delta)\right)\ge 1-2\delta.
\tag{5}
$$

The trials may have unequal event probabilities. For example, 50 events in 1,000 trials gives an observed rate of 5% and a default 95% interval of about 3.73% to 6.54%. [Derivation, Appendix IV, Equation (60)](https://arxiv.org/pdf/2410.04095)

### Configuration in this project

| Setting | Where it comes from |
| --- | --- |
| Centers and scales | QFT estimates them from noise-only fitting paths by check count. Scheduled BB84 uses noise-only moments based on the fitted error rates. [QFT](qft_sweep_scoring.py#L178) · [BB84](bb84.py#L266) |
| Alarm target $\alpha$ | Both study notebooks normally use 0.05. The QFT sweep also accepts `--target-false-alarm`. With multiple decisions the target is the chance of any alarm in one noise-only session. [QFT notebook](../QFT_Repeated_Secret.ipynb) · [BB84 notebook](../BB84.ipynb) · [Sweep option](qft_sweep.py#L363) |
| Interval tail $\delta$ | The helper accepts $0<\delta\le 0.25$ and defaults to 0.025 for an individual 95% interval. QFT calibration uses 0.0125 per tail for two rates. BB84 calibration uses 0.00625 for four rates. The report audit uses $0.05/(2d)$ per tail for a family of $d$ intervals. [QFT calibration](qft_calibration.py#L25) · [BB84 calibration](bb84_calibration.py#L32) · [Report audit](../validation/qft_sweep_uncertainty.py#L60) |

## BB84 calibration

[`bb84_calibration.py`](bb84_calibration.py) asks how finite estimates of the four BB84 state error rates affect the detectors. It scores a common set of simulated trials using the true rates, rates estimated from finite samples, and the corners of a joint confidence region. Each score model fits its own alarm cutoff on the same independent noise-only sample. NumPy handles sampling and arrays, pandas builds the results table, `itertools.product` enumerates corner choices, and `pathlib.Path` locates the CSV. The script reuses sampling and scoring from [`bb84.py`](bb84.py) and rate estimation, percentage rounding, and alarm calibration from [Alarm statistics](#alarm-statistics).

### Functions and outputs

| Function or entry point | What it does | Output |
| --- | --- | --- |
| [`_rate_models(rng, true_rates, config)`](bb84_calibration.py#L32) | Yields the known rates first. For each calibration size and fit, it samples four error counts, computes smoothed estimates and confidence endpoints, and yields each combination of endpoints. | Each case contains the model label, observations per state, fit number, four observed counts, and four rates Bob uses for scoring. `L` and `H` denote lower and upper endpoints in the order $Z0,Z1,X+,X-$. |
| [`run()`](bb84_calibration.py#L48) | Loads the reference setting, generates independent calibration, cutoff, and evaluation samples, and replays pooled QBER, $U_2$, and $U_4$ under each rate model. | A `DataFrame` with one row per rate model, schedule, scenario, and detector. Each row gives the physical rates, scoring rates, fitted cutoff and tie probability, number of alarms, and trial total. |
| [`python -m quantum_study.bb84_calibration`](bb84_calibration.py#L108) | Runs the study from the repository root and saves the results to the module's `OUTPUT` path. | The saved [calibration CSV](../validation/results/bb84_finite_calibration.csv). Calling `run()` directly returns the table in memory. |

### Equations

**Estimate the noise rates.** The physical rates are $q=(q_Z,q_Z,q_X,q_X)$. For each prepared state $s$, a calibration sample of size $m$ produces an error count $C_s$. Bob's smoothed estimate and the per-tail probability for the joint confidence region are

$$
C_s\sim\operatorname{Binomial}(m,q_s),
\qquad \widehat q_s=\frac{C_s+1/2}{m+1},
\qquad \delta=\frac{1-0.95}{2\cdot4}=0.00625.
\tag{6}
$$

Equation (5) gives each interval $[L_s,H_s]$. Allocating the error across eight endpoints gives at least 95% joint coverage for the four rates in one fit. The script tests the known vector $q$, the estimate $\widehat q$ from each fit, and the $2^4=16$ endpoint combinations of $\prod_s[L_s,H_s]$. [Calibration cases](bb84_calibration.py#L32) · [Physical reference rates, §4](https://arxiv.org/abs/0901.0960)

**Generate the simulated checks.** For interception fraction $f$ and Eve's probability $r$ of measuring in Z, the attack contributes a flip probability of $a_Z=f(1-r)/2$ in the Z basis and $a_X=fr/2$ in the X basis. The simulator combines the attack and background as independent flips. For each interval between decisions, with $h$ new retained checks, it draws state counts $N_s$ and mismatch counts $E_s$.

$$
\begin{aligned}
p_s(f,r)&=q_s+(1-2q_s)a_{b(s)},\\
(N_s)_{s=1}^{4}&\sim\operatorname{Multinomial}(h;1/4,1/4,1/4,1/4),\\
E_s\mid N_s&\sim\operatorname{Binomial}(N_s,p_s(f,r)).
\end{aligned}
\tag{7}
$$

Here $b(s)$ is the basis of state $s$. The simulator draws the binomial counts independently given the state totals, adds counts across intervals, and always uses the physical $q_s$ in Equation (7). Each scoring model then processes the same checks. [Error and sampling model](bb84.py#L111) · [Accumulation](bb84.py#L247)

**Score the checks.** At a decision with $n$ retained checks, let $E_g$ and $N_g$ be the cumulative errors and checks in group $g$, and let $u_g$ be its assumed noise rate. The weighted rules use $w(u)=(1-2u)/[u(1-u)]$ for $0<u<1$.

$$
T_{\mathrm{pool}}=\frac{\sum_g E_g}{n},
\qquad
T_{U_k}=\sum_{g=1}^{k} w(u_g)(E_g-N_gu_g),\quad k\in\{2,4\}.
\tag{8}
$$

$U_2$ groups by basis and averages the two assumed state rates within each basis. $U_4$ groups by prepared state. With an assumed rate of zero or one, a group contributes zero for its expected outcome and $+\infty$ for an impossible one. Pooled QBER uses a plain mismatch fraction. [Detector scores](bb84.py#L125)

**Fit and apply Bob's alarm rule.** The final schedule uses the raw score at 100 checks. For scheduled decisions, let $\pi_g=1/k$ be the probability of group $g$ under uniform state sampling and let $\bar u$ be the mean of the four assumed state rates. The noise-only values supplied to Equation (1) are

$$
\begin{aligned}
\mu_{\mathrm{pool}}&=\bar u,&\quad \sigma_{\mathrm{pool}}^2&=\bar u(1-\bar u)/n,\\
\mu_{U_k}&=0,&\quad \sigma_{U_k}^2&=n\sum_{g:\,0<u_g<1}\pi_g w(u_g)^2u_g(1-u_g).
\end{aligned}
\tag{9}
$$

Across the three scheduled decisions, the rule uses the maximum standardized score. The script applies Equations (2) and (3) separately for each scoring model, detector, and schedule. Let $S_i$ be the raw final score or the scheduled maximum for evaluation session $i$, $c$ its fitted cutoff, $r_{\mathrm{tie}}$ the tie probability, and $U_i$ its uniform tie draw. The rate measured on $R$ held-out sessions is

$$
\widehat P(\mathrm{alarm})=\frac{1}{R}\sum_{i=1}^{R}
\mathbf{1}\{S_i>c\ \text{or}\ (S_i=c\ \text{and}\ U_i<r_{\mathrm{tie}})\}.
\tag{10}
$$

That is the false-alarm rate at $f=0$ and detection power on intercepted trials. The rate models share evaluation paths and tie draws. The corner results measure sensitivity at those tested vectors. The 95% coverage applies to the rate region from Equation (6). [Noise-only moments](bb84.py#L155) · [Fitting and evaluation](bb84_calibration.py#L63)

### Configuration in this project

| Setting | Current value and source |
| --- | --- |
| Physical profile | `Erven reference` from `bb84_config("broad")`, with $q_Z=0.002$ and $q_X=0.038$. |
| Noise and interception | A noise-only scenario with $f=0$, plus $f=0.025$ at Eve's $r=0.1,0.5,0.9$. The interception fraction is set in this script, and the basis probabilities come from the preset. |
| Rate calibration | 1,000 or 10,000 observations per state, with four independent fits per size from the preset. The module sets joint confidence to 0.95. |
| Retained checks | The largest preset budget gives 100 checks. It compares one decision at 100 with decisions at 25, 50, and 100. |
| Cutoff fit and evaluation | `TRIALS = 10_000` gives 10,000 noise-only sessions for cutoff fitting and 10,000 evaluation sessions per scenario. The preset supplies the 5% target for any noise-only alarm. |
| Reproducibility | `SEED = 20261202` spawns separate random streams for rate estimation, cutoff fitting, and evaluation. |

[Study settings](bb84_calibration.py#L26) · [Broad preset](bb84.py#L90)

### Saved result example

The CSV has 3,288 rows from 137 rate cases, two schedules, four scenarios, and three detectors. For scheduled $U_4$ at $f=0.025$ and $r=0.1$, the known-rate case detected 3,124 of 10,000 attacked sessions (31.24%). The first 1,000-observation fit recorded state error counts `(3, 1, 45, 35)` and detected 2,975 (29.75%) with the smoothed rates. Their held-out false-alarm rates were 5.14% and 5.18%, respectively. Across the tested corners, detection ranged from 20.59% to 32.57% at 1,000 observations per state and from 29.26% to 32.49% at 10,000. The in-memory run reproduced the archived CSV byte for byte with the same formatting. [Saved results](../validation/results/bb84_finite_calibration.csv)

## BB84 detector study

[`bb84.py`](bb84.py) compares how often three BB84 scores alarm on noise-only checks and on checks disturbed by partial intercept–resend. It samples already-sifted checks, so the budgets count basis-matched checks. The study measures false alarms, detection power, sensitivity to fitted noise rates, and the average number of checks used before an alarm or the cap. [BB84 notebook](../BB84.ipynb) · [Original proposal, §2](../report/QFT_QKD_With_Multiple_Eves.pdf)

The module uses `dataclasses.dataclass` for configuration, `itertools.product` for the attack settings, NumPy for random sampling and arrays, pandas for tables, Matplotlib's `pyplot` and `PercentFormatter` for figures, and SciPy's `stats.norm` for normal tails. It reuses weights, rate estimates, schedule rounding, intervals, and alarm decisions from [Alarm statistics](#alarm-statistics). The notebook calls the runners and plotter. The finite-calibration study also reuses the sampling, scoring, and alarm helpers. The module has no command-line entry point. [Imports](bb84.py#L7) · [Calibration caller](bb84_calibration.py) · [Stopping-cost exporter](../validation/export_bb84_stopping_costs.py)

### Functions and outputs

| Function or class | What it does | Output |
| --- | --- | --- |
| [`_noise_profiles()`](bb84.py#L37) | Builds no-noise, reference, and synthetic noise profiles. | Ten distinct `(label, q_z, q_x)` tuples. |
| [`BB84Config`](bb84.py#L58) | Groups the sweep settings, trial counts, budgets, alarm target, and seeds. | Frozen configuration. |
| [`bb84_config(preset)`](bb84.py#L76) | Loads the quick or broad preset. | `BB84Config`. |
| [`_attacked_rates(...)`](bb84.py#L111) | Combines physical background errors and interception-induced errors. | Four state mismatch probabilities in the order $Z0,Z1,X+,X-$. |
| [`sample_checks(...)`](bb84.py#L116) | Draws retained check counts and then mismatch counts within each state. | Two arrays with shape trials × four states. |
| [`_conditioned_score(...)`](bb84.py#L127) | Weights each group's observed minus expected mismatch count. | One score per trial. A mismatch count outside the fitted noise model's support yields $+\infty$. |
| [`detector_scores(...)`](bb84.py#L139) | Evaluates pooled QBER, basis $U_2$, and state $U_4$ on common data. Reuses $U_2$ for $U_4$ when the two fitted state rates match within each basis. | Array of trials × three detector scores. |
| [`_normal_moments(...)`](bb84.py#L155) | Computes score means and standard deviations for a specified generating model and fitted scoring rates. | Two vectors with one value per detector. |
| [`_normal_alarm(...)`](bb84.py#L183) | Approximates the chance of exceeding the fitted final cutoff. | One normal-tail approximation per detector, with a continuity and tie correction for pooled QBER. |
| [`_fits(...)`](bb84.py#L205) | Adds the known-rate control and draws independent finite fits. | `(observations_per_state, fit_number, scoring_rates)` for each fit. |
| [`_scenarios(...)`](bb84.py#L215) | Prepares the noise-only control and the interception fraction × Eve basis probability combinations. | `(intercept_fraction, eve_p_z, is_attack)` for each case. |
| [`run_terminal(config)`](bb84.py#L222) | Runs one final decision at each budget. | Results table with `alarm_rate`, `cutoff`, four scoring rates, and `normal_approximation`. |
| [`summarize_calibration(results)`](bb84.py#L228) | Groups final-only rows from finite fits by experimental setting and detector. | Mean, minimum, maximum, and sample standard deviation of alarm rates across fits, plus mean normal approximation. |
| [`_sample_looks(...)`](bb84.py#L247) | Samples increments between decisions and sums them through each decision. | Two arrays, each with shape trials × decisions × four states. |
| [`_scores_at_looks(...)`](bb84.py#L259) | Applies the three scores to the cumulative counts at each decision. | Array of trials × decisions × three detectors. |
| [`_null_standardization(...)`](bb84.py#L266) | Uses the fitted-rate noise model to put scores at different decisions on a comparable scale. | Assumed null means and standard deviations for each decision and detector. |
| [`_alarm_outcomes(...)`](bb84.py#L276) | Applies strict and randomized tie decisions and finds the earliest alarm or cap. | Alarm indicators and stopping counts, both shaped trials × detectors. |
| [`_run(config, cumulative)`](bb84.py#L284) | Generates independent sample banks, fits rules on noise-only cutoff trials, and evaluates each rule on held-out trials. | One row per profile, budget, fit, scenario, and detector. |
| [`run_cumulative(config)`](bb84.py#L388) | Runs decisions at the specified fractions of each budget. Fits one cutoff per rule to the greatest standardized score across decisions. | Results table with `any_alarm_rate`, `maximum_cutoff`, and `look_counts`. |
| [`_selected(...)`](bb84.py#L394) | Selects one profile, calibration size, fit, and available Eve basis probability. Recognizes the earlier name `2% mean, higher X` for `Erven reference`. | Rows for the selected profile and fit, including the common noise-only control. |
| [`plot_alarm_curves(...)`](bb84.py#L410) | Plots the chosen attack curves with Wilson bands, a held-out noise point at $f=0$, and a target line. Adds dashed normal curves for final-only decisions. | Figure and held-out false-alarm table by budget and detector. |

Both runners report the physical rates, fitted cutoff's tie probability, alarm count, trial denominator, Wilson bounds, and stopping costs. Detection power is the fraction of attacked trials with an alarm. False-alarm rate uses the same fraction on held-out noise-only trials. The notebook uses `summarize_calibration` on final-only results because the scheduled table has a different rate column and no normal approximation. [Result columns](bb84.py#L342) · [Notebook calls](../BB84.ipynb)

### Equations

**Core model.** Equations (6)–(8) give the smoothed fits, sifted checks, and detector scores. Only the rate fit from Equation (6) applies here. The separate calibration script also computes confidence-region corners. In Equation (7), $r=P(\text{Eve measures Z})$, and uniform partial intercept–resend ($r=1/2$) contributes $f/4$ in either matched basis. The simulator uses the true physical rates $q_s$ to draw both cutoff and evaluation checks. Bob uses known or estimated rates $u_s$ to score those checks. [BB84 basis and sifting](https://arxiv.org/abs/2003.06557) · [Intercept–resend, §I.B.5](https://arxiv.org/abs/0802.4155) · [Project score definitions](../report/QFT_QKD_With_Multiple_Eves.pdf)

**Normal moments.** Let $p_s$ be the generating mismatch probability from Equation (7), and $\bar p=\tfrac14\sum_s p_s$. For $U_2$, assign each state $s$ the fitted rate $u_s$ averaged over its basis pair. For $U_4$, use its own fitted state rate. Write $w_s=w(u_s)$ as in Equation (8) for $0<u_s<1$, and set $w_s=0$ when the fitted rate is deterministic. Then $d_s=w_s(p_s-u_s)$ and $\bar d=\tfrac14\sum_s d_s$. At $n$ checks, the implemented finite moments are

$$
\begin{aligned}
\mu_{\mathrm{pool}}&=\bar p,&
\sigma_{\mathrm{pool}}^2&=\bar p(1-\bar p)/n,\\
\mu_{U_k}&=n\bar d,&
\sigma_{U_k}^2&=\frac{n}{4}\sum_{s=1}^4
\left[w_s^2p_s(1-p_s)+(d_s-\bar d)^2\right].
\end{aligned}
\tag{11}
$$

The two terms in the weighted variance capture mismatch variation within states and the random mix of prepared states. When all fitted groups are deterministic and match the generating rates, the weighted score has zero mean and zero variance. When a deterministic group can receive an impossible count under the generating model, its infinite score makes the weighted moments undefined. For scheduled standardization, the code computes Equation (9) under the fitted-rate null, sets the weighted centers to zero, and treats an undefined scale as zero. Equation (1) handles a zero scale. [Moment calculation](bb84.py#L155) · [Scheduled standardization](bb84.py#L266)

**Alarm probability at the final decision.** Let $c$ be the cutoff, $\rho$ its tie probability, and $\Phi$ the standard normal CDF. Given $\sigma>0$, define $b_\pm=(nc\pm 0.5-n\mu)/(n\sigma)$ for pooled QBER, in mismatch-count units. The normal approximations are

$$
\begin{aligned}
P_{\mathrm{pool}}^{\mathrm{normal}}(\mathrm{alarm})
&=1-\Phi(b_+)+\rho\big[\Phi(b_+)-\Phi(b_-)\big],\\
P_{U_k}^{\mathrm{normal}}(\mathrm{alarm})
&=1-\Phi\big((c-\mu)/\sigma\big).
\end{aligned}
\tag{12}
$$

If $\sigma=0$, the code returns the exact alarm probability $\mathbf 1\{\mu>c\}+\rho\,\mathbf 1\{\mu=c\}$. With known rates and noiseless checks, the score and cutoff are both zero, so the probability equals $\rho$. The approximation is undefined when $\sigma$ is undefined. For the empirical rate, the final rule calibrates its raw score with Equations (2)–(3). The scheduled rule first standardizes each score and calibrates the maximum across decisions, so its target applies to any alarm in one session. Both measure alarm probability with Equation (10). [Normal-tail motivation, §III.A](https://dl.ifip.org/db/conf/ondm/ondm2023/1570879964.pdf) · [Tail calculation](bb84.py#L183) · [Cutoff fitting](bb84.py#L309)

**Sampling interval.** For $\widehat p=A/R$ from $A$ alarms in $R$ evaluation trials, set $z=1.959963984540054$. The Wilson interval uses these lower and upper endpoints, clipped to $[0,1]$.

$$
L,U=\frac{\widehat p+z^2/(2R)\ \mp\
z\sqrt{\widehat p(1-\widehat p)/R+z^2/(4R^2)}}{1+z^2/R}.
\tag{13}
$$

Each pointwise interval holds the fitted rule fixed. The variation across estimated rules is summarized separately by `summarize_calibration`. [Wilson interval](https://doi.org/10.1080/01621459.1927.10502953) · [Shared implementation](alarm_statistics.py#L61)

**Checks and transmitted signals.** Let $\ell_1<\cdots<\ell_J$ be the retained checks at each decision, and $A_{ij}$ indicate that session $i$ alarms at decision $j$ according to Equation (10)'s per-decision rule with the same $U_i$ at every decision. The runners report the sum and mean stopping counts and convert the mean to an expected signal count.

$$
H_i=\min\big(\{\ell_j : A_{ij}=1\}\cup\{\ell_J\}\big),
\qquad \bar H=\frac{1}{R}\sum_{i=1}^R H_i,
\qquad \widehat{\mathbb E}[\mathrm{transmitted\ signals}]=2\bar H .
\tag{14}
$$

The factor of two assumes independent uniform basis choices, which match with probability $1/2$. The model does not simulate the discarded transmissions. Every final-only trial uses its full check budget. [Stopping decision](bb84.py#L276) · [Cost calculation](bb84.py#L366)

### Configuration in this project

| Setting | Quick preset | Broad preset |
| --- | --- | --- |
| Default entry point | `bb84_config()` | `BB84.ipynb` and the report's stopping-cost exporter. |
| Physical noise $(q_Z,q_X)$ | Erven reference $(0.002,0.038)$. | No noise, Erven reference, and synthetic means of 1%, 2%, and 4%. Each mean uses equal rates or a lower/higher pair $(0.1\bar q,1.9\bar q)$ in either order. The 2% higher-X case duplicates the reference pair, yielding ten profiles total. |
| Intercepted fraction $f$ | 2.5%, 5%, 10%, 20%, 50%, 100%. | 0.5%, 1%, 2.5%, 5%, 10%, 20%, 35%, 50%, 75%, 100%. |
| Eve's $r=P(Z)$ | 0.5. | 0.1, 0.5, 0.9. |
| Rate fitting | 1,000 observations per state, with two fits. | 1,000 and 10,000 observations per state, with four fits per size. |
| Final-only cutoff / evaluation | 3,000 noise-only cutoff trials / 3,000 evaluation trials per scenario. | 5,000 / 5,000. |
| Scheduled cutoff / evaluation | 2,000 / 2,000. | 3,000 / 3,000. |

Both presets add one noise-only scenario, a known-rate control indexed by size 0 and fit 1, and a 5% false-alarm target. The budgets are 20, 50, and 100 retained checks. With fractions $(0.25,0.50,1)$ and rounding up, the scheduled decisions are $(5,10,20)$, $(13,25,50)$, and $(25,50,100)$. The final-only and scheduled modes use seeds 20261031 and 20261101, respectively. Each spawns separate streams for the rate fits, cutoff bank, noise-only evaluation, and attacked evaluation. Fits are reused across budgets for a profile. For a given profile, budget, and scenario, detectors and fits share evaluation counts and one tie draw per session. [Preset definitions](bb84.py#L57) · [Seed and sample reuse](bb84.py#L284) · [Reference rates from source visibility, §4](https://arxiv.org/abs/0901.0960)

The notebook displays Erven reference, fit 1 at 1,000 observations per state, and $r=0.5$ by default. `TARGET_FALSE_ALARM` changes cutoff fitting. `POWER_REFERENCE` controls an 80% plot guide. If `VIEW_EVE_P_Z` is absent from the preset, the notebook replaces the quick basis probability or appends it to the broad sweep. For custom budgets, use increasing decision counts through the full budget and leave the noise-only $f=0$ case to the runner. [Notebook configuration](../BB84.ipynb#configuration) · [Scenario and stopping behavior](bb84.py#L215)

### Saved result example

The archived proposal grid contains 16,200 rows for both schedules at $f=0$, 0.5%, 1%, and 2.5%. It records the original six missing weighted analytic values for the known-rate noiseless control. New final-decision runs calculate those values using Equation (12)'s zero-scale rule. The broader notebook preset adds higher interception fractions. A fresh run of the stopping-cost exporter reproduced the 288-row report CSV byte for byte. Its alarm counts and trial totals match the corresponding archived proposal rows. The Eve-basis figure uses a slice of the proposal grid. [Proposal results](../results/bb84_proposal_settings.csv.gz) · [Stopping-cost CSV](../results/bb84_stopping_costs.csv) · [Basis figure](../results/bb84_eve_basis.png)

For Erven reference, $f=2.5\%$, $r=0.5$, and fit 1 of 10,000 observations per state, the 100-check final $U_2$ rule alarmed in 1,203 of 5,000 attacked trials (24.06%) and 285 of 5,000 noise-only trials (5.70%). The $U_2$ rule checking at 25, 50, and 100 alarmed in 589 of 3,000 attacked trials (19.63%) and 128 of 3,000 noise-only trials (4.27%). Its attacked trials used 88.42 retained checks on average, corresponding to 176.83 transmitted signals under Equation (14). The final rule used 100 checks and an estimated 200 signals. The schedules use separately fitted cutoffs and separate evaluation samples, with different observed false-alarm rates in this example. [Stopping-cost CSV](../results/bb84_stopping_costs.csv)

## QFT alarm response

[`qft_alarm.py`](qft_alarm.py) runs the repeated-secret notebook's alarm-response comparison. It asks how fixed versus randomly spaced decisions, and rejecting versus resetting after an alarm, change recovery and accepted-key exposure. The two policies share each simulated path. Reset clears Bob's accumulated check evidence and continues with the same secret. [Notebook alarm-response cell](../QFT_Repeated_Secret.ipynb) · [Original proposal, §2](../report/QFT_QKD_With_Multiple_Eves.pdf) · [Earlier timing study](../README.md#earlier-qft-studies)

### Functions and outputs

| Function | What it does | Output |
| --- | --- | --- |
| [`_look_schedules(rng, trials, attempts, look_range)`](qft_alarm.py#L29) | Builds the common percentage schedule and generates a random schedule per trial. | A one-dimensional `Percentage` array and a `Random` array with one row per trial. A shorter random schedule is padded with copies of the final attempt. |
| [`_decisions(check_totals, schedules, rules, attempts, ties)`](qft_alarm.py#L37) | Replays each detector and schedule under reset. Both policies have the same first alarm, so the runner also uses that result to count rejection on any alarm. | A generator of detector/schedule keys and `ReplayResult` objects with the first alarm attempt, final rejection flag, and whether an interim reset occurred. |
| [`run_qft_alarm_comparison(...)`](qft_alarm.py#L49) | Validates settings, fits rules on noise-only paths, measures alarms on independent noise-only paths, and replays one attacked path bank per coalition. | A 17-column `DataFrame` with one row per coalition, detector, schedule, and policy. Defaults give 40 rows. The notebook displays the tables. The module has no command-line entry point or file export. |

**Dependencies.** NumPy supplies random streams, broadcasting, counts, and means. pandas builds the result table. [`qft_exchange.py`](qft_exchange.py) supplies `_eve_biases` and `simulate_paths`. [`qft_study.py`](qft_study.py) supplies `DEFAULT_SEED`, cumulative detector totals, physical/endpoint RNG separation, and input validation. [`qft_sweep_grid.py`](qft_sweep_grid.py) supplies both schedule generators. [`qft_sweep_scoring.py`](qft_sweep_scoring.py) supplies the alarm target, cutoff fitting, Eve's declaration timing, and alarm replay. The notebook passes the selected readout probabilities. Running this comparison uses local simulation. [Imports](qft_alarm.py#L8) · [Notebook runner](../QFT_Repeated_Secret.ipynb)

| Result | How to read it |
| --- | --- |
| `noise_crossing_rate` and `attack_crossing_rate` | Sessions with at least one alarm divided by the number of noise-only or attacked sessions, respectively. The first alarm is shared across the two policies. |
| `noise_reject_rate` | Noise-only sessions that the alarm policy rejects divided by noise-only sessions. Final key disagreement is a separate condition. |
| `recovered_before_first_crossing` | Attacked sessions where Eve declares the correct key strictly before the first alarm, including correct declarations by the cap if Bob never alarms. |
| `sessions_reset` | Attacked sessions with one or more interim resets. One session contributes at most one to this count. |
| `accepted_sessions` and `exposed_accepted_keys` | Attacked sessions that pass the alarm policy and the final key-agreement check, and the subset where Eve correctly declared by the cap. |
| `exposed_after_reset` | Exposed accepted keys in sessions with at least one reset. Recovery may precede or follow the reset. |
| `accepted_key_exposure_rate` | Exposed accepted keys divided by accepted sessions. The runner returns `NaN` if there are zero acceptances. Divide the exposed-acceptance count by `trials` to measure exposure across all attacked sessions. |

[Outcome counting](qft_alarm.py#L120) · [Glossary](../validation/MODEL_NOTES.md#glossary)

### Equations

**Decision times.** Let $T$ be the maximum attempts and let $a,b$ be the minimum and maximum numbers of random decisions, including the final one.

$$
\mathcal L_{\mathrm{fixed}}=\operatorname{unique}
\big(\lceil T/4\rceil,\lceil T/2\rceil,T\big),
\quad K_i\sim\operatorname{Uniform}\{a,\ldots,b\},
\quad \mathcal L_{i,\mathrm{random}}=\operatorname{sort}(V_i)\cup\{T\}.
\tag{15}
$$

Conditional on $K_i=k$, $V_i$ is uniform over the $\binom{T-1}{k-1}$ subsets of $k-1$ distinct attempts from $1,\ldots,T-1$. The code processes a padded final attempt once. Randomization affects both the timing and the number of decisions. [Schedule generators](qft_sweep_grid.py#L39) · [Skipping padded decisions](qft_sweep_scoring.py#L250)

**Accumulated evidence.** For session $i$ and attempt $t$, let $e_{itj}$ be the mismatch indicator of retained check $j$. The number of retained checks per attempt is $C=\max(4,w-4)$ for block width $w$. Let $p^0_{itb}$ be the noise-only probability of the observed check pattern for block $b$. If $\varepsilon=\texttt{np.finfo(float).eps}$ and $\eta=\texttt{np.finfo(float).tiny}$, the code sets $\widetilde p_{itb}=1$ for $p^0_{itb}\ge 1-16\varepsilon$ and $\widetilde p_{itb}=\max(p^0_{itb},\eta)$ otherwise. It then forms running totals.

$$
D^{\mathrm{pool}}_{it}=\sum_{j=1}^{C}e_{itj},
\qquad D^{\mathrm{joint}}_{it}=-\sum_b\log\widetilde p_{itb},
\qquad S^{d}_{it}=\sum_{v=1}^{t}D^{d}_{iv},\quad S^{d}_{i0}=0.
\tag{16}
$$

The pooled total counts mismatches. Joint-check surprisal sums how unexpected each block's check pattern was under the known-rate noise model, in natural-log units. Bob uses the disclosed check positions and values and his phases, and the model averages over the unknown payload. This runner fits those two detectors. The notebook's `COMPARE_PREPARED_STATE` option applies to its separate focused study. [QFT exchange and checks, §§4.1 and 6.1](https://arxiv.org/abs/2404.12507v2) · [Check count](qft_exchange.py#L401) · [Joint score](qft_exchange.py#L657) · [Running totals](qft_study.py#L55)

**Fit the cutoff.** For one detector, let $M$ be the number of fitting paths. For each attempt $\ell$ the fit uses population-form sample moments across the noise-only paths. For fitting session $i$ it evaluates the largest standardized score at that session's scheduled decisions.

$$
\mu_\ell=M^{-1}\sum_{i=1}^{M} S_{i\ell},
\qquad \sigma_\ell^2=M^{-1}\sum_{i=1}^{M}(S_{i\ell}-\mu_\ell)^2,
\qquad F_i=\max_{t\in\mathcal L_i}z(S_{it};\mu_t,\sigma_t).
\tag{17}
$$

Equation (1) defines $z$, including the zero-variance case. Equations (2)–(3) fit cutoff $c$ and tie probability $\rho$ from $F_i$ separately for each detector and schedule. The random schedule's 5% target pools the sampled schedules. Individual decision times and schedule lengths can have different false-alarm rates. [Fitting loop](qft_alarm.py#L92) · [Fitting a schedule maximum](qft_sweep_scoring.py#L193)

**Apply the rule and handle resets.** Let $r_{it}$ be the most recent reset before decision attempt $t$, or zero at the start. Let $U_i$ be the current uniform tie draw. Bob evaluates the evidence gathered since the last reset using the null moments for a window of that length.

$$
A_{it}=\mathbf 1\!\left\{
z(S_{it}-S_{i,r_{it}};\mu_{t-r_{it}},\sigma_{t-r_{it}})>c
\ \text{or}\
\big[z(S_{it}-S_{i,r_{it}};\mu_{t-r_{it}},\sigma_{t-r_{it}})=c
\ \text{and}\ U_i<\rho\big]\right\}.
\tag{18}
$$

Reject-on-alarm rejects at the first alarm. Under reset, an interim alarm sets the window start to $t$ and selects a fresh pre-drawn tie value indexed by that decision's position. A final alarm rejects the key under either policy. Both policies share the cutoff and tie draw through the first alarm. The target applies to the chance of any alarm. The runner measures the final rejection rate under reset on separate noise-only sessions. [Notebook replay options](qft_alarm.py#L37) · [Window and tie handling](qft_sweep_scoring.py#L234)

**Interception, recovery, and acceptance.** With $m$ Eves each independently intercepting with probability $f$ while active, the chance of at least one interception of a given qubit on a given leg is

$$
f_{\mathrm{eff}}=1-(1-f)^m .
\tag{19}
$$

For trial $i$, let $\pi_i(k\mid t)$ be Eve's posterior on candidate four-bit key $k$ after attempt $t$, and let $k_i$ be Alice's true key. The declaration attempt $\tau_i$ and first alarm $B_i$ use $T+1$ when their respective event never occurs.

$$
\begin{aligned}
\tau_i&=\min\big(\{t:\max_k\pi_i(k\mid t)\ge0.99\}\cup\{T+1\}\big),\\
B_i&=\min\big(\{t\in\mathcal L_i:A_{it}=1\}\cup\{T+1\}\big),\\
R_i&=\mathbf 1\{\tau_i\le T,\ \widehat k_i=k_i\},\qquad
R^{\mathrm{early}}_i=R_i\,\mathbf 1\{\tau_i<B_i\}.
\end{aligned}
\tag{20}
$$

Eve chooses the maximum-posterior key $\widehat k_i$ at declaration and stops intercepting, including when her guess is wrong. Equation (20) gives Bob a tie in timing. If $J_i$ indicates Bob's decoded key agrees with Alice's at the cap, $D_i$ indicates rejection by the policy, and $H_i$ indicates an interim reset, the outputs count

$$
\mathrm{accepted}=\sum_i J_i(1-D_i),\qquad
\mathrm{exposed}=\sum_i R_i J_i(1-D_i),\qquad
\mathrm{exposed\ after\ reset}=\sum_i H_i R_i J_i(1-D_i).
\tag{21}
$$

Rejection uses $D_i=\mathbf 1\{B_i\le T\}$ for reject-on-alarm or $D_i=A_{iT}$ for reset-on-interim-alarm. The strict timing count $R^{\mathrm{early}}_i$ and the acceptance count in Equation (21) answer different questions. [Declaration](qft_sweep_scoring.py#L67) · [Stopping Eve's interception](qft_exchange.py#L690) · [Acceptance formulas](qft_alarm.py#L120)

### Configuration in this project

| Setting | Default and effect |
| --- | --- |
| `attempts`, `trials`, `block_qubits` | 100 cap, 1,024 independent trials each for fitting, noise evaluation, and each attacked coalition, two qubits per block. The runner accepts at least four attempts, positive trial counts, and widths 1, 2, 4, 8, or 16. |
| `intercept_probability`, `coalition_sizes`, `eve_p_z` | 2.5% per Eve per qubit per leg, ordered sizes $(1,2,4,8,16)$, and $P(Z)=0$ for every Eve. Coalition sizes must be unique positive integers. Both probabilities lie in $[0,1]$. The notebook passes `ALARM_EVE_P_Z` here. The separate focused study takes `EVE_Z_PROBABILITIES`. |
| `random_look_range` and `target_false_alarm` | Two to four total random decisions, with $2\le a\le b\le T$. The percentage schedule uses 25%, 50%, and 100%. The 5% target calibrates the chance of any alarm on noise-only paths. |
| `q_z` and `q_x` | 0.002 and 0.038. The simulator uses `q_z` for Pauli X and `q_x` for Pauli Z on each leg. Both must be nonnegative and sum to at most one. |
| `readout_errors` | Function default $(0,0)$. The notebook currently enables the saved Fez control rates $(P(1\mid0),P(0\mid1))$ and refits the rule with those simulated assignment errors. |
| `seed` | 20261122. Five child streams separate fitting, noise evaluation, attacks, schedules, and tie draws. Each coalition gets its own child seed in the supplied order. Separate endpoint RNGs keep Bob's assignment draws from changing Eve's sampled path. Attack schedules and tie draws are reused across coalition sizes. |

The notebook's `RUN_ALARM_COMPARISON` flag enables this section by default. Recovery confidence is fixed at 99% in this runner. [Runner defaults and validation](qft_alarm.py#L49) · [Notebook configuration](../QFT_Repeated_Secret.ipynb) · [Pauli sampling](qft_exchange.py#L59) · [Saved Fez control counts](../results/gate_baseline_hardware.json)

### Saved result example

An in-memory replay reproduced the earlier 1,024-trial timing diagnostic. With ideal readout, 16 X-only Eves, pooled scoring, and decisions at 25, 50, and 100 attempts, 182 attacked sessions had correct recovery before Bob's alarm. Of those, 159 recovered before attempt 25. Reject-on-alarm accepted 21 keys, of which 20 were exposed. Reset accepted 615, of which 613 were exposed and 593 occurred in sessions with a reset. On independent noise-only trials, alarm-driven rejections fell from 39 to 14 out of 1,024. That count covers the alarm policy alone. [Saved timing diagnostic](../results/qft_alarm_recovery_timing.png) · [Replay settings](../validation/MODEL_NOTES.md#reading-the-results)

### Dependency overlap

NumPy already handles broadcasting, reductions, and sampling. The local helpers add rules for mandatory final decisions, cutoffs on schedule maxima, ties, and resets. `numpy.quantile` can compute a threshold, but the shared cutoff helper also computes the alarm probability for tied values. `scipy.stats.zscore` estimates moments from its input, while the replay needs moments from a separate noise-only fit and an explicit zero-scale rule. The paired sweep already shares the schedule generators and lower-level scoring functions. Its replay indexes the tie draws by reset count. This runner indexes them by the position of the decision that caused the reset. Reusing the paired sweep's higher-level replay as written would change the seeded comparison. [Schedule helpers](qft_sweep_grid.py#L39) · [Tie behavior](qft_sweep_scoring.py#L272) · [Shared statistical helpers](alarm_statistics.py#L24)

## QFT finite calibration

[`qft_calibration.py`](qft_calibration.py) measures how Bob's alarms and Eve's recovery outcomes change when Bob uses estimates of the two link noise rates. It holds the physical channel, ideal readout, and Eve's observations fixed across rate cases. Each case fits its own alarm cutoffs on the same noise-only fitting paths. The separate holdout measures realized false alarms, and the attacked paths measure detection and recovery. This is one two-Eve setting with one calibration draw at each sample size. [Study setup](qft_calibration.py#L20) · [Methods and reproduction](../validation/MODEL_NOTES.md#finite-calibration-and-bb84-stopping-costs)

### Functions and outputs

| Function | What it does | Output |
| --- | --- | --- |
| [`_rate_cases(rng)`](qft_calibration.py#L40) | Generates independent calibration counts for the two rates and computes smoothed estimates and confidence endpoints. | Eleven named models. The known-rate control comes first, followed by one point estimate and four corners at each of two sample sizes. Each model includes its counts and rate metadata. |
| [`_paths(seed, cases, trials, attack=...)`](qft_calibration.py#L92) | Simulates one shared path bank and computes check scores under each assumed rate pair. For attacked paths, obtains Eve's declaration once and attaches it to every scoring case. | A dictionary keyed by scoring case, containing trial-by-check detector increments and outcome arrays. |
| [`_augment(rows, cases, rules, schedules, seed=...)`](qft_calibration.py#L119) | Adds calibration metadata, the seed, schedule units, number of decisions, cutoff, and tie probability. Computes alarm and recovery fractions and subtracts the matching known-rate fractions. | Table with one row per model, detector, and schedule-budget pair. |
| [`run_qft_calibration_sensitivity(...)`](qft_calibration.py#L155) | Draws the rate cases and runs independent cutoff-fit, holdout, and attack path banks. Fits each rule, replays the reject-on-alarm policy, and orders the results. | A 231-row, 56-column `DataFrame` and a CSV written to the configured output path. |
| [`main(argv=None)`](qft_calibration.py#L209) | Parses the trial count, seed, and output path for `python -m quantum_study.qft_calibration`. | Writes the CSV and prints its row count and path. |

**Dependencies.** `argparse` reads command-line options, `pathlib.Path` handles the export path, NumPy supplies random streams and calibration draws, and pandas assembles and writes the table. [`alarm_statistics.py`](alarm_statistics.py) supplies Jeffreys estimates and Bernoulli bounds. [`qft_exchange.py`](qft_exchange.py#L763) generates shared paths with different scoring rates. [`qft_sweep_grid.py`](qft_sweep_grid.py#L56) describes the physical setting. [`qft_sweep_scoring.py`](qft_sweep_scoring.py#L67) supplies declaration timing, schedule construction, rule fitting and replay, and outcome counts. The report and model notes use the CSV. [Imports](qft_calibration.py#L8) · [Report results](../report/Final_Report.tex#L322)

The export includes the fit and held-out trial counts, recovered and incorrect declaration counts before alarm, alarm counts, inconclusive sessions, and mean checks and transmissions. It reports final agreement, accepted sessions, and exposed keys only for the complete 400-check schedule. Earlier check budgets leave those fields blank because final agreement is available at the end of the full simulated exchange. [Export fields](qft_calibration.py#L119) · [Full-session acceptance condition](qft_sweep_scoring.py#L312)

### Equations

**Estimate the two link rates.** Let $m$ be the number of calibration observations per rate and let $a\in\{Z,X\}$ index the stored rates. The simulator draws the two counts independently. The smoothed point estimate is the Bernoulli posterior mean under a $\operatorname{Beta}(1/2,1/2)$ prior.

$$
C_a\sim\operatorname{Binomial}(m,q_a),
\qquad \widehat q_a=\frac{C_a+1/2}{m+1},
\qquad \delta=\frac{0.05}{2\cdot 2}=0.0125.
\tag{22}
$$

Equations (4)–(5) give endpoints $[L_a,U_a]$ using tail probability $\delta$. The union bound gives at least 95% joint coverage for $[L_Z,U_Z]\times[L_X,U_X]$ for one calibration draw. The runner evaluates $(\widehat q_Z,\widehat q_X)$ and the four combinations in $\{L_Z,U_Z\}\times\{L_X,U_X\}$ for each $m$, plus the known pair. The coverage applies to the two rates. The corner evaluations give performance at the tested pairs. Each pair must be nonnegative and sum to at most one, which all saved cases satisfy. [Rate cases](qft_calibration.py#L40) · [Score-rate validation](qft_exchange.py#L456) · [Bernoulli bounds, Appendix IV, Equation (60)](https://arxiv.org/abs/2410.04095)

**Score each retained check.** In a scoring case $c$, Bob uses rates $u_c$ to compute a noise-only marginal mismatch probability $\theta_{c,j}$ for retained check $j$ in its block. He also computes the probability $p_{c,1:j}$ of observing the block's check prefix through $j$, given his phases and the disclosed check positions and values, averaging over the unknown payload. Let $e_j$ be the observed mismatch indicator. Set $s_{c,0}=0$ at the start of each block and let $s_{c,j}=-\log\widetilde p_{c,1:j}$, with the same clipping rule as in Equation (16).

$$
D^{\mathrm{pool}}_{c,j}=e_j,\qquad
D^{\mathrm{joint}}_{c,j}=s_{c,j}-s_{c,j-1},\qquad
D^{\mathrm{prepared}}_{c,j}
=\frac{1-2\theta_{c,j}}{\theta_{c,j}(1-\theta_{c,j})}
\,(e_j-\theta_{c,j}) .
\tag{23}
$$

The prepared-state formula applies for $16\varepsilon<\theta_{c,j}<1-16\varepsilon$, with machine precision $\varepsilon$ as in Equation (16). Outside that range an outcome matching the near-deterministic prediction contributes zero and the other outcome contributes $+\infty$. The cumulative detector score sums increments through the current retained check. The shared fit estimates Equation (17)'s moments on finite totals, using zero center and scale if none are finite. The fitting maximum uses the actual score, including infinities, and Equations (2)–(3) handle cutoff ties. Pooled scoring reuses the same observed mismatch sequence for every model, so it is insensitive to the assumed rate pair here. [Check increment functions](qft_exchange.py#L351) · [Null moments and fitting](qft_sweep_scoring.py#L164)

**Compare Bob's alarm time and Eve's declaration time.** Each full attempt contains four retained checks in this setting. Let $\tau_i$ be Eve's first declaration attempt from Equation (20), $\widehat k_i$ her guess, and $k_i$ the true key. At a check-budget $b$, Bob's first alarm $B_{ci}$ is measured in retained checks and uses $b+1$ if he never alarms for that budget. Eve can declare after a full attempt, so the count uses

$$
R_{ci}=\mathbf 1\{4\tau_i\le b,\ 4\tau_i<B_{ci},\
\widehat k_i=k_i\}.
\tag{24}
$$

An alarm on the same check as the declaration counts for Bob. The `checks_final` schedules use budgets 20, 50, and 100. Their `checks_scheduled` counterparts use the fractions in Equation (15). The `attempt_25_50_100` row converts those three attempt numbers to 100, 200, and 400 retained checks. [Schedule construction](qft_sweep_scoring.py#L109) · [First events in check units](qft_sweep_scoring.py#L304)

**Report rates and differences.** Let $N_0$ be the held-out noise-only count and $N_1$ the attacked trial count. For a fixed model and detector/schedule/budget combination, the export reports

$$
\widehat F_c=\frac{\sum_{i\in\mathrm{noise}}\mathbf 1\{B_{ci}\le b\}}{N_0},
\qquad \widehat A_c=\frac{\sum_{i\in\mathrm{attack}}\mathbf 1\{B_{ci}\le b\}}{N_1},
\qquad \widehat R_c=\frac{\sum_{i\in\mathrm{attack}}R_{ci}}{N_1}.
\tag{25}
$$

For each metric $Y\in\{F,A,R\}$ the exported difference is $\widehat Y_c-\widehat Y_{\mathrm{known}}$, matched by detector, schedule, and budget. These are descriptive differences for the shared trials. The reject policy stops at Bob's first alarm or the budget. In this two-qubit layout each retained check represents a completed block with one check bit and one payload bit, sent on both legs, so the mean qubit transmissions equals four times the mean retained checks. [Rate and difference columns](qft_calibration.py#L142) · [Transmission costs](qft_sweep_scoring.py#L353)

### Configuration in this project

| Setting | Current value and source |
| --- | --- |
| Physical exchange | The fixed `SETTING` uses 100 attempts, two-qubit blocks, and ideal readout. The physical link rates are $(q_Z,q_X)=(0.002,0.038)$ throughout. The implementation applies Pauli X at `q_z` and Pauli Z at `q_x`. |
| Coalition | Two Eves with $P(Z)=(0.1,0.9)$, independent 2.5% interception per Eve, qubit, and leg while active, and basis redraw probability 1. Eve uses the 99% declaration threshold. |
| Rate sample sizes | One independent draw for each of 1,000 and 10,000 observations per rate, plus the known-rate control. The module sets the per-tail probability to 0.0125. |
| Rule and schedule | Pooled check errors, joint-check surprisal, and prepared-state check errors, with a 5% schedule-wide noise-only alarm target. Seven schedules, all under rejection on alarm. |
| `--trials` | 4,096 each for cutoff fitting, noise-only evaluation, and attacked evaluation. Must be a positive multiple of 16 so attacked trials can use each secret equally often. |
| `--seed` | 20261202. Seven child streams are reserved for rate cases, fit paths, noise paths, attack paths, schedules, noise ties, and attack ties. The schedules in this setting are fixed. For each schedule the rate cases share the same held-out paths and tie draws. |
| `--output` | `validation/results/qft_finite_calibration.csv`. The function also accepts an alternate path through `output=`. |

[`SETTING` and constants](qft_calibration.py#L20) · [Command-line settings](qft_calibration.py#L209) · [Seed streams and shared draws](qft_calibration.py#L155)

### Saved result example

A default run to a temporary path reproduced the 231-row CSV byte for byte. At 1,000 observations per rate, the seeded counts were $(3,39)$ and the point estimates were approximately $(0.003497,0.039461)$. With prepared-state scoring and decisions at attempts 25, 50, and 100, the known-rate rule alarmed in 2,753 of 4,096 attacked trials (67.21%). The 1,000-observation point model alarmed in 2,749 (67.11%), a difference of about $-0.10$ percentage points. Both alarmed in 219 of 4,096 noise-only trials (5.35%). Across all tested rate models at this schedule, prepared-state attack alarms ranged from 2,682 to 2,754 (65.48%–67.24%) with zero correct recoveries before alarm. The 11 scoring models share the same 4,096 attacked paths. [Saved results](../validation/results/qft_finite_calibration.csv) · [Report result](../report/Final_Report.tex#L322)

## Known-word QFT decoder

[`qft_decoder.py`](qft_decoder.py) builds and scores the known-word circuits for the gate benchmark. For every two- or four-bit input word, it builds a computational-basis control and a circuit that prepares the Fourier state and applies the inverse QFT. The control gives a baseline for preparation and measurement. The inverse-QFT measurements include Fourier-state preparation, the compiled decoder, and measurement. The notebook handles backend selection, execution, display, and export. The simulated exchange uses the separate single-qubit assignment export. [Gate Baseline notebook](../Gate_Baseline.ipynb) · [Hardware results](../README.md#hardware-benchmark)

### Functions and outputs

| Function | What it does | Output |
| --- | --- | --- |
| [`_validate_width(width)`](qft_decoder.py#L11) | Requires a built-in integer width of 2 or 4. Both public functions use this check. | Raises `ValueError` for any other input. |
| [`decoder_circuits(width)`](qft_decoder.py#L16) | Builds computational controls with X gates and inverse-QFT circuits with H and phase preparation. It inserts a barrier after preparation to keep compilation from absorbing preparation into decoding, then measures each $q_j$ into classical bit $j$. | Parallel lists of circuits and `(case, word)` labels. All controls come first, followed by all inverse-QFT circuits, with ascending word order within each case. There are 8 circuits for width 2 and 32 for width 4. |
| [`decoder_summary(width, cases, counts_by_circuit)`](qft_decoder.py#L49) | Validates the circuit labels and the outcome histogram for each circuit. It XORs each measured word with the expected word to identify flipped bits. | Two dictionaries, one per circuit case, with total shots, wrong words, whole-word error rate, and one error rate per bit. |

**Dependencies.** The module uses the standard library's `math.tau`, `collections.abc.Mapping`, and `numbers.Integral`. It imports Qiskit's `QuantumCircuit` and `QFTGate` inside the circuit builder, so the histogram summary runs without Qiskit. There are no sibling-module imports. The gate notebook is the production caller and uses both functions. The validation tests independently check Qiskit statevectors and known histograms. [Imports](qft_decoder.py#L3) · [Circuit and count tests](../validation/test_qft_decoder.py)

The summary requires one histogram per label, at least one shot per histogram, and results for both cases. It strips spaces from count keys before checking their binary width. Counts must be nonnegative integers, and expected words must fit the width. The summary can aggregate a subset of words if both circuit cases are present. The builder supplies the full word set, and the tests verify that each circuit/word pair occurs once. [Input checks](qft_decoder.py#L51) · [Coverage test](../validation/test_qft_decoder.py#L37)

### Equations

**Prepare and recover the word.** Let $w\in\{2,4\}$, $D=2^w$, and $x$ be the expected integer word. Write $x_q=(x\mathbin{\gg}q)\mathbin{\&}1$ for its bit on wire $q$, with $q=0$ least significant. The control applies $X$ to each wire with $x_q=1$, producing $\lvert x\rangle$. Qiskit's full Fourier transform includes the output swaps and has the convention

$$
F_D\lvert x\rangle
=\frac{1}{\sqrt D}\sum_{y=0}^{D-1}
e^{2\pi ixy/D}\lvert y\rangle .
\tag{26}
$$

For the inverse-QFT branch, an H gate prepares each wire in $\lvert+\rangle$ and a phase gate gives its $\lvert1\rangle$ component the phase

$$
d_q=2^{w-q},\qquad
\theta_q=\frac{2\pi(x\bmod d_q)}{d_q},\qquad
P(\theta_q)H\lvert 0\rangle
=\frac{\lvert0\rangle+e^{i\theta_q}\lvert1\rangle}{\sqrt2}.
\tag{27}
$$

Since $y=\sum_{q=0}^{w-1}2^qy_q$, multiplying the wire phases gives the coefficient in Equation (26). The circuit then applies $F_D^\dagger$ and measures $\lvert x\rangle$ with probability one in the noiseless model. For $w=2$ and $x=01_2$, the phases are $\pi/2$ on $q_0$ and $\pi$ on $q_1$, so the Fourier amplitudes in integer order are $(1,i,-1,-i)/2$. [Qiskit QFT definition](https://docs.quantum.ibm.com/api/qiskit/qiskit.circuit.library.QFTGate) · [Circuit implementation](qft_decoder.py#L23) · [Product-state test](../validation/test_qft_decoder.py#L81)

**Count errors across shots.** Let $a$ denote the circuit case, $c$ a circuit in that case with expected word $x_c$, and $n_c(y)$ the number of shots yielding word $y$. For bit $q$, let $[y\oplus x_c]_q$ be the corresponding bit of the XOR. The module reports

$$
\begin{aligned}
N_a&=\sum_{c\in a}\sum_y n_c(y),\\
\widehat p_{\mathrm{word},a}
&=\frac{\sum_{c\in a}\sum_y n_c(y)\,\mathbf 1\{y\ne x_c\}}{N_a},\\
\widehat p_{q,a}
&=\frac{\sum_{c\in a}\sum_y n_c(y)\,[y\oplus x_c]_q}{N_a}.
\end{aligned}
\tag{28}
$$

One shot can contribute to several bit-error counts and at most one word-error count, so $\max_q\widehat p_{q,a}\le\widehat p_{\mathrm{word},a}\le\min(1,\sum_q\widehat p_{q,a})$. Both rates divide by all shots in that circuit case, so words with more shots carry more weight. The rightmost character of the measured bitstring is bit 0. [Qiskit bit ordering](https://docs.quantum.ibm.com/guides/bit-ordering) · [Error aggregation](qft_decoder.py#L65)

### Configuration in this project

| Setting | Current notebook default and effect |
| --- | --- |
| `QFT_DECODER_WIDTHS` | `(2, 4)`. Select either width, both, or the empty tuple to skip the decoder benchmark. The exchange simulator has its own block-width settings. |
| `SHOTS` and `SEED` | 4,096 shots per circuit. Seed 20261028 is used by the local sampler and by the hardware transpiler in their respective modes. |
| `RUN_MODE` and local noise | `"ideal"` selects local Aer. `ENABLE_SIM_NOISE=True` enables a 0.01 depolarizing parameter for `x` and `h` and a 0.02 symmetric readout flip probability. Set `ENABLE_SIM_NOISE=False` for a noiseless Aer run. |
| Hardware backend and layout | `"hardware"` selects `ibm_fez` by default, with minimum backend width 100 and optimization level 1. The decoder initial layout uses the first $w$ entries of `QFT_PHYSICAL_QUBITS=(0,1,2,3)`. The separate single-qubit controls use `PHYSICAL_QUBIT=0`. |
| Export | The notebook writes decoder histograms, summaries, and provenance to `qft_decoder_<source>.json` under a timestamped `results/gate_runs/` directory. The file is separate from the assignment-error export. |

[Notebook configuration and export](../Gate_Baseline.ipynb) · [Saved Fez decoder output](../results/qft_decoder_hardware.json)

### Saved result example

Reaggregating all 40 raw histograms from Fez job `dc7ki54qtr3c73bcns10` reproduced every saved summary field, including each bit-error rate. Both widths reported `cz` among the compiled two-qubit operations. The report gives descriptive Wilson intervals for the whole-word error rates. The module itself calculates the counts and rates. [Saved Fez histograms](../results/qft_decoder_hardware.json) · [Report hardware table](../report/Final_Report.tex#L295)

| Width and initial layout | Computational control | Inverse QFT |
| --- | ---: | ---: |
| 2, `[0, 1]` | 604 / 16,384 (3.69%) | 2,024 / 16,384 (12.35%) |
| 4, `[0, 1, 2, 3]` | 4,381 / 65,536 (6.68%) | 33,662 / 65,536 (51.36%) |

### Dependency overlap

The circuit builder already uses Qiskit's full `QFTGate` and `.inverse()`. Its explicit H-and-phase preparation fixes the operations before the decoder for this benchmark. The exchange simulator's `_rotations()` represents the same Fourier phases in the opposite wire order and uses those factors to compute measurement probabilities. The two modules use those phases through different APIs. [Circuit construction](qft_decoder.py#L33) · [Exchange phase factors](qft_exchange.py#L48)

Qiskit's `Counts.int_outcomes()` converts a histogram's keys to integers. The summary still needs to pair each histogram with its expected word, validate the input, and pool denominators across circuits. The explicit measurement call preserves the classical register `c` used by the hardware result reader. Qiskit's default `measure_all()` would add a separate `meas` register. [Qiskit Counts API](https://docs.quantum.ibm.com/api/qiskit/qiskit.result.Counts) · [Summary validation](qft_decoder.py#L49) · [Notebook result reader](../Gate_Baseline.ipynb#L290)

## QFT exchange simulation

[`qft_exchange.py`](qft_exchange.py) generates repeated-secret trials. Bob prepares phase-scrambled qubits, Alice encodes the same four-bit secret with fresh hidden checks, and Bob undoes his phases and decodes. The simulator adds link noise and sequential intercept–resend on both legs. It returns the check scores, optional Eve posteriors, and final key agreement for each trial. The study and sweep runners fit alarm rules and decide which outcomes count as recovery before alarm or exposure of a key Bob accepts. [Exchange protocol, §§4.1 and 6.1](https://arxiv.org/abs/2404.12507v2) · [Original proposal, §2](../report/QFT_QKD_With_Multiple_Eves.pdf) · [Outcome processing](qft_sweep_scoring.py#L312)

### Functions and outputs

| Function | What it computes |
| --- | --- |
| [`_validate_recovery_confidence(...)`](qft_exchange.py#L35) | Converts a finite scalar strictly between zero and one to a confidence threshold. |
| [`_bits(width)`](qft_exchange.py#L43) | Lists all words as rows of bits, most significant bit first. |
| [`_rotations(qubits)`](qft_exchange.py#L48) | Lists Alice's unit-modulus phase factors by encoded word and signal. Width 16 reduces the word modulo each signal's period before exponentiation. |
| [`_sample_paulis(...)`](qft_exchange.py#L59) | Mutates the signal states by drawing one of $X$, $Z$, or identity on a leg. |
| [`_measure_resend(...)`](qft_exchange.py#L69) | Samples the Born outcome for each intercepted signal, replaces it with the measured eigenstate, and updates the selected record. |
| [`_intercept_leg(...)`](qft_exchange.py#L82) | Runs Eves in order with independent basis draws on hits. Returns the first or last record per signal as requested. |
| [`_init_basis_state(...)`](qft_exchange.py#L94) | Initializes one persistent measurement basis per trial and Eve from that Eve's configured basis distribution. |
| [`_intercept_leg_sticky(...)`](qft_exchange.py#L100) | Processes signals in order and carries Eve's basis forward, with a chance to redraw after each signal including a miss. |
| [`_null_decoding_probabilities_8(...)`](qft_exchange.py#L127) | Expands the periodic Fourier factors in bounded payload batches and returns the width-8 null outcome distribution. |
| [`_null_coherence(...)`](qft_exchange.py#L157) | Propagates the off-diagonal element of each local density matrix through both Pauli channels, Alice's phase, and Bob's phase undo. Supports rate arrays for callers such as the channel-drift demo. |
| [`_null_decoding_probabilities(...)`](qft_exchange.py#L177) | Returns the decoded word distribution under noise alone, averaging over payload values compatible with the disclosed checks. |
| [`_readout_distribution(...)`](qft_exchange.py#L189) | Applies the independent assignment matrix to each bit axis of a decoded-word distribution. |
| [`_decode_wide_block(...)`](qft_exchange.py#L202) | Samples the decoded integer one bit at a time, least significant first, without forming a dense word probability array for each trial. |
| [`_fourier_pattern_probability(...)`](qft_exchange.py#L219) | Evaluates a noiseless-readout check pattern by summing over compatible decoded words and averaging over transmitted payload candidates. |
| [`_half_frequency_transfer()`](qft_exchange.py#L233) | Caches a 14-node interpolation grid and transfer matrices for the width-16 scoring recurrences. |
| [`_frequency_shifts(...)`](qft_exchange.py#L252) | Interpolates the centered suffix's characteristic function at the three frequencies needed for the next bit. |
| [`_fourier_bit_one_probabilities(...)`](qft_exchange.py#L258) | Uses the interpolation recurrence to approximate width-16 decoded-bit marginals and returns them in most-significant-first word order. |
| [`_fourier_readout_pattern_probability(...)`](qft_exchange.py#L287) | Uses the interpolation recurrence with assignment probabilities to approximate the likelihood of a reported width-16 check pattern. |
| [`_prepared_state_increments(...)`](qft_exchange.py#L351) | Sums the null distribution over words that disagree with each disclosed check, then scores the observed mismatches using those marginal rates. |
| [`_weighted_check_error_increments(...)`](qft_exchange.py#L357) | Applies Equation (23)'s weight per check, with a distinct outcome for an impossible mismatch or match. |
| [`_joint_check_increments(...)`](qft_exchange.py#L368) | Differences consecutive null prefix surprisals to get the contribution of each check in a block. |
| [`_payload_likelihoods(...)`](qft_exchange.py#L387) | Multiplies the informative last-forward and first-return record factors for each candidate encoding. |
| [`_checks_per_attempt(qubits)`](qft_exchange.py#L401) | Returns four retained checks through width 8 and twelve for width 16. |
| [`_validate_path_settings(...)`](qft_exchange.py#L405) | Checks the trial count, attempt cap, width, and interception probability. |
| [`_eve_biases(...)`](qft_exchange.py#L417) | Materializes Eves' Z-basis probabilities as a tuple and validates each value. |
| [`_simulate_paths(...)`](qft_exchange.py#L425) | Runs the physical trajectory and Eve updates once, then scores each named readout mode along that trajectory. |
| [`simulate_paths(...)`](qft_exchange.py#L732) | Returns the result dictionary for one readout mode. If omitted, its endpoint generator is the physical RNG. |
| [`simulate_paired_paths(...)`](qft_exchange.py#L763) | Returns a dictionary of named modes on shared physical paths. Requires a distinct bit generator for the exchange and each endpoint and optionally accepts different scoring rates for each mode. |

**Dependencies and callers.** NumPy handles random draws, word indexing, and probability arrays. SciPy's `logsumexp` normalizes Eve's posterior in log space. The standard library's `functools.cache` reuses the interpolation coefficients. [`alarm_statistics.py`](alarm_statistics.py#L18) supplies the prepared-state weight calculation. The module has no command-line entry point or file writer. The notebook's focused and alarm-response studies call the single-mode entry point. The paired sweep and finite-calibration analysis call the paired entry point. [Imports](qft_exchange.py#L14) · [Focused study](qft_study.py) · [Alarm response](qft_alarm.py#L49) · [Paired sweep](qft_sweep.py#L71) · [Finite calibration](qft_calibration.py#L92)

| Returned field in a mode | Shape and meaning |
| --- | --- |
| `secret`, `final_key_agrees` | One integer key and one final-attempt agreement flag per trial. |
| `check_errors`, `joint_score`, optional `prepared_state_score` | Trials × attempts. Each entry describes that attempt's checks. Alarm replay accumulates those scores or the individual increments. |
| Optional `check_error_increments`, `joint_score_increments`, `prepared_state_score_increments` | Trials × (attempts × retained checks per attempt). Available at widths 2 and 4. The prepared-state field also requires `include_prepared_state`. |
| Optional `posterior`, `bit_posterior` | Trials × attempts × 16 key probabilities or × four bit-one probabilities, saved after each complete attempt. Paired modes share these arrays and the secret array. |

[Output allocation](qft_exchange.py#L488) · [Output finalization](qft_exchange.py#L719)

### Equations

**Prepare, encode, and return.** Let $m$ be the integer word formed from the current payload bits and hidden checks of one block. In this simulator signal position $j=0$ has period two. This is the reverse of the circuit-wire phase order in Equation (27). Bob's independent phase $\phi_j$ is uniform on $[0,2\pi)$. Alice multiplies the $\lvert1\rangle$ amplitude by $r_j(m)$, and Bob multiplies it by $e^{-i\phi_j}$ after the return.

$$
\lvert\psi_j\rangle=\frac{\lvert0\rangle+e^{i\phi_j}\lvert1\rangle}{\sqrt2},
\qquad r_j(m)=e^{2\pi i m/2^{j+1}},
\qquad (P_X,P_Z,P_I)=(q_z,q_x,1-q_z-q_x).
\tag{29}
$$

The Pauli draw precedes interception on each leg, independently for every qubit at fixed rates. Each active Eve independently decides whether to intercept each passing qubit. Eves traverse both legs in the same configured order. For amplitudes $(a_0,a_1)$, their probabilities of Z outcome 0 and X outcome $+$ are $\lvert a_0\rvert^2$ and $\lvert a_0+a_1\rvert^2/2$. Every hit replaces the input with its measured eigenstate. The code keeps the last forward and first return records while applying every physical hit. With basis persistence, it completes a block's forward and return legs before processing the next block. [State and interception code](qft_exchange.py#L59) · [Exchange sequence](qft_exchange.py#L544)

**Decode the block.** For each local state $(a_{j0},a_{j1})$ after Bob undoes his phases, Equation (26)'s Fourier basis factors into individual signal states. The probability of word $y$ and the equivalent conditional probability of a zero next bit are

$$
P(Y=y)=\prod_{j=0}^{w-1}\frac{\lvert a_{j0}+a_{j1}\overline{r_j(y)}\rvert^2}{2},
\qquad
P(Y_j=0\mid S_j=s)=\frac12+\Re\!\left(a_{j1}\overline{a_{j0}}\,\overline{r_j(s)}\right).
\tag{30}
$$

Here $Y_j$ is bit $j$ of the integer counted from the least significant bit, and $S_j$ is the integer represented by its lower $j$ bits. The signal at position $j$ determines that conditional factor. Its phase depends only on the lower $j+1$ bits. Widths 1–8 sample from the enumerated word distribution. Width 16 samples the conditional factors successively, using their exact factorization up to floating-point arithmetic. [Enumerated and conditional sampling](qft_exchange.py#L578) · [Wide sampler](qft_exchange.py#L202)

**Compute Bob's expected outcomes under noise alone.** With no Eve, the local populations remain $1/2$. Let $z=\rho_{10}$ be the complex off-diagonal element, starting at $e^{i\phi_j}/2$. A Pauli channel at Bob's assumed rates $u=(u_z,u_x)$ updates $z$, and an independent readout error maps a decoded bit through the matrix $A$.

$$
C_u(z)=(1-u_z-2u_x)z+u_z\overline z,
\qquad
z^{\rm out}_{j,m}=e^{-i\phi_j} C_u\!\left(r_j(m)C_u(e^{i\phi_j}/2)\right),
\qquad
A=\begin{pmatrix}1-p_{01}&p_{01}\\p_{10}&1-p_{10}\end{pmatrix}.
\tag{31}
$$

The density-matrix equivalent of Equation (30) uses local factors $1/2+\Re(z^{\rm out}_{j,m}\overline{r_j(y)})$. Bob's noise-only model averages their product uniformly over the payload candidates consistent with this attempt's disclosed checks. It then applies the assignment probabilities, with $p_{01}=P(\mathrm{read}\ 1\mid0)$ and $p_{10}=P(\mathrm{read}\ 0\mid1)$. The physical trajectory uses the generating rates $q$ on both legs. The paired API's `score_rates` changes $u$ for joint and prepared-state scoring. Pooled mismatches derive directly from the reported bits. [Coherence propagation](qft_exchange.py#L157) · [Assignment matrix](qft_exchange.py#L189) · [Readout modes](qft_exchange.py#L613)

**Score the disclosed checks.** Let $J_b$ be the positions of the checks in block $b$, $v_{b,j}$ the announced values, and $\widehat Y_{b,j}$ the reported bits. With $P_0$ computed from Equation (31) under Bob's scoring model, the full-pattern likelihood and marginal mismatch rate are

$$
\ell_b=P_0(\widehat Y_{b,J_b}=y_{b,J_b}),\qquad
\theta_{b,j}=P_0(\widehat Y_{b,j}\ne v_{b,j}).
\tag{32}
$$

The pooled score counts $\mathbf 1\{\widehat Y_{b,j}\ne v_{b,j}\}$. The joint score adds $-\log\ell_b$ across blocks, with the near-one rounding and lower probability floor in Equation (16). The prepared-state score adds Equation (23)'s weighted mismatch increments, including $+\infty$ for an outcome outside a near-deterministic check's support. At widths 2 and 4, the per-check joint scores use differences of prefix surprisals. [Check likelihood and scores](qft_exchange.py#L629) · [Prefix increments](qft_exchange.py#L368)

**Evaluate wide-block checks efficiently.** Width 8 expands the periodic factors in batches. Width 16 sums over compatible outputs directly for the joint score with ideal readout. For the width-16 marginals and the joint score with assignment errors, write $X_j=(S_j+1/2)/2^j-1/2$ for the centered lower-bit integer. Let $g_j(d,x)$ be Equation (30)'s conditional bit probability expressed at $X_j=x$, using the coherence in Equation (31). If $m_d$ is the assignment likelihood for a reported check under decoded bit $d$, and $m_d=1$ for a bit with no reported check, the underlying update is

$$
X_{j+1}=\frac{X_j+d-1/2}{2},\qquad
Z_j=\mathbb E\!\left[\sum_{d=0}^1 m_dg_j(d,X_j)\right],\qquad
F_{j+1}(f)=
\frac{\mathbb E\!\left[\sum_{d=0}^1 m_dg_j(d,X_j)
e^{-2\pi i f(X_j+d-1/2)/2}\right]}{Z_j}.
\tag{33}
$$

$F_j(f)=\mathbb E[e^{-2\pi i fX_j}]$ is the characteristic function of the centered lower bits, conditional on the check reports already processed. The recurrence uses frequencies $f/2$ and $(f\pm1)/2$. The code interpolates the real part and the imaginary part divided by frequency as functions of $f^2$ on 14 nodes. It multiplies the successive normalizers $Z_j$ and averages over payload candidates for the reported-pattern likelihood. A zero normalizer gives zero likelihood for that candidate. The resulting marginals and readout-pattern likelihood are numerical approximations. [Width-8 recurrence](qft_exchange.py#L127) · [Interpolation and width-16 checks](qft_exchange.py#L233) · [Dense validation](../validation/test_qft_study.py#L438)

**Update Eve's posterior.** For a candidate key $k$, fill in the candidate block word $m_b(k)$ using the announced check positions and values. The last-forward and first-return X outcomes contribute a relative sign $s_{b,j}=+1$ if they agree and $-1$ if they differ. After marginalizing Bob's private phases, other record types contribute a factor common to all keys. The likelihood factor retained by the code is

$$
L_{b,j}(k)=
\begin{cases}
\bigl[1+s_{b,j}(1-2q_x)\Re(r_j(m_b(k)))\bigr]/2,&\text{both retained outcomes use X},\\
1,&\text{otherwise}.
\end{cases}
\tag{34}
$$

Pauli Z on the return leg flips an X measurement outcome, giving the factor $1-2q_x$. Pauli X preserves the X outcome. At width 1 the code drops the records from dedicated check blocks before this update. Starting with $\pi_0(k)=1/16$, let $L_b(k)=\prod_jL_{b,j}(k)$ for each block containing payload. The update and bit-one marginal are

$$
\pi_t(k)=\frac{\pi_{t-1}(k)\prod_b\max(L_b(k),\eta)}
{\displaystyle\sum_{h=0}^{15}\pi_{t-1}(h)\prod_b\max(L_b(h),\eta)},
\qquad
P_t(K_j=1)=\sum_{k=0}^{15}\pi_t(k)\,\mathbf 1\{k_j=1\}.
\tag{35}
$$

$\eta$ is the machine's smallest positive normal floating-point value. The implementation normalizes in log space. After the maximum reaches the configured threshold, Eve stops intercepting and her posterior stays fixed, even if the caller suppresses the posterior output. Bob's simulated path still reaches the cap, where key agreement is $\mathbf 1\{\widehat K_{\mathrm{cap}}=K\}$ on the final reported payload. Rule replay uses that agreement and its alarm result to count accepted keys. The intercept–resend model uses classical measurement records and assumes known physical $q_x$ for Eve's likelihood. [Likelihood](qft_exchange.py#L387) · [Posterior and stopping](qft_exchange.py#L695) · [Bayes' rule citation](../report/Final_Report.tex#L425) · [Final agreement](qft_exchange.py#L623)

### Configuration in this project

| Setting | Default or supported values |
| --- | --- |
| Width and layout | Widths 1, 2, 4, 8, and 16. The number of blocks per attempt is 8, 4, 2, 1, and 1, respectively. Width 1 uses four randomly assigned whole check blocks. Widths 2, 4, and 8 use half checks within each block. Width 16 uses four payload and twelve check positions in one block. |
| `trials`, `attempts`, `balanced_secrets` | The simulator requires positive integers for counts. By default each trial draws a uniform four-bit secret. Balance requires a multiple of 16 and shuffles an equal number of trials per secret. All attempts in each trial use its original secret. |
| `q_z` and `q_x` | Required generating link rates, nonnegative and summing to at most one. The notebook uses $(0.002,0.038)$ as an illustrative pair based on source visibility. |
| `intercept_probability`, `eve_z_probabilities`, `redraw_probability` | Defaults are 0, empty tuple, and 1. One bias entry per Eve gives her Z-basis probability. A redraw probability below 1 retains basis state between passing signals. At 0 an Eve keeps her initial basis throughout a trial. |
| `recovery_confidence` | Defaults to 0.99. Eve stops making hits after a full attempt crosses the threshold, including when the top key is wrong. |
| `readout_errors`, `endpoint_modes`, `score_rates` | The single-mode default is ideal readout $(0,0)$. The paired caller defines a readout pair per mode and may separately define Bob's assumed link rates for each mode. |
| Output flags | `include_posterior` defaults to true. `include_bit_posterior` defaults to true for the single-mode API and false for the paired API. Both `include_prepared_state` and `include_check_increments` default to false. |
| RNGs | The caller supplies the generators. Use a separate endpoint RNG for single-mode comparisons when changing readout, to prevent those extra draws from shifting the next attempt's physical RNG. The paired API enforces separate bit generators. |

[Defaults and validation](qft_exchange.py#L425) · [Public entry points](qft_exchange.py#L732) · [Notebook settings](../QFT_Repeated_Secret.ipynb) · [Source visibility, §4](https://arxiv.org/abs/0901.0960) · [Width comparison](../validation/MODEL_NOTES.md#qft-block-size-comparison)

### Saved result example

The module returns arrays, and its callers save summaries. A noiseless replay with seed 27, 16 trials, three attempts, and no interception gave zero check errors, 16 final agreements, and a uniform Eve posterior at each of the five widths. The independent tests also compare the small-block likelihoods with a full density-matrix calculation and the width-16 scoring helpers with a dense output distribution. [Full-density tests](../validation/test_qft_study.py#L238) · [Width and dense checks](../validation/test_qft_study.py#L406)

In a second replay, 64 balanced trials shared a two-qubit exchange across ideal and Fez-based readout for 25 attempts, with $(q_z,q_x)=(0.002,0.038)$, $f=0.025$, and Eve biases $(0.1,0.9)$. The physical, ideal, and Fez RNGs used the first three children of seed 20261122 in that order. The ideal and Fez modes returned 806 and 880 check mismatches out of 6,400 checks, respectively, and both had 35 final agreements out of 64. The per-check mismatches summed exactly to the attempt counts. Both modes returned the same posterior array. These are path outputs before any alarm policy. [Saved Fez assignment rates](../results/gate_baseline_hardware.json) · [Paired-mode validation](../validation/test_qft_sweep_exchange.py#L125)

### Dependency overlap

The same Fourier transform appears in the Qiskit decoder benchmark, which builds and compiles gate circuits. This module samples product-state outcomes and needs noise-only probabilities conditioned on the disclosed checks. Sharing the circuit builder would change how those probabilities are computed. NumPy handles array operations, and SciPy already supplies the stable posterior normalization. The width-16 interpolators preserve the conditional check and readout model without materializing all reported words, a calculation that a direct FFT of the output indices would not supply. The independent and persistent interception paths have different RNG and basis-update orderings, so consolidating them requires preserving their seeded behavior. [Benchmark circuit](qft_decoder.py#L16) · [Wide check calculation](qft_exchange.py#L287) · [Path order](qft_exchange.py#L548) · [Log normalization](qft_exchange.py#L710)

## Focused QFT study

[`qft_study.py`](qft_study.py) runs one repeated-secret setting for the main sections of the QFT notebook. It fits Bob's detectors on noise-only paths, measures false alarms on a separate noise-only sample, and compares alarms and recovery on one shared attacked sample. The notebook uses the returned tables to show who acted first, Eve's posterior over time, and how many accepted keys Eve recovered. The published sweep has its own runner and also includes schedules measured in retained checks. [Repeated-secret notebook](../QFT_Repeated_Secret.ipynb) · [Published sweep](../README.md#paired-qft-readout-sweep)

### Functions and outputs

| Function | What it does | Output |
| --- | --- | --- |
| [`load_gate_baseline(path)`](qft_study.py#L34) | Loads a Gate Baseline JSON with source `hardware` or `aer`. Checks each bit's integer shot and error counts. | Assignment probabilities $(P(1\mid0),P(0\mid1))$ and the original export dictionary. |
| [`_detector_statistics(...)`](qft_study.py#L55) | Sums each available detector's increments through every attempt. Divides pooled mismatches by retained checks when a check count per attempt is supplied. | One trials × attempts score array per detector. `qft_alarm.py` also calls this helper and uses the cumulative pooled counts. |
| [`_true_bit_probabilities(paths)`](qft_study.py#L66) | Selects the posterior probability of each bit value Alice actually sent. | Trials × attempts × four bits, ordered most significant first. |
| [`_study_rows(...)`](qft_study.py#L74) | Classifies first events, counts acceptances and exposures, and computes mean checks and transmissions. | One summary row plus masks for Bob-first, correct recovery before alarm, and any Eve-first declaration. |
| [`_curve_rows(...)`](qft_study.py#L116) | Computes cumulative first-event rates and freezes each trial's displayed bit posterior at the appropriate point. | One curve row per attempt for a detector. |
| [`_path_rngs(seed_sequence)`](qft_study.py#L152) | Spawns an endpoint child sequence so readout draws do not shift the physical path RNG. | Separate `rng` and `endpoint_rng` for the exchange. This helper also serves the alarm-response runner. |
| [`_validate_study(...)`](qft_study.py#L162) | Reuses the physical path checks for width, trial count, cap, and interception probability, then requires at least four attempts. | Raises `ValueError` for invalid settings. |
| [`run_qft_study(...)`](qft_study.py#L170) | Sets up the fixed schedule and the three independent samples, fits and replays each detector, and assembles the output. | Summary and curve `DataFrame` objects, each with the false-alarm target. The module itself writes no files. |

**Dependencies.** The standard library's `json` and `pathlib.Path` load the assignment export. NumPy handles sampling, cumulative scores, and rates. pandas creates the result tables. [`qft_exchange.py`](qft_exchange.py) supplies paths, check counts, and input validation. [`qft_sweep_grid.py`](qft_sweep_grid.py#L39) supplies the percentage schedule. [`qft_sweep_scoring.py`](qft_sweep_scoring.py#L20) supplies detector labels, fitting, alarm replay, first-event rules, and costs. The sweep and two validation analyses also reuse the baseline loader. [Imports](qft_study.py#L3) · [Sweep caller](qft_sweep.py#L390) · [Confidence analysis](../validation/qft_confidence_sensitivity.py#L167) · [Information analysis](../validation/qft_conditional_information.py#L128)

The summary has 14 columns and one row per detector. Its attacked first-outcome rates divide by all attacked trials. The held-out false-alarm rate uses the noise-only sample. The accepted-key exposure rate uses accepted sessions. The curve table has 10 columns and one row per detector and attempt, starting at attempt 1. Its cumulative alarm line counts Bob-first outcomes, and its bit lines average over the entire attacked sample. The tables report point estimates. [Summary fields](qft_study.py#L95) · [Curve fields](qft_study.py#L136)

### Equations

**Load assignment errors and fit alarm rules.** For the two Z-control inputs, let $E_b$ of $N_b$ shots report the wrong bit for prepared bit $b$. The export gives the probabilities used in Equation (31).

$$
p_{01}=\frac{E_0}{N_0},\qquad p_{10}=\frac{E_1}{N_1}.
\tag{36}
$$

Let $T$ be the cap, $C$ the checks per attempt, and $D^d_{iv}$ the raw score from detector $d$ on trial $i$'s attempt $v$. For pooled errors, $D^{\rm pool}_{iv}$ counts mismatches. For the joint and prepared-state rules, Equations (16), (23), and (32) give the per-attempt scores. The study standardizes these cumulative quantities at the fixed attempt decisions from Equation (15).

$$
S_{it}^{\rm pool}=\frac{\sum_{v=1}^{t}D^{\rm pool}_{iv}}{Ct},
\qquad
S_{it}^{d}=\sum_{v=1}^{t}D^{d}_{iv},\quad d\in\{\mathrm{joint},\mathrm{prepared}\}.
\tag{37}
$$

Each detector uses the noise-only sample means and population-form standard deviations at its scheduled attempts. As in Equation (17), the fit uses the maximum standardized score across decisions, then Equations (2)–(3) calculate one cutoff and tie probability. Alarm replay uses the rule in Equation (18) with no evidence reset and a single uniform tie draw per trial, shared across decisions and detectors within each evaluation sample. [Baseline loader](qft_study.py#L34) · [Cumulative statistics](qft_study.py#L55) · [Fit and replay](qft_study.py#L233) · [Common-look moment calculation](qft_sweep_scoring.py#L206)

**Classify first outcomes.** Let $B_i$ be Bob's alarm attempt in attacked trial $i$, $D_i$ Eve's first declaration attempt at the 99% threshold, and $B_i^0$ the alarm attempt in a held-out noise-only trial. Each uses $T+1$ if the event never occurs. Let $K_i$ be Alice's key and $\widehat K_i$ Eve's declared key. The attacked outcomes are

$$
\begin{aligned}
A_i&=\mathbf1\{B_i\le T,\ B_i\le D_i\},\\
V_i&=\mathbf1\{D_i\le T,\ D_i<B_i\},\\
R_i&=V_i\,\mathbf1\{\widehat K_i=K_i\},\qquad
W_i=V_i-R_i,\qquad I_i=1-A_i-V_i.
\end{aligned}
\tag{38}
$$

Here $A_i$ is a Bob-first alarm, $R_i$ a correct Eve-first declaration, $W_i$ an incorrect Eve-first declaration, and $I_i$ an inconclusive trial. Their four sample fractions sum to one. An alarm on the same attempt as a declaration counts for Bob. A later alarm following Eve's declaration can still reject the key and stop the session. [First-event helper](qft_sweep_scoring.py#L304) · [Study outcome masks](qft_study.py#L74)

**Count noise alarms and session costs.** With $n_0$ noise-only and $n$ attacked trials, the false-alarm rate uses any noise-only alarm. Costs count complete attempts through Bob's alarm or the cap, even if Eve declared earlier.

$$
\widehat p_{\mathrm{FA}}=\frac{1}{n_0}\sum_{i=1}^{n_0}\mathbf1\{B_i^0\le T\},
\qquad H_i=\min(B_i,T),
\qquad \overline{\mathrm{checks}}=\frac{C}{n}\sum_i H_i,
\qquad \overline{\mathrm{transmissions}}=\frac{2(4+C)}{n}\sum_i H_i.
\tag{39}
$$

The factor of two counts the forward and return legs. A width-16 attempt has twelve checks and 32 transmissions. The other widths use four checks and 16 transmissions. [Cost and rate fields](qft_study.py#L84) · [Shared cost helper](qft_sweep_scoring.py#L346)

**Count exposed accepted keys.** Let $J_i$ indicate that Bob's decoded key agrees with Alice's at the cap. The focused study uses rejection on any alarm.

$$
U_i=J_i\,\mathbf1\{B_i>T\},\qquad
N_{\rm accepted}=\sum_i U_i,\qquad
N_{\rm exposed}=\sum_i U_iR_i,\qquad
\widehat p_{\rm exposed\mid accepted}=\frac{N_{\rm exposed}}{N_{\rm accepted}} .
\tag{40}
$$

The last rate is undefined when $N_{\rm accepted}=0$ and the table stores `NaN`. The exposed count includes only trials that pass final key agreement and the alarm policy. Dividing $N_{\rm exposed}$ by all attacked trials answers how often an exposed key passes in a run. [Acceptance accounting](qft_study.py#L89) · [Validation fixture](../validation/test_qft_study.py#L373)

**Build the time curves.** For bit $j$ of the true key let $k_{ij}$ be its value and let $p_{itj}$ be the bit-one marginal in Equation (35). The plot keeps each trial's last available posterior, at attempt $B_i-1$ if Bob wins, $D_i$ if Eve declares first, and $T$ if neither acts. Write this last available attempt as $L_i$.

$$
\begin{aligned}
L_i&=
\begin{cases}
B_i-1 & A_i=1,\\
D_i & V_i=1,\\
T & I_i=1,
\end{cases}
\qquad
u_{itj}=k_{ij}p_{itj}+(1-k_{ij})(1-p_{itj}),\qquad u_{i0j}=1/2,\\
\bar u_{tj}&=\frac{1}{n}\sum_i u_{i,\min(t,L_i),j},\qquad
\widehat F_{\rm alarm}(t)=\frac{1}{n}\sum_i A_i\,\mathbf1\{B_i\le t\},\qquad
\widehat F_{\rm rec}(t)=\frac{1}{n}\sum_i R_i\,\mathbf1\{D_i\le t\}.
\end{aligned}
\tag{41}
$$

An alarm on the first attempt leaves that trial at the uniform $1/2$ bit prior. An Eve-first declaration freezes the posterior at her triggering attempt even when her declared key is wrong. Freezing the bit curves applies the study's event-ordering convention to the posterior already computed by the simulator. The whole-key recovery curve counts correct declarations before alarm, while the bit curves track probabilities assigned to the four actual bit values. [Bit conversion](qft_study.py#L66) · [Curve construction](qft_study.py#L116) · [Same-attempt tie test](../validation/test_qft_study.py#L322)

### Configuration in this project

| Setting | Default in the function and notebook |
| --- | --- |
| `attempts` and `trials` | 100 attempts with decisions at 25, 50, and 100. The function uses 256 trials per sample. The notebook supplies 1,024 each for fitting, held-out noise, and attack. Custom caps use rounded-up decisions as in Equation (15). |
| `block_qubits` | 2. Supported widths are 1, 2, 4, 8, and 16. |
| `intercept_probability` and `eve_z_probabilities` | 0.025 per Eve, qubit, and leg, with Z-basis probabilities $(0.1,0.9)$. The supplied tuple requires at least one entry. The runner uses fresh basis draws and the default 99% declaration threshold from the exchange. |
| `q_z` and `q_x` | $(0.002,0.038)$ per leg. The implementation applies Pauli X at rate `q_z` and Pauli Z at rate `q_x`. |
| `compare_prepared_state` | The function defaults to false. The notebook enables it, adding the weighted detector to the pooled and joint rules. |
| `readout_errors` | The function defaults to ideal readout $(0,0)$. The notebook currently loads the saved Fez assignment export and uses the two rates in Equation (36) for all three samples. |
| `target_false_alarm` | 0.05, applied to any alarm across the scheduled noise-only decisions. The held-out rate can differ from the target. |
| `seed` | 20261122. Five child sequences separate the fit, held-out noise, attack, noise tie draws, and attack tie draws. Each path batch has its own endpoint child. |

[Function defaults](qft_study.py#L170) · [Notebook configuration](../QFT_Repeated_Secret.ipynb#L28) · [Seed allocation](qft_study.py#L203) · [Fez control export](../results/gate_baseline_hardware.json)

### Saved result example

A replay of the saved notebook settings reproduced all acceptance and exposure counts and all three printed recovery counts. Each detector had 0 correct recoveries before alarm in 1,024 attacked trials. The replay produced 3 summary rows and 300 curve rows. For each detector, the final curve values matched the corresponding summary rates. [Saved notebook outcomes](../QFT_Repeated_Secret.ipynb) · [Fez control counts](../results/gate_baseline_hardware.json)

| Detector | Held-out false alarms / 1,024 | Bob alarmed first / 1,024 attacked | Accepted keys | Exposed accepted keys |
| --- | ---: | ---: | ---: | ---: |
| Pooled check errors | 44 | 546 | 258 | 0 |
| Joint-check surprisal | 41 | 574 | 248 | 0 |
| Prepared-state check errors | 45 | 564 | 252 | 0 |

### Dependency overlap

The module already reuses the shared alarm replay, first-event helper, and cost calculation. The sweep's higher-level summary also handles retained-check schedules and reset policies. The focused study adds detector-specific bit curves and uses only complete attempts, so a replacement would need to preserve those outputs. Standard-library JSON parsing supplies the baseline data, while the local loader enforces the expected source and count format. [Shared replay](qft_sweep_scoring.py#L234) · [Sweep summary](qft_sweep_scoring.py#L392) · [Baseline validation](qft_study.py#L34)

The pooled rate and count are related by a fixed positive factor at each decision, so they have the same standardized scores in exact arithmetic. Changing the calculation can affect floating-point cutoff comparisons. In a seeded fixture of 32 trials with decisions at attempts 4, 7, and 13, replacing the pooled rate with counts changed one trial's first alarm. Preserve the focused runner's rate calculation for exact replay. [Pooled statistics](qft_study.py#L55) · [Cutoff comparisons](qft_sweep_scoring.py#L260)

## QFT sweep grid

[`qft_sweep_grid.py`](qft_sweep_grid.py) defines which settings the sweep runs, how settings share noise-only calibration, and how to select Bob's decision times. By default it reads the published setting order from the saved manifest. A named profile expands to a Cartesian product of editable physical settings. The runner uses those settings for both readout modes and handles simulation, fitting, checkpoints, and publication. [Published manifest](../results/qft_readout_sweep/manifest.json) · [Runner entry point](qft_sweep.py#L354)

### Functions and outputs

| Function or property | What it provides |
| --- | --- |
| [`percentage_looks(horizon, percentages)`](qft_sweep_grid.py#L39) | A sorted, unique integer array of rounded-up decision positions, clipped to the horizon. Positions can be attempts or retained checks. |
| [`random_looks(rng, trials, attempts, look_range)`](qft_sweep_grid.py#L44) | One row of decision positions per trial. It draws a total decision count, samples distinct earlier attempts, and pads shorter rows with the cap. |
| [`SweepSetting`](qft_sweep_grid.py#L56) | A frozen record for one physical setting and its confirmation flag, used for both readout modes. |
| [`SweepSetting.__post_init__()`](qft_sweep_grid.py#L71) | Builds the stable setting ID when the record is created. |
| [`SweepSetting.physical_parameters`](qft_sweep_grid.py#L77) | A tuple of normalized physical values, the schedule label, and the secret-model label. Custom-grid duplicate detection uses this tuple. |
| [`SweepSetting.schedule`](qft_sweep_grid.py#L87) | The label `proposal_checks` for proposal settings or `attempts` for the other studies. The scorer builds the actual decision arrays. |
| [`SweepSetting.eve_count`](qft_sweep_grid.py#L91) | The number of Eves, inferred from the length of their basis-probability tuple. |
| [`SweepSetting.calibration_name`](qft_sweep_grid.py#L95) | The base name for shared noise-only fitting and evaluation, from the study family, width, cap, and channel rates. |
| [`SweepSetting.fields(compact=...)`](qft_sweep_grid.py#L101) | Twelve columns in the order defined by `SETTING_FIELDS`. Eve's basis probabilities are serialized as a JSON array string. The runner uses compact strings in result rows and `compact=False` in manifests. |
| [`_published_settings()`](qft_sweep_grid.py#L114) | Reconstructs settings from the saved manifest in its original order. It checks the recomputed IDs, Eve counts, allowed study names, total count, and ID uniqueness. |
| [`group_settings(settings)`](qft_sweep_grid.py#L133) | Groups compatible settings by a final calibration name and puts wider or larger groups first for job scheduling. |
| [`build_settings(profile_name)`](qft_sweep_grid.py#L152) | Loads the published design for `None`, or validates and expands a named profile. Rejects an empty expansion and duplicate physical tuples. |

**Dependencies and callers.** NumPy handles schedule arithmetic and random draws. The standard library supplies the Cartesian product, frozen dataclass, JSON and path handling, SHA-256, and grouping counts. [`alarm_statistics.py`](alarm_statistics.py#L7) supplies percentage rounding. The module has no command-line entry point or file writer. The sweep CLI imports the profile and grouping functions. The scorer and focused studies reuse the schedule helpers, and the finite-calibration script builds a `SweepSetting` directly. [Imports](qft_sweep_grid.py#L3) · [Scorer's schedule builder](qft_sweep_scoring.py#L109) · [Focused study](qft_study.py#L204) · [Alarm-response schedules](qft_alarm.py#L29) · [Finite-calibration setting](qft_calibration.py#L27)

### Equations

**Expand the custom profile.** Let $W,T,Q,E,F,\Lambda$ be the width, attempt-cap, noise-profile, Eve-coalition, interception-probability, and redraw-probability axes. Each member of $E$ is an ordered tuple of Eve Z-basis probabilities. The builder preserves the axis order shown in the product, with redraw probability varying fastest.

$$
\mathcal G=W\times T\times Q\times E\times F\times\Lambda,
\qquad |\mathcal G|=|W|\,|T|\,|Q|\,|E|\,|F|\,|\Lambda|,
\qquad N_{\mathrm{Eve}}=\lvert(r_1,\ldots,r_k)\rvert=k .
\tag{42}
$$

The product size gives the output count for a valid profile. A change of only the display label for otherwise identical noise rates leaves the physical tuple unchanged, so the builder rejects that duplicate. The runner applies one false-alarm target and readout baseline per run, outside this product. [Editable profile](qft_sweep_grid.py#L14) · [Custom grid validation](qft_sweep_grid.py#L152) · [Runner options](qft_sweep.py#L379)

**Identify settings and share calibration.** Write $s$ for the study tag and $n_{\mathrm{label}}$ for the noise label. With `uniform_repeated_4bit` as the secret-model label $M$, and $L$ the schedule label from the setting, the physical tuple and grouping key are

$$
\begin{aligned}
P&=(w,T,q_z,q_x,(r_1,\ldots,r_k),f,\lambda,L,M),\\
\mathrm{ID}&=\texttt{setting-}\ \Vert\
\operatorname{hex}\big(\operatorname{SHA256}(\operatorname{compactJSON}(s,n_{\mathrm{label}},P_1,\ldots,P_9))\big)_{1:20},\\
G&=\bigl(c,w,T,q_z,q_x,\mathbf1\{s\in\{\mathrm{stress},\mathrm{mixed}\}\}\bigr),
\qquad c=\begin{cases}\mathrm{proposal}&s=\mathrm{proposal},\\
\mathrm{attempts}&\text{otherwise}.\end{cases}
\end{aligned}
\tag{43}
$$

The ID includes the display label for compatibility with the published grid. Confirmation adds trials to the same ID. Different Eve coalitions, hit probabilities, and redraw probabilities share calibration when their $G$ keys match, because the calibration paths use noise only. If the same base name appears with both schedule catalogs, the code appends `:fixed` and `:extended`. This preserves the original names when only one catalog is present. These names feed the stable fitting and holdout seeds. Groups sort descending by $(\mathbf1\{w\ge8\},\lvert G_{\rm members}\rvert\, w\,T)$, preserving input order when that priority ties. [Identity](qft_sweep_grid.py#L71) · [Grouping and order](qft_sweep_grid.py#L133) · [Seed derivation](qft_sweep.py#L46)

**Schedule Bob's decisions.** For positive integer horizon $H$ and a set of fractions $\mathcal P$, the rounded positions are

$$
\mathcal L(H,\mathcal P)=\operatorname{sortunique}
\left\{\min(H,\max(1,\lceil Hp\rceil)):p\in\mathcal P\right\}.
\tag{44}
$$

The default $\mathcal P=\{0.25,0.5,1\}$ includes the cap. A fraction list supplied directly to this helper needs an entry reaching the cap to give a guaranteed final decision. For random schedules, Equation (15) applies with $K_i$ drawn uniformly from the inclusive range. The helper samples $\min(K_i,T)-1$ distinct earlier attempts without replacement from $1,\ldots,T-1$. It keeps the result in increasing order and uses $T$ for the final decision and every remaining pad position. The replay skips repeated pad positions. [Schedule generators](qft_sweep_grid.py#L39) · [Replay padding](qft_sweep_scoring.py#L250)

| Study tag | Catalog the scorer builds |
| --- | --- |
| `proposal` | Final-only and 25/50/100% decisions for each of the retained-check budgets 20, 50, and 100 that fits within the horizon. Plus the 25/50/100% attempt schedule converted to retained checks. With a 100-attempt cap that schedule evaluates at 100, 200, and 400 checks. |
| `stress`, `mixed` | Four attempt schedules. The common 25/50/100%, the 10/50/90/100%, the last two attempts, and a random two-to-four-decision schedule including the cap. |
| `width`, `custom` | The fixed 25/50/100% schedule in attempts. |

[Scorer's full catalog](qft_sweep_scoring.py#L109) · [Truncation and units test](../validation/test_qft_sweep_exchange.py#L78)

### Configuration in this project

| Setting | Current value and source |
| --- | --- |
| Default grid | With no CLI `--profile`, read `results/qft_readout_sweep/manifest.json`. The published studies include widths 1, 2, 4, 8, and 16. |
| Named `comparison` profile | Widths $(2,4)$, cap 100, reference noise $(0.002,0.038)$, one coalition $(0.1,0.9)$, interception probabilities $(0.005,0.01,0.025)$, and redraw probability 1. These axes give six settings. |
| Custom profile limits | Built-in integer widths of 1, 2, or 4 qubits per block and integer caps of at least four attempts. The link rates are nonnegative and sum to at most one. Each coalition has at least one Eve and every basis, hit, and redraw probability lies in $[0,1]$. |
| Run-wide calibration inputs | Both modes use the same physical settings. The current profile uses a 0.05 noise-only any-alarm fitting target and the saved Fez assignment export for informed readout. The runner accepts `--target-false-alarm` and `--gate-baseline` overrides. |
| Random look defaults | Two to four total decisions including the cap. Each caller supplies the generator. The sweep derives the schedule seed from the relevant setting or calibration group name and the purpose of the draw. |

[Profile defaults](qft_sweep_grid.py#L14) · [Custom limits](qft_sweep_grid.py#L157) · [CLI inputs](qft_sweep.py#L354) · [Schedule-seed allocation](qft_sweep.py#L170)

### Saved result example

The loader rebuilt all 1,251 settings in saved order and reproduced every manifest setting field with `fields(compact=False)`. The validation suite independently pins both the setting-ID order and the 31-group processing order with hashes. The six custom comparison settings fell into two groups, one per block width. [Saved manifest](../results/qft_readout_sweep/manifest.json) · [Order checks](../validation/test_qft_sweep_exchange.py#L28)

| Published study | Physical settings | Calibration groups |
| --- | ---: | ---: |
| Proposal | $2$ widths × $1$ cap × $10$ noise profiles × $9$ coalitions × $3$ interception rates × $2$ redraw rates = 1,080 | 20 |
| Stress | $2$ widths × $4$ caps × $5$ X-only coalitions × $4$ interception rates = 160 | 8 shared with mixed |
| Mixed basis | $2$ widths × $4$ caps at one two-Eve setting = 8 | Same 8 as stress |
| Width extension | One setting each at widths 1, 8, and 16 = 3 | 3 |

The manifest records two readout modes for these 1,251 settings. The runner's campaign counts $1{,}251\times1{,}024+4\times9{,}216=1{,}317{,}888$ paired attacked sessions. The four confirmation settings keep their screening paths and add an independent cohort. The grid replay checks design and ordering from the manifest. [Campaign counts](qft_sweep.py#L254) · [Published cohort notes](../README.md#paired-qft-readout-sweep)

### Dependency overlap

The standard library supplies the Cartesian product and stable hash. The project code adds normalized duplicate checks, serialization, and the calibration grouping rules. BB84 and QFT share percentage rounding. QFT clips and deduplicates decision positions, while BB84 keeps duplicate positions in a custom schedule. The sweep records the source file hash in the run plan, so a refactor can change the checkpoint fingerprint even when the data reproduce. [BB84 schedule calculation](bb84.py#L300) · [Source hashing](qft_sweep.py#L249) · [Plan fingerprint](qft_sweep.py#L298)

## QFT sweep scoring

[`qft_sweep_scoring.py`](qft_sweep_scoring.py) takes completed exchange paths and fits one alarm rule per detector and schedule on noise-only data. It replays those rules on held-out noise-only and attacked paths and produces counts for each readout mode, matched counts across modes, and counts by secret. The sweep supplies common decision schedules and tie draws so that the paired counts compare the same underlying trials. [Exchange paths](qft_exchange.py#L763) · [Sweep calls](qft_sweep.py#L170)

### Functions and outputs

| Function or class | What it provides |
| --- | --- |
| [`detector_arrays(dataset)`](qft_sweep_scoring.py#L33) | Yields the pooled, joint, and prepared-state detector arrays present in the dataset, in that order. |
| [`Schedule`](qft_sweep_scoring.py#L38) | A named schedule whose decision positions are in attempts or retained checks, with a budget in the same units. |
| [`AlarmRule`](qft_sweep_scoring.py#L48) | Noise-only means and scales by evidence length, one schedule-wide cutoff, and its exact-tie probability. |
| [`ReplayResult`](qft_sweep_scoring.py#L58) | Per-trial first alarm position, rejection flag, and whether any interim reset occurred. |
| [`recovery_declarations(...)`](qft_sweep_scoring.py#L67) | Returns Eve's earliest confidence-threshold attempt and the most probable key there. Uses the attempt cap plus one and guess `-1` if she never declares. |
| [`prepare_scoring_paths(...)`](qft_sweep_scoring.py#L78) | Converts the shared posterior to declaration fields for attacked paths and maps proposal check increments to the scorer's detector fields. The sweep, finite-calibration, and conditional-information runners use the adapter. |
| [`_field(...)`](qft_sweep_scoring.py#L98) | Reads a setting value from a dictionary or a setting object. |
| [`_constant_schedule(...)`](qft_sweep_scoring.py#L104) | Repeats a fixed schedule for every trial and returns an independent array. |
| [`make_schedule_catalog(...)`](qft_sweep_scoring.py#L109) | Builds the catalog for a study using the QFT grid's schedule helpers. Skips retained-check budgets beyond the physical horizon. |
| [`make_tie_draws(...)`](qft_sweep_scoring.py#L152) | Spawns one random stream per schedule in sorted key order and prepares one uniform per trial plus enough new draws for resets. |
| [`_prefixes(...)`](qft_sweep_scoring.py#L164) | Cumulatively sums finite increments and counts positive infinities separately. Rejects empty, nonmatrix, NaN, or negative-infinite inputs. |
| [`_null_moments(...)`](qft_sweep_scoring.py#L178) | Computes the noise-only mean and population standard deviation at each evidence length from paths with finite evidence through that length. |
| [`fit_alarm_rule(...)`](qft_sweep_scoring.py#L193) | Fits a single rule to the maximum standardized score over the scheduled decisions in each fit trial. |
| [`fit_rules(...)`](qft_sweep_scoring.py#L218) | Fits an `AlarmRule` per detector and schedule, sharing each detector's noise-only moments across schedules. |
| [`replay_alarm(...)`](qft_sweep_scoring.py#L234) | Applies one rule to every trial at its scheduled decisions, optionally discarding evidence after interim alarms. |
| [`replay(...)`](qft_sweep_scoring.py#L284) | Prepares the prefixes once per detector and returns replay results keyed by detector, schedule, and policy. |
| [`first_events(...)`](qft_sweep_scoring.py#L304) | Returns Bob-first and Eve-first masks, giving Bob same-position ties within the budget. |
| [`_event_masks(...)`](qft_sweep_scoring.py#L312) | Converts declaration attempts into the schedule units and builds the first-event, any-alarm, and full-session acceptance masks. |
| [`mean_attempt_costs(...)`](qft_sweep_scoring.py#L346) | Converts completed attempts into mean retained checks and qubit transmissions over both legs. |
| [`_costs(...)`](qft_sweep_scoring.py#L353) | Applies the policy's stopping point and calculates costs in attempt or check-budget units. |
| [`_row_prefix(...)`](qft_sweep_scoring.py#L370) | Supplies the setting, detector, schedule, policy, check budget if applicable, and fit-size columns. |
| [`_event_counts(...)`](qft_sweep_scoring.py#L383) | Tallies each available event mask, optionally within a selected subset of trials. Preserves missing outcomes. |
| [`summarize_mode(...)`](qft_sweep_scoring.py#L392) | Returns summary row dictionaries and the attacked-trial masks for one readout mode. |
| [`summarize_paired(...)`](qft_sweep_scoring.py#L421) | Returns both, ideal-only, hardware-only, and neither counts for each of six outcomes on matched trials. |
| [`summarize_by_secret(...)`](qft_sweep_scoring.py#L460) | Returns one attack-count row for each of the 16 secret values per supplied replay key and mode, including zero-trial strata. |

**Dependencies and callers.** NumPy provides cumulative sums, per-trial indexing, random streams, and mask counts. The standard library's frozen dataclasses describe schedules and results. [`alarm_statistics.py`](alarm_statistics.py) supplies standardization, the randomized empirical cutoff, and the exact-tie alarm decision. [`qft_exchange.py`](qft_exchange.py) supplies the declaration threshold, its validation, and the check counts. [`qft_sweep_grid.py`](qft_sweep_grid.py) supplies the schedule generators and study families. The focused QFT, alarm-response, and calibration runners also use the shared scorer. The module returns arrays and row dictionaries. The sweep runner adds the cohort labels and writes the result tables. [Imports](qft_sweep_scoring.py#L8) · [Focused runner](qft_study.py#L240) · [Alarm response](qft_alarm.py#L37) · [Calibration replay](qft_calibration.py#L171) · [Saving by cohort](qft_sweep.py#L289)

### Equations

**Accumulate and fit the evidence.** Let $d_{iv}$ be a detector increment for trial $i$ at check or attempt $v$, in the schedule's units. The scorer stores the finite sum and the number of impossible outcomes separately.

$$
P_i(t)=\sum_{\substack{v\le t\\d_{iv}<+\infty}}d_{iv},
\qquad Q_i(t)=\sum_{v\le t}\mathbf1\{d_{iv}=+\infty\},
\qquad P_i(0)=Q_i(0)=0 .
\tag{45}
$$

At evidence length $t$, the noise-only means and population standard deviations in Equation (17) use fit trials with $Q_i(t)=0$. Both moments are zero if that subset is empty. At scheduled decisions, trials with $Q_i(t)>0$ score as $+\infty$. For each trial the rule takes the maximum of the standardized scheduled scores, then fits a cutoff and tie probability using Equations (1)–(3). The 5% default targets any noise-only alarm for one fitted rule. A random schedule pools the sampled decision patterns. The held-out paths estimate the realized rate. Direct callers can supply cumulative totals or precomputed moments to preserve their existing score calculations. [Prefixes and moments](qft_sweep_scoring.py#L164) · [Schedule-wide fit](qft_sweep_scoring.py#L193)

**Replay a rule after each decision.** Let $r_i$ be the last reset position before a decision at $t$, or zero at the start. The window length is $h=t-r_i$. The replay standardizes the new evidence with the fitted moments for length $h$.

$$
E_i(t)=
\begin{cases}
+\infty & Q_i(t)-Q_i(r_i)>0,\\
P_i(t)-P_i(r_i) & \text{otherwise},
\end{cases}
\qquad Z_i(t)=z\big(E_i(t);\mu_h,\sigma_h\big).
\tag{46}
$$

An alarm occurs above the cutoff or at an exact tie when the current uniform draw falls below the fitted tie probability. The sweep reuses that draw until an interim reset advances to the next. The alarm-response notebook instead indexes the new draw by the decision position that triggered the reset. Repeated padding positions are skipped. Reject-on-alarm rejects at the first alarm. Reset clears the evidence after an interim alarm, keeps the first alarm recorded, and rejects only on an alarm at the budget. The cutoff stays fixed after resets. Its fitting target governs the first noise-only alarm, and the scorer separately measures how frequently reset-policy trials end in rejection. [Tie draws](qft_sweep_scoring.py#L152) · [Replay](qft_sweep_scoring.py#L234) · [Notebook reset option](qft_alarm.py#L37)

**Convert timing and count accepted keys.** Eve declares after a full attempt once her most probable key reaches the threshold, as in Equation (20). For a declaration at attempt $D_i$, set $D_i'=4D_i$ for the proposal's retained-check units and $D_i'=D_i$ for attempt units. Let $B_i$ be the first recorded alarm, $b$ the budget, $J_i$ final key agreement, $J_i^{\mathrm{rej}}$ the replay's rejection flag, and $\widehat K_i$ Eve's declared key. With $K_i$ Alice's actual key, the masks use

$$
\begin{aligned}
\mathrm{BobFirst}_i&=\mathbf1\{B_i\le b,\ B_i\le D_i'\},\\
\mathrm{RecoveredBeforeAlarm}_i&=\mathbf1\{D_i'\le b,\ D_i'<B_i,\ \widehat K_i=K_i\},\\
\mathrm{Accepted}_i&=J_i(1-J_i^{\mathrm{rej}}),\\
\mathrm{Exposed}_i&=\mathrm{Accepted}_i\,\mathbf1\{D_i'\le b,\ \widehat K_i=K_i\}.
\end{aligned}
\tag{47}
$$

The any-alarm mask separately counts $B_i\le b$, including alarms after Eve declares. The first-outcome masks partition trials into Bob first, correct or incorrect Eve-first declaration, and neither event by the cap. The simulator checks key agreement at the full exchange cap, so earlier check-budget rows leave agreement, acceptance, and exposure missing. Reset can expose a key that Eve recovers after Bob's first alarm if the final check and agreement both pass. Noise-only rejection counts track the alarm policy. [Declaration extraction](qft_sweep_scoring.py#L67) · [Event masks](qft_sweep_scoring.py#L304) · [Noise counts](qft_sweep_scoring.py#L406)

**Count transmissions.** Let $H_i=B_i$ for a trial rejected under the reject policy, and $H_i=b$ otherwise. For attempt units, use Equation (39). With a check-unit schedule and $w$ qubits per block, the proposal layout has $w/2$ checks per block. The scorer includes the entire last block even when Bob stops at a check within it.

$$
\mathrm{checks}_i=H_i,\qquad
\mathrm{qubits\ sent}_i=2w\left\lceil\frac{H_i}{w/2}\right\rceil
\qquad\text{for retained-check schedules.}
\tag{48}
$$

Both costs average over the attacked sample. An interim reset keeps the exchange running to the cap. [Cost functions](qft_sweep_scoring.py#L346)

**Reconcile the tables.** For one outcome and two aligned Boolean masks, let $I_i$ and $F_i$ indicate the event with ideal and Fez-informed readout. For $n$ matched trials, their four joint counts obey

$$
\begin{aligned}
n_{11}&=\sum_i I_iF_i,& n_{10}&=\sum_i I_i-n_{11},\\
n_{01}&=\sum_i F_i-n_{11},& n_{00}&=n-n_{11}-n_{10}-n_{01},\\
\widehat p_{\rm Fez}-\widehat p_{\rm ideal}&=(n_{01}-n_{10})/n.
\end{aligned}
\tag{49}
$$

The exported labels are `both`, `ideal_only`, `hardware_only`, and `neither`. Each comparison matches the same detector, schedule, policy, and fit size. Summing the appropriate two cells recovers each mode's marginal count in the summary table. The function checks matching replay keys and one Boolean value per shared trial. It relies on the caller to keep trials in the same order. The per-secret table counts the same attack masks within each key value $k$ by summing $\mathbf1\{K_i=k\}$ times the event indicator. Across all 16 key values, those counts add back to the matching summary row. The combined cohorts already include their screening paths. [Paired counts](qft_sweep_scoring.py#L421) · [Counts by secret](qft_sweep_scoring.py#L460) · [Cohort construction](qft_sweep.py#L119)

### Configuration in this project

| Setting | How the scorer uses it |
| --- | --- |
| Detector fields | Pooled check errors, joint-check surprisal, and prepared-state check errors. It uses whichever supported arrays the caller provides. |
| False-alarm and declaration thresholds | Default noise-only any-alarm target 0.05 and Eve confidence 0.99. The sweep supplies its fitting target. The declaration helper accepts a confidence override for sensitivity runs. |
| Schedules and policy | Catalog from the study tag, as in the [grid walkthrough](#qft-sweep-grid). The paired runner includes reset only for `stress` and `mixed`. The finite-calibration runner uses reject only. |
| Random tie draws | The sweep creates per-schedule tie draws separately for held-out noise and attack. Each set is shared across the associated readouts, detectors, policies, and fit sizes. |
| Sample sizes | The runner supplies 1,000- and 10,000-trial fits for proposal settings and 4,096-trial fits for extensions. It supplies 4,096 noise-only holdout trials per calibration group and 1,024 screening attacks per setting, with 10,240 attacks in each of the four combined cohorts. |
| Per-secret export | The sweep selects the largest fit size and the fixed 25/50/100% attempt schedule with rejection on alarm. The scorer tallies the replay keys it is given. |

[Scoring defaults](qft_sweep_scoring.py#L20) · [Runner sizes](qft_sweep.py#L38) · [Policy selection and shared draws](qft_sweep.py#L178) · [By-secret selection](qft_sweep.py#L204)

### Saved result example

All 49,515 saved paired rows reconcile with the two corresponding mode rows across the six paired outcomes. All 120,480 by-secret rows sum back to their 7,530 matching mode rows for the recorded attack counts. The published prepared-state comparison on the fixed attempt schedule has 1,105,920 matched trials at the 10,000-trial fit size. Correct recovery before alarm occurred in both modes on 104 trials, only in ideal on 40, and only in Fez-based readout on 14. The marginal counts are 144 ideal and 118 Fez-based. [Mode summaries](../results/qft_readout_sweep/summary.csv.gz) · [Matched counts](../results/qft_readout_sweep/paired.csv.gz) · [By-secret counts](../results/qft_readout_sweep/by_secret.csv.gz) · [Published row filter](../validation/MODEL_NOTES.md#qft-sweep-uncertainty)

### Dependency overlap

The QFT runners already share the prefix/replay and cutoff logic. NumPy supplies the reductions, while project code defines schedule maxima, resets, and exact ties. Replacing the finite-sum and impossibility-count prefixes with a single cumulative sum would make some reset windows subtract $+\infty$ from itself. Any future scorer edit changes the sweep plan fingerprint because the runner hashes its source. [Prefix handling](qft_sweep_scoring.py#L164) · [Source hashing](qft_sweep.py#L249)

## Resumable QFT sweep

[`qft_sweep.py`](qft_sweep.py) is the command-line runner for the paired repeated-secret sweep. It expands the chosen grid, runs one worker task per calibration group, and checkpoints the complete results for each attack setting. After every setting finishes, it publishes the summary, paired, and by-secret tables together. It runs locally. The hardware baseline supplies Bob's two assignment probabilities from a saved export. [Sweep commands](../README.md#paired-qft-readout-sweep) · [Saved input](../results/gate_baseline_hardware.json)

### Functions and outputs

| Function | What it does |
| --- | --- |
| [`_stable_seed(seed, name, purpose)`](qft_sweep.py#L46) | Derives a NumPy seed sequence from a base seed and the labels for the setting or group and the purpose of the draw. |
| [`_raw_paths(...)`](qft_sweep.py#L51) | Generates both readout modes from shared physical paths. Attacked paths include Eve's posterior. The caller selects whether to request per-check increments. |
| [`_paths(...)`](qft_sweep.py#L71) | Prepares paired paths for scoring. Extracts Eve's declaration and guess from the posterior and exposes the per-check increments for proposal settings. |
| [`_attack_batch_seeds(trials)`](qft_sweep.py#L86) | Yields the purpose and seed for screening and each added confirmation batch in trial order. |
| [`_attack_cohort(...)`](qft_sweep.py#L93) | Generates the requested screening or combined cohort at the supplied Eve declaration threshold. Can reuse an existing screening cohort when appending the additional batches. |
| [`_attack_paths(setting, readout)`](qft_sweep.py#L119) | Yields the screening cohort and, for a confirmation setting, a combined cohort containing screening and nine extra independently seeded batches. |
| [`_final_write(path, content)`](qft_sweep.py#L128) | Writes plain or compressed JSON to a temporary sibling file and replaces the destination after writing completes. |
| [`_run_jobs(...)`](qft_sweep.py#L138) | Submits one process-pool task per group and yields each group's result when it completes. |
| [`_pilot_group(...)`](qft_sweep.py#L146) | Times 256 noise-only and 256 attacked paths for a representative group setting, verifies matching Eve outputs and balanced secrets, checks for NaN joint scores in fit paths, and estimates full-group time. |
| [`_fit(...)`](qft_sweep.py#L170) | Builds the fitting schedules and fits a separate set of rules for each readout mode. |
| [`_replay(...)`](qft_sweep.py#L178) | Builds evaluation schedules and tie draws, shares them across modes and fits, and applies the configured policies. |
| [`_score_attack(...)`](qft_sweep.py#L204) | Produces one cohort's mode summaries and paired counts at each fit size. It also produces by-secret rows for the largest fit and the fixed attempt schedule with rejection on alarm. |
| [`_manifest(...)`](qft_sweep.py#L227) | Records the exact settings, source and baseline hashes, software versions, seeds, sample counts, and readout provenance. |
| [`_group_run(...)`](qft_sweep.py#L271) | Skips existing setting checkpoints, fits and evaluates the shared noise-only rules if needed, then checkpoints each newly completed setting. Returns completed and total counts for the group. |
| [`_plan_fingerprint(manifest)`](qft_sweep.py#L298) | Hashes the sorted-key manifest JSON for run-directory and publication identity. |
| [`_matching_publication(...)`](qft_sweep.py#L302) | Checks that an existing publication has the expected fingerprint, result table names, and matching compressed-file hashes. |
| [`_compile_outputs(...)`](qft_sweep.py#L314) | Reads checkpoints in setting order, writes all three compressed CSVs and a result manifest to a staging directory, and publishes that directory with a rename. |
| [`main()`](qft_sweep.py#L354) | Parses the CLI, resolves the run plan, starts the pilot or resumes the sweep, and publishes completed results. |

**Dependencies.** The standard library provides the CLI, process pool, timing, paths, staging, JSON/gzip, and SHA-256. NumPy supplies seed sequences and array operations. pandas serializes the result tables. The runner records Python, NumPy, pandas, and SciPy versions in the manifest. [`qft_sweep_grid.py`](qft_sweep_grid.py) supplies the grid and calibration groups, [`qft_exchange.py`](qft_exchange.py#L763) supplies the paired physical paths, [`qft_study.py`](qft_study.py#L34) loads the baseline, and [`qft_sweep_scoring.py`](qft_sweep_scoring.py) fits and replays the rules and tallies the outcomes. [Imports](qft_sweep.py#L7) · [Version and source provenance](qft_sweep.py#L249)

### Equations

**Derive and share draws.** For group or setting name $n$ and a purpose string $p$, take the first 16 bytes of the SHA-256 digest of the UTF-8 string `n/p` and interpret them as four little-endian unsigned 32-bit integers $d_1,\ldots,d_4$. With base seed $s$, the runner starts the sequence

$$
\operatorname{SeedSequence}\big([s,d_1,d_2,d_3,d_4]\big).
\tag{50}
$$

A path sequence spawns three children, for the physical exchange, ideal endpoint, and Fez-informed endpoint. Fit and holdout paths are keyed by calibration group. Attack paths are keyed by setting ID. The screening cohort uses the main seed and purpose `attack`. Extra confirmation batches use the confirmation seed and numbered purposes `confirm-0` through `confirm-8`. The attack schedule draw is keyed by batch offset, preserving the screening schedule when the extra batches are appended. Both readouts share the draw arrays for a given replay. [Seed derivation](qft_sweep.py#L46) · [Confirmation cohorts](qft_sweep.py#L119) · [Replay draws](qft_sweep.py#L178)

**Size the samples.** A setting uses $B=1{,}024$ screening paths. A confirmation setting reaches $C=10{,}240$ paths by appending $C-B$ new paths to its original screening cohort. With $N$ settings, $N_c$ confirmation settings, and a set of fit sizes $\mathcal F_g$ for group $g$, the unique paired attack count and the noise-only path count per group are

$$
N_{\rm attack}=NB+N_c(C-B),\qquad
N_{{\rm noise},g}=\sum_{m\in\mathcal F_g}m+4{,}096 .
\tag{51}
$$

The published design gives 1,317,888 paired attack paths. Adding the screen and combined export counts for confirmation settings would count the screening paths twice. Attacked batches balance the 16 keys. The holdout is reused across fitting sizes and attack settings in its group. [Campaign counts](qft_sweep.py#L254) · [Paths and per-group fitting](qft_sweep.py#L71) · [Group holdout](qft_sweep.py#L271)

**Estimate runtime and apply the deadline.** The pilot chooses the setting with the largest tuple of Eve count, whether bases persist, and interception probability in each group. Let $t_{g,f}$ and $t_{g,a}$ be its elapsed times for generating $m_p=256$ noise-only and attacked paths. Let $N_{g,a}$ be Equation (51)'s unique attack count within that group. The estimate is

$$
\widehat t_g=\frac{t_{g,f}N_{{\rm noise},g}+t_{g,a}N_{g,a}}{m_p},
\qquad
\widehat T_{\rm hours}=\frac{1.5}{3{,}600}\max_j L_j .
\tag{52}
$$

In the second expression, $L_j$ are the estimated worker loads after assigning groups from largest to smallest estimate to the currently least-loaded worker. The timed samples cover path generation. Fitting, replay, and publication add work beyond those samples. The pilot estimates the full grid even when some settings already have checkpoints. During a production run the deadline is the start time plus the requested hours. Workers check it at group entry and before starting each pending setting. Work already started can finish and checkpoint after that time. [Pilot timing](qft_sweep.py#L146) · [Worker estimate](qft_sweep.py#L405) · [Deadline checks](qft_sweep.py#L271)

**Identify a run and publish it.** Let $M$ be the run manifest before result metadata is added. The fingerprint and checkpoint directory are

$$
P=\operatorname{SHA256}(\operatorname{JSON}_{\rm sorted\ keys}(M)),
\qquad
\mathrm{run\ directory}=\mathrm{work\ directory}/\operatorname{hex}(P)_{1:16}.
\tag{53}
$$

A new source, baseline, profile, or fitting target can produce a new plan. The pilot filename also includes the worker count, and its contents verify that count and the full fingerprint. Changing the time budget or destination leaves the simulation fingerprint intact. Each setting checkpoint uses its setting ID as the filename inside the plan directory. A worker treats that checkpoint's presence as completion. At publication the runner checks that each expected table in the checkpoint is nonempty and that its rows carry that setting's ID. Schema and cross-table reconciliation are separate checks. New publications include compressed-file hashes and row totals. A matching publication can be reused. [Manifest construction](qft_sweep.py#L227) · [Fingerprint and pilot](qft_sweep.py#L395) · [Checkpoint ingestion and publication](qft_sweep.py#L314)

### Configuration in this project

| Setting | Default and effect |
| --- | --- |
| `--work-dir` and `--output` | Required work-directory root and optional publication directory. Output defaults to `results/` inside the plan directory. Both locations must be outside the checked-in publication. |
| `--profile` | Omit to use the 1,251 settings in the published manifest. Use `comparison` for the six-setting editable profile. |
| `--gate-baseline` | Uses the profile's hardware export or the saved Fez export unless overridden. The CLI requires a hardware-source export. The loader uses single-qubit assignment counts. |
| `--target-false-alarm` | Uses the profile target or 0.05 unless overridden. This is the fitted probability of any noise-only alarm across the schedule. |
| `--workers`, `--hours`, `--pilot` | Four workers and a 24-hour production time budget by default. Run the pilot for the same plan, work root, and worker count before starting or resuming. |
| Seeds, fit sizes, and cohorts | Main seed 20261122, confirmation seed 20261123. The proposal uses fits of 1,000 and 10,000 paths. Extensions and custom settings use 4,096. Each group uses 4,096 holdout paths. Screening uses 1,024 paths and each combined confirmation cohort uses 10,240. |
| Policy and by-secret settings | Reset replay is enabled for the stress and mixed studies. The by-secret result uses the largest available fit, fixed 25/50/100% attempt schedule, and rejection on alarm. |

[Runner constants](qft_sweep.py#L33) · [CLI and pilot requirements](qft_sweep.py#L354) · [Policy and export selection](qft_sweep.py#L178)

### Saved result example

The checked-in full-sweep manifest records 1,251 settings and 99,030 summary rows, 49,515 paired rows, and 120,480 by-secret rows. That historical manifest supplies the default grid. The current runner adds the plan fingerprint and result-file hashes when publishing a new run. [Published manifest](../results/qft_readout_sweep/manifest.json) · [Current publication fields](qft_sweep.py#L341)

A temporary run of the six-setting `comparison` profile used two workers and the saved Fez export. The pilot and full run produced six checkpoints and 36 summary, 18 paired, and 576 by-secret rows. Running again against the same publication reported that the results were already saved. Removing one temporary checkpoint and resuming to a second destination restored its JSON content exactly and reproduced the three compressed CSVs and manifest byte for byte. The recorded file hashes verified. [Comparison profile](qft_sweep_grid.py#L14) · [Checkpoint loop](qft_sweep.py#L271) · [Publication regression test](../validation/test_qft_sweep_exchange.py#L298)

### Dependency overlap

The early publication check in the CLI avoids starting a sweep when results already exist. The publication-time check also protects direct calls and handles a destination created after the run begins. The separate checks serve those different points in the run. [CLI publication check](qft_sweep.py#L428) · [Publication-time check](qft_sweep.py#L314)
