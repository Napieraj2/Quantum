# Model notes

## Proposal deliverables

*Detecting Patient Attacks on a Repeated Secret* (Napieraj and Chuang, October 30, 2026, `QFT_QKD_With_Multiple_Eves.pdf`) specifies the methods in §2 and the project outputs in §3.

| Week | Output | Status and evidence |
| --- | --- | --- |
| 1 | Circuit probabilities | **Complete for simulation.** The exchange computes the noise-only check-pattern probabilities for two- and four-qubit blocks. Full-density and ideal-decoder tests provide independent checks. [Exchange](../quantum_study/qft_exchange.py) · [Exchange validation](test_qft_study.py) · [Decoder validation](test_qft_decoder.py) |
| 2 | BB84 power and false alarms | **Complete for the detector comparison.** The saved grid covers QBER, U2, and U4 on shared trials, both alarm schedules, true rates, repeated fits, and the normal approximation for a single final decision. The 400,000-round control verifies `f/4`. Ian Chuang's exact calculation checks the fixed-count, known-rate case. [BB84 detector comparison](../README.md#bb84-detector-comparison) · [BB84 notebook](../BB84.ipynb) · [Exact BB84 power](#exact-bb84-power-check) |
| 3 | QFT recovery | **Known-rate prepared-state comparison complete.** The paired sweep compares all three detectors across 1,080 proposal-grid settings with ideal and Fez-informed readout. It fits alarm cutoffs on independent noise-only trials. Validation checks recovery and alarm order given the posterior. [Paired sweep](../README.md#paired-qft-readout-sweep) · [QFT notebook](../QFT_Repeated_Secret.ipynb) · [Validation](test_qft_study.py) |
| 4 | Noise, schedules, and hardware | **Simulation and hardware benchmark complete.** The saved grid covers all ten noise profiles, both redraw probabilities, and the retained-check schedules. The follow-up compares fixed and random decisions and resets. The `ibm_fez` job supplies single-qubit assignment counts and two- and four-qubit inverse-QFT decoder measurements. [Earlier QFT sweeps](../README.md#earlier-qft-studies) · [Hardware baseline](../results/gate_baseline_hardware.json) · [Hardware decoder](../results/qft_decoder_hardware.json) |
| 5 | Figures, costs, and report | **Report and QFT costs complete.** The eight-page report body presents three figures and seven tables, including the detector, timing, hardware, and cost comparisons. The BB84 results give retained-check budgets. A BB84 stopping-cost calculation that also counts signals discarded in sifting remains open. [Report PDF](../report/Final_Report.pdf) · [LaTeX source](../report/Final_Report.tex) · [Results inventory](SCRIPT_REVIEW.md) |
| 6 | Presentation and rehearsal | **Outside the checked-in work.** Completion of the presentation and rehearsal is unverified. |

Proposal §2 also calls for sharp Bernoulli bounds on calibration uncertainty. That calculation is open. The repeated BB84 fits measure variation, and the Wilson intervals describe sampling uncertainty in the reported alarm rates. [Mannalath, Zapatero, and Curty](https://arxiv.org/abs/2410.04095)

## Active files

The [script and artifact review](SCRIPT_REVIEW.md#active-study-and-controls) is
the authoritative inventory of active code, notebooks, validation, saved
results, dependencies, and source attribution.

## Glossary

### Runs and channel settings

| Term | Definition |
| --- | --- |
| **QFT** | Quantum Fourier transform. Bob undoes his private phase rotations and applies the inverse QFT to decode Alice's block. |
| **BB84** | Bennett and Brassard's 1984 quantum key distribution protocol. Alice prepares bits in X or Z and Bob measures them. They keep the results where their bases match. |
| **Attempt** | One QFT round trip carrying Alice's complete four-bit candidate key and fresh check bits. Block sizes 1, 2, 4, and 8 use four checks. The 16-qubit block uses twelve. Alice repeats the same key across attempts within a trial. `ATTEMPTS` is the maximum number of round trips. |
| **Trial or session** | One simulated run of a setting. A QFT trial follows one candidate key. In the QFT notebook, `TRIALS = 1024` gives 1,024 independent runs in each batch used to fit the rule, test it under noise alone, or test it under interception. |
| **Block** | A group of qubits encoded and decoded together. Block sizes 2, 4, and 8 mix equal numbers of payload and check bits within each block. With one-qubit blocks, Alice randomly assigns four whole blocks to checks and four to the payload. These layouts send eight qubits on each leg. The 16-qubit layout uses one block containing four payload bits and twelve checks. |
| **Leg** | One direction of the quantum exchange. The forward leg goes from Bob to Alice. The return leg goes from Alice to Bob. |
| **Eve and coalition** | Eve is an interceptor on the link. A coalition is a group of Eves pooling their classical measurement records. |
| **Interception probability** | The chance one Eve intercepts a given qubit on a given leg. For $K$ Eves acting independently with the same probability $f$, **effective interception** is the chance at least one Eve intercepts that qubit on that leg, $1-(1-f)^K$. |
| **Measurement basis and redraw** | A Z-basis measurement gives `0` or `1`. An X-basis measurement gives `+` or `−`. `P(Z)` is Eve's probability of choosing Z on a basis draw, so `P(Z) = 0` means X-only. The redraw probability is the chance Eve chooses a basis again after a passing signal, including when she skips it. |
| **Channel noise (`q_z`, `q_x`)** | The subscripts name the bases in which the errors appear. On each QFT leg, Pauli X is applied with probability `q_z` (a Z-basis bit error) and Pauli Z with probability `q_x` (an X-basis bit error). A profile labeled **higher X** has larger `q_x`. |

### Checks, alarms, and calibration

| Term | Definition |
| --- | --- |
| **Hidden check and retained checks** | In QFT, Alice inserts test bits with fresh positions and values, then discloses them after Bob measures so he can compare the decoded values. A retained check is a bit included in the score. One complete QFT attempt yields four retained checks for block sizes 1–8 and twelve for the 16-qubit block. BB84 retains sifted bits whose preparation and measurement bases match. |
| **Pooled check errors / QBER** | The fraction of retained checks with the wrong value. QBER stands for quantum bit error rate in BB84. |
| **Joint-check surprisal** | The negative log of the noise-only probability of Bob's observed check pattern within a QFT block. Rarer patterns give larger scores. Bob adds the scores across the blocks in his current evidence window. |
| **Prepared-state check errors** | A QFT score that weights each check using its noise-only chance of an error, given Bob's phases, Alice's disclosed check positions and values, the known link rates, and the selected readout model. |
| **Basis U2 / State U4** | BB84 scores that weight error counts relative to the noise baseline. U2 groups counts by the two bases. U4 uses the four prepared states. |
| **Final alarm decision only** | Bob decides whether to alarm once, at the full check budget. The proposal results CSVs label this schedule `terminal`. |
| **Multiple scheduled alarm decisions** | Bob can alarm at several points. In the proposal runs, each decision uses all checks collected so far. With a 100-check budget, he can alarm at 25, 50, or 100 checks. The proposal results CSVs label this schedule `cumulative`. |
| **Fixed and random schedules (QFT)** | Bob collects check bits on every attempt. On the fixed schedule he can alarm at 25%, 50%, and 100% of the attempt cap. By default the random schedule chooses 2–4 attempts and always includes the final attempt. |
| **Calibration and held-out noise** | One set of noise-only trials sets the cutoff. A separate set measures how often Bob alarms. The 5% target is for at least one alarm in a noise-only trial. |
| **Trials with an alarm** | The share of trials with at least one alarm, including alarms Bob dismisses. **Trials rejected by alarm** counts the share where an alarm caused Bob to reject the key. |
| **Bob alarmed first** | Bob alarmed before or on the same attempt as Eve's first guess, or he alarmed and Eve never guessed. |
| **Reject on alarm** | Bob rejects the key as soon as he alarms. |
| **Reset on early alarm** | Bob dismisses alarms before the final attempt and clears the evidence he has collected so far. Alice keeps sending the same key, and Eve keeps what she learned. An alarm at the final attempt still rejects the key. |
| **Sessions reset** | The number of trials where Bob dismissed at least one alarm. A trial with several resets counts once. |
| **Detection power** | In the BB84 results, the fraction of attacked trials that raise an alarm under the stated detector and check schedule. |

### Recovery and key acceptance

| Term | Definition |
| --- | --- |
| **Eve's confidence and guess** | Eve tracks a probability for each of the 16 keys. She guesses when one reaches at least 99% confidence and then stops intercepting. |
| **Mean probability of true bit** | The average probability Eve assigned to the value Alice actually sent at one bit position. Each line tracks one bit across trials. The plot carries forward each stopped trial's last available confidence. |
| **Full recovery before alarm** | Eve guessed all four bits correctly before Bob's first alarm, or she guessed correctly and Bob never alarmed. An alarm on the same attempt as her guess counts for Bob. |
| **Reached cap / inconclusive** | The paired tables use `reached_cap` for sessions where neither Bob nor Eve had a first event by the cap. The paired simulator continues the shared path after Eve declares to evaluate Bob's later decision. |
| **Accepted session** | Bob reaches the final attempt, has no alarm that requires him to reject the key, and his final decoded key matches Alice's. |
| **Exposed accepted key** | Bob accepted the key and Eve guessed it correctly by the final attempt. The separate `exposed_after_reset` field counts the subset whose session also dismissed an interim alarm. |
| **Exposure among accepted keys** | Exposed accepted keys divided by accepted sessions. This fraction is undefined when no key is accepted. Dividing by all attacked trials gives the overall frequency of exposed acceptance. |

For example, 8 exposed keys among 8 acceptances out of 1,024 attacked trials gives **100% exposure among accepted keys** and **0.78% exposed acceptance across all attacked trials**.

The earlier alarm-policy sweep uses `noise_crossing_rate` and `attack_crossing_rate` for the shares of trials with an alarm. `recovered_before_first_crossing` counts trials where Eve recovered before Bob's alarm. [Alarm sweep CSV](../results/qft_alarm_policy_sweep.csv)

## Reading the results

- **Report.** Tables 1–3 use the paired sweep for QFT recovery, timing, reset outcomes, and transmission costs. Figure 2 illustrates recovery over time in a separate 100-attempt run. [Report](../report/Final_Report.pdf) · [Paired results](../README.md#paired-qft-readout-sweep) · [Earlier timing diagnostic](../results/qft_alarm_recovery_timing.png)
- **BB84.** With uniform Eve bases, sifted attack-only QBER is `f/4`. The project combines background bit flips and attack errors as `q + (1 - 2q) × attack_error`. Equal true rates within each basis make true-rate U2 and U4 coincide. The curves show realized false alarms at zero interception. Wilson intervals describe Monte Carlo uncertainty. The sharp Bernoulli bounds in [Mannalath et al.](https://arxiv.org/abs/2410.04095) remain outside these runs.
- **QFT.** The focused notebook sections use one noise and attack setting with a fixed schedule to show who acts first, accepted-key exposure, and Eve's growing confidence. The false-alarm panel uses separate noise-only trials. The joint detector scores the disclosed check pattern within each block. Eve's probabilities account for Bob's unknown phases and use measurement records from both legs.
- **QFT cost counts.** The notebook and paired sweep count checks and transmissions until Bob rejects the key or reaches the cap. Under the reset policy, the exchange continues to the cap. The original proposal bundle stops its cost count at the earliest of Bob's alarm, Eve's guess, or the budget. Each qubit sent on either leg counts as one transmission. [Paired sweep](../README.md#paired-qft-readout-sweep) · [Original proposal sweep](../results/proposal_setting_results.zip)

## Exact BB84 power check

Ian Chuang's independent check uses 25 retained bits per prepared state and known background error rates $q_Z=0.002$ and $q_X=0.038$. For interception probability $f$ and Eve Z-basis probability $r$, the attack alone gives error probabilities $a_Z=f(1-r)/2$ and $a_X=fr/2$. Independent background flips give $p_b=q_b+(1-2q_b)a_b$. The check enumerates binomial error counts and sets each detector's nonrandomized cutoff to keep its noise-only alarm probability at or below 5%. The proposal's U2 and U4 scores coincide here because the two states in each basis share the same known rate and weight $w_b=(1-2q_b)/(q_b(1-q_b))$. [Power calculation](independent_bb84_validation.py)

For $f=0.025$ and $r=0.5$, pooled QBER detects 11.87% and U2/U4 detect 16.69%. Their actual false-alarm rates are 4.93% and 3.14%, respectively, so this comparison uses unequal false-alarm rates. With $r=0.9$ at the same interception probability, the power ordering reverses. [Exact and Monte Carlo estimates](results/bb84_single_look_power.csv) · [Figure](results/bb84_single_look_power.png)

## Fixed channel-noise profiles

Each BB84 and QFT simulation setting holds its channel error probabilities fixed across trials and attempts. Individual errors remain random. Different sweep settings use different rate pairs, and the Fez-informed QFT simulations apply fixed assignment probabilities at Bob. Resetting an interim alarm clears Bob's accumulated evidence while the link rates stay fixed. The published results therefore describe detector behavior under stationary channel rates. [Channel-drift future work](../future_work/qft_channel_drift.py)

## Prepared-state comparison in QFT

QFT prepares a block with continuous private phases. For each check bit, Bob can use those phases and the disclosed check positions and values to compute the noise-only probability $q_i$ of a wrong decoded bit. The simulator averages over all payloads consistent with the disclosed checks. The prepared-state detector adapts the weighted error score from proposal §2. If $e_i$ is 1 for a mismatch and 0 for a match, it adds $(e_i-q_i)(1-2q_i)/(q_i(1-q_i))$ for each check. The detector uses marginal probabilities for individual bits. The existing joint-check score uses the probability of their whole pattern, including correlations within a block. Both derive their probabilities from the same density calculation. [Exchange and score](../quantum_study/qft_exchange.py)

The notebook uses each score on the same trials. It fits separate alarm cutoffs on noise-only trials to target a 5% chance of any alarm, then measures false alarms on fresh noise-only trials. The paired sweep extends this comparison to the proposal's retained-check and basis-redraw grid. It uses known link rates for $q_i$, with one independent cutoff fit per calibration group and fit size. Fitting the underlying channel rates for the score remains open. [Paired sweep](../README.md#paired-qft-readout-sweep) · [QFT notebook](../QFT_Repeated_Secret.ipynb)

The tracked two-qubit slice of the historical block-size comparison uses seed
`20261122`. Pooled, joint, and prepared-state scores yielded 34, 39, and 97
recoveries before alarm out of 4,096 attacked trials, with 215, 219, and 243
false alarms out of 4,096 holdout trials. [Earlier comparison](../results/qft_block_sizes/comparison.csv)

## Hardware-informed measurement option

The gate baseline exports wrong outcomes and shot counts for the prepared `|0⟩` and `|1⟩` same-state controls measured in Z. The saved Fez run measured `P(1|0) = 91/8192` and `P(0|1) = 187/8192`. The measurements include state preparation. The model applies these rates from physical qubit 0 independently to each decoded bit at Bob. His check scores and final key agreement both use the reported bits. Alarm fitting and held-out false-alarm trials use the same assignment model. The existing per-leg Pauli rates still describe the link.

The notebook's X–X and H–H bars show single-qubit round trips. The report's hardware table combines the saved Z-assignment counts and the results of a separate decoder test. That test prepares every 2- and 4-qubit Fourier word with single-qubit gates and runs the inverse QFT. The decoder rates characterize the tested compiled circuits. The simulated readout uses the single-qubit assignment rates. Local Aer uses synthetic X/H and readout noise. [Gate baseline](../Gate_Baseline.ipynb) · [Hardware results](../README.md#hardware-benchmark) · [QFT settings](../QFT_Repeated_Secret.ipynb)

## QFT block-size comparison

The proposal used two- and four-qubit blocks. The notebook also runs one-, eight-, and sixteen-qubit blocks. Sizes 1–8 send four payload bits and four fresh check bits per attempt, for 16 qubit transmissions counting both legs. The one-qubit layout randomly selects four dedicated check blocks each attempt. A disturbance to a payload block cannot propagate to a separate check block. The eight-qubit layout puts the entire payload and all four checks in one block. The 16-qubit layout puts four payload bits and twelve fresh checks in one block, for 32 qubit transmissions counting both legs. Its results reflect the larger block and the larger check budget together. All layouts use the same link noise and ideal circuit operations. [Notebook settings](../QFT_Repeated_Secret.ipynb)

At 16 qubits the simulator samples the decoded word one bit at a time using the conditional Fourier probabilities. The joint score sums over the sixteen output words consistent with Bob's observed checks. The prepared-state score uses interpolation of the Fourier factors to compute marginal check probabilities. Validation compares those probabilities with enumeration of all 65,536 outputs. [Exchange implementation](../quantum_study/qft_exchange.py) · [Validation](test_qft_study.py)

The earlier block-size comparison uses 4,096 trials per batch for each size, a cap of 100 attempts, and alarm decisions at attempts 25, 50, and 100. Bob discards the key on any alarm. Four Eves each intercept with probability 2.5% per qubit per leg and choose Z with probability 0.1 on fresh basis draws. The noise rates are `(q_z, q_x) = (0.038, 0.002)` and the seed is `20261122`. The plot shows 95% Wilson intervals. The CSV records check and payload counts and exposure among accepted keys. [Comparison plot](../results/qft_block_sizes/comparison.png) · [Counts and settings](../results/qft_block_sizes/comparison.csv)

## QFT acceptance by secret

One confirmation in the paired sweep balances 640 attacked sessions per secret, for 10,240
sessions in total. It uses two-qubit blocks, 100 attempts, four Eves with 2.5%
interception each, Eve's Z probability of 0.1, fresh basis draws, and link rates
`(q_z, q_x) = (0.038, 0.002)`. Bob checks at attempts 25, 50, and 100 and rejects
on alarm. The prepared-state detector's observed accepted counts range from
74 to 119 per secret with ideal readout and from 40 to 85 with Fez-informed
readout. A Pearson test of accepted and unaccepted counts across the 16 secrets
suggests acceptance varies with the secret in this setting (ideal readout
`p ≈ 0.0011`, Fez-informed `p ≈ 2.3 × 10⁻⁶`). This is an exploratory result
at a fixed link setting and calibration size of 10,000. [Counts by secret](../results/qft_readout_sweep/by_secret.csv.gz)

## First bounds on Eve's information

Let $K$ be the uniform four-bit key and $T_t$ the coalition's transcript through attempt $t$. The transcript contains its modeled measurements and the disclosed checks. Bob's private phases and alarm decisions are outside this transcript. For the coalition's posterior $p_t$, the information gained in bits is $I(K;T_t)=4-\mathbb{E}[H(p_t)]$. The average over simulated trials estimates this quantity. We can also bound it directly from the modeled records.

On a given qubit, the secret can affect Eve's likelihood only if the last forward measurement and first return measurement are both in X. Write $p_{XX}$ for the probability of that pair while Eve is intercepting. Under independent hits and fresh bases it is the product of the two endpoint X probabilities. With ordered Eves of hit rates $f_i$ and Z probabilities $r_i$, the probability the first recorded measurement is in X is $\sum_i f_i(1-r_i)\prod_{j<i}(1-f_j)$. Use $j>i$ for the probability the last recorded measurement is in X. For an all-X coalition of size $k$ with common interception $f$, $p_{XX}=[1-(1-f)^k]^2$.

A paired X outcome carries at most $C=1-h_2(q_x)$ bits, where $h_2$ is binary entropy. The relative outcome is binary and its conditional error probability lies between $q_x$ and $1-q_x$ for the proposal noise rates. Let $N$ be the number of qubit positions per attempt: $N=8$ for block sizes 1–8 and $N=16$ for the 16-qubit block. Thus $I(K;T_t)\le\min(4,Nt\,p_{XX}C)$. Eve's early stop can only reduce the number of these outcomes. [Record likelihood](../quantum_study/qft_exchange.py)

A lower bound follows from the first attempt alone. The rotation on the first qubit encodes the parity of the block word. When its least significant bit is payload, a paired X outcome gives one secret bit through a binary flip with probability $q_x$. If $r$ is the probability that this position is payload and $B$ is the number of blocks, the contributions from different payload blocks give $I(K;T_t)\ge Brp_{XX}C$ for $t\ge1$. Sizes 2, 4, and 8 have $r=1/2$. The 16-qubit block has $r=4/16=1/4$. With one-qubit blocks, four of the eight dedicated blocks carry payload, so $Br=4$. A separate lower bound from Fano's inequality uses Eve's best-guess error probability $P_e$ and gives $\max(0,4-h_2(P_e)-P_e\log_2 15)$ bits.

The upper bound tightens by enumerating the check layouts, disclosed values, and qubit positions. In each case find the smallest and largest probabilities $a,b$ of equal X outcomes among the block words consistent with the disclosed checks. Maximize $h_2((1-u)a+ub)-(1-u)h_2(a)-uh_2(b)$ over $0\le u\le1$ to bound what the next pair can reveal under any prior. Averaging these capacities over the layouts, values, and positions replaces $C$ in the upper bound. At $q_x=0.038$ the averages are 0.34427 bits for two-qubit blocks and 0.39203 bits for four-qubit blocks.

For the notebook's default two-qubit, two-Eve settings, the chance of an X pair on a signal is 0.00060941 while the coalition is intercepting. At 100 attempts the lower bound is **0.00093 bits**, the loose upper bound is **0.374 bits**, and the layout-aware upper bound is **0.168 bits**. As a check, averaging the posterior entropy over 4,096 trials with seed `7120` gave **0.166 bits** with a Monte Carlo standard error of **0.0052 bits**. This is an estimate of average information in the coalition's modeled records. Recovery before alarm and exposure among accepted keys use their own denominators. An analysis conditioned on acceptance would start from $H(K\mid\text{accept})$ and include whatever Bob reveals about his decision.

## QFT research direction

**Alice's encoder as a phase oracle.** In the ideal circuit, applying Alice's encoding for an $n$-qubit block word $m$ to a $\lvert+\rangle^{\otimes n}$ probe produces $\mathrm{QFT}\lvert m\rangle$. Eve could store Bob's original block, send Alice the probe, and apply the inverse QFT to the returned probe to read the block word. Applying Alice's encoding to the stored block before forwarding it would give Bob the expected state, with the hidden checks intact. [Encoding circuit, §4.1 and §6.1](https://arxiv.org/abs/2404.12507v2)

This scenario assumes access to the whole block on both legs, that Alice accepts the substituted input, and that Eve can store and forward Bob's block within the exchange's timing. A follow-up study could test how much information Eve can recover with partial access and how memory noise or timing changes affect Bob's alarm. The current notebook models X/Z intercept-resend.
