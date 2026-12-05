# Model notes

## Proposal deliverables

*Detecting Patient Attacks on a Repeated Secret* (Napieraj and Chuang, October 30, 2026, `QFT_QKD_With_Multiple_Eves.pdf`) specifies the methods in §2 and the project outputs in §3.

| Week | Output | Status and evidence |
| --- | --- | --- |
| 1 | Circuit probabilities | **Complete for simulation.** The exchange computes the noise-only check-pattern probabilities for two- and four-qubit blocks. Full-density and ideal-decoder tests provide independent checks. [Exchange](../quantum_study/qft_exchange.py) · [Exchange validation](test_qft_study.py) · [Decoder validation](test_qft_decoder.py) |
| 2 | BB84 power and false alarms | **Complete for the detector comparison.** The saved grid covers QBER, U2, and U4 on shared trials, both alarm schedules, true rates, repeated fits, and the normal approximation for a single final decision. The 400,000-round control verifies `f/4`. Ian Chuang's exact calculation checks the fixed-count, known-rate case. [BB84 detector comparison](../README.md#bb84-detector-comparison) · [BB84 notebook](../BB84.ipynb) · [Exact BB84 power](#exact-bb84-power-check) |
| 3 | QFT recovery | **Known-rate prepared-state comparison complete.** The paired sweep compares all three detectors across 1,080 settings with ideal and Fez-based readout. Saved rows cover 20, 50, and 100 retained checks with final and scheduled decisions. The report leads with the 100-attempt comparison. Validation checks recovery and alarm order given the posterior. [Paired sweep](../README.md#paired-qft-readout-sweep) · [Sweep counts](../results/qft_readout_sweep/summary.csv.gz) · [Validation](test_qft_study.py) |
| 4 | Noise, schedules, and hardware | **Simulation and hardware benchmark complete.** The saved grid covers all ten noise profiles, both redraw probabilities, and the retained-check schedules. The follow-up compares fixed and random decisions and resets. The `ibm_fez` job supplies single-qubit assignment counts and two- and four-qubit inverse-QFT decoder measurements. [Earlier QFT sweeps](../README.md#earlier-qft-studies) · [Hardware baseline](../results/gate_baseline_hardware.json) · [Hardware decoder](../results/qft_decoder_hardware.json) |
| 5 | Figures, costs, and report | **Complete for the modeled settings.** The report covers the detector, timing, hardware, and cost comparisons. The QFT cost table counts qubits sent on both legs. The BB84 cost export gives mean retained checks and expected signals sent, including discards. [Report PDF](../report/Final_Report.pdf) · [LaTeX source](../report/Final_Report.tex) · [BB84 cost counts](../results/bb84_stopping_costs.csv) |
| 6 | Presentation and rehearsal | **Outside the checked-in work.** Completion of the presentation and rehearsal is unverified. |

### Finite calibration and BB84 stopping costs

| Item | Result |
| --- | --- |
| How does finite calibration affect the alarm comparison? | The reference-profile studies compare scores computed with the simulated channel rates, smoothed estimates, and the corners of a joint 95% confidence region for the rates. Each choice sets its own 5%-target cutoff on the same noise-only sample and uses shared held-out trials. Corner evaluations show sensitivity at those rate choices. [BB84 sensitivity](results/bb84_finite_calibration.csv) · [QFT sensitivity](results/qft_finite_calibration.csv) |
| What is the BB84 transmission cost up to a stopping decision? | The analysis counts retained checks through the first alarm or the retained-check cap. With independent uniform bases, the wait to a matched basis has mean two transmitted signals and is independent of the retained observations. The mean transmission cost is therefore twice the mean retained-check count. The saved reference-profile results cover 20, 50, and 100 retained checks, both decision schedules, and all three detectors. [BB84 cost counts](../results/bb84_stopping_costs.csv) |

Independent calibration observations estimate four BB84 prepared-state rates or two QFT link rates. Each fit uses 1,000 or 10,000 observations per rate. Appendix IV, Equation (60), gives the one-sided Bernoulli bounds. A Bonferroni allocation across both tails of all rates gives the joint coverage for one fit. BB84 uses four fits per size and separate 10,000-session cutoff, noise-evaluation, and per-attack-setting samples. QFT uses one fit per size and 4,096 sessions in each of those three groups. The QFT sensitivity study uses ideal readout and reuses the same physical paths and Eve records across choices of Bob's score rates. [Finite-statistics reference](https://arxiv.org/abs/2410.04095)

Run from the repository root.

```sh
python -m quantum_study.bb84_calibration
python -m quantum_study.qft_calibration
python validation/export_bb84_stopping_costs.py
```

Presentation and rehearsal remain a separate deliverable. Fresh-secret comparisons, time-varying channel noise, and a full hardware exchange remain follow-up work.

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
| **Leg** | One direction of the quantum exchange. The forward leg goes from Bob to Alice. The return leg goes from Alice to Bob. Both legs traverse the Eves in the same configured order. |
| **Eve and coalition** | Eve is an interceptor on the link. A coalition is a group of Eves pooling their classical measurement records. |
| **Interception probability** | The chance one active Eve intercepts a given qubit on a given leg. For $K$ active Eves acting independently with the same probability $f$, **effective interception** is the chance at least one Eve intercepts that qubit on that leg, $1-(1-f)^K$. |
| **Measurement basis and redraw** | A Z-basis measurement gives `0` or `1`. An X-basis measurement gives `+` or `−`. `P(Z)` is Eve's probability of choosing Z on a basis draw, so `P(Z) = 0` means X-only. The redraw probability is the chance Eve chooses a basis again after a passing signal, including when she skips it. |
| **Channel noise (`q_z`, `q_x`)** | The subscripts name the bases in which the errors appear. On each QFT leg, Pauli X is applied with probability `q_z` (a Z-basis bit error) and Pauli Z with probability `q_x` (an X-basis bit error). A profile labeled **higher X** has larger `q_x`. |

### Checks, alarms, and calibration

| Term | Definition |
| --- | --- |
| **Hidden check and retained checks** | In QFT, Alice inserts test bits with fresh positions and values, then discloses them after Bob measures so he can compare the decoded values. A retained check is a bit included in the score. One complete QFT attempt yields four retained checks for block sizes 1–8 and twelve for the 16-qubit block. BB84 retains sifted bits whose preparation and measurement bases match. |
| **Pooled check errors / QBER** | QFT sweep and alarm-policy scores count mismatches in the current evidence window. The focused QFT comparison divides that count by the number of retained checks at each decision. BB84 QBER is the fraction of sifted checks with the wrong value. |
| **Joint-check surprisal** | The negative log of the noise-only probability of Bob's observed check pattern within a QFT block. Rarer patterns give larger scores. Bob adds the scores across the blocks in his current evidence window. |
| **Prepared-state check errors** | A QFT score that weights each check using its modeled noise-only chance of an error, given Bob's phases, Alice's disclosed check positions and values, the assumed link rates, and the selected readout model. |
| **Basis U2 / State U4** | BB84 scores that weight error counts relative to the noise baseline. U2 groups counts by the two bases. U4 uses the four prepared states. |
| **Final alarm decision only** | Bob decides whether to alarm once, at the full check budget. The proposal results CSVs label this schedule `terminal`. |
| **Multiple scheduled alarm decisions** | Bob can alarm at several points. In the proposal runs, each decision uses all checks collected so far. With a 100-check budget, he can alarm at 25, 50, or 100 checks. The proposal results CSVs label this schedule `cumulative`. |
| **Fixed and random schedules (QFT)** | Bob collects check bits on every attempt. On the fixed schedule he can alarm at 25%, 50%, and 100% of the attempt cap. By default the random schedule chooses 2–4 attempts and always includes the final attempt. |
| **Calibration and held-out noise** | The finite-calibration studies estimate noise rates from independent calibration counts. A separate noise-only sample sets each alarm cutoff to target a 5% chance of at least one alarm. Held-out noise trials measure how often Bob alarms. The paired QFT sweep shares the cutoff-fitting and evaluation samples within calibration groups. |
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
| **Mean probability of true bit** | The average probability Eve assigned to the value Alice actually sent at one bit position. Each line tracks one bit across trials. The plot freezes each path at Eve's declaration or at the last posterior before Bob's first alarm, whichever event comes first. |
| **Full recovery before alarm** | Eve guessed all four bits correctly before Bob's first alarm, or she guessed correctly and Bob never alarmed. An alarm on the same attempt as her guess counts for Bob. |
| **Reached cap / inconclusive** | The paired tables use `reached_cap` for sessions where neither Bob nor Eve had a first event by the cap. The paired simulator continues the shared path after Eve declares to evaluate Bob's later decision. |
| **Accepted session** | Bob reaches the final attempt without an alarm that requires rejection. The simulator then checks whether his decoded key matches Alice's true key. |
| **Exposed accepted key** | The simulator counted the key as accepted and Eve's correct declaration reached the 99% threshold by the cap. The `exposed_after_reset` field also requires Bob to have dismissed an interim alarm. Eve may have recovered the key before or after that reset. |
| **Exposure among accepted keys** | Exposed accepted keys divided by accepted sessions. This fraction is undefined when no key is accepted. Dividing by all attacked trials gives the overall frequency of exposed acceptance. |

For example, 8 exposed keys among 8 acceptances out of 1,024 attacked trials gives **100% exposure among accepted keys** and **0.78% exposed acceptance across all attacked trials**.

## Reading the results

- **Report.** The detector, timing, and reset tables use the paired sweep for QFT recovery, timing, reset outcomes, and transmission costs. [Report](../report/Final_Report.pdf) · [Paired results](../README.md#paired-qft-readout-sweep)
- **Noise-only availability in the reset table.** Replay the original 4,096-session holdout for `setting-8f214d10509822a5ad94` under pooled scoring at attempts 50, 100, and 200. Use seed `20261122` and the saved Fez rates. Count failure if the alarm policy rejects the session or if the final decoded key disagrees. The replay gives 1,429 and 1,307 failed sessions under ideal readout, and 1,575 and 1,483 under Fez-based readout, for rejection and reset respectively. [Sweep manifest](../results/qft_readout_sweep/manifest.json) · [Outcome counting](../quantum_study/qft_sweep_scoring.py)
- **Earlier timing diagnostic.** Use the defaults in `run_qft_alarm_comparison()` with seed `20261122`, 100 attempts, 1,024 sessions, two-qubit blocks, ideal readout, and link rates `(0.002, 0.038)`. Keep the tested coalition sizes in order `(1, 2, 4, 8, 16)` to reproduce the paths. Each Eve uses X only and intercepts 2.5% per qubit per leg. Select the 16-Eve, pooled-error row with decisions at 25, 50, and 100 attempts and rejection on alarm. Of 182 recoveries before alarm, 159 occurred before attempt 25. [Alarm-policy runner](../quantum_study/qft_alarm.py) · [Timing diagnostic](../results/qft_alarm_recovery_timing.png)
- **BB84.** With uniform Eve bases, sifted attack-only QBER is `f/4`. The project combines background bit flips and attack errors as `q + (1 - 2q) × attack_error`. Equal true rates within each basis make true-rate U2 and U4 coincide. The curves show realized false alarms at zero interception. Wilson intervals describe Monte Carlo uncertainty. The separate calibration analysis applies Bernoulli bounds to the estimated noise rates. [Calibration method](#finite-calibration-and-bb84-stopping-costs)
- **QFT.** The focused notebook sections use one noise and attack setting with a fixed schedule to show who acts first, accepted-key exposure, and Eve's growing confidence. The false-alarm panel uses separate noise-only trials. The joint detector scores the disclosed check pattern within each block. Eve's probabilities account for Bob's unknown phases and use measurement records from both legs.
- **QFT cost counts.** The notebook and paired sweep count checks and transmissions until Bob rejects the key or reaches the cap. Under the reset policy, the exchange continues to the cap. Each qubit sent on either leg counts as one transmission. [Paired sweep](../README.md#paired-qft-readout-sweep)

## Exact BB84 power check

Ian Chuang's independent check uses 25 retained bits per prepared state and known background error rates $q_Z=0.002$ and $q_X=0.038$. For interception probability $f$ and Eve Z-basis probability $r$, the attack alone gives error probabilities $a_Z=f(1-r)/2$ and $a_X=fr/2$. Independent background flips give $p_b=q_b+(1-2q_b)a_b$. The check enumerates binomial error counts and sets each detector's nonrandomized cutoff to keep its noise-only alarm probability at or below 5%. The proposal's U2 and U4 scores coincide here because the two states in each basis share the same known rate and weight $w_b=(1-2q_b)/(q_b(1-q_b))$. [Power calculation](independent_bb84_validation.py)

The strict rules alarm on scores above the cutoff $c$. At $f=0.025$ and $r=0.5$, pooled QBER detects 11.87% at 4.93% false alarms and U2/U4 detect 16.69% at a stricter 3.14%. Matching both rules to 5.00% adds alarms on exact cutoff ties with probability $(0.05-P_0(T>c))/P_0(T=c)$. At the matched size, power is 11.97% pooled and 22.29% weighted for $r=0.5$. At $r=0.9$, power is 11.64% pooled and 9.96% weighted. [Archived strict comparison](results/bb84_single_look_power.csv)

Run the matched calculation from the repository root. The command writes `bb84_single_look_matched_power.csv` to the specified directory.

```bash
python validation/independent_bb84_validation.py --match-false-alarm --output-dir /tmp/bb84-matched
```

## Fixed channel-noise profiles

Each BB84 and QFT simulation setting holds its channel error probabilities fixed across trials and attempts. The reference values `(0.002, 0.038)` come from errors inferred from entangled-photon source visibility. The QFT model uses them as illustrative Pauli probabilities on each leg. The Fez-based QFT simulations also apply fixed assignment probabilities at Bob. An interim alarm reset clears Bob's accumulated evidence. [Erven et al., §4](https://arxiv.org/abs/0901.0960v2) · [Channel-drift future work](../future_work/qft_channel_drift.py)

## Prepared-state comparison in QFT

Bob uses his private phases and the disclosed check positions and values to compute the modeled noise-only mismatch probability $q_i$ for each check bit. The simulator averages over the payloads consistent with the disclosed checks. With mismatch indicator $e_i$, the prepared-state score adds $(e_i-q_i)(1-2q_i)/(q_i(1-q_i))$ for a nondeterministic check. The simulator treats rates numerically equal to zero or one as deterministic and assigns zero for the expected outcome or positive infinity for the impossible outcome. The joint-check score uses the probability of the whole pattern, including correlations within a block. [Exchange and score](../quantum_study/qft_exchange.py)

The focused notebook compares the scores on shared trials. The paired sweep extends the comparison to the proposal's retained-check and basis-redraw grid, with cutoff rules fit for each calibration group, fit size, detector, decision schedule, and readout mode. The sweep gives Bob the simulated link rates. The separate calibration study also uses independently estimated rates to compute his scores. [Paired sweep](../README.md#paired-qft-readout-sweep) · [QFT notebook](../QFT_Repeated_Secret.ipynb) · [Calibration results](results/qft_finite_calibration.csv)

### QFT sweep uncertainty

The headline QFT detector table filters `results/qft_readout_sweep/summary.csv.gz` to `study=proposal`, `cohort=screen`, `policy=reject`, `attempts=100`, `schedule=attempt_25_50_100`, `retained_check_budget=400`, and `fit_trials=10000`. Group the 6,480 selected rows by `detector` and `mode` and sum `correct_recovery` and `trials`. Each group has 1,080 settings and 1,105,920 attacked sessions. For noise-only rates, deduplicate `block_qubits`, `q_z`, and `q_x` within each detector and mode before summing `noise_alarm_count` and `noise_trials`. The 20 distinct groups give 81,920 noise-only sessions per table cell. [Sweep summary](../results/qft_readout_sweep/summary.csv.gz)

The 400-check filter fixes decisions at attempts 25, 50, and 100. Shorter budgets and final-only rules use separate rows. The headline excludes all follow-up settings and the `combined` confirmation cohort. If the cohort filter is omitted, the prepared-state totals become 400 (ideal) and 317 (Fez-based) instead of 144 and 118, because `combined` includes its setting's initial 1,024 sessions again. The 1,000- and 10,000-session cutoffs also replay the same paths, so their counts have separate denominators. The two-Eve, 10,240-session result is a focused confirmation at one setting.

The archive gives the outcome overlap between readout modes within each detector. To cover contrasts between detectors, the audit bounds all 42 recovery proportions simultaneously, then subtracts the appropriate upper and lower endpoints. It uses one-sided non-identically distributed Bernoulli bounds with tail probability $0.05/84$. This covers contrasts despite shared attack paths across rules. It assumes independent sessions within each comparison and fixes the equally weighted grid, fitted cutoffs, and readout model. [Bernoulli bounds, Appendix IV](https://arxiv.org/abs/2410.04095) · [Audit](qft_sweep_uncertainty.py)

For the headline schedule, prepared-state minus pooled recovery is 68.7 [8.3, 129.1] per million under ideal readout and 26.2 [−34.4, 86.8] under Fez-based readout. Prepared-state minus joint recovery is 76.9 [18.0, 135.6] and 26.2 [−34.4, 86.8], respectively. Both joint-minus-pooled intervals include zero. The 1,000-session fit yields the same qualitative result. Both fits use the same attack and held-out noise paths. Confirmatory ranking requires a prespecified grid and independent fits at comparable false-alarm rates.

With the 10,000-session fit, aggregate false-alarm intervals include 5% in all 42 cells. The 120 headline group-rule-readout estimates range from 4.004% (164/4,096, pointwise exact 95% interval 3.424–4.650%) to 6.592% (270/4,096, interval 5.851–7.395%). The simultaneous intervals for these selected extremes are 3.008–5.197% and 5.303–8.065%. The estimates are 1.00 percentage point below and 1.59 above the target. Of the 120 estimates, 97 (80.83%) lie in the descriptive 4.5–5.5% band. The 1,000-session fit has 70 of 120 (58.33%) in the band. Holm correction across 840 exact binomial group tests for the 10,000-session fit identifies four departures, including two in the headline schedule. [Headline group intervals](results/qft_headline_false_alarms.csv)

```bash
python -m validation.qft_sweep_uncertainty --headline-calibration-csv validation/results/qft_headline_false_alarms.csv
python -m validation.qft_sweep_uncertainty --fit-trials 1000
```

- [x] Explain the pooled versus prepared-state recovery gap in the four ideal-readout settings that account for 64 of the 76 net extra recoveries under prepared-state scoring.

#### Focused score replay

The replay matched the archived outcomes on the first 1,024 paths per setting. All four settings use two-qubit blocks, four Eves with 2.5% interception per qubit per leg, and a 10% chance of drawing Z. Each score uses the same 10,000 noise-only fit paths per noise profile and gets its own cutoff targeting a 5% chance of any noise-only alarm across attempts 25, 50, and 100. For mismatch indicator $e_i$, noise-only mismatch probability $q_i$, and weight $w_i=(1-2q_i)/[q_i(1-q_i)]$, the four scores sum $e_i$, $e_i-q_i$, $e_iw_i$, and $(e_i-q_i)w_i$, respectively. For these nondeterministic checks, the replay recovered $q_i$ from each original prepared-state increment $s_i$ as $[1+(1-e_i)s_i]/(2+s_i)$.

| Z / X error rates | Basis redraw | Pooled | Centered count | Weighted errors | Prepared-state |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.9% / 0.1% | 10% | 4 | 4 | 20 | 20 |
| 1.9% / 0.1% | 100% | 5 | 4 | 13 | 13 |
| 3.8% / 0.2% | 10% | 17 | 15 | 40 | 40 |
| 3.8% / 0.2% | 100% | 10 | 6 | 27 | 27 |
| Total correct recoveries before alarm | | 36 | 29 | 100 | 100 |

The two weighted scores counted exactly the same 100 recoveries. On each 4,096-session holdout, they also produced the same number of false alarms (192 and 195 for the two noise profiles). Pooled produced 185 and 189, and the centered count produced 176 and 208. Pooled alarmed on or before the declaration in 68 sessions that counted as prepared-state recoveries. The reverse occurred in four sessions. At the decisive look in the 68 sessions, the medians were 12 mismatches and 5.13 expected from noise. Pooled was 0.94 noise-only standard deviations above its fitted cutoff, and prepared-state was 0.88 below its own.

Across all attacked paths at attempt 25, the quarter of checks with the lowest modeled mismatch probabilities contributed about 10% of the excess mismatches relative to the noise-only model. In the noise-only holdouts that quarter contributed 68–69% of the prepared-state score variance, measured by its covariance with the total score divided by the total variance. The quarter with the highest probabilities contributed 37% of the excess mismatches. The replay supports pooling as a better fit for the distributed rise in mismatches in these four settings. [Archived counts](../results/qft_readout_sweep/summary.csv.gz) · [Score implementation](../quantum_study/qft_exchange.py)

### Eve declaration sensitivity

The threshold test uses two published confirmation settings. One uses 100 attempts with two Eves whose Z probabilities are 0.1 and 0.9. The other uses 200 attempts with 16 X-only Eves. Both use two-qubit blocks, 2.5% interception per Eve per qubit per leg, fresh bases, and link rates `(0.002, 0.038)`. Bob applies pooled check errors at 25%, 50%, and 100% of the cap and rejects at the first alarm. Each setting uses 10,240 attacked sessions and separately uses 4,096 sessions each for fitting and noise-only evaluation.

The test reruns Eve's stopping and Bob's subsequent observations at 95%, 99%, and 99.9% confidence, holding the noise-only rules fixed within each setting and readout mode. The two-Eve case gives zero declarations at all three thresholds. In the 16-Eve ideal-readout case with rejection on alarm, correct recoveries fall from 9,032 to 7,800 to 5,885 and wrong guesses fall from 248 to 32 to 4. When the exchange continues past Bob's alarm, Eve declares by the cap in all 10,240 stress sessions at each threshold. On these full paths, correct guesses rise from 9,974 to 10,198 to 10,234, and wrong guesses fall from 266 to 42 to 6. The 99% run reproduces the corresponding published counts. The posterior threshold concerns the modeled secret given Eve's records and assumed rates. A majority-vote comparison would need a rule that translates phase-dependent records into votes and specifies when Eve declares. [Threshold results](results/qft_confidence_sensitivity.csv)

```bash
python validation/qft_confidence_sensitivity.py
```

## Hardware-informed measurement option

The gate baseline exports wrong outcomes and shot counts for the prepared `|0⟩` and `|1⟩` same-state controls measured in Z. The saved Fez run measured `P(1|0) = 91/8192` and `P(0|1) = 187/8192`. The measurements include state preparation. The model applies these rates from physical qubit 0 independently to each decoded bit at Bob. His check scores and final key agreement both use the reported bits. Alarm fitting and held-out false-alarm trials use the same assignment model. The existing per-leg Pauli rates still describe the link.

The notebook's X–X and H–H bars show single-qubit round trips. The report's hardware table combines the saved Z-assignment counts and a separate decoder test. That test prepares every 2- and 4-qubit Fourier word with single-qubit gates and runs the inverse QFT. The shot-level Wilson intervals describe this job under a binomial approximation. Characterizing correlated errors and circuit or job variation would require further hardware measurements. The simulation uses only the single-qubit assignment rates. Local Aer uses synthetic X/H and readout noise. [Gate baseline](../Gate_Baseline.ipynb) · [Hardware results](../README.md#hardware-benchmark) · [QFT settings](../QFT_Repeated_Secret.ipynb)

## QFT block-size comparison

The proposal used two- and four-qubit blocks. The notebook also runs one-, eight-, and sixteen-qubit blocks. Sizes 1–8 send four payload bits and four fresh check bits per attempt, for 16 qubit transmissions counting both legs. The one-qubit layout randomly selects four dedicated check blocks each attempt. A disturbance to a payload block cannot propagate to a separate check block. The eight-qubit layout puts the entire payload and all four checks in one block. The 16-qubit layout puts four payload bits and twelve fresh checks in one block, for 32 qubit transmissions counting both legs. Its results reflect the larger block and the larger check budget together. All layouts use the same link noise and ideal circuit operations. [Notebook settings](../QFT_Repeated_Secret.ipynb)

At 16 qubits the simulator samples the decoded word one bit at a time using conditional Fourier probabilities. The ideal-readout joint score sums over the sixteen output words consistent with Bob's observed checks. With Fez-based readout, the simulator uses Fourier interpolation to marginalize over the latent decoded words and their noisy readout. The prepared-state score uses interpolated bit marginals, adjusted for readout when applicable. The validation test compares the Fourier calculations against enumeration of all 65,536 outputs. [Exchange implementation](../quantum_study/qft_exchange.py) · [Validation](test_qft_study.py)

The earlier block-size comparison uses 4,096 trials per batch for each size, a cap of 100 attempts, and alarm decisions at attempts 25, 50, and 100. Bob discards the key on any alarm. Four Eves each intercept with probability 2.5% per qubit per leg and choose Z with probability 0.1 on fresh basis draws. The noise rates are `(q_z, q_x) = (0.038, 0.002)` and the seed is `20261122`. The plot shows 95% Wilson intervals. The CSV records check and payload counts and exposure among accepted keys. [Comparison plot](../results/qft_block_sizes/comparison.png) · [Counts and settings](../results/qft_block_sizes/comparison.csv)

## QFT acceptance by secret

The sweep designated four confirmation settings. Each combined cohort has
640 attacked sessions per secret, for 10,240 total. Bob checks at 25%, 50%,
and 100% of the attempt cap. He accepts if the checks pass and the full keys
agree at the end.

The retrospective analysis highlighted the proposal's four-Eve confirmation.
It uses two-qubit blocks, 100 attempts, 2.5% interception per Eve per qubit
per leg, fresh bases with a 0.1 Z probability, and link rates
`(q_z, q_x) = (0.038, 0.002)`. The Holm correction includes all four
confirmation settings. The proposal setting contributes 12 tests across its
1,000- and 10,000-session cutoff fits, two readout models, and three detectors.
The mixed two-Eve setting and the four- and sixteen-Eve X-only stress settings
each contribute six tests from their 4,096-session cutoff fits.

Each Pearson test compares accepted and unaccepted counts across the 16
secrets in one setting, fit, readout, and detector. The smallest expected
cell count across the 30 tests is 6.5. Holm allows dependence from reusing sessions.

| Cutoff fit sessions | Prepared-state readout | Total accepted | Accepted per secret (out of 640) | Cramér's V | Pearson p | Holm-adjusted p |
|---:|---|---:|---:|---:|---:|---:|
| 1,000 | Ideal | 1,680 | 81–131 | 0.0608 | 0.000936 | 0.0262 |
| 10,000 | Ideal | 1,586 | 74–119 | 0.0604 | 0.00111 | 0.0300 |
| 1,000 | Fez-based | 814 | 36–79 | 0.0672 | 0.0000494 | 0.00143 |
| 10,000 | Fez-based | 935 | 40–85 | 0.0729 | 0.00000226 | 0.0000679 |

Prepared-state acceptance in the proposal setting shows a small overall
association with the secret under both fits and readout modes (Cramér's V
of 0.060–0.073). The observed gap between the lowest and highest per-secret
acceptance rates ranges from 6.7 to 7.8 percentage points. The other 26 tests
have adjusted p-values of at least 0.572. These exploratory results condition
on the tested settings and fitted cutoffs. The adjustment covers the
confirmation family, and the practical effect on Eve's recovery remains
unestablished. [Archived counts by secret](../results/qft_readout_sweep/by_secret.csv.gz)

The command below replays the proposal setting with both published cutoff
fits, checks the 10,000-fit counts against the archive, and combines the
1,000-fit counts with the archived counts for all four settings. [Audit implementation](qft_sweep_uncertainty.py)

```bash
python -m validation.qft_sweep_uncertainty --acceptance-by-secret
```

## First bounds on Eve's information

Let $K$ be the uniform four-bit key and $T_t$ contain only the coalition's modeled measurements and Alice's disclosed checks through attempt $t$. The exchange runs through $t$ attempts regardless of Bob's alarms. Eve stops intercepting when she declares a key. For her posterior $p_t$, the information in this transcript is $I(K;T_t)=4-\mathbb{E}[H(p_t)]$ bits.

On a given qubit, the secret can affect Eve's likelihood only if the last forward measurement and first return measurement are both in X. With independent hits and fresh bases, the pair's probability $p_{XX}$ while Eve is intercepting is the product of the endpoint X probabilities. Both legs use the same configured Eve order, including when the basis persists. The persistent-basis simulation runs both legs of each block before moving to the next block. For ordered Eves with hit rates $f_i$ and Z probabilities $r_i$, the probability the first recorded measurement is in X is $\sum_i f_i(1-r_i)\prod_{j<i}(1-f_j)$. Use $j>i$ for the last recorded measurement. For an all-X coalition of size $k$ with common interception $f$, $p_{XX}=[1-(1-f)^k]^2$.

A paired X outcome carries at most $C=1-h_2(q_x)$ bits, where $h_2$ is binary entropy. The relative outcome is binary and its conditional error probability lies between $q_x$ and $1-q_x$ for the proposal noise rates. Let $N$ be the number of qubit positions per attempt: $N=8$ for block sizes 1–8 and $N=16$ for the 16-qubit block. Thus $I(K;T_t)\le\min(4,Nt\,p_{XX}C)$. Eve's early stop can only reduce the number of these outcomes. [Record likelihood](../quantum_study/qft_exchange.py)

A lower bound follows from the first attempt alone. The rotation on the first qubit encodes the parity of the block word. When its least significant bit is payload, a paired X outcome gives one secret bit through a binary flip with probability $q_x$. Independent informative pairs and distinct secret bits in eligible blocks give $I(K;T_t)\ge Brp_{XX}C$ for $t\ge1$, where $r$ is the probability that the position carries payload and $B$ is the number of blocks. Sizes 2, 4, and 8 have $r=1/2$. The 16-qubit block has $r=4/16=1/4$. With one-qubit blocks, four of the eight dedicated blocks carry payload, so $Br=4$. A separate lower bound from Fano's inequality uses Eve's best-guess error probability $P_e$ and gives $\max(0,4-h_2(P_e)-P_e\log_2 15)$ bits.

The upper bound tightens by enumerating the check layouts, disclosed values, and qubit positions. In each case find the smallest and largest probabilities $a,b$ of equal X outcomes among the block words consistent with the disclosed checks. Maximize $h_2((1-u)a+ub)-(1-u)h_2(a)-uh_2(b)$ over $0\le u\le1$ to bound what the next pair can reveal under any prior. Averaging these capacities over the layouts, values, and positions replaces $C$ in the upper bound. At $q_x=0.038$ the averages are 0.34427 bits for two-qubit blocks and 0.39203 bits for four-qubit blocks.

For the notebook's default two-qubit, two-Eve settings, the chance of an X pair on a signal is 0.00060941 during interception. At 100 attempts the lower bound is **0.00093 bits**, the loose upper bound is **0.374 bits**, and the layout-aware upper bound is **0.168 bits**. The full-cap transcript estimate is **0.166 bits** with a Monte Carlo standard error of **0.0052 bits**, based on 4,096 trials with seed `7120`. It uses the full-cap transcript definition above.

### Information by public outcome

The separate outcome analysis replays the 10,240-session mixed two-Eve confirmation at the 99% declaration threshold. Bob uses pooled checks and rejects on alarm at attempt 25, 50, or 100. The analysis treats the alarm time, acceptance, or rejection due to key mismatch as public. Eve's transcript includes disclosures through that outcome's attempt and ends at the first alarm for rejected sessions. The simulation checks final key equality directly. A concrete key-confirmation protocol could disclose additional information.

Let $O$ be the public outcome and $T_O$ the transcript up to its stopping attempt. For each outcome $o$, the predictive lower bound on $I(K;T_O\mid O=o)$ is $H(K\mid O=o)+\mathbb E[\log_2 q(K\mid T_O)\mid O=o]$, where $q$ is Eve's original modeled posterior. The analysis evaluates $q$ at the true simulated key. The bound follows because the true outcome-conditioned posterior minimizes expected log loss. The within-outcome key entropy upper-bounds the conditional information. Stratified bootstrap intervals describe Monte Carlo uncertainty with the fitted alarm rule held fixed. [Outcome counts and estimates](results/qft_conditional_information.csv)

Among the 1,844 ideal-readout acceptances, the predictive lower estimate is **0.140 bits**. Among the 2,169 Fez-based acceptances, it is **0.151 bits**. The full-cap 0.166-bit estimate above addresses a different transcript and population. The public outcome alone gives descriptive plug-in estimates of 0.0039 and 0.0048 bits, respectively. These small estimates include finite-sample bias. Zero declarations by the 99% rule can coexist with measurable partial information. [Outcome results](results/qft_conditional_information.csv)

```bash
python validation/qft_conditional_information.py
```

## QFT research direction

A follow-up could study Alice's encoder as a phase oracle under input substitution. The scenario assumes an accepted substitute block, quantum memory, and whole-block access on both legs. Partial access, memory noise, and exchange timing determine how well the idealized scenario would apply. [Encoding circuit, §4.1 and §6.1](https://arxiv.org/abs/2404.12507v2)
