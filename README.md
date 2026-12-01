# Quantum eavesdropping detection studies

ECSE 6969 final project · Andrew Napieraj and Ian Chuang

[Run the notebooks](#run-all) · [Paired QFT results](#paired-qft-readout-sweep) · [Earlier QFT studies](#earlier-qft-studies) · [BB84 proposal results](#proposal-setting-results) · [Validation](#validation) · [Future work](#future-work)

## Run All

Use the same `requirements.txt` for all three notebooks and the validation scripts. From the repository root, install the dependencies and launch Jupyter.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open a notebook, edit the first code cell if needed, and choose **Run All**. The figures appear directly under the cells that produce them.

[Glossary of settings, metrics, and result columns](validation/MODEL_NOTES.md#glossary)

| Notebook | Figures you get |
| --- | --- |
| [BB84](BB84.ipynb) | Detection with one final alarm decision or several scheduled decisions, for QBER, U2, and U4. Zero interception gives the held-out false-alarm rate. |
| [QFT repeated secret](QFT_Repeated_Secret.ipynb) | False alarms, Eve's recovery, and what happens when Bob dismisses an alarm or changes when he checks. |
| [Gate baseline](Gate_Baseline.ipynb) | X/H round-trip error rates and whole-word and per-bit errors for the 2- and 4-qubit inverse QFT. The default submits one job to `ibm_fez`. |

## Study scope

BB84 and QFT start with the Erven reference noise rates. The BB84 notebook offers a broader sweep in its first cell. The QFT notebook starts with two Eves using different basis biases and compares pooled errors, the joint check-pattern score, and prepared-state check errors on the same trials. It uses the published two-pass circuit and the proposal's repeated four-bit secret. [Paired sweep and figures](#paired-qft-readout-sweep) · [Proposal deliverable status](validation/MODEL_NOTES.md#proposal-deliverables) · [Script and result inventory](validation/SCRIPT_REVIEW.md) · [Information bounds](validation/MODEL_NOTES.md#first-bounds-on-eves-information)

The BB84 and QFT simulations use a fixed noise profile within each setting. Sweeps compare different profiles across settings. [Noise model and limitation](validation/MODEL_NOTES.md#fixed-channel-noise-profiles)

The block-size comparison covers 1, 2, 4, 8, and 16 qubits per block. All five settings carry the same four-bit secret. The 16-qubit block uses twelve hidden checks per attempt, compared with four checks at the other sizes. [Comparison plot](results/qft_block_sizes/comparison.png) · [Counts and settings](results/qft_block_sizes/comparison.csv)

From the repo root, run `python qkd_connect.py` with your local `apikey.json` beside it. Then open the gate notebook and choose **Run All**. The notebook loads your saved account and submits to the backend named in `QPU`, which defaults to `ibm_fez`. [Account setup script](qkd_connect.py) · [Gate baseline](Gate_Baseline.ipynb)

The gate notebook's `MIN_BACKEND_QUBITS` defaults to 100. Set it to 0 to size the minimum from the selected physical layout. [Gate baseline configuration](Gate_Baseline.ipynb#configuration)

Set `USE_HARDWARE_BASELINE = True` in the repeated-secret notebook to use the saved Fez readout measurements in `results/gate_baseline_hardware.json`. Bob's alarms are recalibrated with those rates. To use the saved Aer rates, point `GATE_BASELINE_FILE` at `results/gate_baseline_aer.json`. [Repeated-secret notebook](QFT_Repeated_Secret.ipynb)

The gate notebook also decodes every known word at the sizes in `QFT_DECODER_WIDTHS`. It shows a computational-basis control and the inverse QFT side by side. The separate `results/qft_decoder_hardware.json` or `results/qft_decoder_aer.json` export preserves the observed words, error rates, and compiled two-qubit operations for each size. [Decoder benchmark](Gate_Baseline.ipynb#bobs-inverse-qft-on-known-words)

The saved `ibm_fez` run measured 100 wrong outcomes in 8,192 shots for prepared 0 (1.22%) and 192 in 8,192 for prepared 1 (2.34%) on physical qubit 0. The repeated-secret model uses these two assignment rates when the hardware baseline is enabled. [Hardware baseline](results/gate_baseline_hardware.json)

| QFT block size | Control word errors | Inverse QFT word errors |
| --- | ---: | ---: |
| 2 qubits | 930 / 16,384 (5.68%) | 2,392 / 16,384 (14.60%) |
| 4 qubits | 5,681 / 65,536 (8.67%) | 36,251 / 65,536 (55.31%) |

The decoder rates include state preparation, the compiled inverse QFT, and readout. The compiled two-qubit operation was CZ at both sizes. [Hardware decoder counts](results/qft_decoder_hardware.json)

## Paired QFT readout sweep

The sweep uses **1,251 attack settings** and **1,317,888 matched sessions per readout model**. Each setting tests all 16 four-bit secrets equally. The proposal grid uses 2- and 4-qubit blocks, 1–4 Eves, 0.5–2.5% interception per Eve per qubit per leg, and ten link noise profiles. Extensions reach 16 Eves, 5% interception, 500 attempts, and 16 qubits per block. Each session reuses the same value with fresh hidden checks and private phases. [Exact settings and run provenance](results/qft_readout_sweep/manifest.json)

Both readout models share the link noise, interception records, and Eve's declaration. The Fez-informed model applies the saved qubit-0 assignment probabilities independently to Bob's decoded bits. Bob's three detectors are fitted separately in each mode to target a 5% chance of any noise-only alarm, with randomized decisions at exact cutoff ties. The sweep submitted **zero hardware jobs**. The separate decoder benchmark above uses the saved Aer and Fez measurements.

### Readout changes the detector comparison

![Proposal recovery counts and held-out false alarms for pooled, joint, and prepared-state checks under both readout models.](results/qft_readout_sweep/proposal_recovery_readout.png)

At 100 attempts, Fez-informed readout changed recoveries before Bob's alarm from **68 to 86** for pooled errors, **59 to 91** for joint-check surprisal, and **144 to 113** for prepared-state checks, out of **1,105,920** attacked sessions per detector and mode. With pooled checks, final key agreement fell from **67.8% to 63.5%** and Bob's alarm rate fell from **44.5% to 38.8%**. Acceptance rose from **36.9% to 39.0%**. The held-out pooled false-alarm rates were **4.97%** and **5.12%**. The default two-Eve mixed-basis confirmation recorded **0/10,240** recoveries before alarm in each mode for all three detectors.

### Later checks give Eve more time

![X-only recovery and exposed acceptance by coalition size and interception rate, with recovery across four attempt caps and decision schedules.](results/qft_readout_sweep/x_only_stress_windows.png)

With **16 X-only Eves at 2.5% each** and a 200-attempt cap, the first decision at attempt **20** gave **1,656/10,240** ideal-readout recoveries before alarm. Moving Bob's first decision to attempt **199** raised that to **10,198/10,240**. The Fez-informed results were **1,884/10,240** and **10,198/10,240**, respectively. The exposure heatmap separately counts recoveries for keys Bob actually accepted.

### Clearing an alarm lets more exposed keys pass

![Exposed keys per attacked trial, exposure among accepted keys, overall acceptance, and paired switches for reject and reset policies.](results/qft_readout_sweep/assignment_policy_tradeoff.png)

For the same 16-Eve setting with decisions at attempts 50, 100, and 200, clearing early alarms reduced Fez-informed rejection of noise-only sessions from **4.88% to 1.37%**. Exposed acceptances rose from **655 to 6,500 per 10,240 attacked sessions**. Bob accepted 660 and 6,527 keys under the two policies, respectively. The comparable ideal-readout exposure counts were **462** and **6,935**. The readout model increased exposure under strict rejection and decreased it under reset in this setting.

### Block width and the repeated four-bit value

![Recovery and acceptance at block widths from one to sixteen qubits, with per-secret counts for all sixteen four-bit patterns.](results/qft_readout_sweep/block_secret_structure.png)

The 16-qubit block carries **12 hidden checks per attempt**, compared with four at the other widths. In that width comparison, pooled checks accepted **19/1,024** sessions with ideal readout and **23/1,024** with Fez-informed readout. The lower panels use **640 sessions per secret** from the separate two-qubit proposal confirmation. For its Fez-informed prepared-state score, recovery counts ranged from **7 to 19** across the 16 values.

<details>
<summary>Run settings and reproduction</summary>

Bob wins ties with Eve's 99%-confidence declaration. On shorter proposal check budgets, Bob scores the retained checks from the decoded blocks and Eve updates after a complete attempt. The chain encounters Eves in configured order on both legs. At a redraw probability of 0.1, each block completes both legs before the next block and each passing signal can trigger a redraw, including misses. For full sessions, Bob accepts only if his final key agrees with Alice's and the alarm policy allows it.

The `screen` rows contain 1,024 attacked sessions per setting. The `combined` rows for four prespecified settings use the screening trials plus 9,216 more from an independent seed. Bob's cutoffs were fitted using 1,000 and 10,000 noise-only sessions for the proposal grid and 4,096 for the extensions. Each calibration group uses a separate 4,096-session holdout shared by the attack settings in that group. Holdout counts repeat across those settings in the CSV. [Counts by setting and readout mode](results/qft_readout_sweep/summary.csv.gz) · [Paired outcome counts](results/qft_readout_sweep/paired.csv.gz) · [Counts by four-bit secret](results/qft_readout_sweep/by_secret.csv.gz)

```sh
python scripts/plot_qft_sweep.py
```

To reproduce the published run with its recorded source hashes, start from the linked commit. Run the timing pilot first and use the same source version and work directory when resuming the sweep. [Published sweep source](https://github.com/Napieraj2/Quantum/tree/15390068359d771058fe8e531694479410c6848b)

```sh
python -m quantum_study.qft_sweep --pilot --work-dir ../qft-readout-work
python -m quantum_study.qft_sweep --work-dir ../qft-readout-work
```

For a comparison with a different saved hardware baseline or false-alarm target, pass `--gate-baseline` or `--target-false-alarm` to both commands. These settings go into the run manifest. With custom inputs, results default to the run's checkpoint directory. Pass that result directory to `python scripts/plot_qft_sweep.py --input-dir` and use `--output-dir` to save its figures separately.

To change the physical sweep, edit the `SWEEP_PROFILES` entry named `comparison`. The runner tests every combination in its tuple fields. Each Eve coalition lists one Z-basis probability per Eve. The false-alarm target and saved hardware baseline apply to the whole profile and can be changed there too. Custom sweeps use blocks of 1, 2, or 4 qubits and Bob's decisions at 25%, 50%, and 100% of the attempt cap. [Sweep profile](quantum_study/qft_sweep_grid.py)

```sh
python -m quantum_study.qft_sweep --profile comparison --pilot --work-dir ../qft-readout-work
python -m quantum_study.qft_sweep --profile comparison --work-dir ../qft-readout-work
```

The runner prints the custom result directory. Its manifest records the profile and settings. Use `summary.csv.gz` and `paired.csv.gz` to compare custom runs. Running without `--profile` reads the original setting list from the published manifest, including its wider block experiments.

</details>

<a id="qft-alarm-response-results"></a>
## Earlier QFT studies

<details>
<summary>Earlier alarm-response and original proposal-grid results</summary>

### Alarm-response sweep

The earlier X-only follow-up tested 300 attack settings with 1,024 trials each and a 100-attempt cap. **Reject on alarm** discards the key as soon as Bob alarms. **Reset on early alarm** lets Bob dismiss an alarm before the final attempt, clear his accumulated evidence, and keep testing the same key. Both policies reject the key if Bob alarms on the final attempt or his key differs from Alice's. Bob makes alarm decisions at attempts 25, 50, and 100 on the fixed schedule. The random schedule chooses 2–4 attempts for those decisions, always including attempt 100. [Full sweep data](results/qft_alarm_policy_sweep.csv)

| Schedule | Detector | Bob's response | Noise-only trials rejected by alarm | Exposed keys / all attacked trials | Exposed keys / accepted sessions |
| --- | --- | --- | ---: | ---: | ---: |
| Fixed | Pooled check errors | Reject on alarm | 4.95% | 0.37% | 1,134 / 96,134 |
| Fixed | Pooled check errors | Reset on early alarm | 1.07% | 6.11% | 18,766 / 137,849 |
| Fixed | Joint-check surprisal | Reject on alarm | 5.02% | 0.37% | 1,142 / 95,448 |
| Fixed | Joint-check surprisal | Reset on early alarm | 1.08% | 6.11% | 18,770 / 137,137 |
| Random | Pooled check errors | Reject on alarm | 4.99% | 0.54% | 1,668 / 95,649 |
| Random | Pooled check errors | Reset on early alarm | 0.92% | 6.57% | 20,185 / 153,024 |
| Random | Joint-check surprisal | Reject on alarm | 4.97% | 0.56% | 1,714 / 95,216 |
| Random | Joint-check surprisal | Reset on early alarm | 0.96% | 6.57% | 20,190 / 152,528 |

Each row uses 20,480 noise-only trials and 307,200 attacked trials. Both policies use the same trials. The table counts a key as exposed when Bob accepts it and Eve has recovered it. Dismissing early alarms reduces rejections due to noise and increases how often Bob accepts an exposed key.

### When does Bob alarm or Eve recover?

![Share of attacked trials where Bob alarms first or Eve recovers first, by attempt. Bob can alarm at attempts 25, 50, and 100.](results/qft_alarm_recovery_timing.png)

This setting uses two-qubit blocks, Erven reference noise, and 16 X-only Eves intercepting 2.5% of qubits per Eve per leg. Bob uses pooled check errors and rejects on alarm. Each line follows the share of trials where Bob alarmed first or Eve recovered first by that attempt. An alarm on the same attempt as Eve's guess counts for Bob. In **159 of the 182 trials where Eve recovered first**, she did so before Bob's first chance to alarm.

### How does coalition size affect recovery?

![Recovery before Bob's first alarm by number of Eves and interception rate, with fixed and random schedules.](results/qft_coalition_recovery.png)

Each point combines 20,480 attacked trials across both block sizes and all ten noise profiles, using pooled check errors. As the number of Eves increases, so does the chance at least one Eve intercepts a given qubit on a leg.

### Original proposal QFT sweep

The original proposal sweep uses the ten distinct noise pairs in §2 of the proposal. These include zero noise and balanced or 90%-skewed rates at 1%, 2%, and 4% mean noise. The Erven pair `(0.002, 0.038)` is the 2% mean case with higher errors in the X basis. Percentages in the tables average the included settings. The bundle contains the individual results and a self-contained QFT runner. From the extracted folder, run `python qft_runner/run.py` in the study’s Python environment. [Proposal setting data and runner](results/proposal_setting_results.zip)

#### QFT repeated secret

The run covers **1,080 attack settings and 20 noise-only controls** across two- and four-qubit blocks. A coalition has 1, 2, or 4 Eves sharing a configured intercept probability of 0.5%, 1%, or 2.5%, a Z-basis probability of 0.1, 0.5, or 0.9, and a per-signal basis redraw probability of 0.1 or 1. Each Eve samples her own interception events. Each attack setting uses 256 trials, and each control uses 1,024 held-out trials.

QFT uses known channel rates for the likelihoods and fits each alarm rule on 1,000 or 10,000 noise-only trials. Bob makes one alarm decision at the full retained-check budget or up to three at 25%, 50%, and 100% of that budget, rounded up to a whole check. At each decision he uses all checks collected so far. The 100-attempt study makes decisions at attempts 25, 50, and 100, with four retained checks per attempt. Eve updates her confidence in each possible key after every complete attempt. An alarm on the same attempt as her guess counts for Bob. Columns give **pooled check errors / joint-check surprisal**.

| Budget | Bob can alarm after | Fit paths | Noise-only alarms | Bob alarmed first | Eve recovered first |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 checks | 20 checks | 1,000 | 4.97% / 4.85% | 14.84% / 15.14% | 0% / 0% |
| 20 checks | 20 checks | 10,000 | 5.06% / 5.12% | 14.97% / 15.58% | 0% / 0% |
| 20 checks | 5, 10, or 20 checks | 1,000 | 5.09% / 5.25% | 13.64% / 14.41% | 0% / 0% |
| 20 checks | 5, 10, or 20 checks | 10,000 | 5.12% / 5.25% | 13.74% / 14.46% | 0% / 0% |
| 50 checks | 50 checks | 1,000 | 4.78% / 4.82% | 21.93% / 22.75% | 0% / 0% |
| 50 checks | 50 checks | 10,000 | 4.89% / 4.94% | 22.28% / 23.15% | 0% / 0% |
| 50 checks | 13, 25, or 50 checks | 1,000 | 5.03% / 5.03% | 20.45% / 20.79% | 0% / 0% |
| 50 checks | 13, 25, or 50 checks | 10,000 | 4.91% / 5.01% | 20.38% / 20.94% | 0% / 0% |
| 100 checks | 100 checks | 1,000 | 5.01% / 5.12% | 29.69% / 30.72% | 0% / 0% |
| 100 checks | 100 checks | 10,000 | 4.98% / 5.02% | 29.70% / 30.60% | 0% / 0% |
| 100 checks | 25, 50, or 100 checks | 1,000 | 4.92% / 4.99% | 26.77% / 28.04% | 0% / 0% |
| 100 checks | 25, 50, or 100 checks | 10,000 | 4.94% / 4.95% | 26.76% / 27.88% | 0% / 0% |
| 100 attempts | 25, 50, or 100 attempts | 1,000 | 4.97% / 5.02% | 43.99% / 45.56% | 0.0054% / 0.0054% |
| 100 attempts | 25, 50, or 100 attempts | 10,000 | 5.04% / 5.05% | 44.46% / 45.78% | 0.0054% / 0.0054% |

At 100 attempts, each detector recorded **15 recoveries before alarm in 276,480 attacked trials** for each calibration size. All recoveries occurred with four Eves intercepting at 2.5% each. The highest observed setting was **4/256 (1.56%)** with two-qubit blocks, a Z-basis probability of 0.1, a redraw probability of 1, and noise rates `(0.038, 0.002)`.

With 10,000 fit paths, Eve recovered **7 of the 102,038** keys Bob accepted with the pooled detector and **7 of the 99,549** keys he accepted with the joint detector. Bob accepted only if he never alarmed and his final key matched Alice's. Both detectors used the same attack trials.

</details>

## Proposal setting results

The original proposal bundle also contains the BB84 detector comparison below,
the independent control, manifests, and the self-contained QFT runner.
[Proposal setting data and runner](results/proposal_setting_results.zip)

### BB84 detector comparison

The BB84 run covers the same ten noise pairs and three proposal interception probabilities in its one-way sifted-check model, plus attack-free controls. It uses all three Eve basis biases, 20, 50, and 100 retained checks, four independent fits at each of 1,000 and 10,000 calibration trials per state, and the true-rate control. The tests with one final alarm decision use 5,000 evaluation trials per setting. Those with multiple scheduled decisions use 3,000. Columns give **pooled QBER / basis U2 / state U4**.

| Retained check budget | Bob can alarm after | Noise-only alarms | Alarms during interception |
| ---: | --- | ---: | ---: |
| 20 | 20 checks | 5.12% / 5.22% / 5.18% | 7.08% / 8.29% / 8.26% |
| 20 | 5, 10, or 20 checks | 5.05% / 4.97% / 5.01% | 6.71% / 7.99% / 8.03% |
| 50 | 50 checks | 5.03% / 5.14% / 5.08% | 8.62% / 11.23% / 11.14% |
| 50 | 13, 25, or 50 checks | 5.14% / 5.39% / 5.36% | 8.36% / 10.94% / 10.92% |
| 100 | 100 checks | 5.20% / 4.93% / 4.96% | 10.97% / 14.18% / 14.08% |
| 100 | 25, 50, or 100 checks | 4.96% / 4.94% / 4.94% | 10.26% / 13.80% / 13.77% |

The independent BB84 control used 400,000 transmitted rounds per interception fraction. Its largest deviation from the expected sifted QBER of `f/4` was 2.13 binomial standard errors. The result bundle also includes the normal approximation for a single final decision and Wilson intervals for the evaluation runs. The proposal's sharp Bernoulli bounds are a separate analysis.

## Validation

```sh
python -m unittest discover -s validation -p "test_*.py" -v
```

- **BB84** tests the four prepared states, sifting, ideal intercept-resend QBER
  of `f/4`, and state-conditioned baseline errors.
- **QFT** tests the exact Eve likelihood, circuit and decoder behavior, paired
  readout paths, and detector outcomes.

Run `python validation/independent_bb84_validation.py` to regenerate the
[independent BB84 figure and CSVs](validation/results/). It uses 400,000
transmitted rounds per interception fraction and a fixed seed. See the
[model notes](validation/MODEL_NOTES.md) for formulas and limitations and the
[script review](validation/SCRIPT_REVIEW.md) for the source and artifact
inventory. Notebook runs display the study figures.

Run `python validation/bb84_power_check.py` to regenerate Ian Chuang's
fixed-count BB84 power control using known error rates and exact binomial
probabilities. [Method and results](validation/MODEL_NOTES.md#exact-bb84-power-check)

## Future work

The 500-attempt channel-drift demo compares a fixed baseline with one updated
after each decision. It studies Bob's alarm behavior under time-correlated
noise, with and without interception. Run it from the repository root with
`python -m future_work.qft_channel_drift`. Add `--plot` to display the alarm
curves. [Channel-drift demo](future_work/qft_channel_drift.py) · [Research directions](validation/MODEL_NOTES.md#qft-research-direction)
