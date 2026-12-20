# Quantum eavesdropping detection studies

ECSE 6969 final project · Andrew Napieraj and Ian Chuang

[Final report (PDF)](report/Final_Report.pdf) · [LaTeX source](report/Final_Report.tex) · [Presentation (PPTX)](report/final_ppt.pptx)

[Run the notebooks](#run-all) · [Paired QFT results](#paired-qft-readout-sweep) · [BB84 results](#bb84-detector-comparison) · [Hardware](#hardware-benchmark) · [Validation](#validation) · [Script analysis](quantum_study/Script_Analysis.md#index) · [Future work](#future-work)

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
| [BB84](BB84.ipynb) | The default broad preset compares pooled QBER, U2, and U4 at final and scheduled decisions. Zero interception gives the held-out false-alarm rate. |
| [QFT repeated secret](QFT_Repeated_Secret.ipynb) | A local simulation of false alarms, Eve's recovery, and Bob's acceptance decisions. The default uses the saved Fez readout errors. |
| [Gate baseline](Gate_Baseline.ipynb) | X/H round-trip error rates and decoder errors for the 2- and 4-qubit inverse QFT. The default `RUN_MODE = "ideal"` uses local Aer with synthetic noise enabled. Selecting `"hardware"` submits a job to `ibm_fez`. |

## Study scope

The study extends the two-pass QFT exchange to fixed Pauli noise on both legs, calibrated alarm decisions, and recovery of a repeated four-bit secret by a coalition. It compares pooled check errors, joint-check surprisal, and prepared-state check errors on shared trials. The primary outcome is correct recovery before Bob's first alarm. The BB84 control tests how Eve's bias toward measuring in Z changes the detector ranking under asymmetric noise. [Source exchange](https://arxiv.org/abs/2404.12507v2) · [Deliverables and closeout](validation/MODEL_NOTES.md#proposal-deliverables) · [Information bounds](validation/MODEL_NOTES.md#first-bounds-on-eves-information)

## Paired QFT readout sweep

The sweep uses **1,251 attack settings** and **1,317,888 matched sessions per readout model**. Each setting tests all 16 four-bit secrets equally. The proposal grid uses 2- and 4-qubit blocks, 1–4 Eves, 0.5–2.5% interception per Eve per qubit per leg, and ten link noise profiles. Extensions reach 16 Eves, 5% interception, 500 attempts, and 16 qubits per block. Each session reuses the same value with fresh hidden checks and private phases. [Exact settings and run provenance](results/qft_readout_sweep/manifest.json)

Both readout models share the link noise, interception records, and Eve's declaration. The Fez-based model applies the saved qubit-0 assignment probabilities independently to Bob's decoded bits. Bob's three detectors are fitted separately in each mode to target a 5% chance of any noise-only alarm, with randomized decisions at exact cutoff ties. The sweep is a simulation using assignment probabilities from the separate hardware benchmark below.

### Readout changes the detector comparison

![Proposal recovery counts and held-out false alarms for pooled, joint, and prepared-state checks under both readout models.](report/figures/proposal_recovery_readout.png)

The exploratory comparison weights 1,080 settings equally and uses the initial screening cohort, 10,000-session fits, and immediate rejection at checks on attempts 25, 50, and 100. Each detector and readout model uses 1,105,920 attacked sessions and 81,920 distinct noise-only sessions across 20 calibration groups. A recovery counts when Eve correctly declares the secret before Bob's first alarm, or by the cap if Bob raises none. [Exact detector-table row filter](validation/MODEL_NOTES.md#qft-sweep-uncertainty)

| Detector | Total recoveries, ideal / Fez | Recovery in one mode, ideal only / Fez only | False-alarm rate, ideal / Fez |
| --- | ---: | ---: | ---: |
| Pooled check errors | 68 / 89 | 8 / 29 | 4.97% / 5.14% |
| Joint-check surprisal | 59 / 89 | 6 / 36 | 4.99% / 5.07% |
| Prepared-state check errors | 144 / 118 | 40 / 14 | 5.12% / 5.01% |

Under ideal readout, prepared-state weighting yielded more Eve recoveries than either alternative, indicating weaker protection on this grid. The simultaneous 95% contrasts include zero under Fez-based readout. The intervals condition on the tested grid and fitted rules. Individual groups had 4.00–6.59% false alarms, and 97 of 120 estimates were within the descriptive 4.5–5.5% band. Two headline rules in the same group exceeded 5% after correction. The focused two-Eve confirmation recorded **0/10,240** recoveries per detector and mode. [Group calibration intervals](validation/results/qft_headline_false_alarms.csv) · [Uncertainty analysis](validation/MODEL_NOTES.md#qft-sweep-uncertainty)

The focused two-Eve replay conditions on Bob's modeled public outcome and uses Eve's records through the decision. Among accepted sessions, it estimates leakage lower bounds of 0.140 bits under ideal readout and 0.151 bits under Fez-based readout. The bootstrap intervals hold the fitted alarm rules fixed. [Outcome analysis](validation/MODEL_NOTES.md#information-by-public-outcome)

### Later checks give Eve more time

This stress comparison uses two-qubit blocks, the fixed rates adapted from Erven's source-visibility estimates, pooled check errors, **16 X-only Eves** with **2.5% interception per Eve per signal per leg**, and a **200-attempt** cap. Each cell counts correct recovery before Bob's first alarm out of the same 10,240 attacked sessions. [Reference rates](https://arxiv.org/abs/0901.0960)

| Bob checks at attempts | Ideal readout | Fez-based readout |
| --- | ---: | ---: |
| 20, 100, 180, 200 | 1,656 (16.17%) | 1,906 (18.61%) |
| 199, 200 | 10,198 (99.59%) | 10,198 (99.59%) |

The schedules differ in both the timing and number of decisions. Each has a separately fitted alarm cutoff. [Sweep counts](results/qft_readout_sweep/summary.csv.gz)

The simulator uses **99%** as Eve's default declaration threshold. With rejection on alarm, raising the threshold from 95% to 99.9% reduced correct recoveries from **9,032 to 5,885** of 10,240 ideal-readout stress sessions. If the exchange continues through the cap regardless of alarm, correct guesses rise from **9,974 to 10,234** and wrong guesses fall from 266 to 6. The test kept Bob's schedule and calibration fixed. [Threshold results and reproduction](validation/MODEL_NOTES.md#eve-declaration-sensitivity)

<a id="qft-alarm-response-results"></a>

### Clearing an alarm lets more exposed keys pass

The same stress setting uses decisions at attempts **50, 100, and 200**. Resetting clears Bob's evidence after an early alarm as Alice continues with the same secret. Each row uses 4,096 noise-only sessions and 10,240 attacked sessions. Exposed acceptances count keys Bob accepted and Eve recovered, with percentages of all attacked sessions. Mean costs use the attacked sessions and count qubit transmissions on both legs.

| Readout | Bob's response | Noise-only alarms | Noise-only rejections by alarm | Accepted keys | Exposed accepted keys | Mean checks | Mean qubits sent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ideal | Reject on alarm | 217 | 217 | 466 | 462 (4.51%) | 243.6 | 974.5 |
| Ideal | Reset on early alarm | 217 | 50 | 6,963 | 6,935 (67.72%) | 800 | 3,200 |
| Fez-based | Reject on alarm | 199 | 199 | 639 | 634 (6.19%) | 261.2 | 1,044.8 |
| Fez-based | Reset on early alarm | 199 | 55 | 6,573 | 6,546 (63.93%) | 800 | 3,200 |

Discarding alarm evidence while reusing the key was unsafe in the 16-Eve stress test. Exposed acceptance rose from **4.51% to 67.72%** of attacked sessions under ideal readout and from **6.19% to 63.93%** under Fez-based readout. Fewer noise-only sessions ended in rejection, and the number of sessions with any alarm stayed the same. [Sweep counts](results/qft_readout_sweep/summary.csv.gz)

<details>
<summary>Run settings and reproduction</summary>

Bob wins ties with Eve's 99%-confidence declaration. On shorter check budgets, Bob scores the retained checks from the decoded blocks and Eve updates after each complete attempt. The exchange uses the same configured Eve order on both legs. At a redraw probability of 0.1, each block completes both legs before the next block and each passing signal can trigger a redraw. At the cap, the simulator compares Bob's final key with Alice's true key and checks the alarm policy.

The `screen` rows contain 1,024 attacked sessions per setting. The `combined` rows for four prespecified settings use the screening trials plus 9,216 more from an independent seed. Bob's cutoffs were fitted using 1,000 and 10,000 noise-only sessions for the proposal grid and 4,096 for the extensions. Each calibration group uses a separate 4,096-session holdout shared by the attack settings in that group. Holdout counts repeat across those settings in the CSV. [Counts by setting and readout mode](results/qft_readout_sweep/summary.csv.gz) · [Paired outcome counts](results/qft_readout_sweep/paired.csv.gz) · [Counts by four-bit secret](results/qft_readout_sweep/by_secret.csv.gz)

```sh
python validation/plot_qft_sweep.py --report-layout --output-dir report/figures
```

The published tables use the linked commit and the package versions and Fez export recorded in the manifest. To reproduce the published run exactly, use that source and environment. The commands below rerun the published design with the current code. Use the same work directory, workers, and settings for each pilot and resume. Write each export to its own directory. [Verified sweep source](https://github.com/Napieraj2/Quantum/tree/3029e67eff667221a56d6479eba96d2e5bd025e4)

```sh
python -m quantum_study.qft_sweep --pilot --work-dir ../qft-readout-work
python -m quantum_study.qft_sweep --work-dir ../qft-readout-work --output ../qft-readout-results
python validation/plot_qft_sweep.py --input-dir ../qft-readout-results --output-dir ../qft-readout-results
```

Pass the same `--gate-baseline` hardware export or `--target-false-alarm` to both commands to change the assignment data or alarm target. The plotter renders the proposal projection from the published design.

To change the physical sweep, edit the `SWEEP_PROFILES` entry named `comparison`. The runner tests every combination in its tuple fields. Each Eve coalition lists one Z-basis probability per Eve. The false-alarm target and saved hardware baseline apply to the whole profile and can be changed there too. Custom sweeps use blocks of 1, 2, or 4 qubits and Bob's decisions at 25%, 50%, and 100% of the attempt cap. [Sweep profile](quantum_study/qft_sweep_grid.py)

```sh
python -m quantum_study.qft_sweep --profile comparison --pilot --work-dir ../qft-comparison-work
python -m quantum_study.qft_sweep --profile comparison --work-dir ../qft-comparison-work
```

The default output is the results directory inside the run-specific work directory. Its manifest records the profile and settings. Use `summary.csv.gz` and `paired.csv.gz` to compare custom runs. Running without `--profile` reads the original setting list from the published manifest.

</details>

<a id="proposal-setting-results"></a>

## BB84 detector comparison

![BB84 alarm rates versus Eve's Z-basis probability for final and scheduled checks.](results/bb84_eve_basis.png)

The figure holds the asymmetric reference noise rates, **2.5% interception**, and **100 retained checks** fixed. Points average four fits of 10,000 calibration checks per prepared state. Whiskers span the fit-to-fit range on shared evaluation trials. In the separate known-rate calculation at exactly **5.00% false alarms**, weighted detection power is **22.29%** versus **11.97%** for pooled QBER at an Eve Z probability of 0.5. At 0.9, the ordering reverses (**9.96%** weighted and **11.64%** pooled). [Exact BB84 calculation](validation/MODEL_NOTES.md#exact-bb84-power-check) · [Final report](report/Final_Report.pdf)

Regenerate the figure with `python validation/plot_bb84_bias.py`. [Saved BB84 settings](results/bb84_proposal_settings.csv.gz)

### Calibration and signal costs

The calibration studies compare known noise rates, estimates from independent noise-only counts, and the corners of joint 95% confidence regions for the rates. The alarm ranges summarize the tested cases. The BB84 cost study counts retained checks up to the first alarm or budget. Under independent uniform bases, the expected number of signals sent is twice the mean retained count, including discards during sifting. [Methods and reproduction](validation/MODEL_NOTES.md#finite-calibration-and-bb84-stopping-costs) · [BB84 calibration](validation/results/bb84_finite_calibration.csv) · [QFT calibration](validation/results/qft_finite_calibration.csv) · [BB84 stopping costs](results/bb84_stopping_costs.csv)

At the 100-check budget, mean BB84 costs across detectors and Eve biases give the following ranges. Each mean averages four fits.

| Decision schedule | Noise-only checks / signals sent | 2.5% interception checks / signals sent |
| --- | ---: | ---: |
| Final only | 100 / 200 | 100 / 200 |
| At checks 25, 50, and 100 | 97.38–97.59 / 194.75–195.18 | 81.83–95.71 / 163.67–191.43 |

## Hardware benchmark

The saved `ibm_fez` run measured effective preparation and Z-basis readout errors on physical qubit 0 and separately benchmarked decoding of known words. The Fez-based simulation applies only the two qubit-0 rates as independent assignment errors on Bob's decoded bits. A full hardware exchange would require measurements of both links and correlated errors. [Assignment counts](results/gate_baseline_hardware.json) · [Decoder counts](results/qft_decoder_hardware.json)

| Measurement | Computational control errors | Inverse QFT errors |
| --- | ---: | ---: |
| Prepared 0, measured in Z | 91 / 8,192 (1.11%) | — |
| Prepared 1, measured in Z | 187 / 8,192 (2.28%) | — |
| 2-qubit known word | 604 / 16,384 (3.69%) | 2,024 / 16,384 (12.35%) |
| 4-qubit known word | 4,381 / 65,536 (6.68%) | 33,662 / 65,536 (51.36%) |

<details>
<summary>Reproduce the hardware benchmark or use the saved assignment rates</summary>

For a hardware run, run `python qkd_connect.py` with your local `apikey.json` beside it. Use unique JSON field names, a nonempty string for `apikey` and an optional string or null for `crn`. The script rejects duplicate fields before authentication. After verification it overwrites the named account `default-ibm-quantum-platform` used by the gate notebook. In the gate notebook set `RUN_MODE = "hardware"` and choose **Run All** to submit to `ibm_fez`. New outputs go to a timestamped run folder under `results/gate_runs/`. Each folder contains the assignment export and any selected decoder results from the same run. [Account setup](qkd_connect.py) · [Gate notebook](Gate_Baseline.ipynb)

Set `USE_HARDWARE_BASELINE = True` in the repeated-secret notebook to apply the saved assignment rates and recalibrate Bob's alarms. Set `GATE_BASELINE_FILE` to the printed file for a new run or to `results/gate_baseline_aer.json` for the saved Aer baseline. [Repeated-secret notebook](QFT_Repeated_Secret.ipynb)

</details>

## Earlier QFT studies

The earlier pooled-detector timing diagnostic uses 16 X-only Eves, 100 attempts, ideal readout, and seed 20261122. **159 of 182** correct recoveries occurred before Bob's first decision. [Timing diagnostic](results/qft_alarm_recovery_timing.png) · [Earlier sweep records](validation/SCRIPT_REVIEW.md#earlier-sweep-records)

The supplemental width comparison varies layout and the number of checks. The small association between prepared-state acceptance and the secret in the four-Eve case (Cramér's V of 0.060–0.073) remained significant after correction across all four confirmation settings. Its practical effect on Eve's recovery remains unestablished. [Block sizes](validation/MODEL_NOTES.md#qft-block-size-comparison) · [Acceptance by secret](validation/MODEL_NOTES.md#qft-acceptance-by-secret)

## Validation

From the repository root, run the study tests and optional channel-drift tests separately.

```sh
python -m unittest discover -s validation -p "test_*.py" -v
python -m unittest discover -s future_work -p "test_*.py" -v
```

- **BB84** tests the four prepared states, sifting, ideal intercept-resend QBER
  of `f/4`, and state-conditioned baseline errors.
- **QFT** tests the exact Eve likelihood, circuit and decoder behavior, paired
  readout paths, and detector outcomes.

To check the published QFT comparison without rerunning the simulations, run
`python -m validation.qft_sweep_uncertainty`. The [audit](validation/qft_sweep_uncertainty.py)
checks the 1,080 proposal settings, calibration groups, and counts before computing intervals.

<details>
<summary>Regenerate the BB84 controls and build the report</summary>

Run `python validation/independent_bb84_validation.py` to regenerate the
reference controls. The transmit-and-sift control used **400,000 rounds per
interception fraction** and agreed with `f/4` within 2.13 binomial standard
errors. Ian Chuang's exact power check uses fixed state counts and known error
rates. [Transmit-and-sift counts](validation/results/intercept_resend_ideal.csv) · [Exact power check](validation/MODEL_NOTES.md#exact-bb84-power-check) · [Artifact inventory](validation/SCRIPT_REVIEW.md)

Rebuild the PDF with `latexmk -cd -pdf report/Final_Report.tex`.

</details>

## Future work

The 500-attempt channel-drift demo compares a fixed baseline with one updated
after each decision. It studies Bob's alarm behavior under time-correlated
noise, with and without interception. Run it from the repository root with
`python -m future_work.qft_channel_drift`. Add `--plot` to display the alarm
curves. [Channel-drift demo](future_work/qft_channel_drift.py) · [Research directions](validation/MODEL_NOTES.md#qft-research-direction)
