# Quantum eavesdropping detection studies

ECSE 6969 final project · Andrew Napieraj and Ian Chuang

[Report draft (PDF)](report/Final_Report.pdf) · [LaTeX source](report/Final_Report.tex)

[Run the notebooks](#run-all) · [Paired QFT results](#paired-qft-readout-sweep) · [BB84 results](#bb84-detector-comparison) · [Hardware](#hardware-benchmark) · [Validation](#validation) · [Future work](#future-work)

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

The proposal asks how prepared-state checking changes Eve's chance of recovering the repeated four-bit secret before Bob alarms. BB84 provides a detector comparison under simpler conditions. The QFT study uses the published two-pass circuit and compares pooled check errors, joint-check surprisal, and prepared-state check errors on shared trials. Each setting uses fixed channel-noise rates. [Proposal deliverables](validation/MODEL_NOTES.md#proposal-deliverables) · [Noise model](validation/MODEL_NOTES.md#fixed-channel-noise-profiles) · [Information bounds](validation/MODEL_NOTES.md#first-bounds-on-eves-information)

## Paired QFT readout sweep

The sweep uses **1,251 attack settings** and **1,317,888 matched sessions per readout model**. Each setting tests all 16 four-bit secrets equally. The proposal grid uses 2- and 4-qubit blocks, 1–4 Eves, 0.5–2.5% interception per Eve per qubit per leg, and ten link noise profiles. Extensions reach 16 Eves, 5% interception, 500 attempts, and 16 qubits per block. Each session reuses the same value with fresh hidden checks and private phases. [Exact settings and run provenance](results/qft_readout_sweep/manifest.json)

Both readout models share the link noise, interception records, and Eve's declaration. The Fez-informed model applies the saved qubit-0 assignment probabilities independently to Bob's decoded bits. Bob's three detectors are fitted separately in each mode to target a 5% chance of any noise-only alarm, with randomized decisions at exact cutoff ties. The sweep is a simulation using assignment probabilities from the separate hardware benchmark below.

### Readout changes the detector comparison

![Proposal recovery counts and held-out false alarms for pooled, joint, and prepared-state checks under both readout models.](results/qft_readout_sweep/proposal_recovery_readout.png)

In the 100-attempt proposal grid, the prepared-state score recorded more recoveries before alarm than pooled errors under both readout models. Fez-informed readout changed the observed counts from **68 to 89** for pooled errors, **59 to 89** for joint-check surprisal, and **144 to 118** for prepared-state checks, out of **1,105,920** attacked sessions per detector and mode. The held-out pooled false-alarm rates were **4.97%** and **5.14%**. The default two-Eve mixed-basis confirmation recorded **0/10,240** recoveries before alarm in each mode for all three detectors.

The upper panels show that almost all recoveries occurred at 2.5% interception. At that rate, the lower-left panel shows 40 prepared-state recoveries counted under ideal readout alone and 14 under Fez-informed readout alone. The paired trials share Eve's declarations, so the paired differences show where Bob's alarm decision changed relative to Eve's declaration. The lower-right panel shows the spread of false-alarm rates across calibration groups.

### Later checks give Eve more time

This stress comparison fixes two-qubit blocks, Erven link noise, pooled check errors, **16 X-only Eves** with **2.5% interception per Eve per signal per leg**, and a **200-attempt** cap. Each cell counts correct recovery before Bob's first alarm out of the same 10,240 attacked sessions.

| Bob checks at attempts | Ideal readout | Fez-informed readout |
| --- | ---: | ---: |
| 20, 100, 180, 200 | 1,656 / 10,240 | 1,906 / 10,240 |
| 199, 200 | 10,198 / 10,240 | 10,198 / 10,240 |

The late schedule leaves Eve more retransmissions before Bob can act. [Sweep counts](results/qft_readout_sweep/summary.csv.gz)

<a id="qft-alarm-response-results"></a>

### Clearing an alarm lets more exposed keys pass

The same stress setting uses decisions at attempts **50, 100, and 200**. The reset policy clears Bob's evidence after an early alarm and continues with the same secret. An exposed acceptance means Bob accepted the key and Eve recovered it.

| Readout | Bob's response | Noise-only rejections / 4,096 | Attacked sessions | Accepted keys | Exposed accepted keys |
| --- | --- | ---: | ---: | ---: | ---: |
| Ideal | Reject on alarm | 217 | 10,240 | 466 | 462 |
| Ideal | Reset on early alarm | 50 | 10,240 | 6,963 | 6,935 |
| Fez-informed | Reject on alarm | 199 | 10,240 | 639 | 634 |
| Fez-informed | Reset on early alarm | 55 | 10,240 | 6,573 | 6,546 |

Resetting lowers final rejection of noise-only sessions and raises exposed acceptance in both readout modes. The number of noise-only sessions with any alarm stays the same. [Sweep counts](results/qft_readout_sweep/summary.csv.gz)

<details>
<summary>Run settings and reproduction</summary>

Bob wins ties with Eve's 99%-confidence declaration. On shorter proposal check budgets, Bob scores the retained checks from the decoded blocks and Eve updates after a complete attempt. The chain encounters Eves in configured order on both legs. At a redraw probability of 0.1, each block completes both legs before the next block and each passing signal can trigger a redraw, including misses. For full sessions, Bob accepts only if his final key agrees with Alice's and the alarm policy allows it.

The `screen` rows contain 1,024 attacked sessions per setting. The `combined` rows for four prespecified settings use the screening trials plus 9,216 more from an independent seed. Bob's cutoffs were fitted using 1,000 and 10,000 noise-only sessions for the proposal grid and 4,096 for the extensions. Each calibration group uses a separate 4,096-session holdout shared by the attack settings in that group. Holdout counts repeat across those settings in the CSV. [Counts by setting and readout mode](results/qft_readout_sweep/summary.csv.gz) · [Paired outcome counts](results/qft_readout_sweep/paired.csv.gz) · [Counts by four-bit secret](results/qft_readout_sweep/by_secret.csv.gz)

```sh
python validation/plot_qft_sweep.py
```

The active paired QFT tables were rerun from the linked commit with the saved Fez export. The manifest records its hash, job ID, package versions, source hashes, and `new_hardware_jobs = 0`. Run the timing pilot first and use the same source version and work directory when resuming the sweep. [Verified sweep source](https://github.com/Napieraj2/Quantum/tree/3029e67eff667221a56d6479eba96d2e5bd025e4)

```sh
python -m quantum_study.qft_sweep --pilot --work-dir ../qft-readout-work
python -m quantum_study.qft_sweep --work-dir ../qft-readout-work --output ../qft-readout-results
python validation/plot_qft_sweep.py --input-dir ../qft-readout-results --output-dir ../qft-readout-results
```

Pass `--gate-baseline` or `--target-false-alarm` to the pilot and full sweep commands to change the saved assignment data or alarm target. The manifest records those choices.

To change the physical sweep, edit the `SWEEP_PROFILES` entry named `comparison`. The runner tests every combination in its tuple fields. Each Eve coalition lists one Z-basis probability per Eve. The false-alarm target and saved hardware baseline apply to the whole profile and can be changed there too. Custom sweeps use blocks of 1, 2, or 4 qubits and Bob's decisions at 25%, 50%, and 100% of the attempt cap. [Sweep profile](quantum_study/qft_sweep_grid.py)

```sh
python -m quantum_study.qft_sweep --profile comparison --pilot --work-dir ../qft-readout-work
python -m quantum_study.qft_sweep --profile comparison --work-dir ../qft-readout-work
```

The runner prints the custom result directory. Its manifest records the profile and settings. Use `summary.csv.gz` and `paired.csv.gz` to compare custom runs. Running without `--profile` reads the original setting list from the published manifest, including its wider block experiments.

</details>

<a id="proposal-setting-results"></a>

## BB84 detector comparison

![BB84 alarm rates versus Eve's Z-basis probability for final and scheduled checks.](results/bb84_eve_basis.png)

The figure holds the Erven noise rates, **2.5% interception**, and **100 retained checks** fixed. The plotted rates pool four independent fits using 10,000 calibration trials per state. At the final check, U2 alarmed in **35.2%** of attacked trials versus **11.8%** for pooled QBER at Eve's Z probability of 0.1. At 0.9 the observed rates were **10.0%** for U2 and **10.5%** for pooled QBER. The panels use separate fits and evaluation samples and report their own held-out false-alarm rates. [Full proposal grid](results/proposal_setting_results.zip)

Regenerate the figure with `python validation/plot_bb84_bias.py`.

## Hardware benchmark

The saved `ibm_fez` run measured Z-basis assignment errors on physical qubit 0 and benchmarked decoding of known words. The two single-qubit assignment rates parameterize the Fez-informed simulation. The decoder error rates include state preparation, compiled operations, and readout. [Assignment counts](results/gate_baseline_hardware.json) · [Decoder counts](results/qft_decoder_hardware.json)

| Measurement | Computational control errors | Inverse QFT errors |
| --- | ---: | ---: |
| Prepared 0, measured in Z | 91 / 8,192 (1.11%) | — |
| Prepared 1, measured in Z | 187 / 8,192 (2.28%) | — |
| 2-qubit known word | 604 / 16,384 (3.69%) | 2,024 / 16,384 (12.35%) |
| 4-qubit known word | 4,381 / 65,536 (6.68%) | 33,662 / 65,536 (51.36%) |

<details>
<summary>Reproduce the hardware benchmark or use the saved assignment rates</summary>

Run `python qkd_connect.py` from the repository root with your local `apikey.json` beside it. Then use **Run All** in the gate notebook. It uses the saved account and the backend named in `QPU`, which defaults to `ibm_fez`. Set `MIN_BACKEND_QUBITS = 0` to size the minimum from the selected layout. The decoder section uses the sizes in `QFT_DECODER_WIDTHS`. [Account setup](qkd_connect.py) · [Gate notebook](Gate_Baseline.ipynb)

Set `USE_HARDWARE_BASELINE = True` in the repeated-secret notebook to apply the saved assignment rates and recalibrate Bob's alarms. To use Aer instead, set `GATE_BASELINE_FILE = "results/gate_baseline_aer.json"`. [Repeated-secret notebook](QFT_Repeated_Secret.ipynb)

</details>

## Earlier QFT studies

The earlier fixed-versus-random alarm sweep covers two proposal widths and ten noise profiles. Its timing diagnostic shows that **159 of 182** recoveries before alarm in one setting occurred before Bob's first chance to alarm. The original proposal bundle includes the earlier two-detector results, its cost convention, and a self-contained QFT runner. [Alarm-sweep counts](results/qft_alarm_policy_sweep.csv) · [Timing diagnostic](results/qft_alarm_recovery_timing.png) · [Proposal bundle](results/proposal_setting_results.zip)

The proposal bundle preserves its original tables, a QFT group runner, and the BB84 run settings. Reproduction begins with the QFT runner's 20 group CSVs and their consolidation. The manifest records the BB84 reproduction recipe, and the active BB84 plot reads the preserved table. The active notebooks display focused results and leave these historical artifacts unchanged.

The supplemental width comparison varies layout and the number of checks. The separate by-secret analysis examines whether acceptance depends on the repeated value in one confirmation setting. [Block sizes](validation/MODEL_NOTES.md#qft-block-size-comparison) · [Acceptance by secret](validation/MODEL_NOTES.md#qft-acceptance-by-secret)

## Validation

```sh
python -m unittest discover -s validation -p "test_*.py" -v
```

- **BB84** tests the four prepared states, sifting, ideal intercept-resend QBER
  of `f/4`, and state-conditioned baseline errors.
- **QFT** tests the exact Eve likelihood, circuit and decoder behavior, paired
  readout paths, and detector outcomes.

Run `python validation/independent_bb84_validation.py` to regenerate the
reference controls. The transmit-and-sift control used **400,000 rounds per
interception fraction** and agreed with `f/4` within 2.13 binomial standard
errors. Ian Chuang's exact power check uses fixed state counts and known error
rates. [Transmit-and-sift counts](validation/results/intercept_resend_ideal.csv) · [Exact power check](validation/MODEL_NOTES.md#exact-bb84-power-check) · [Artifact inventory](validation/SCRIPT_REVIEW.md)

## Future work

The 500-attempt channel-drift demo compares a fixed baseline with one updated
after each decision. It studies Bob's alarm behavior under time-correlated
noise, with and without interception. Run it from the repository root with
`python -m future_work.qft_channel_drift`. Add `--plot` to display the alarm
curves. [Channel-drift demo](future_work/qft_channel_drift.py) · [Research directions](validation/MODEL_NOTES.md#qft-research-direction)
