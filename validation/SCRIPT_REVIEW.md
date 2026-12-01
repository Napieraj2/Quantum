# Script review

## Active study and controls

Proposal §2 specifies the noise model, detector calibration, and recovery criterion. The two-pass QFT circuit and hidden checks follow Papadopoulos and Linvill. Erven et al. supply the reference channel rates. [Proposal deliverables](MODEL_NOTES.md#proposal-deliverables) · [Papadopoulos and Linvill, §4.1, Fig. 2, Eqs. (1)–(3), and §6.1](https://arxiv.org/abs/2404.12507v2) · [Erven et al., §4](https://arxiv.org/abs/0901.0960v2)

The BB84 study uses Bennett and Brassard for preparation and sifting, Scarani et al. for the ideal partial intercept-resend control, Lo et al. for basis-separated errors, and Lee et al. for the pooled-score normal approximation. The gate benchmarks also use the four BB84 preparations and measurements for the single-qubit controls. [Bennett and Brassard, pp. 175–177](https://arxiv.org/abs/2003.06557) · [Scarani et al., §I.B.5](https://arxiv.org/abs/0802.4155) · [BB84 references](../BB84.ipynb#references) · [Gate benchmark references](../Gate_Baseline.ipynb#baseline-interpretation-and-sources)

| Script | Dependencies and callers | Review result |
| --- | --- | --- |
| [quantum_study/__init__.py](../quantum_study/__init__.py) | Package marker for notebook and test imports. | Kept the minimal initializer. Callers load their own submodules. |
| [bb84.py](../quantum_study/bb84.py) | NumPy, SciPy, pandas, and Matplotlib. Drives `BB84.ipynb` using the proposal's sifted-check model. | Builds each scenario grid once and reuses decision counts per budget. The plot legend displays the configured false-alarm target. |
| [qft_exchange.py](../quantum_study/qft_exchange.py) | NumPy and SciPy. Supplies exchange paths and check scores to the notebook and paired sweep. | Supports independent and persistent Eve bases. The paired simulation uses one exchange path for both readout models and computes all three check scores. |
| [qft_study.py](../quantum_study/qft_study.py) | Active exchange, shared QFT scoring, NumPy, and pandas. Runs the focused notebook. | Counts transmissions and checks until Bob alarms or reaches the cap. The notebook enables prepared-state check errors alongside the pooled and joint scores. Eve stops intercepting once she guesses. |
| [qft_alarm.py](../quantum_study/qft_alarm.py) | Active exchange, shared QFT scoring, and focused-study simulation helpers. Drives the alarm-response section of the QFT notebook. | Compares fixed and random schedules and key acceptance after a reset. Its saved policy sweep preserves the original pooled and joint-pattern scores. |
| [qft_sweep.py](../quantum_study/qft_sweep.py), [grid](../quantum_study/qft_sweep_grid.py), and [scoring](../quantum_study/qft_sweep_scoring.py) | Uses the active exchange and saved Fez assignment counts. The scorer also serves both QFT notebook comparisons. | Defines the settings, runs and checkpoints paired paths, and exports paired outcomes. The scorer fits the proposal §2 alarm threshold across all looks, evaluates alarms, and finds Eve's first confident guess. |
| [plot_qft_sweep.py](../scripts/plot_qft_sweep.py) | Reads the paired sweep CSVs with pandas and Matplotlib. | Regenerates the four README figures from the saved counts. |
| [qft_decoder.py](../quantum_study/qft_decoder.py) and [its tests](test_qft_decoder.py) | Qiskit and the gate benchmark notebook. | Builds the known-word controls and inverse-QFT circuits. Tests check bit ordering and errors in the decoder summary. |
| [independent_bb84_validation.py](independent_bb84_validation.py) | NumPy, Matplotlib and CSV. Standalone transmit–sift control for the ideal intercept–resend calculation. | Rejects non-finite baselines and calculates the total error count once. The control CSV values match the saved results. |
| [test_bb84_validation.py](test_bb84_validation.py) | Independent BB84 control and NumPy. | Checks states, sifting, reproducibility, and rejection of a non-finite baseline. |
| [test_qft_study.py](test_qft_study.py) | Active QFT modules and independent circuit and likelihood checks. | Checks the corrected session costs after Eve declares, as well as alarm order, recovery, and final acceptance. |
| [test_qft_sweep_exchange.py](test_qft_sweep_exchange.py) | Active exchange and NumPy. | Checks persistent bases, balanced secrets, shared exchange paths, and per-check score increments. |

The current paired sweep and the QFT notebook compare all three QFT scores. The original proposal and alarm-policy datasets use pooled and joint-pattern scores. The model notes explain their cost conventions. [Paired sweep](../README.md#paired-qft-readout-sweep) · [Model notes](MODEL_NOTES.md#reading-the-results)

## Tracked results inventory

| Tracked artifact | Verified contents | Proposal role |
| --- | --- | --- |
| [Paired QFT sweep](../results/qft_readout_sweep/) | Manifest, four plots, 99,030 summary rows, 49,515 paired rows, and 120,480 rows by secret. | Compares three detectors on shared ideal and Fez-informed paths. Also covers wider blocks, larger coalitions, and alarm policy. |
| [Proposal setting bundle](../results/proposal_setting_results.zip) | 30,800 QFT rows using pooled errors and joint-check surprisal; 16,200 BB84 rows using QBER, U2, and U4; a six-row 400,000-round BB84 control; manifest and self-contained QFT runner. | Primary proposal grid: recovery, false alarms, detector power, calibration sizes, schedules, and transmission/check costs. |
| [QFT alarm-policy sweep](../results/qft_alarm_policy_sweep.csv) | 2,400 rows. The preserved pooled/joint scores cross block size, noise, coalition size, interception rate, fixed/random schedules, and reject/reset responses. | Follow-up evidence for alarm timing, recovery, resets, acceptance, and exposed accepted keys. |
| [QFT timing](../results/qft_alarm_recovery_timing.png) and [coalition recovery](../results/qft_coalition_recovery.png) | Two published figures derived from the alarm-policy study. | Presentation of who acts first and how coalition size/interception change recovery. |
| [QFT block-size plot](../results/qft_block_sizes/comparison.png) and [counts](../results/qft_block_sizes/comparison.csv) | Fifteen rows comparing three detectors across five block sizes under a fixed four-Eve attack setting. | Extends the proposal's two layouts. The 16-qubit case also increases the number of checks from four to twelve. |
| [BB84 Eve-basis figures](../results/bb84_eve_basis/) | 22 plots: 11 Eve Z-basis probabilities, each with final-only and scheduled-decision views. | Supplemental basis-bias and alarm-schedule sensitivity. |
| [Fez assignment counts](../results/gate_baseline_hardware.json), [Aer assignment counts](../results/gate_baseline_aer.json), and [Fez](../results/qft_decoder_hardware.json) and [Aer decoder counts](../results/qft_decoder_aer.json) | Single-qubit assignment errors and separate two- and four-qubit decoder measurements. | Assignment counts inform Bob's simulated readout. Decoder counts benchmark the circuit. |
| [Independent BB84 validation outputs](results/) | Eight preparation/measurement probability rows, six 400,000-round intercept-control rows, four state-conditioned XOR rows, and one validation plot. | Independent circuit, sifting, `f/4`, and conditional-noise controls. |
| [Ian's BB84 power CSV](../ian_analysis/results/bb84_single_look_power.csv) and [figure](../ian_analysis/results/bb84_single_look_power.png) | 42 rows and one plot: two Eve basis biases × seven interception fractions × pooled/U2/U4. | Independent exact, Monte Carlo, and normal single-look power comparison. |
| [Archived canonical QFT pilot](../archive/results/qft_factorial_results.csv), [manifest](../archive/results/qft_factorial_run_manifest.json), and [notes](../archive/results/README.md) | 1,210 setting rows from the historical GPU pilot, with provenance, runtime, configuration, and written interpretation. | Earlier QFT factorial recovery, false-alarm, and cost evidence retained for reproducibility. |
| [Conflicted local QFT export](../archive/results/qft_factorial_results_local.csv) | Provenance-only merge artifact containing conflict markers and duplicate payloads; not a canonical result table. | Historical preservation only; excluded from reported evidence. |

The root [project guide](../README.md) publishes the current paired sweep and the earlier proposal and alarm-policy results, while the archive notes publish the historical pilot interpretation. Method, physical-execution, and report-scope qualifications are maintained in [MODEL_NOTES.md](MODEL_NOTES.md#proposal-deliverables).

## Ian's independent calculations

These scripts use the fixed-count known-rate BB84 control, the ideal QFT identity, and the proposal's uniform four-bit prior. Each can be checked without importing the primary simulator. [Derivations and references](../ian_analysis/RESULTS_AND_DERIVATION.md)

| Script | Dependencies and callers | Review result |
| --- | --- | --- |
| [bb84_power_check.py](../ian_analysis/bb84_power_check.py) | NumPy, SciPy binomial and normal distributions, and Matplotlib. Generates the standalone power CSV and figure. | Calculates the known-rate conditioned statistic once for U2 and U4, which agree under equal rates within each basis. Retains both result rows. |
| [qft_ideal_check.py](../ian_analysis/qft_ideal_check.py) | NumPy. Checks ideal encoding, phase removal, and inverse-QFT decoding. | Matches the active model's most-significant-bit-first block representation and validates the block and phase inputs. |
| [recovery_posterior.py](../ian_analysis/recovery_posterior.py) | NumPy and SciPy `logsumexp`. Consumes cumulative likelihoods for the 16 keys. | Clarifies the cumulative-evidence input and checks attempt and secret values for recovery decisions. |
| [test_analysis.py](../ian_analysis/test_analysis.py) | All three independent controls. | Checks the equivalent U2 and U4 formulas, ideal decoding, and posterior and alarm ordering. |

## Archived QFT pilot

This pilot retains its historical sampled-phase inference, shared Eve settings, and check budget. Its notebook, recalibration demo, GPU pipeline, and saved data are housed together under `archive/`. The active QFT inference uses exact phase averaging. [Pilot sources and settings](../archive/qft_pilot/README.md) · [Saved results and limitations](../archive/results/README.md)

| Script | Dependencies and callers | Review result |
| --- | --- | --- |
| [__init__.py](../archive/qft_pilot/__init__.py) | Package marker. | Kept for archive imports. |
| [qft_protocol.py](../archive/qft_pilot/qft_protocol.py) | NumPy. Supplies the pilot circuit, Pauli noise, and intercept-resend trajectory. | Checked the proposal's circuit and noise scope. The pilot tests use its scalar routines. |
| [qft_inference.py](../archive/qft_pilot/qft_inference.py) | Pilot circuit, NumPy, SciPy, optional CuPy. Supplies likelihoods and posterior updates. | Documents the sampled-phase approximation and potential spurious information from return-only records. |
| [qft_trials.py](../archive/qft_pilot/qft_trials.py) | Pilot circuit, inference and pandas. Runs per-trial stopping, calibration and recovery. | Clarifies the pilot's terminal budget of 100 retained checks, reached after 25 attempts. The calibration and stopping logic remain historical. |
| [qft_sweep.py](../archive/qft_pilot/qft_sweep.py) | Pilot trials, backend, pandas, and checkpoint files. | Removed a DataFrame conversion after a runner that already returns a DataFrame. Verified the published grid, configuration hash, and seed derivation. |
| [qft_results.py](../archive/qft_pilot/qft_results.py) | Saved CSV, pandas and Matplotlib. Builds dashboard summaries. | Reports missing summary columns explicitly and labels the cutoff target from the configured value. |
| [qft_validation.py](../archive/qft_pilot/qft_validation.py) | Pilot circuit, inference and trials. | Explains the scope of the noiseless circuit and backend checks. |
| [qft_recalibration.py](../archive/qft_pilot/qft_recalibration.py) | Pilot circuit, density-matrix channel, and cutoff helpers. | Reuses the window residual for the score and subsequent baseline update. The drift and baseline-update rules are project choices. |
| [qft_experiment.py](../archive/qft_pilot/qft_experiment.py) | Pilot submodules. Compatibility imports for the original study. | Retains referenced exports and uses the submodules as their implementations. |
| [test_qft_results.py](../archive/qft_pilot/test_qft_results.py) | Result and sweep helpers plus the saved CSV. | Tests the diagnostic for missing summary columns alongside the historical result checks. |
| [test_qft_recalibration.py](../archive/qft_pilot/test_qft_recalibration.py) | Drift demo and independent scalar circuit reference. | Confirms decoding, paired paths, post-decision updates, and time-correlated noise. |

## Proposal sweep runner

The bundled scripts reproduce the saved proposal sweep using its original inputs and seed order. [Proposal results bundle](../results/proposal_setting_results.zip)

| Script in `qft_runner/` | Dependencies and callers | Review result |
| --- | --- | --- |
| `run.py` | NumPy, pandas, the bundled exchange, and the bundled alarm rules. | Defines the original proposal grid and retained-check budgets. Both smoke groups reproduced their previous CSVs. |
| `qft_proposal_alarm.py` | NumPy and the bundled recovery threshold. | Preserves the rules for when Bob alarms and when Eve guesses the key. |
| `qft_proposal_exchange.py` | NumPy, SciPy, and the bundled basis implementation. Derived from the active exchange and exact phase marginal. | Retains per-check pooled and pattern scores so the 20, 50, and 100 check budgets can fall within an attempt. |
| `qft_proposal_basis.py` | NumPy. Supplies Eve measurement draws to the bundled exchange. | Retains the proposal's basis-redraw process and its independent-draw special case. |

## Notebooks and hardware references

The default study notebooks and local Bell control were checked on their local execution paths. IBM-specific account and transpilation calls were checked with mocks and a local fake backend. [Hardware source map](../archive/README.md)

| Script or notebook | Dependencies and callers | Review result |
| --- | --- | --- |
| [BB84.ipynb](../BB84.ipynb) | Active BB84 study and its plotting functions. | The final-only and scheduled decision figures and the calibration table serve separate parts of the proposal. |
| [QFT_Repeated_Secret.ipynb](../QFT_Repeated_Secret.ipynb) | Active exchange, focused study, and alarm-policy runner. | Shows who acts first, which keys Bob accepts, how much Eve learns, and what changes when Bob dismisses alarms. The prepared-state option is enabled for the main comparison. |
| [Gate_Baseline.ipynb](../Gate_Baseline.ipynb) | Qiskit circuits, local Aer or IBM Runtime with a saved account, Matplotlib, and [qft_decoder.py](../quantum_study/qft_decoder.py). | Measures X/H round trips and how often the inverse QFT returns known 2- and 4-qubit words. The decoder benchmark has its own output export. |
| [BB84_Quick_Control.ipynb](../archive/BB84_Quick_Control.ipynb) | NumPy standalone earlier BB84 comparison using a strict cutoff. | Removed unused settings for larger sweeps. Kept the original single-budget demonstration. |
| [QFT_Factorial_Pilot.ipynb](../archive/qft_pilot/QFT_Factorial_Pilot.ipynb) | Archived result, sweep, validation, and recalibration modules. | The saved dashboard and optional reproduction runs use their original data and interfaces. |
| [First_Job.ipynb](../archive/reference_code/First_Job.ipynb) | IBM Runtime Estimator, Qiskit transpilation and local Aer for the fake backend. | Selects one backend and reads the result once. Both choices use the same six-observable circuit. |
| [100_Qubit_Test.ipynb](../archive/reference_code/100_Qubit_Test.ipynb) | IBM Runtime Estimator and a GHZ circuit on a logical chain. | Corrected the correlation label to match the anchored qubit in the Pauli strings. The original hardware results remain archived. |
| [bell_runtime_smoke.py](../archive/reference_code/bell_runtime_smoke.py) | Qiskit `StatevectorSampler` and Matplotlib. | Reads the local measurement counts once for printing and plotting. |
| [bell_state_remote.py](../archive/reference_code/bell_state_remote.py) | Runtime backend lookup and Qiskit transpiler. | Prints the transpiled Bell circuit and removes unused estimator and observable setup. |
| [qkd_connect.py](../qkd_connect.py) | Local JSON account configuration and IBM Runtime. | Verifies the configured account before saving it. |
| [runtime_service_smoke.py](../archive/reference_code/runtime_service_smoke.py) | Runtime service and backend listing. | The account lookup runs on explicit script execution. |
