# Script review

## Active study and controls

Proposal §2 specifies the noise model, detector calibration, and recovery criterion. The two-pass QFT circuit and hidden checks follow Papadopoulos and Linvill. The simulations adapt Erven et al.'s source-visibility-derived rates as an illustrative profile. [Proposal deliverables](MODEL_NOTES.md#proposal-deliverables) · [Papadopoulos and Linvill, §4.1, Fig. 2, Eqs. (1)–(3), and §6.1](https://arxiv.org/abs/2404.12507v2) · [Erven et al., §4](https://arxiv.org/abs/0901.0960v2)

The BB84 study uses Bennett and Brassard for preparation and sifting, Scarani et al. for the ideal partial intercept-resend control, Lo et al. for basis-separated errors, and Lee et al. for the pooled-score normal approximation. The gate benchmarks also use the four BB84 preparations and measurements for the single-qubit controls. [Bennett and Brassard, pp. 175–177](https://arxiv.org/abs/2003.06557) · [Scarani et al., §I.B.5](https://arxiv.org/abs/0802.4155) · [BB84 references](../BB84.ipynb#references) · [Gate benchmark references](../Gate_Baseline.ipynb#baseline-interpretation-and-sources)

The final report presents eight content pages followed by references. Its figures and tables use the saved evidence listed below. [Report PDF](../report/Final_Report.pdf) · [LaTeX source](../report/Final_Report.tex) · [Python dependencies](../requirements.txt)

| Script | Dependencies and callers | Review result |
| --- | --- | --- |
| [quantum_study/__init__.py](../quantum_study/__init__.py) | Package marker for notebook and test imports. | Kept the minimal initializer. Callers load their own submodules. |
| [alarm_statistics.py](../quantum_study/alarm_statistics.py) | NumPy and SciPy. Shared by BB84 and QFT alarm fitting and calibration. | Standardizes scores, randomizes cutoff ties, and computes the sharp independent Bernoulli calibration bounds. |
| [bb84.py](../quantum_study/bb84.py) | NumPy, SciPy, pandas, and Matplotlib. Drives `BB84.ipynb` using the proposal's sifted-check model. | Final and scheduled decisions share threshold fitting and stopping costs. The [cost exporter](export_bb84_stopping_costs.py) validates the reference-profile result keys. The [stopping tests](test_bb84_stopping.py) check the first alarm and cap. |
| [qft_exchange.py](../quantum_study/qft_exchange.py) | NumPy and SciPy. Supplies exchange paths and check scores to the notebook and paired sweep. | Supports independent and persistent Eve bases. The paired simulation uses one exchange path for both readout models and computes all three check scores. |
| [qft_study.py](../quantum_study/qft_study.py) | Active exchange, shared QFT scoring, NumPy, and pandas. Runs the focused notebook. | Counts transmissions and checks until Bob alarms or reaches the cap. The notebook enables prepared-state check errors alongside the pooled and joint scores. Eve stops intercepting once she guesses. |
| [qft_alarm.py](../quantum_study/qft_alarm.py) | Active exchange, shared QFT scoring, and focused-study simulation helpers. Drives the alarm-response section of the QFT notebook. | Compares fixed and random schedules and key acceptance after a reset. |
| [qft_sweep.py](../quantum_study/qft_sweep.py), [grid](../quantum_study/qft_sweep_grid.py), and [scoring](../quantum_study/qft_sweep_scoring.py) | Uses the active exchange and saved Fez assignment counts. The notebook and sweep share schedule and scoring helpers. | The grid defines settings and calibration groups. The runner checkpoints per-setting summary, paired-count, and by-secret aggregates. The scorer fits and evaluates the alarm rules. |
| [qft_sweep_uncertainty.py](qft_sweep_uncertainty.py) and [qft_confidence_sensitivity.py](qft_confidence_sensitivity.py) | Reuse the saved sweep summary, shared Bernoulli bounds, and existing QFT exchange and scoring. | Reproduce the headline detector-table selection and quantify recovery and calibration uncertainty. The sensitivity run replays two settings at three declaration thresholds. [Group calibration results](results/qft_headline_false_alarms.csv) · [Threshold results](results/qft_confidence_sensitivity.csv) |
| [qft_conditional_information.py](qft_conditional_information.py) | Replays the mixed two-Eve confirmation with the saved sweep settings and pooled alarm rule. | Estimates lower bounds on modeled leakage by public outcome and uses Eve's transcript only through that outcome. [Information methods](MODEL_NOTES.md#information-by-public-outcome) · [Outcome results](results/qft_conditional_information.csv) |
| [plot_qft_sweep.py](plot_qft_sweep.py) | Reads the paired QFT sweep with pandas and Matplotlib. | Validates the input grid and plots the proposal detector comparison. |
| [plot_bb84_bias.py](plot_bb84_bias.py) | Reads the saved BB84 proposal table with pandas and Matplotlib. | Shows how detector ordering changes with Eve's basis bias for final and scheduled checks. |
| [bb84_calibration.py](../quantum_study/bb84_calibration.py) and [qft_calibration.py](../quantum_study/qft_calibration.py) | Active detector and exchange code plus the shared Bernoulli bounds. | Refit cutoffs at known rates, estimates, and interval corners on shared reference-profile trials. |
| [qft_decoder.py](../quantum_study/qft_decoder.py) and [its tests](test_qft_decoder.py) | Qiskit when circuits are built, NumPy in the tests, and the gate benchmark notebook. | Builds the known-word controls and inverse-QFT circuits. Tests check bit ordering and errors in the decoder summary. |
| [independent_bb84_validation.py](independent_bb84_validation.py) and [tests](test_bb84_validation.py) | NumPy, SciPy, Matplotlib, and standard-library CSV. Runs the transmit-and-sift control and Ian Chuang's fixed-count, known-rate calculation. | Checks preparation, the ideal intercept-resend error rate, conditional noise, and exact detector power at strict or matched false-alarm rates. [Model and results](MODEL_NOTES.md#exact-bb84-power-check) |
| [qft_channel_drift.py](../future_work/qft_channel_drift.py), [tests](../future_work/test_qft_channel_drift.py), and [package marker](../future_work/__init__.py) | QFT exchange and scoring helpers. Optional 500-attempt follow-up. | Compares fixed and adaptive alarm baselines under time-correlated channel rates. This exploratory study is outside the reported results. |
| [test_qft_study.py](test_qft_study.py) | Active QFT modules, fixed density references, and likelihood fixtures. | Checks session costs, alarm order, recovery, final acceptance, and likelihoods for supplied endpoint records. |
| [test_qft_sweep_exchange.py](test_qft_sweep_exchange.py) | Active exchange, sweep runner, grid, scoring, and NumPy. | Checks persistent bases, balanced secrets, paired exchange paths, calibration, and the setting grid. |

The paired sweep and the QFT notebook compare all three QFT scores. [Paired sweep](../README.md#paired-qft-readout-sweep) · [Model notes](MODEL_NOTES.md#reading-the-results)

From the repository root, regenerate the print figures and build the report after installing the Python requirements and LaTeX.

```sh
python validation/plot_qft_sweep.py --report-layout --output-dir report/figures
python validation/plot_bb84_bias.py --variant report
latexmk -cd -pdf report/Final_Report.tex
```

## Report and results inventory

| Artifact | Verified contents | Proposal role |
| --- | --- | --- |
| [Final report](../report/Final_Report.pdf) and [source](../report/Final_Report.tex) | Eight content pages plus references, with three figures, six Results tables, and one information-bound table. The QFT and BB84 print figures are in [`report/figures/`](../report/figures/), and the timing figure is reused from `results/`. | Synthesizes the detector, timing, reset, BB84, information, and Fez evidence with its assumptions and limitations. |
| [Paired QFT sweep](../results/qft_readout_sweep/) | Manifest, proposal comparison figure, 99,030 summary rows, 49,515 paired rows, and 120,480 rows by secret. The full rerun used commit `3029e67` and the saved Fez export. The manifest records `new_hardware_jobs = 0`. | Supplies the detector figure and the timing and reset tables. The full counts cover wider blocks and sensitivity settings. |
| [BB84 proposal settings](../results/bb84_proposal_settings.csv.gz) | 16,200 BB84 rows for QBER, U2, and U4. The CSV preserves the original sweep rows byte for byte. | Supplies the BB84 basis-bias figure and held-out false-alarm table. |
| [QFT timing diagnostic](../results/qft_alarm_recovery_timing.png) | Ideal-readout pooled policy run with 16 X-only Eves, 100 attempts, 1,024 sessions, and seed 20261122. | Shows when recovery occurred relative to the first decision. [Replay settings](MODEL_NOTES.md#reading-the-results) |
| [QFT block-size plot](../results/qft_block_sizes/comparison.png) and [counts](../results/qft_block_sizes/comparison.csv) | Fifteen preserved rows comparing three detectors across five block sizes under a fixed four-Eve attack setting. | Extends the proposal's two layouts. The 16-qubit case also increases the number of checks from four to twelve. |
| [BB84 Eve-basis figure](../results/bb84_eve_basis.png) | One conditioned slice of the proposal grid with three Eve basis biases and two decision schedules. | Shows the observed change in detector ordering under the Erven reference noise. |
| [BB84 calibration](results/bb84_finite_calibration.csv), [QFT calibration](results/qft_finite_calibration.csv), and [BB84 stopping costs](../results/bb84_stopping_costs.csv) | Finite rate estimates, held-out alarm and attack outcomes, and mean signals sent through the BB84 stopping decision. | Covers calibration uncertainty and the cost of BB84 basis sifting for the reference profile. |
| [Fez assignment counts](../results/gate_baseline_hardware.json), [Aer assignment counts](../results/gate_baseline_aer.json), and [Fez decoder counts](../results/qft_decoder_hardware.json) | Effective single-qubit preparation and readout errors and separate two- and four-qubit Fez decoder measurements. | The assignment counts parameterize Bob's simulated readout. Fez decoder counts support the hardware table. The gate notebook can generate new Aer decoder counts locally. |
| [Preparation and measurement probabilities](results/eight_case_probabilities.csv), [intercept-resend counts](results/intercept_resend_ideal.csv), and [conditional-noise counts](results/state_conditioned_xor_model.csv) | Eight probability rows, six 400,000-round intercept-control rows, and four state-conditioned XOR rows. | Independent circuit, sifting, `f/4`, and conditional-noise controls. |
| [Ian's BB84 power CSV](results/bb84_single_look_power.csv) | 42 rows covering two Eve basis biases, seven interception fractions, and three detectors. | Independent exact, Monte Carlo, and normal single-look power comparison. |

## Earlier sweep records

The paired sweep supplies the current QFT comparisons. Git history preserves the earlier alarm-policy export and the original proposal bundle, including its manifest, reproduction settings, and QFT runner. The BB84 plotter reads the preserved BB84 settings directly. [Earlier sweep files](https://github.com/Napieraj2/Quantum/tree/f347b5aaa1073ed827508d782d3574fa5a6af226/results) · [BB84 settings](../results/bb84_proposal_settings.csv.gz)

Run `python validation/independent_bb84_validation.py --output-dir /tmp/bb84-controls` to regenerate the ideal-control and strict-power preview plots locally. [Independent validation](independent_bb84_validation.py)

## Notebooks and hardware references

The analysis notebooks use the shared Python requirements. The gate notebook starts in local Aer mode. Selecting hardware uses a saved IBM Quantum account and submits one job. New runs export to separate folders. The report and QFT simulations use the published Fez exports.

| Script or notebook | Dependencies and callers | Review result |
| --- | --- | --- |
| [BB84.ipynb](../BB84.ipynb) | Active BB84 study and its plotting functions. | The final-only and scheduled decision figures and the calibration table serve separate parts of the proposal. |
| [QFT_Repeated_Secret.ipynb](../QFT_Repeated_Secret.ipynb) | Active exchange, focused study, and alarm-policy runner. | Shows who acts first, which keys Bob accepts, how much Eve learns, and what changes when Bob dismisses alarms. The prepared-state option is enabled for the main comparison. |
| [Gate_Baseline.ipynb](../Gate_Baseline.ipynb) | Qiskit circuits, local Aer or IBM Runtime with a saved account, Matplotlib, and [qft_decoder.py](../quantum_study/qft_decoder.py). | Measures X/H round trips and how often the inverse QFT returns known 2- and 4-qubit words. The decoder benchmark has its own output export. |
| [qkd_connect.py](../qkd_connect.py) | Local JSON account configuration and IBM Runtime. | Verifies the configured account before saving it. |
