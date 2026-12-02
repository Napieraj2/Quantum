# Script review

## Active study and controls

Proposal §2 specifies the noise model, detector calibration, and recovery criterion. The two-pass QFT circuit and hidden checks follow Papadopoulos and Linvill. Erven et al. supply the reference channel rates. [Proposal deliverables](MODEL_NOTES.md#proposal-deliverables) · [Papadopoulos and Linvill, §4.1, Fig. 2, Eqs. (1)–(3), and §6.1](https://arxiv.org/abs/2404.12507v2) · [Erven et al., §4](https://arxiv.org/abs/0901.0960v2)

The BB84 study uses Bennett and Brassard for preparation and sifting, Scarani et al. for the ideal partial intercept-resend control, Lo et al. for basis-separated errors, and Lee et al. for the pooled-score normal approximation. The gate benchmarks also use the four BB84 preparations and measurements for the single-qubit controls. [Bennett and Brassard, pp. 175–177](https://arxiv.org/abs/2003.06557) · [Scarani et al., §I.B.5](https://arxiv.org/abs/0802.4155) · [BB84 references](../BB84.ipynb#references) · [Gate benchmark references](../Gate_Baseline.ipynb#baseline-interpretation-and-sources)

The final report presents eight content pages followed by references. Its figures and tables use the saved evidence listed below. [Report PDF](../report/Final_Report.pdf) · [LaTeX source](../report/Final_Report.tex) · [Python dependencies](../requirements.txt)

| Script | Dependencies and callers | Review result |
| --- | --- | --- |
| [quantum_study/__init__.py](../quantum_study/__init__.py) | Package marker for notebook and test imports. | Kept the minimal initializer. Callers load their own submodules. |
| [alarm_statistics.py](../quantum_study/alarm_statistics.py) | NumPy. Shared by BB84 and QFT alarm fitting. | Handles zero-variance scores and randomized cutoff ties at the requested false-alarm target. |
| [bb84.py](../quantum_study/bb84.py) | NumPy, SciPy, pandas, and Matplotlib. Drives `BB84.ipynb` using the proposal's sifted-check model. | Final-only and scheduled decisions share sampling, threshold fitting, and evaluation. The plot legend displays the configured false-alarm target. |
| [qft_exchange.py](../quantum_study/qft_exchange.py) | NumPy and SciPy. Supplies exchange paths and check scores to the notebook and paired sweep. | Supports independent and persistent Eve bases. The paired simulation uses one exchange path for both readout models and computes all three check scores. |
| [qft_study.py](../quantum_study/qft_study.py) | Active exchange, shared QFT scoring, NumPy, and pandas. Runs the focused notebook. | Counts transmissions and checks until Bob alarms or reaches the cap. The notebook enables prepared-state check errors alongside the pooled and joint scores. Eve stops intercepting once she guesses. |
| [qft_alarm.py](../quantum_study/qft_alarm.py) | Active exchange, shared QFT scoring, and focused-study simulation helpers. Drives the alarm-response section of the QFT notebook. | Compares fixed and random schedules and key acceptance after a reset. Its saved policy sweep preserves the original pooled and joint-check surprisal scores. |
| [qft_sweep.py](../quantum_study/qft_sweep.py), [grid](../quantum_study/qft_sweep_grid.py), and [scoring](../quantum_study/qft_sweep_scoring.py) | Uses the active exchange and saved Fez assignment counts. Both QFT notebook comparisons share the grid's decision schedules and alarm scoring. | The grid defines settings and calibration groups. The runner simulates and checkpoints paired paths. The scorer fits and evaluates the proposal §2 alarms and summarizes the paired results. |
| [plot_qft_sweep.py](plot_qft_sweep.py) | Reads the paired QFT sweep with pandas and Matplotlib. | Regenerates the proposal detector and readout comparison figure. |
| [plot_bb84_bias.py](plot_bb84_bias.py) | Reads the saved BB84 proposal table with pandas and Matplotlib. | Shows how detector ordering changes with Eve's basis bias for final and scheduled checks. |
| [qft_decoder.py](../quantum_study/qft_decoder.py) and [its tests](test_qft_decoder.py) | Qiskit when circuits are built, NumPy in the tests, and the gate benchmark notebook. | Builds the known-word controls and inverse-QFT circuits. Tests check bit ordering and errors in the decoder summary. |
| [independent_bb84_validation.py](independent_bb84_validation.py) and [tests](test_bb84_validation.py) | NumPy, SciPy, pandas, and Matplotlib. Runs the transmit-and-sift control and Ian Chuang's fixed-count, known-rate calculation. | Checks state preparation, the ideal intercept-resend error rate, conditional noise, and exact detector power. [Model and results](MODEL_NOTES.md#exact-bb84-power-check) |
| [qft_channel_drift.py](../future_work/qft_channel_drift.py), [tests](../future_work/test_qft_channel_drift.py), and [package marker](../future_work/__init__.py) | QFT exchange and scoring helpers. Optional 500-attempt follow-up. | Compares fixed and adaptive alarm baselines under time-correlated channel rates. This exploratory study is outside the reported results. |
| [test_qft_study.py](test_qft_study.py) | Active QFT modules and independent circuit and likelihood checks. | Checks the corrected session costs after Eve declares, as well as alarm order, recovery, and final acceptance. |
| [test_qft_sweep_exchange.py](test_qft_sweep_exchange.py) | Active exchange and NumPy. | Checks persistent bases, balanced secrets, shared exchange paths, and per-check score increments. |

The current paired sweep and the QFT notebook compare all three QFT scores. The original proposal and alarm-policy datasets use pooled errors and joint-check surprisal. The model notes explain their cost conventions. [Paired sweep](../README.md#paired-qft-readout-sweep) · [Model notes](MODEL_NOTES.md#reading-the-results)

From the repository root, install with `python -m pip install -r requirements.txt` and run the active validation suite with `python -m unittest discover -s validation -p "test_*.py" -v`. The commands `python validation/plot_qft_sweep.py` and `python validation/plot_bb84_bias.py` regenerate the repository result figures. They read saved results. The PDF build uses the print variants saved in `report/figures/`. Rebuild the PDF with `latexmk -cd -pdf report/Final_Report.tex`, which requires a separate LaTeX installation. The [project guide](../README.md#paired-qft-readout-sweep) gives the pilot and resumable commands for a full paired sweep.

## Tracked report and results inventory

| Tracked artifact | Verified contents | Proposal role |
| --- | --- | --- |
| [Final report](../report/Final_Report.pdf) and [source](../report/Final_Report.tex) | Eight content pages plus references, with three figures, six Results tables, and one information-bound table. The QFT and BB84 print figures are in [`report/figures/`](../report/figures/), and the timing figure is reused from `results/`. | Synthesizes the detector, timing, reset, BB84, information, and Fez evidence with its assumptions and limitations. |
| [Paired QFT sweep](../results/qft_readout_sweep/) | Manifest, proposal comparison figure, 99,030 summary rows, 49,515 paired rows, and 120,480 rows by secret. The full rerun used commit `3029e67` and the saved Fez export. The manifest records `new_hardware_jobs = 0`. | Supplies the detector figure and the timing and reset tables. The full counts cover wider blocks and sensitivity settings. |
| [Proposal setting bundle](../results/proposal_setting_results.zip) | 30,800 earlier QFT rows using pooled errors and joint-check surprisal; 16,200 BB84 rows using QBER, U2, and U4; a six-row 400,000-round BB84 control; manifest and self-contained QFT runner. | Preserves the earlier QFT grid and supplies the BB84 basis-bias table used in the report. |
| [QFT alarm-policy sweep](../results/qft_alarm_policy_sweep.csv) | 2,400 preserved rows crossing block size, noise, coalition size, interception rate, fixed/random schedules, and reject/reset responses. | Follow-up evidence for alarm timing, recovery, resets, acceptance, and exposed accepted keys. |
| [QFT timing diagnostic](../results/qft_alarm_recovery_timing.png) | Preserved within-session timing for one 1,024-session setting. | The report uses it to motivate the separate 200-attempt schedule comparison. |
| [QFT block-size plot](../results/qft_block_sizes/comparison.png) and [counts](../results/qft_block_sizes/comparison.csv) | Fifteen preserved rows comparing three detectors across five block sizes under a fixed four-Eve attack setting. | Extends the proposal's two layouts. The 16-qubit case also increases the number of checks from four to twelve. |
| [BB84 Eve-basis figure](../results/bb84_eve_basis.png) | One conditioned slice of the proposal grid with three Eve basis biases and two decision schedules. | Shows the observed change in detector ordering under the Erven reference noise. |
| [Fez assignment counts](../results/gate_baseline_hardware.json), [Aer assignment counts](../results/gate_baseline_aer.json), and [Fez](../results/qft_decoder_hardware.json) and [Aer decoder counts](../results/qft_decoder_aer.json) | Single-qubit assignment errors and separate two- and four-qubit decoder measurements. | Fez assignment counts parameterize Bob's active simulated readout. Aer exports are local controls. Decoder counts benchmark the circuit separately. |
| [Preparation and measurement probabilities](results/eight_case_probabilities.csv), [intercept-resend counts](results/intercept_resend_ideal.csv), [conditional-noise counts](results/state_conditioned_xor_model.csv), and [ideal-control plot](results/bb84_ideal_validation.png) | Eight probability rows, six 400,000-round intercept-control rows, four state-conditioned XOR rows, and one plot. | Independent circuit, sifting, `f/4`, and conditional-noise controls. |
| [Ian's BB84 power CSV](results/bb84_single_look_power.csv) and [figure](results/bb84_single_look_power.png) | 42 rows and one plot: two Eve basis biases × seven interception fractions × pooled/U2/U4. | Independent exact, Monte Carlo, and normal single-look power comparison. |

The root [project guide](../README.md) presents the detector, timing, and reset comparisons. The earlier sweeps remain as preserved sensitivity artifacts. The report and model notes document the information bounds and Monte Carlo estimate. [Methods and scope](MODEL_NOTES.md#proposal-deliverables)

## Proposal sweep runner

The proposal bundle preserves its original tables, manifest, and self-contained QFT group runner. The QFT runner emits 20 group CSVs for consolidation into the archived QFT results table. The manifest records the BB84 settings and reproduction recipe, and the active plotting script reads the preserved `bb84_settings.csv`. [Proposal results bundle](../results/proposal_setting_results.zip)

| Script inside the bundle's `qft_runner/` directory | Dependencies and callers | Review result |
| --- | --- | --- |
| `run.py` | NumPy, pandas, the bundled exchange, and the bundled alarm rules. | Defines the earlier proposal grid and retained-check budgets. A full run emits 20 group files for later consolidation into `qft_settings.csv` and the preserved bundle. |
| `qft_proposal_alarm.py` | NumPy and the bundled recovery threshold. | Preserves the rules for when Bob alarms and when Eve guesses the key. |
| `qft_proposal_exchange.py` | NumPy, SciPy, and the bundled basis implementation. Derived from the active exchange and exact phase marginal. | Retains per-check pooled and pattern scores so the 20, 50, and 100 check budgets can fall within an attempt. |
| `qft_proposal_basis.py` | NumPy. Supplies Eve measurement draws to the bundled exchange. | Retains the proposal's basis-redraw process and its independent-draw special case. |

## Notebooks and hardware references

The analysis notebooks use the shared Python requirements. Gate hardware mode also requires a saved IBM Quantum account and submits one job. The tracked Fez exports let the report and QFT simulations run without a new hardware submission.

| Script or notebook | Dependencies and callers | Review result |
| --- | --- | --- |
| [BB84.ipynb](../BB84.ipynb) | Active BB84 study and its plotting functions. | The final-only and scheduled decision figures and the calibration table serve separate parts of the proposal. |
| [QFT_Repeated_Secret.ipynb](../QFT_Repeated_Secret.ipynb) | Active exchange, focused study, and alarm-policy runner. | Shows who acts first, which keys Bob accepts, how much Eve learns, and what changes when Bob dismisses alarms. The prepared-state option is enabled for the main comparison. |
| [Gate_Baseline.ipynb](../Gate_Baseline.ipynb) | Qiskit circuits, local Aer or IBM Runtime with a saved account, Matplotlib, and [qft_decoder.py](../quantum_study/qft_decoder.py). | Measures X/H round trips and how often the inverse QFT returns known 2- and 4-qubit words. The decoder benchmark has its own output export. |
| [qkd_connect.py](../qkd_connect.py) | Local JSON account configuration and IBM Runtime. | Verifies the configured account before saving it. |
