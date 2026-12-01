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
| [bb84_power_check.py](bb84_power_check.py) and [tests](test_bb84_power_check.py) | NumPy, SciPy, and Matplotlib. Ian Chuang's independent fixed-count, known-rate BB84 power check. | Computes exact binomial power and checks the equivalence of U2 and U4 for this model. [Model and results](MODEL_NOTES.md#exact-bb84-power-check) |
| [qft_channel_drift.py](../future_work/qft_channel_drift.py) | QFT exchange and scoring helpers. Optional 500-attempt follow-up. | Compares fixed and adaptive alarm baselines under time-correlated channel rates. |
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
| [Ian's BB84 power CSV](results/bb84_single_look_power.csv) and [figure](results/bb84_single_look_power.png) | 42 rows and one plot: two Eve basis biases × seven interception fractions × pooled/U2/U4. | Independent exact, Monte Carlo, and normal single-look power comparison. |

The root [project guide](../README.md) publishes the current paired sweep and the earlier proposal and alarm-policy results. Method, physical-execution, and report-scope qualifications are maintained in [MODEL_NOTES.md](MODEL_NOTES.md#proposal-deliverables).

## Proposal sweep runner

The bundled scripts reproduce the saved proposal sweep using its original inputs and seed order. [Proposal results bundle](../results/proposal_setting_results.zip)

| Script in `qft_runner/` | Dependencies and callers | Review result |
| --- | --- | --- |
| `run.py` | NumPy, pandas, the bundled exchange, and the bundled alarm rules. | Defines the original proposal grid and retained-check budgets. Both smoke groups reproduced their previous CSVs. |
| `qft_proposal_alarm.py` | NumPy and the bundled recovery threshold. | Preserves the rules for when Bob alarms and when Eve guesses the key. |
| `qft_proposal_exchange.py` | NumPy, SciPy, and the bundled basis implementation. Derived from the active exchange and exact phase marginal. | Retains per-check pooled and pattern scores so the 20, 50, and 100 check budgets can fall within an attempt. |
| `qft_proposal_basis.py` | NumPy. Supplies Eve measurement draws to the bundled exchange. | Retains the proposal's basis-redraw process and its independent-draw special case. |

## Notebooks and hardware references

The study notebooks were checked on their local execution paths. IBM-specific account and transpilation calls were checked with mocks and a local fake backend.

| Script or notebook | Dependencies and callers | Review result |
| --- | --- | --- |
| [BB84.ipynb](../BB84.ipynb) | Active BB84 study and its plotting functions. | The final-only and scheduled decision figures and the calibration table serve separate parts of the proposal. |
| [QFT_Repeated_Secret.ipynb](../QFT_Repeated_Secret.ipynb) | Active exchange, focused study, and alarm-policy runner. | Shows who acts first, which keys Bob accepts, how much Eve learns, and what changes when Bob dismisses alarms. The prepared-state option is enabled for the main comparison. |
| [Gate_Baseline.ipynb](../Gate_Baseline.ipynb) | Qiskit circuits, local Aer or IBM Runtime with a saved account, Matplotlib, and [qft_decoder.py](../quantum_study/qft_decoder.py). | Measures X/H round trips and how often the inverse QFT returns known 2- and 4-qubit words. The decoder benchmark has its own output export. |
| [qkd_connect.py](../qkd_connect.py) | Local JSON account configuration and IBM Runtime. | Verifies the configured account before saving it. |
