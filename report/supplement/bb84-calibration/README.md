# BB84 calibration supplement

This folder contains the experiment behind the interval-aware BB84 calibration comparison in the final report. The runner compares cutoffs that treat fitted noise rates as exact with cutoffs that account for uncertainty. It uses seed `2026113007` and checks at 25, 50, and 100 retained bits.

## Reproduce the experiment

From this folder, use Python 3.14 and run:

```sh
python -m pip install -r requirements.txt
python run_calibration.py test
python run_calibration.py run
```

The runner uses the included BB84 module from commit `82201fc9e47bf0cf3ea94e342693b78a07242e71`. It writes new outputs to `calibration_aware/`. The original results are in `saved-results/`.

- [Report values](saved-results/report_table.csv) lists the comparison at both calibration sizes. The report uses the two `10000,U2` rows.
- [Run settings](saved-results/manifest.json) records the seed, sample sizes, cutoff settings, and assumptions.
- [Results by fit](saved-results/replicate_results.csv) contains the per-fit alarm counts and mean checks. For the reported (U_2) comparison, select `Basis U2`, 10,000 calibration observations per state, and `eve_p_z=0.5`. Use `intercept_fraction=0` for false alarms and `0.025` for detection and mean checks.
