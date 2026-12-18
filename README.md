# nslkdd-drift-detector-bench

**How fast do classic drift detectors notice that an intrusion detector has gone stale, and how many labels does acting on them cost?** A small, reproducible benchmark of DDM, EDDM and Page-Hinkley on an NSL-KDD stream with a known change point.

![tests](https://github.com/akshayaakkuz/nslkdd-drift-detector-bench/actions/workflows/tests.yml/badge.svg)

## Why it matters

An intrusion detection model trained once degrades when traffic and attacks change. Retraining on every labelled sample works, but labels are the expensive part in a SOC. Drift detectors promise a middle way: leave the model alone until its error stream says something changed, then retrain. This repository measures that trade-off on public data instead of assuming it.

## Setup of the experiment

- **Stream:** `KDDTrain+` (shuffled) followed by `KDDTest+` (shuffled). The test file contains 17 attack types that never appear in the train file, so the boundary is a known point of real distribution change. Everything before it is i.i.d., so any alarm there is a false alarm.
- **Task:** binary, normal vs. attack. 52 features: the numeric columns (heavy-tailed ones log-scaled) plus one-hot protocol and TCP flag. `service` is dropped.
- **Model:** linear classifier (`SGDClassifier`, logistic loss) on standardised features, trained on the first 5,000 samples.
- **Evaluation:** prequential (predict first, then the label becomes available), batches of 32.
- **Strategies:**
  - `static`: never update.
  - `continual`: update on every batch.
  - `ddm`, `eddm`, `page_hinkley`: model stays frozen; on an alarm, collect the next 2,000 labelled samples and refit from scratch on those.
- Detectors are implemented from the original papers in [`src/driftbench/detectors.py`](src/driftbench/detectors.py) (about 130 lines, no streaming library) with their usual default parameters, not tuned on this stream.

## Quickstart

```bash
git clone https://github.com/akshayaakkuz/nslkdd-drift-detector-bench
cd nslkdd-drift-detector-bench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                 # 22 tests, no download needed
driftbench --seeds 5      # downloads NSL-KDD (22 MB, checksum-verified), ~30 s on a laptop CPU
```

Outputs go to `results/`: `results.md`, `results.json` (per-seed numbers) and `error_curve.svg`. The dataset is downloaded to `data/` and is not committed.

## Results

Full stream (125,973 + 22,544 samples), 5 seeds (shuffle order and model initialisation), mean ± standard deviation:

| Strategy | Accuracy % | Before change % | After change % | False alarms | Detection delay (samples) | Detected | Labels used for updates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| static | 91.41 ± 1.75 | 94.30 ± 1.94 | 75.89 ± 1.31 | - | - | - | 0 ± 0 |
| continual | 95.21 ± 0.03 | 95.57 ± 0.03 | 93.30 ± 0.10 | - | - | - | 143517 ± 0 |
| ddm | 93.47 ± 2.54 | 94.89 ± 2.19 | 85.88 ± 5.29 | 0.6 ± 0.8 | 6850 ± 6956 | 5/5 | 6847 ± 5783 |
| eddm | 93.93 ± 0.53 | 95.18 ± 0.48 | 87.24 ± 1.02 | 6.6 ± 3.4 | 4595 ± 2314 | 5/5 | 25840 ± 8995 |
| page_hinkley | 93.83 ± 1.20 | 94.67 ± 1.23 | 89.30 ± 2.01 | 0.2 ± 0.4 | 284 ± 50 | 5/5 | 2419 ± 807 |

![Rolling error per strategy, seed 0](results/error_curve.svg)

What the numbers say:

- The change is real: a frozen model drops from about 94% to about 76% accuracy when `KDDTest+` starts.
- **Page-Hinkley** reacts within about 300 samples with almost no false alarms, and recovers to 89% after the change using roughly 2,400 labels for updates, against 143,517 for continual updating (93%).
- **DDM** is quiet but slow here. Its error estimate is a running mean since the last reset, so after 120,000 stable samples a jump takes thousands of samples to move it. The large spread comes from seeds where an earlier false alarm happened to reset it.
- **EDDM** raises several false alarms on the stationary part (6.6 per run on average), so it spends ten times more labels than Page-Hinkley for a worse result.
- Continual updating is still the most accurate. Detectors buy label savings, not accuracy.

## Limitations

- One dataset, one model family, one abrupt change. NSL-KDD is old and small; these numbers do not transfer to modern traffic.
- The stream is constructed (train file then test file). Real drift is often gradual or recurring, which this benchmark does not test.
- All three detectors need true labels to compute errors. The "labels used for updates" column counts only labels used for fitting, not the ones the detector itself consumes for monitoring.
- Default detector parameters only; no sensitivity analysis.
- The post-alarm refit uses only 2,000 samples, which caps how good the recovered model can be.
- Detection delay is measured from the change point to the next alarm; if a retrain triggered by an earlier false alarm is still pending, the detector is not listening during that time.

## Next steps

- Add ADWIN and a label-free detector on feature distributions, and report label cost for monitoring too.
- Parameter sensitivity curves (false alarms vs. delay) per detector.
- A second stream with gradual drift, e.g. CIC-IDS2017 days in order.

## Layout

```
src/driftbench/detectors.py   DDM, EDDM, Page-Hinkley
src/driftbench/data.py        download, checksum, feature encoding, stream construction
src/driftbench/stream.py      prequential loop and update strategies
src/driftbench/cli.py         benchmark runner, table and SVG plot
tests/                        pytest suite (synthetic data only)
```

## References

- J. Gama, P. Medas, G. Castillo, P. Rodrigues. *Learning with Drift Detection.* SBIA 2004.
- M. Baena-García et al. *Early Drift Detection Method.* 2006.
- E. S. Page. *Continuous Inspection Schemes.* Biometrika, 1954.
- M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani. *A Detailed Analysis of the KDD CUP 99 Data Set.* CISDA 2009 (NSL-KDD).

## License

MIT
