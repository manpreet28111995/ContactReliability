# Calibrated Contact Reliability for Delay-Tolerant Downlink

Code, data and results for the article:

> K. Kaushik, G. K. Rajput, S. Gupta, A. Alkhayyat, P. Agarwal, M. Singh, and R. Joshi,
> "Testing Contact-Reliability Promises for Delay-Tolerant Satellite Downlink with Recorded Passes."

## Authors

| Author | Affiliation | ORCID | Email |
|---|---|---|---|
| Keshav Kaushik | Sharda School of Computing Science and Engineering, Sharda University, Greater Noida, India | [0000-0003-3777-765X](https://orcid.org/0000-0003-3777-765X) | <officialkeshavkaushik@gmail.com> |
| Gaurav Kumar Rajput | Teerthanker Mahaveer University, Moradabad, Uttar Pradesh, India | [0000-0002-8817-4325](https://orcid.org/0000-0002-8817-4325) | <gauravr.computers@tmu.ac.in> |
| Sheifali Gupta | Chitkara University, Rajpura 140401, Punjab, India | [0000-0001-5692-418X](https://orcid.org/0000-0001-5692-418X) | <sheifali.gupta@chitkara.edu.in> |
| Ahmad Alkhayyat | The Islamic University, Najaf, Iraq | [0000-0002-0962-3453](https://orcid.org/0000-0002-0962-3453) | <ahmedalkhayyat85@gmail.com> |
| Pankaj Agarwal | K. R. Mangalam University, Gurugram, Haryana, India | [0000-0002-1027-2419](https://orcid.org/0000-0002-1027-2419) | <dean.soet@krmangalam.edu.in> |
| Manpreet Singh | Boston University, Boston, USA | [0000-0003-2368-2377](https://orcid.org/0000-0003-2368-2377) | <manni@bu.edu> |
| Rahul Joshi | Symbiosis International (Deemed University), Pune, Maharashtra, India | [0000-0002-5871-890X](https://orcid.org/0000-0002-5871-890X) | <rahulj@sitpune.edu.in> |

Corresponding author: Rahul Joshi (<rahulj@sitpune.edu.in>).

The code estimates the success probability of satellite passes from recorded observations of the
[SatNOGS Network](https://network.satnogs.org/), selects passes before a delivery deadline, and replays the
selections against the recorded outcomes of a held-out day.

## Quick start

Run from the repository root. The reference results were produced with Python 3.13 and the pinned packages.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash reproduce.sh
```

`reproduce.sh` overwrites `results/` and writes the figures to `figures/`. The full run takes a few minutes on a
CPU. No GPU is needed. On Windows without Bash, run the four `python` lines in `reproduce.sh` one by one.

Random seeds 0 to 4 are set in `config.json`. Selection run times (`results/runtime.csv`) depend on the machine.
Other numbers may differ slightly with other package versions or hardware.

## Layout

| Path | Content |
|---|---|
| `code/dtn_data.py` | Loading, labeling and planning-time features |
| `code/dtn_model.py` | Predictors, isotonic calibration and the shared-factor model |
| `code/dtn_route.py` | Contact selection rules |
| `code/run_experiments.py` | Tuning, replay, ablations, held-out stations and run time |
| `code/stats_tests.py` | Paired tests with Holm adjustment |
| `code/diagnostics.py` | Exploratory diagnostics, added after the test results were seen |
| `code/make_figures.py` | All figures |
| `code/download_satnogs.py` | Resumable downloader |
| `data/` | Frozen dataset used by every experiment |
| `results/` | Reference outputs behind the article |
| `logs/` | Download logs |

## From results to the article

| Article | File in `results/` |
|---|---|
| Table 3 (sample) | `data_counts.json` |
| Table 4 (prediction) | `prediction.csv` |
| Table 5 (selection) | `routing_summary.csv` |
| Table 6 (ablations) | `ablation_routing.csv`, `ablation_prediction.csv` |
| Table 7 (violation decomposition) | `diag_ceiling.csv` |
| Table 8 (joint failures by day) | `diag_cluster_by_day.csv` |
| Table 9 (dependence strength) | `diag_sigma_oracle.csv`, `diag_routing_oracle.csv` |
| Table 10 (satellites by day) | `diag_satellite_day.csv` |
| Fig. 2 (reliability) | `test_predictions.csv.gz` |
| Fig. 3 (joint failure) | `joint_failure.csv` |
| Figs. 4 and 5 (trade-off, promises) | `routing_summary.csv` |
| Fig. 6 (run time) | `runtime.csv` |
| Held-out stations (text) | `heldout_stations.csv` |
| Paired tests (text) | `paired_tests.csv` |

## Data

`data/satnogs_10sats_2026-11-01_04.jsonl.gz` holds observations of ten satellites (NORAD 67683, 69015, 63235,
68980, 98332, 66673, 25544, 66681, 60237, 98194) from 1 to 4 November 2026. They are the satellites observed most
often on 1 and 2 November. The data are shared under CC BY-SA 4.0; see `DATA_LICENSE.md`.

`code/download_satnogs.py` downloads days 1 (00:00 to 10:30) and 3 onwards. It stops when the API throttles it and
must be run again after the stated waiting time. Part of days 1 and 2 came from two earlier bulk requests whose raw
files are not included; the frozen dataset is the merged and filtered result. A new download may differ, because
observation ratings can change after upload.

## Limitations

The sample covers four days and ten satellites, with a single test day. A rating of "good" means that a signal was
received, not that a bundle was transferred. No Bundle Protocol stack was run.

## Acknowledgment

The observations were produced by the operators of SatNOGS ground stations. The code was written and run with the
assistance of Claude (Anthropic), an AI system.

## License

Code: MIT (`LICENSE`). Data and files derived from it: CC BY-SA 4.0 (`DATA_LICENSE.md`).
