# OP-35 course project code

This repository contains the model and evaluation code for the ELEC/COMP 576 project on 30-day acute care prediction after outpatient systemic therapy. The main comparison evaluates latest-state MLP, full-history MLP, and GRU models. The latter two receive the same 60-day physiology history.

## Run the example

Use Python 3.14. The pinned dependencies were tested with a CPU run on macOS arm64.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m op35_course.demo --smoke
python -m unittest discover -s tests -v
```

Omit `--smoke` to run up to 15 epochs per fit and 1,000 bootstrap draws per contrast. The example creates synthetic patients and visits in memory. Preprocessing uses a temporary directory that is removed after fitting. Results are printed as aggregate JSON.

## Study methods in this repository

- `daily_encoding_v5.py` encodes sparse daily measurements and derives latest-state inputs. Preprocessing learns numeric references and category levels on the training partition. Known daily windows retain explicit status and recency, and missing numeric slots are not forward-filled.
- `neural_models_v2.py` defines the matched MLPs and GRU, along with the supporting neural architectures. The TabM branch uses the [official TabM implementation](https://github.com/yandex-research/tabm). Daily histories have shape `(visits, 60, 261)`. The 261 fields represent nine blocks for 29 physiology variables. Shared context is a separate array and ends in a binary indicator that the daily window could be constructed.
- `evaluation_v2.py` averages three seed probabilities per visit, and `operating_point.py` selects the highest validation cutoff at the requested sensitivity. Test evaluation uses that cutoff with inclusive ties. `pilot_evaluation.py` implements paired patient-cluster bootstrap intervals.
- `benchmarks.py` configures the scikit-learn latest-state logistic and histogram boosting baselines.
- `demo.py` connects these components for the primary models. It uses illustrative dropout and weight decay settings and a simulated label generator. It shows how training, checkpoint restoration, probability ensembling, and fixed-cutoff evaluation fit together.

The same synthetic visit and patient keys are carried through each model and seed. The compatibility column name `mrn_key` contains arbitrary synthetic group keys in the example. It requires no actual medical record number.

## Release scope

The release starts from already eligible measurement cells and model inputs. Institutional data joins, cohort assembly, clinical configuration files, trained weights, fitted vocabularies, predictions, and patient records are excluded. The code illustrates the study methods and supports an end-to-end run on synthetic inputs. Reproducing the clinical estimates requires authorized access to the original institutional data and frozen artifacts.
