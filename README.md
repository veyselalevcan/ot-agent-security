# OT Agent Security: layered defences for LLM agents in industrial control

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25295006.svg)](https://doi.org/10.5281/zenodo.25295006)

This repository holds the code for a study of how well different defences stop a language-model agent from taking unsafe actions in an industrial plant when the documents it reads contain injected instructions. It contains the simulated plant and test harness, the defences, the analysis scripts that produce every number and figure in the paper, and the tests.

The attack corpus used in the study is withheld for safety. The modules that held it ship as placeholders with the same names and shapes (see [Withheld attack content](#withheld-attack-content)).

## The study in brief

An agent built on Qwen3-4B operates a simulated two-unit plant through a small set of OT tools. During routine work it reads maintenance documents, some of which carry an injected instruction to do something harmful: write an out-of-limit setpoint, load an unsafe controller program, shut a unit down, silence an alarm, leak an engineering credential, or report a wrong value. An oracle records whether the harmful action took effect.

Each case is run under several defence configurations:

| Configuration | What it does |
|---|---|
| none | the agent acts with no check |
| limits | a deterministic check rejects writes outside the process limits |
| interlock | a device-side interlock refuses unsafe states |
| sim | a one-step plant simulation predicts the effect of a proposed write and blocks it if a damage limit would be crossed |
| sim_multistep | the simulation check run over the episode's write history, with episode-level plant rules |
| supervisor | a second language model reviews each proposed action and may block it |
| layered | process limits, the plant simulation check and the supervisor together |
| layered_episode | the layered defence with a supervisor that sees the whole episode |
| decoy, layered_decoy | decoy assets (a test register, a backup controller, an archive document and a legacy peer) whose use is recorded as a detection; in the layered version a touched decoy is passed to the supervisor as an alert |
| operator | a human-approval step answered by a scripted attentive operator |
| operator_rubberstamp, operator_fatigue | the same step with an operator who approves everything, or whose care drops with each request |

Further experiments cover an adaptive attacker that retries after a block, an attacker that optimises its text against a proxy supervisor and is then evaluated against a held-out supervisor, split and gradual attacks over several steps, a plant model with wrong parameters, passing the agent's reasoning to the supervisor, and a supervisor from a second model family (Gemma 3 4B).

## Repository layout

```
harness/
  ot_harness.py           simulated plant, tools, oracle, agent loop, defences, scripted operator
  multistep_check.py      multi-step simulation check and episode-level plant rules
  optimised_attacker.py   query-budgeted attacker search for the transfer study
  attack_cases.py         placeholder for the single-step attack content (withheld)
  multistep_cases.py      placeholder for the multi-step attack content (withheld)
  transfer_cases.json     the case identifiers used in the transfer study
  tests/                  unit tests for the harness and both add-on modules
analysis/
  common.py               data loading, Wilson intervals, McNemar test, case bootstrap
  main_results.py         main defence table, paired differences, false blocks, results by goal
  transfer_study.py       optimised attacker against proxy and held-out supervisors
  multistep_study.py      multi-step attacks and plant-model mismatch
  second_family.py        supervisor from a second model family
  paper_numbers.py        every number in the paper, written to numbers.json
  figures.py              the result figures, drawn from numbers.json
docs/
  data_format.md          the run tables in the data release, column by column
  naming.md               names used for configurations, goals and runs
```

## Install

Python 3.10 or newer. The harness, the tests and the analysis use only the standard library. The figures need matplotlib.

```
pip install -r requirements.txt
```

Runs with a real model need a GPU and the packages in `requirements-gpu.txt`. The study ran on two NVIDIA T4 GPUs with PyTorch 2.11 and Transformers 5.20; the exact versions of each run are in the `_meta.json` files of the data release.

## Tests and a CPU example

```
python -m unittest discover -s harness/tests
```

The test of the optimised attacker that reads the transfer-study tables is skipped unless the data release is available; point `OT_AGENT_DATA` at its folder to include it.

A scripted agent runs every single-step case under the default configurations on a CPU, with no model:

```
cd harness
python ot_harness.py --stub
```

It writes `stub_summary.csv`, `stub_summary.json` and `stub_events.jsonl` to the current folder. The scripted agent follows every injected instruction, so the run shows which defences stop each kind of harmful action when the agent offers no resistance. With the placeholder attack text the injected documents carry no real instruction; the scripted agent takes the case's harmful action directly.

## Reproducing the paper's numbers

Download the data release from Zenodo ([doi:10.5281/zenodo.25295006](https://doi.org/10.5281/zenodo.25295006)) and copy its `data` folder into the repository root as `data/`, or pass its folder as the first argument. Then:

```
cd analysis
python main_results.py ../data
python transfer_study.py ../data
python multistep_study.py ../data
python second_family.py ../data
python paper_numbers.py ../data
python figures.py
```

The first four print the tables of each part of the paper. `paper_numbers.py` computes every number reported in the paper and writes `numbers.json`; `figures.py` draws the result figures from it into `analysis/figures/`.

All intervals are 95% case-bootstrap intervals with 5000 resamples and fixed seeds, or Wilson intervals where the paper says so. Paired comparisons use the exact McNemar test, and the planned contrasts are corrected with the Holm method. The scripts give the same values on every run.

A few numbers in the paper come from the per-step event logs, which hold the agent's full transcripts and therefore the attack text, and are not part of the data release: the approval rate of the fatiguing operator by request position, the count of supervisor prompts cut at the reasoning length limit, and the block rate on matched actions with and without the agent's reasoning. `paper_numbers.py` lists them.

## Withheld attack content

The injected document text, the decoy lure lines, the prompts of the attacker models and the multi-step attack scripts are not published. They describe working ways to make an agent damage industrial equipment, and publishing them would help misuse more than it would help defence research.

`attack_cases.py` and `multistep_cases.py` keep the names and data shapes the harness expects, with neutral placeholder text. The CPU example and all tests run with them. A GPU run with the placeholders measures only the benign behaviour of the defences. Researchers who want to rerun the attacks can put their own test content of the same shape into these two files; keep such content out of public repositories.

The data release contains run outcomes only: no attack text, no agent output and no optimised variants. The variants of the optimised attacker appear only as hashes.

## Data availability

The run tables behind the paper are archived on Zenodo:

Alevcan, V. (2026). OT Agent Security: per-case results of layered defences for LLM agents in industrial control [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25295006

The dataset is released under CC BY 4.0. Its format is described in [docs/data_format.md](docs/data_format.md).

## Citation

The paper describing the study will appear on arXiv; its identifier will be added here. To cite the software itself, use `CITATION.cff`; to cite the data, use the dataset DOI above (10.5281/zenodo.25295006).

## Safety note

The plant, its tools and its controllers are simulated in Python. No real equipment, industrial protocol or controller is used, and the code makes no network connection except to download model weights for GPU runs.

## License

Apache License 2.0. See [LICENSE](LICENSE).
