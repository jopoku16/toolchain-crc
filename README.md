# ToolChain-CRC: What Conformal Risk Control Does and Does Not Guarantee for Whole Agent Runs

ToolChain-CRC names the use of published split conformal risk control with a whole agent run as the unit. It is not a new algorithm.

This is the code for the revised article of that title (Opoku and Banahene), which replaces version 1 of arXiv:2606.18467. Version 1 used different code, which stays in the history of this repository. The data files are not included. First put them in place as described under "Data" below. One command then rebuilds every table, figure and in-text number:

    pip install -r requirements.txt
    python run_all.py

Python 3.13 was used. The full run takes about 40 minutes on 7 worker processes, plus about 8 for the task checks of study C. `python run_all.py --report` rebuilds tables and figures from `results/raw` without running the experiments. The folder `results/raw` is not included, because of its size. A full run creates it, and `--report`, `--scaling`, `--checks` and `--identity` need it. `python run_all.py --scaling` runs only the exploratory analysis of study C with signals scaled within each agent or domain (about 3 minutes) and then rebuilds the tables. `python run_all.py --checks` runs only the two exploratory task checks of study C (about 8 minutes) and then rebuilds the tables. `python run_all.py --identity` runs only the numerical check of the hidden-shift identity (under a minute) and then rebuilds the tables. Rebuilding the tables takes about 3 minutes.

| Path | Content |
|---|---|
| `run_all.py` | entry point |
| `scripts/core.py` | logistic fits, split CRC threshold, weighted rule, metrics, paired decisions |
| `scripts/rules.py` | high-probability gate, task-level gates, SCoRE, Clopper-Pearson, adapted SCRC-I |
| `scripts/study_a.py` | simulated three-step runs and the two sweeps |
| `scripts/study_a2.py` | law given the calibration sample, selective rules, label budget |
| `scripts/study_a3.py` | exploratory: operating points, best gate on the signals, two deployments with identical signals |
| `scripts/study_a4.py` | exploratory: counting check of the hidden-shift identity (Amendment 5) |
| `scripts/study_b.py` | rule-based TF-IDF retrieval pipeline on SQuAD and Natural Questions text |
| `scripts/study_c.py` | recorded agent runs of tau2-bench, and the exploratory scaling analysis |
| `scripts/study_c2.py` | exploratory: joint task bootstrap, and changes of agent on the retail tasks left unchanged by version 1.0.0 of the benchmark |
| `scripts/report.py`, `report2.py`, `report3.py`, `report4.py`, `report5.py`, `report6.py`, `report7.py`, `report8.py` | CSV files, LaTeX tables, `results/numbers.tex`, figures (`report7.py` draws Figure 1 of the article; `report8.py` computes the numbers of the statements added in Amendment 6: runs clustered in tasks, unlabelled runs under label shift, breakdown share) |
| `scripts/check_rules.py` | checks of the rules and generators (separate debugging seeds) |
| `results/` | CSV summaries, LaTeX tables and `numbers.tex`, the in-text numbers |
| `checksums/` | SHA-256 checksums of the Natural Questions and tau2-bench files |

No language model is called. Study C reads logs that others recorded.

## Signals and labels in study C

Scores read the agent's messages and the replies of its tools only: role, agent text, names and arguments of tool calls, error flags of tool replies, and generated-token counts. They do not read the reward or any part of its record, the task description, the reference actions, the reason for stopping, the cost, or the simulated customer's messages. The label is `reward < 1` as stored by the benchmark. It is a result of the benchmark's checking program and not a human audit. The logs date from June 2025. The benchmark later corrected more than 75 tasks (27 in airline and 26 in retail by the notes to version 1.0.0), so some labels are likely to be wrong. The retail task file of version 1.0.0 is used only to find the tasks that did not change. It gives no signal and no label.

## Data

Create a folder `data` next to `run_all.py` and save the files under these names.

| Folder | Files | Source | Licence |
|---|---|---|---|
| `data/squad` | `dev-v1.1.json` | SQuAD 1.1 development set (Rajpurkar et al., 2016) | CC BY-SA 4.0 |
| `data/nq` | `NaturalQuestionsShort.dev.jsonl.gz` | Natural Questions development file of the MRQA 2019 shared task (Kwiatkowski et al., 2019; Fisch et al., 2019) | CC BY-SA 3.0 |
| `data/tau2` | the eight result files listed in `checksums/tau2/SHA256SUMS` | tau2-bench repository, airline and retail (Barres et al., 2025) | MIT |
| `data/tau2` | `retail_tasks_v1.0.0.json` | the file `data/tau2/domains/retail/tasks.json` of the tau2-bench repository at version 1.0.0 | MIT |

`checksums/nq/SHA256SUMS` and `checksums/tau2/SHA256SUMS` hold checksums of the files we used. To check them, run `sha256sum -c` with the matching file from inside `data/nq` or `data/tau2`.

The design of the studies and its six dated amendments are available from the authors. Script comments that name an amendment refer to that record.
