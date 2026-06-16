# Statistical Paper Four

Workspace for developing the manuscript:

**ToolChain-CRC: Conformal Risk Control for Agentic AI Under Retrieval and Tool-Use Drift**

## Core Idea

Modern AI systems increasingly act as agents. They retrieve documents, call tools, write code, query APIs, revise answers, and make multi-step decisions. A single final answer can fail because of any step in the chain: bad retrieval, wrong tool output, unsupported synthesis, unsafe action, or overconfident final response.

This paper develops a statistical calibration layer for such systems. The goal is to control risk over the whole agent trajectory, not only over a single prompt-response pair.

## Why This Is Hot

- Agentic AI and retrieval-augmented generation are moving fast in industry and research.
- Tool-calling systems introduce new uncertainty that ordinary conformal prediction does not directly handle.
- Long-horizon agents need risk control across sequences of decisions.
- A method with theory, diagnostics, and reusable code can be cited by AI safety, LLM evaluation, conformal prediction, and RAG papers.

## Planned Files

- `main.tex`: manuscript draft.
- `references.bib`: bibliography.
- `project_notes.md`: concept map, math plan, and experiment plan.
- `scripts/run_first_simulation.py`: first synthetic tool-chain drift simulation.
- `scripts/run_rag_tool_benchmark.py`: benchmark-style RAG/tool-use stress test.
- `scripts/run_public_rag_support_experiment.py`: public SQuAD-derived RAG support experiment.
- `scripts/run_public_baseline_comparison.py`: public SQuAD-derived comparison with confidence, retrieval, final-answer, and trajectory baselines.
- `scripts/run_agentic_qa_case_study.py`: API-free retrieval-answer-verification agentic QA case study.
- `scripts/run_multiseed_robustness.py`: 20-seed robustness study for the two main synthetic stress tests.
- `scripts/run_alpha_sensitivity.py`: target-risk sensitivity and ablation check across several values of alpha.
- `scripts/run_component_ablation.py`: component ablation for trajectory scoring, local weighting, and effective-sample-size correction.
- `scripts/run_drift_margin_audit.py`: drift-margin audit estimating the Lipschitz slope and operational drift margin.
- `scripts/run_live_agent_rag_tool_benchmark.py`: live RAG/tool-use agent benchmark with public SQuAD retrieval and deterministic tools.
- `scripts/make_architecture_figure.py`: creates the architecture figure.
- `figures/`: manuscript figures.
- `results/`: generated result summaries and time series.

## Reproducing The First Result

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python scripts/run_first_simulation.py
```

This creates:

- `figures/figure1_toolchain_crc_simulation.png`
- `figures/figure2_toolchain_crc_architecture.png`
- `results/first_simulation_summary.csv`
- `results/first_simulation_timeseries.csv`

For the benchmark-style RAG/tool-use stress test, run:

```bash
python scripts/run_rag_tool_benchmark.py
```

This creates:

- `figures/figure3_rag_tool_benchmark.png`
- `results/rag_tool_benchmark_summary.csv`
- `results/rag_tool_benchmark_timeseries.csv`

For the public SQuAD-derived RAG support experiment, run:

```bash
python scripts/run_public_rag_support_experiment.py
```

This downloads the public SQuAD development file and creates:

- `figures/figure4_public_rag_support.png`
- `results/public_rag_support_summary.csv`
- `results/public_rag_support_timeseries.csv`

For the public baseline comparison, run:

```bash
python scripts/run_public_baseline_comparison.py
```

This creates:

- `figures/figure8_public_baseline_comparison.png`
- `results/public_baseline_comparison_summary.csv`

For the API-free agentic QA case study, run:

```bash
python scripts/run_agentic_qa_case_study.py
```

This creates:

- `figures/figure6_agentic_qa_case_study.png`
- `results/agentic_qa_case_study_summary.csv`
- `results/agentic_qa_case_study_timeseries.csv`

For the multi-seed robustness study, run:

```bash
python scripts/run_multiseed_robustness.py
```

This creates:

- `figures/figure5_multiseed_robustness.png`
- `results/multiseed_robustness_summary.csv`
- `results/multiseed_robustness_raw.csv`

For the target-risk sensitivity study, run:

```bash
python scripts/run_alpha_sensitivity.py
```

This creates:

- `figures/figure7_alpha_sensitivity.png`
- `results/alpha_sensitivity_summary.csv`

For the component ablation, run:

```bash
python scripts/run_component_ablation.py
```

This creates:

- `figures/figure9_component_ablation.png`
- `results/component_ablation_summary.csv`

For the drift-margin audit, run:

```bash
python scripts/run_drift_margin_audit.py
```

This creates:

- `figures/figure10_drift_margin_audit.png`
- `results/drift_margin_audit_summary.csv`
- `results/drift_margin_audit_timeseries.csv`

For the live RAG/tool-use agent benchmark, run:

```bash
python scripts/run_live_agent_rag_tool_benchmark.py
```

This creates:

- `figures/figure11_live_agent_rag_tool_benchmark.png`
- `results/live_agent_rag_tool_benchmark_summary.csv`
- `results/live_agent_rag_tool_benchmark_timeseries.csv`

## Working Target

Primary target: JMLR, Annals of Applied Statistics, or a strong ML/statistics journal depending on the final balance between theory and experiments.
