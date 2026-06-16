# Paper Four Project Notes

## Working Title

ToolChain-CRC: Conformal Risk Control for Agentic AI Under Retrieval and Tool-Use Drift

## Short Pitch

Most conformal methods for language models calibrate one input-output pair. But real AI systems are becoming multi-step agents. They retrieve information, call tools, use intermediate answers, and then produce a final response. Risk can build up across the chain. This paper proposes a conformal risk-control method for the whole trajectory.

## Main Statistical Question

How can we control the probability or expected rate of bad outcomes for an AI agent whose tool calls and retrieval steps are adaptive, sequential, and possibly non-exchangeable?

## Proposed Method

Name: ToolChain-CRC.

Ingredients:

1. Represent each agent run as a trajectory:
   \[
   \tau_i = (x_i, a_{i,1}, o_{i,1}, a_{i,2}, o_{i,2}, \ldots, y_i),
   \]
   where \(x_i\) is the user request, \(a_{i,j}\) is an action or tool call, \(o_{i,j}\) is the observation returned by the tool, and \(y_i\) is the final answer.

2. Define step-level risks:
   \[
   R_{i,j} = \ell_j(a_{i,j}, o_{i,j}, y_i) \in [0,1].
   \]

3. Define a trajectory risk:
   \[
   R_i^{\mathrm{traj}} = 1 - \prod_{j=1}^{T_i}(1-R_{i,j}),
   \]
   or a weighted version
   \[
   R_i^{\mathrm{traj}} = \sum_{j=1}^{T_i} \omega_j R_{i,j}.
   \]

4. Use conformal risk control to choose a threshold \(\lambda\) so that
   \[
   \mathbb{E}[R^{\mathrm{traj}}(\lambda)] \leq \alpha.
   \]

5. Add anytime monitoring so that risk remains controlled as the agent keeps acting:
   \[
   M_t(\lambda)=\prod_{s=1}^{t}\exp\{\eta(R_s(\lambda)-\alpha)-\psi(\eta)\}
   \]
   is used as a risk alarm or stopping signal.

6. Add retrieval/tool drift diagnostics:
   \[
   D_t = W_1(\widehat{P}_{\mathrm{cal}}, \widehat{P}_{t,\mathrm{tool}}),
   \]
   where the distributions compare calibration trajectories with current tool-use trajectories.

## Hot Contribution Angle

The paper should not only say "we calibrate LLMs." It should say:

> We calibrate whole AI-agent trajectories under tool use, retrieval drift, and sequential decision risk.

That is a clearer citation hook.

## Novelty Moat

To make this Q1-ready, the paper should defend a precise novelty claim:

1. The unit of calibration is the full agent trajectory, not only the final answer, token, prompt, or prediction set.
2. The risk is decomposable across retrieval, tool calls, intermediate observations, final synthesis, and escalation decisions.
3. The guarantee targets trajectory-level risk and anytime escalation, not only marginal final-output risk.
4. The diagnostics are operational: drift score, effective trajectory sample size, source-of-risk decomposition, and intervention rate.
5. The empirical story must show cases where final-answer calibration looks acceptable but upstream tool or retrieval failures still create unsafe trajectories.

The strongest phrase to use carefully is:

> To our knowledge, this is the first conformal risk-control framework that treats the complete tool-using agent trajectory as the calibrated statistical object while jointly reporting drift, effective calibration support, and anytime escalation signals.

We should only use this after a deeper literature check.

## Main Theorems To Build

1. Split conformal trajectory risk control under exchangeable trajectories.
2. Weighted trajectory risk control under tool/retrieval drift.
3. Anytime-valid risk alarm using an e-process or martingale bound.
4. Effective trajectory sample size diagnostic:
   \[
   n_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
   \]

## Experiment Plan

Synthetic:

- Agent with three steps: retrieve, tool call, final answer.
- Inject retrieval drift, tool-noise drift, and task-composition drift.
- Compare static CRC, prompt-only CRC, retrieval-only CRC, and ToolChain-CRC.

Public benchmark-inspired:

- RAG question answering.
- Tool-using QA with calculator/search/classifier calls.
- Hallucination-sensitive long-context QA.
- Multi-step code or math agent where intermediate errors propagate.

## Current Empirical Results

1. First synthetic tool-chain drift simulation:
   - Final-answer-only CRC post-drift risk: 0.104.
   - Fixed trajectory CRC post-drift risk: 0.013.
   - ToolChain-CRC post-drift risk: 0.006.

2. Benchmark-style RAG/tool-use stress test:
   - Final-answer-only CRC post-shift risk: 0.104.
   - Prompt-only CRC post-shift risk: 0.050.
   - Fixed trajectory CRC post-shift risk: 0.004.
   - ToolChain-CRC post-shift risk: 0.003.

The second test is intentionally severe. Its value is that it shows final-answer calibration can remain blind to upstream retrieval/tool failures.

3. Public SQuAD-derived RAG support stress test:
   - Final-answer-only CRC post-shift accepted risk: 0.317.
   - Retrieval-only CRC post-shift accepted risk: 0.001.
   - Fixed trajectory CRC post-shift accepted risk: 0.000.
   - ToolChain-CRC post-shift accepted risk: 0.000.

The public-data test shows that the retrieval support signal is essential. It does not show a large separation between fixed trajectory CRC and ToolChain-CRC, so the write-up should be honest: the value is public-data validation of the trajectory-risk target.

3b. API-free agentic QA case study:
   - Final-answer-only CRC post-shift accepted risk: 0.122.
   - Retrieval-only CRC post-shift accepted risk: 0.009.
   - Fixed trajectory CRC post-shift accepted risk: 0.010.
   - ToolChain-CRC post-shift accepted risk: 0.010.

This is the hottest applied addition so far because it uses an actual retrieval-answer-verification pipeline, not only score simulation.

4. Multi-seed robustness over 20 random seeds:
   - Tool-chain simulation: final-only 0.110, trajectory 0.024, ToolChain 0.019 mean post-shift risk.
   - RAG/tool stress test: final-only 0.102, prompt-only 0.051, trajectory 0.006, ToolChain 0.005 mean post-shift risk.

This is a strong Q1-readiness upgrade because it shows the pattern is not a one-seed artifact.

## Added Reviewer-Facing Maturity

The manuscript now includes:

- A related-work positioning table.
- A limitations section.

These are important because the novelty claim must be careful. The paper should not claim that conformal risk control, anytime risk control, RAG uncertainty, or safe wrappers are new. The specific claim is that ToolChain-CRC calibrates the complete tool-using agent trajectory and reports retrieval/tool drift, effective trajectory support, and anytime escalation diagnostics.

## First Figures

1. Diagram of agent trajectory and risk flow.
2. Coverage/risk control before and after tool drift.
3. Risk-width or risk-intervention tradeoff.
4. Anytime alarm curve under drift.
5. Effective trajectory sample size diagnostic.

## Manuscript Tone

Simple, direct, and statistical. Avoid sounding like marketing. The paper should read like a serious method paper that happens to address a very current AI problem.
