# NL-PDDL-Bench: Planner-in-the-Loop Optimization for Executable Planning Specifications

This repository accompanies our work **“Benchmarking and Improving PDDL Formalization Ability of Large Language Models with Planner-in-the-Loop Feedback.”**  
We study natural-language-to-PDDL problem specification generation under strict symbolic planning semantics, and propose a **planner-in-the-loop (PITL)** framework that systematically improves executability and plan-level correctness using validator and planner diagnostics.

---

## 1. Planner-in-the-Loop Performance

A central claim of our work is that **surface-plausible plans or specifications are not reliable indicators of executability** under classical planning semantics. Planning correctness is governed by precondition satisfaction, effect consistency, and long-horizon reachability constraints, which are difficult to enforce through direct language generation alone. We evaluate planner-in-the-loop feedback from two complementary perspectives: (i) comparison against direct plan generation by mainstream LLMs, and (ii) end-to-end symbolic metrics on the NL-PDDL-Bench benchmark.

### 1.1 Planner Success: Direct Plan Generation vs. Our Method

We first compare mainstream large language models that *directly generate full action sequences* with our planner-in-the-loop approach, which generates a symbolic PDDL specification and delegates plan synthesis to a classical planner (Fast Downward). Results are reported as **planner success rate**, i.e., the fraction of instances for which an executable plan is found by the planner.

| Model            | Logistics | Zenotravel | Blocksworld |
|------------------|-----------|------------|-------------|
| GPT-4o           | 22.4%     | 33.7%      | 0.0%        |
| GPT-5.2          | 42.3%     | 64.2%      | 6.2%        |
| Claude 3.5       | 22.6%     | 57.9%      | 0.0%        |
| DeepSeek-R1      | 56.8%     | 98.9%      | 43.3%       |
| **Ours**  | **78.0%** | **99.0%**  | **87.3%**   |

These results highlight the brittleness of direct plan generation under strict executability requirements, especially in domains such as Blocksworld where long-horizon state consistency is critical. While direct generation can appear fluent and plausible, even a single missing or inconsistent precondition can invalidate an entire plan. In contrast, our approach relies on a verifiable symbolic interface and uses planner-in-the-loop diagnostics to transform global failures into localized, correctable specification edits, yielding substantially higher planner success across domains.

---

### 1.2 Overall Results on NL-PDDL-Bench

We next evaluate eight representative model families on the NL-PDDL-Bench test set under two settings: **Baseline**, where models directly generate PDDL problems that are then solved by a fixed planner, and **Planner-in-the-Loop**, which applies our full pipeline including localized repair. We report four complementary metrics:

- **SVR**: Syntax Validity Rate (parseability)
- **PSR**: Planner Success Rate (conditional on parsing)
- **TSR**: Text Similarity Rate (atom-level Jaccard similarity)
- **CR**: Consistency Rate (outcome-aware plan-level agreement)

Parentheses report the **absolute change** of Planner-in-the-Loop over Baseline.

| Model | Setting | SVR | PSR | TSR | CR |
|------|---------|-----|-----|-----|----|
| Gemma3-4B | Baseline | 37.2% | 0.8% | 6.8% | 10.1% |
|  | Planner-in-the-Loop | 60.6% (+23.4%) | 25.5% (+24.7%) | 32.3% (+25.5%) | 29.4% (+19.3%) |
| GLM-4.1V-9B | Baseline | 75.6% | 9.9% | 21.1% | 11.1% |
|  | Planner-in-the-Loop | 80.0% (+4.4%) | 63.3% (+53.4%) | 75.9% (+54.8%) | 64.2% (+53.1%) |
| Llama3.1-8B | Baseline | 76.3% | 9.7% | 52.9% | 10.9% |
|  | Planner-in-the-Loop | 84.9% (+8.6%) | 80.7% (+71.0%) | 82.8% (+29.9%) | 81.2% (+70.3%) |
| Qwen2.5-7B | Baseline | 76.8% | 21.7% | 61.2% | 23.3% |
|  | Planner-in-the-Loop | 81.8% (+5.0%) | 62.5% (+40.8%) | 78.8% (+17.6%) | 61.9% (+38.6%) |
| Qwen3-8B | Baseline | 82.1% | 24.8% | 61.5% | 25.6% |
|  | Planner-in-the-Loop | 82.7% (+0.6%) | 78.9% (+54.1%) | 80.8% (+19.3%) | 79.7% (+54.1%) |
| GPT-OSS-20B | Baseline | 69.9% | 37.5% | 39.9% | 38.3% |
|  | Planner-in-the-Loop | 79.0% (+9.1%) | 37.6% (+0.1%) | 31.5% (−8.4%) | 38.4% (+0.1%) |
| DeepSeek-R1-7B | Baseline | 84.6% | 32.4% | 34.1% | 33.7% |
|  | Planner-in-the-Loop | 90.2% (+5.6%) | 58.3% (+25.9%) | 57.0% (+22.9%) | 58.1% (+24.4%) |
| DeepSeek-Coder-V2-16B | Baseline | 32.2% | 5.3% | 13.1% | 6.1% |
|  | Planner-in-the-Loop | 38.5% (+6.3%) | 32.0% (+26.7%) | 32.8% (+19.7%) | 32.8% (+26.7%) |

Across model families, planner-in-the-loop feedback yields consistent and substantial improvements in **planner success (PSR)** and **plan-level agreement (CR)**, while syntax validity improves more modestly. This pattern indicates that the dominant failure mode of baseline models is not formatting or grammar, but missing constraint closure and reachability support. Planner-grounded diagnostics effectively expose such defects and guide localized repairs, leading to robust gains under fixed symbolic semantics.

---

## 2. NL-PDDL-Bench Dataset

**NL-PDDL-Bench** is a large-scale, multi-domain benchmark designed to support reproducible evaluation and optimization of natural-language-to-PDDL specification generation. Unlike benchmarks that rely on surface-level matching or manual rewriting, NL-PDDL-Bench enforces **planner-verified executability** as a first-class criterion. Each instance pairs a natural-language task description with a PDDL problem specification that is validated and solved under a unified symbolic toolchain.

The benchmark is constructed from classical IPC domains and their problem generators. We control task difficulty using **object count as a unified scaling surrogate**, stratifying instances into four levels (L1–L4). For each symbolic problem, we generate an aligned natural-language description via structure-preserving rewriting, ensuring traceability between textual constraints and symbolic structure. All instances are passed through a validator and a fixed Fast Downward configuration; only planner-solvable instances are included in the executable subset, while failures are retained with diagnostic logs for analysis and feedback construction.

### Dataset Distribution and Planning Statistics

| Level | Objects | Solvable pairs | Plan length (median [Q1, Q3]) |
|------:|:-------:|---------------:|------------------------------:|
| L1 | 1–10  | 154,219 | 15.0 [12.8, 17.5] |
| L2 | 11–20 | 112,003 | 39.0 [21.5, 91.5] |
| L3 | 21–30 | 93,909  | 56.0 [19.0, 144.0] |
| L4 | 31–40 | 96,918  | 86.5 [30.2, 208.5] |

Starting from approximately **1.7M aligned NL–PDDL pairs**, NL-PDDL-Bench yields about **460K planner-solvable executable instances** spanning **13 domains**. As object count increases, plan lengths grow rapidly and exhibit larger variance, reflecting tighter constraint coupling and longer planning horizons. This design enables controlled studies of robustness under scaling, cross-domain generalization, and planner-grounded feedback.

---

**Code and data links will be released/updated here.**  
For full methodological details and analyses, please refer to the accompanying paper.
