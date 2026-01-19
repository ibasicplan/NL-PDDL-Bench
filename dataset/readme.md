# NL-PDDL-Bench Dataset Release

This folder contains the dataset artifacts associated with **NL-PDDL-Bench**. NL-PDDL-Bench is a multi-domain benchmark for **natural language to PDDL** problem generation and planner-grounded evaluation. All instances are validated with a fixed classical planning toolchain (**Fast Downward**). The benchmark supports both **direct generation** (baseline) and **planner-in-the-loop** iterative repair.

We prioritize **reproducibility** and aim to make our artifacts easy to use. The complete NL-PDDL-Bench release includes an executable subset with **~460K planner-verified instances** across **13 domains**. Because the full dataset is very large, we plan to release it publicly via **Hugging Face Datasets** after the review process (upon acceptance).

---

## Release Plan (Full Dataset)

The full planner-verified executable subset will be released on **Hugging Face** after acceptance.

- ~460K executable instances
- 13 planning domains
- dataset metadata and official splits

---

## Currently Available (This Repository)

To enable immediate reproduction of the evaluation pipeline, we provide a lightweight **JSONL test set**.

### Test Set (JSONL)

**File:** `test_dataset.zip`

- Format: JSONL
- Scale: 1,000 instances
- Use case: quick end-to-end evaluation, debugging, and baseline vs PITL runs

---

## Unzip

```bash
unzip test_dataset.zip -d ./test_dataset
