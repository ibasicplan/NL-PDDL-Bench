
# NL-PDDL-Bench Dataset Release

This folder hosts the **NL-PDDL-Bench** dataset files used in our paper. NL-PDDL-Bench is a multi-domain benchmark for **natural language to PDDL** problem generation and planner-grounded evaluation. All instances are validated using a fixed classical planning toolchain, and the benchmark supports both **direct generation** (baseline) and **planner-in-the-loop** iterative repair.

We place a strong emphasis on **reproducibility** and **artifact completeness**. The full dataset release includes an executable subset containing **~460K planner-verified instances** spanning **13 domains**. Since the full archive is large, we are uploading it in stages.

---

## Release Status

### Full Planner-Verified Executable Subset (Coming Soon)

We will release the complete **460K executable subset** covering all **13 domains** in this repository.

- Size is large and will be uploaded progressively
- Files will appear under this folder once each upload finishes
- The final release will include dataset metadata and domain-level splits

---

## Currently Available Files

To enable immediate reproduction of the evaluation pipeline, we first provide two compact JSONL packages.

### 1) Test Set (JSONL)
**File:** `test_dataset.zip`  
Contains a small test subset for quick end-to-end evaluation and debugging.

- Format: JSONL
- Scale: 1,000 instances
- Intended use: evaluation pipeline sanity check, baseline vs PITL runs

### 2) Training Subset (JSONL)
**File:** `train_dataset.zip`  
Contains a training subset sampled from NL-PDDL-Bench for finetuning experiments.

- Format: JSONL
- Scale: 60,000 instances
- Intended use: supervised finetuning and preference-based training recipes

---

## File Format

Each package uses **JSONL**, where each line corresponds to one instance.  
The fields include the natural language task description along with planning-related annotations needed by our codebase.

The scripts in `NL-PDDL-Bench/` expect these JSONL files as inputs via `--test_jsonl` or `--data_file`.

---

### Unzip

```bash
unzip test_dataset.zip -d ./test_dataset
unzip train_dataset.zip -d ./train_dataset
