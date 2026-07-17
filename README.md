# PLLVul

PLLVul is a graph-based framework for **function-level vulnerability detection** and **line-level vulnerability localization** under weak line supervision. It represents each source-code function as a line graph, combines structural and sequential representations, and jointly predicts whether a function is vulnerable and which lines are most likely to contain the vulnerability.

## Overview

The current implementation provides:

- line-aware tokenization with support for multi-segment functions;
- optional graph edges for sequential adjacency, token co-occurrence, and repeated identifiers;
- a dual-branch architecture that combines residual GCN/GGNN message passing with a BiGRU sequence branch;
- gated fusion of structural and sequential line representations;
- joint function-level detection and line-level localization;
- validation-based threshold selection for function F1 and line IoU;
- ranking-oriented evaluation with Top-k accuracy, MAR, MFR, and IFA;
- saved checkpoints, CWE-level evaluation results, case studies, and error-analysis artifacts.

## Model architecture

For each function, PLLVul constructs a graph in which nodes represent source-code lines. Node features are initialized from a pretrained code model. The main `GraphDualBranch` model then applies:

1. an input projection and normalization layer;
2. a structural branch with residual GCN layers and optional GGNN propagation;
3. a sequential branch based on a bidirectional GRU;
4. gated fusion of the two branches;
5. a line-level classification head;
6. function-level aggregation and classification.

The implementation also supports weakly supervised training, consistency objectives, negative-line supervision, and ranking-aware checkpoint selection.

## Repository structure

```text
PLLVul/
|-- Entry/
|   |-- StagedBert_line_vul_graph.py   # training and evaluation entry point
|   `-- util.py                        # tokenization and graph construction
|-- Models/
|   `-- StagedModel_line_vul_graph.py  # graph and dual-branch models
|-- graph_model/
|   |-- 20260611_132647/               # checkpoints and case studies
|   |-- 20260623_202838/               # checkpoints and analysis outputs
|   `-- log_*.txt                      # training logs
`-- README.md
```

## Requirements

- Python 3.10 or later
- PyTorch
- PyTorch Geometric
- Transformers
- NumPy
- pandas
- SciPy
- scikit-learn
- tqdm

Install the Python dependencies in a virtual environment. Select a PyTorch and PyTorch Geometric build compatible with your CUDA version.

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install torch transformers numpy pandas scipy scikit-learn tqdm
pip install torch-geometric
```

> The exact PyTorch installation command may differ by operating system, CUDA version, and GPU. Refer to the official PyTorch and PyTorch Geometric installation instructions for your environment.

## Dataset format

The default configuration expects the Big-Vul splits at:

```text
Dataset/Big-vul/train.csv
Dataset/Big-vul/val.csv
Dataset/Big-vul/test.csv
```

The dataset is **not included** in this repository. Each CSV file must contain at least the following columns:

| Column | Description |
| --- | --- |
| `processed_func` | Preprocessed source code of a function |
| `target` | Function-level label: `1` for vulnerable and `0` for non-vulnerable |
| `flaw_line_index` | Vulnerable line index or indices used for validation and testing |

During weakly supervised training, line labels from the training split are not directly used. Validation and test splits use `flaw_line_index` for localization evaluation.

## Training

Run commands from the repository root:

```bash
python Entry/StagedBert_line_vul_graph.py \
  --train_data_file Dataset/Big-vul/train.csv \
  --eval_data_file Dataset/Big-vul/val.csv \
  --test_data_file Dataset/Big-vul/test.csv \
  --output_dir graph_model \
  --pretrained_model microsoft/unixcoder-base-nine \
  --gpu_id 0 \
  --epochs 20 \
  --train_batch_size 192 \
  --eval_batch_size 192
```

On Windows PowerShell, use backticks for multiline commands or place the command on one line.

Important options:

| Option | Default | Description |
| --- | ---: | --- |
| `--block_size` | `512` | Token length of each segment, including special tokens |
| `--seg_num` | `1` | Maximum number of segments per function |
| `--hidden_dim` | `384` | Hidden representation size |
| `--num_layers` | `3` | Number of GCN layers |
| `--use_A1` | `0` | Enable sequential line edges |
| `--use_A2` | `0` | Enable token co-occurrence edges |
| `--use_A3` | `0` | Enable same-identifier edges |
| `--gpu_id` | `0` | CUDA device ID; use `-1` for CPU |
| `--early_stop_number` | `0` | Stop after N epochs without function-F1 improvement; `0` disables it |

The pretrained model is downloaded automatically by Hugging Face Transformers on first use.

## Evaluation from a checkpoint

To evaluate an existing checkpoint without retraining:

```bash
python Entry/StagedBert_line_vul_graph.py \
  --eval_checkpoint graph_model/20260623_202838/checkpoint-best-func_f1.pt \
  --eval_data_file Dataset/Big-vul/val.csv \
  --test_data_file Dataset/Big-vul/test.csv \
  --output_dir graph_model \
  --gpu_id 0
```

When `--eval_checkpoint` is provided, training is disabled automatically. Function and line thresholds are selected on the validation split before test evaluation.

## Included results

The repository contains two checkpoints from the `20260623_202838` run. The included test summaries report:

| Checkpoint | Precision | Recall | Function F1 | Line IoU | IFA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best function F1 | 0.9476 | 0.8909 | 0.9184 | 0.2212 | 14.9401 |
| Best ranking checkpoint under the F1 constraint | 0.9485 | 0.7828 | 0.8577 | 0.2212 | 9.3675 |

The first checkpoint prioritizes function-level detection performance, while the second improves inspection effort as measured by IFA under the configured F1 constraint.

Additional artifacts include:

- CWE-level metrics and per-sample predictions in `graph_model/20260623_202838/cwe_detection/`;
- false-negative error analysis in `graph_model/20260623_202838/error_analysis_fn_tokens300/`;
- line-probability CSV files, heatmaps, and selected case studies in `graph_model/20260611_132647/`.

## Evaluation metrics

- **Precision / Recall / F1:** function-level vulnerability-detection metrics.
- **IoU:** overlap between predicted and ground-truth vulnerable lines.
- **Top-k accuracy:** whether a vulnerable line appears among the top-ranked lines.
- **MAR:** mean average rank of vulnerable lines.
- **MFR:** mean first rank of a vulnerable line.
- **IFA:** initial false alarms before the first vulnerable line is found.

## Reproducibility notes

- The default random seed is `12345`.
- Graph objects are cached next to their source CSV files to accelerate later runs.
- Training outputs are written to timestamped subdirectories under `graph_model/`.
- GPU memory requirements depend strongly on batch size, segment count, and hidden dimension. Reduce `--train_batch_size` and `--eval_batch_size` if necessary.

## Citation

If you use this repository in academic work, please cite the corresponding paper once its citation information is available.

## License

No license has been specified yet. All rights are reserved unless a license file is added to the repository.
