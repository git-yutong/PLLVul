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

## Repository structure

```text
PLLVul/
|-- Entry/
|   |-- StagedBert_line_vul_graph.py   # training and evaluation entry point
|   `-- util.py                        # tokenization and graph construction
|-- Models/
|   `-- StagedModel_line_vul_graph.py  # graph and dual-branch models
|-- graph_model/
|   |-- 20260611_132647/               # checkpoints for line location in 512 token
|   |-- 20260623_202838/               # checkpoints for vul detection in 2k token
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

## Evaluation metrics

- **Precision / Recall / F1:** function-level vulnerability-detection metrics.
- **IoU:** overlap between predicted and ground-truth vulnerable lines.
- **Top-k accuracy:** whether a vulnerable line appears among the top-ranked lines.
- **MAR:** mean average rank of vulnerable lines.
- **MFR:** mean first rank of a vulnerable line.
- **IFA:** initial false alarms before the first vulnerable line is found.


