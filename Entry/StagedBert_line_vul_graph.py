# this is Stagedbert_line_vul_graph.py
from __future__ import absolute_import, division, print_function

# ===== 标准库 =====
import os
import sys
import math
import random
import pickle
import logging
import multiprocessing
from datetime import datetime
from collections import Counter

# ===== 第三方库 =====
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import argparse

from tqdm import tqdm
from transformers import (
    get_linear_schedule_with_warmup,
    AutoTokenizer,
    AutoModel,
)

from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import scatter, to_dense_batch
from torch_geometric.utils import softmax as pyg_softmax


from Entry.util import build_graphs_from_csv
from Models.StagedModel_line_vul_graph import GraphDualBranch

# ===== logger =====
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings("ignore", message="An issue occurred while importing 'torch-spline-conv'")
warnings.filterwarnings("ignore", message="An issue occurred while importing 'torch-sparse'")

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from sklearn.metrics import precision_recall_curve


def focal_loss_with_beta(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beta: float,
    reduction="mean",
):
    """
    logits: [N, 2]
    targets: [N]
    beta: focusing 参数（这里相当于 focal 的 gamma）
    """
    ce = F.cross_entropy(logits, targets, reduction="none")  # [N]
    pt = torch.exp(-ce)
    loss = ((1 - pt) ** beta) * ce

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss

@torch.no_grad()
def search_best_line_threshold_on_val(
    args,
    model,
    loader,
    metric="iou",
    t_min=0.0,
    t_max=1.0,
    num_steps=101,
):
    """
    在 val 上搜索行级阈值 t_line。
    默认：最大化 IoU（只在 y_func==1 的函数上统计，且只统计有效行）。
    返回：best_t_line, meta
    """
    device = args.device
    model.eval()

    thresholds = np.linspace(t_min, t_max, num_steps, dtype=np.float32)

    iou_sum = np.zeros_like(thresholds, dtype=np.float64)
    iou_cnt = np.zeros_like(thresholds, dtype=np.int64)

    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits_func, logits_line = model(batch)

        batch_index = batch.batch.detach().cpu().numpy()                         # [N_nodes]
        y_func_batch = batch.y_func.detach().cpu().numpy().astype(int)           # [B]
        valid_node_mask = batch.valid_node_mask.view(-1).detach().cpu().numpy().astype(bool)  # [N_nodes]

        line_prob = torch.softmax(logits_line, dim=-1)[:, 1].detach().cpu().numpy()           # [N_nodes]
        line_labels_np = batch.y_line.view(-1).detach().cpu().numpy().astype(int)             # [N_nodes]

        num_graphs = y_func_batch.shape[0]
        for g in range(num_graphs):
            if int(y_func_batch[g]) != 1:
                continue

            # 只保留该函数的有效行
            mask = (batch_index == g) & valid_node_mask
            if not np.any(mask):
                continue

            score_g = line_prob[mask]        # [n_g]
            true_g  = line_labels_np[mask]   # [n_g]

            # 再保险：只保留有效标签（理论上 valid_node_mask 已经够了，但这里更稳）
            keep = (true_g >= 0)
            score_g = score_g[keep]
            true_g = true_g[keep]

            if len(score_g) == 0:
                continue

            pred_mat = (score_g[None, :] > thresholds[:, None]).astype(np.int32)   # [T, n_g]
            true_mat = (true_g[None, :] == 1).astype(np.int32)                      # [T, n_g]

            inter = (pred_mat & true_mat).sum(axis=1)                               # [T]
            union = ((pred_mat == 1) | (true_mat == 1)).sum(axis=1)                 # [T]

            # union == 0 视为 IoU=1
            iou = np.where(union > 0, inter / (union + 1e-12), 1.0)

            iou_sum += iou
            iou_cnt += 1

    avg_iou = np.where(iou_cnt > 0, iou_sum / iou_cnt, 0.0)

    best_idx = int(np.argmax(avg_iou))
    best_t = float(thresholds[best_idx])
    best_score = float(avg_iou[best_idx])

    meta = {
        "metric": metric,
        "best_iou": best_score,
        "num_funcs_used": int(iou_cnt[0]) if len(iou_cnt) > 0 else 0,
        "search_grid": int(num_steps),
        "t_range": [float(t_min), float(t_max)],
    }
    return best_t, meta


@torch.no_grad()
def search_best_func_threshold_on_val(args, model, loader, metric="f1"):
    """
    在 val 上搜索函数级阈值 t_func。
    默认：最大化 F1（更适合类别不平衡）。
    返回：best_t, meta
    """
    device = args.device
    model.eval()

    all_probs = []
    all_labels = []

    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits_func, _ = model(batch)
        prob_pos = torch.softmax(logits_func, dim=-1)[:, 1].detach().cpu().numpy()  # [B]
        labels = batch.y_func.detach().cpu().numpy().astype(int)                   # [B]
        all_probs.append(prob_pos)
        all_labels.append(labels)

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    # PR curve 上搜索 best F1
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # 注意：precision/recall 比 thresholds 多一个点，对齐时取[:-1]
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)

    if len(thresholds) == 0:
        # 极端情况：全同类等
        best_t = 0.5
        best_f1 = 0.0
    else:
        best_idx = int(np.argmax(f1))
        best_t = float(thresholds[best_idx])
        best_f1 = float(f1[best_idx])

    meta = {
        "metric": metric,
        "best_f1": float(best_f1),
        "num_samples": int(len(labels)),
        "pos_ratio": float(labels.mean()) if len(labels) > 0 else 0.0,
    }
    return best_t, meta


@torch.no_grad()
def evaluate_on_test(args, model, loader, split_name="test", func_threshold=0.5, line_threshold=0.1):
    """
    专用于 test：
    - 函数级：用 func_threshold 对正类概率做阈值判定
    - 行级：只在 y_func==1 的函数上统计，且只统计有效行
    """
    device = args.device
    model.eval()

    all_func_probs = []
    all_func_labels = []

    IoUs = 0.0
    IoUs_num = 0

    top5_percent_hits = 0
    top10_percent_hits = 0

    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    top10_hits = 0

    mar_sum = 0.0
    mfr_sum = 0.0
    ifa_sum = 0.0
    rank_func_cnt = 0

    num_vul_funcs_for_acc = 0
    num_vul_tp_for_percent = 0

    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits_func, logits_line = model(batch)

        # ===== 函数级 =====
        func_prob_batch = torch.softmax(logits_func, dim=-1)[:, 1].detach().cpu().numpy()   # [B]
        func_label_batch = batch.y_func.detach().cpu().numpy().astype(int)                   # [B]

        all_func_probs.append(func_prob_batch)
        all_func_labels.append(func_label_batch)

        # ===== 行级 =====
        batch_index = batch.batch.detach().cpu().numpy()                                     # [N_nodes]
        y_func_batch = func_label_batch                                                      # [B]
        valid_node_mask = batch.valid_node_mask.view(-1).detach().cpu().numpy().astype(bool)

        line_prob = torch.softmax(logits_line, dim=-1)[:, 1].detach().cpu().numpy()         # [N_nodes]
        line_labels_np = batch.y_line.view(-1).detach().cpu().numpy().astype(int)           # [N_nodes]

        num_graphs = y_func_batch.shape[0]
        for g in range(num_graphs):
            if int(y_func_batch[g]) != 1:
                continue

            # 只看有效行
            mask = (batch_index == g) & valid_node_mask
            if not np.any(mask):
                continue

            score_g = line_prob[mask]
            true_g = line_labels_np[mask]

            # 再过滤一次有效标签
            keep = (true_g >= 0)
            score_g = score_g[keep]
            true_g = true_g[keep]

            if len(score_g) == 0:
                continue

            # ===== IoU =====
            pred_g = (score_g > line_threshold).astype(int)

            union = np.logical_or(pred_g == 1, true_g == 1).sum()
            inter = np.logical_and(pred_g == 1, true_g == 1).sum()

            if union > 0:
                IoUs += inter / union
            else:
                IoUs += 1.0
            IoUs_num += 1

            num_vul_funcs_for_acc += 1

            # ===== 排序指标 =====
            mfr_one, mar_one, ifa_one, has_pos = compute_rank_metrics_from_sorted_scores(score_g, true_g)
            if has_pos:
                mfr_sum += mfr_one
                mar_sum += mar_one
                ifa_sum += ifa_one
                rank_func_cnt += 1

            order0 = np.argsort(score_g)[::-1]
            n_lines = len(order0)

            # percent top-k
            k5_percent = max(1, math.ceil(0.05 * n_lines))
            top5p_idx = order0[:k5_percent]

            k10_percent = max(1, math.ceil(0.10 * n_lines))
            top10p_idx = order0[:k10_percent]

            num_vul_tp_for_percent += 1
            if np.any(true_g[top5p_idx] == 1):
                top5_percent_hits += 1
            if np.any(true_g[top10p_idx] == 1):
                top10_percent_hits += 1

            # abs top-k
            k1 = min(1, n_lines)
            k3 = min(3, n_lines)
            k5 = min(5, n_lines)
            k10 = min(10, n_lines)

            if np.any(true_g[order0[:k1]] == 1):
                top1_hits += 1
            if np.any(true_g[order0[:k3]] == 1):
                top3_hits += 1
            if np.any(true_g[order0[:k5]] == 1):
                top5_hits += 1
            if np.any(true_g[order0[:k10]] == 1):
                top10_hits += 1

    # ===== 函数级整体指标 =====
    func_probs = np.concatenate(all_func_probs, axis=0)
    func_labels = np.concatenate(all_func_labels, axis=0).astype(int)
    func_preds = (func_probs >= func_threshold).astype(int)

    eval_acc = accuracy_score(func_labels, func_preds)
    eval_rec = recall_score(func_labels, func_preds, zero_division=0)
    eval_pre = precision_score(func_labels, func_preds, zero_division=0)
    eval_f1 = f1_score(func_labels, func_preds, zero_division=0)

    # ===== 行级整体指标 =====
    eval_IoU = IoUs / IoUs_num if IoUs_num > 0 else 0.0

    if rank_func_cnt > 0:
        eval_MFR = mfr_sum / rank_func_cnt
        eval_MAR = mar_sum / rank_func_cnt
        eval_IFA = ifa_sum / rank_func_cnt
    else:
        eval_MFR = 0.0
        eval_MAR = 0.0
        eval_IFA = 0.0

    if num_vul_tp_for_percent > 0:
        eval_top_5_percent_acc = top5_percent_hits / num_vul_tp_for_percent
        eval_top_10_percent_acc = top10_percent_hits / num_vul_tp_for_percent
    else:
        eval_top_5_percent_acc = 0.0
        eval_top_10_percent_acc = 0.0

    if num_vul_funcs_for_acc > 0:
        eval_top_1_acc = top1_hits / num_vul_funcs_for_acc
        eval_top_3_acc = top3_hits / num_vul_funcs_for_acc
        eval_top_5_acc = top5_hits / num_vul_funcs_for_acc
        eval_top_10_acc = top10_hits / num_vul_funcs_for_acc
    else:
        eval_top_1_acc = 0.0
        eval_top_3_acc = 0.0
        eval_top_5_acc = 0.0
        eval_top_10_acc = 0.0

    result = {
        "eval_accuracy": float(eval_acc),
        "eval_recall": float(eval_rec),
        "eval_precision": float(eval_pre),
        "eval_f1": float(eval_f1),
        "eval_IoU": float(eval_IoU),
        "eval_MAR": float(eval_MAR),
        "eval_MFR": float(eval_MFR),
        "eval_IFA": float(eval_IFA),
        "top_5%_accuracy": float(eval_top_5_percent_acc),
        "top_10%_accuracy": float(eval_top_10_percent_acc),
        "top_1_accuracy": float(eval_top_1_acc),
        "top_3_accuracy": float(eval_top_3_acc),
        "top_5_accuracy": float(eval_top_5_acc),
        "top_10_accuracy": float(eval_top_10_acc),
    }

    logger.info(f"[{split_name}] func_threshold={func_threshold:.4f}, line_threshold={line_threshold:.4f}")
    logger.info("    Accuracy          = %.4f", result["eval_accuracy"])
    logger.info("    Precision         = %.4f", result["eval_precision"])
    logger.info("    Recall            = %.4f", result["eval_recall"])
    logger.info("    F1                = %.4f", result["eval_f1"])
    logger.info("   ***************************")
    logger.info("    IoU               = %.4f", result["eval_IoU"])
    logger.info("    MAR               = %.4f", result["eval_MAR"])
    logger.info("    MFR               = %.4f", result["eval_MFR"])
    logger.info("    IFA               = %.4f", result["eval_IFA"])
    logger.info("    Top_5%%_accuracy   = %.4f", result["top_5%_accuracy"])
    logger.info("    Top_10%%_accuracy  = %.4f", result["top_10%_accuracy"])
    logger.info("    Top_1_accuracy    = %.4f", result["top_1_accuracy"])
    logger.info("    Top_3_accuracy    = %.4f", result["top_3_accuracy"])
    logger.info("    Top_5_accuracy    = %.4f", result["top_5_accuracy"])
    logger.info("    Top_10_accuracy   = %.4f", result["top_10_accuracy"])

    return result


def set_seed(args):
    seed = int(args.seed)

    # —— Python / Numpy / PyTorch 层面 ——
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # —— cuDNN 确定性设置 ——
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # —— cuBLAS 是必须的，否则触发 GCNConv/Linear 报错 ——
    # 必须在 import torch 前设也可以，这里也可以设置（在 torch.use_deterministic_algorithms 前）
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

    # —— 强制 PyTorch 报告非确定性算子（可 debug） ——
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass



def seed_worker(worker_id):
    # PyTorch 会把 initial_seed() 传进来（不同 worker 不同）
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# def focal_loss_with_beta(
#     logits: torch.Tensor,
#     targets: torch.Tensor,
#     beta: float,
#     reduction="mean",
# ):
#     """
#     logits: [N,2]
#     targets: [N]
#     beta: focusing 参数（越大越关注 hard positive）
#     """
#     ce = F.cross_entropy(logits, targets, reduction="none")  # [N]
#     pt = torch.exp(-ce)

#     # focal: (1-pt)^beta * CE
#     loss = ((1 - pt) ** beta) * ce

#     if reduction == "mean":
#         return loss.mean()
#     elif reduction == "sum":
#         return loss.sum()
#     return loss

def build_experiment_c_masks(
    batch,
    logits_line_view1,
    logits_line_view2,
    positive_top_k=1,
    negative_supervision="all",
):
    """
    Experiment C pseudo supervision:
    - positive bags: supervise the highest-scoring valid Top-k lines as positive;
    - negative bags: supervise every valid line as negative.

    The positive pseudo line is selected from the mean prediction of two
    stochastic views, making it less sensitive to one dropout realization.
    """
    batch_index = batch.batch
    y_func = batch.y_func.long()
    valid_node_mask = batch.valid_node_mask.view(-1).bool()

    prob_view1 = torch.softmax(logits_line_view1.detach(), dim=-1)[:, 1]
    prob_view2 = torch.softmax(logits_line_view2.detach(), dim=-1)[:, 1]
    mean_prob = 0.5 * (prob_view1 + prob_view2)

    node_labels = y_func[batch_index]
    positive_top_k = max(1, int(positive_top_k))
    score_dense, dense_mask = to_dense_batch(
        mean_prob, batch_index, fill_value=float("-inf")
    )
    valid_dense, _ = to_dense_batch(
        valid_node_mask, batch_index, fill_value=False
    )
    score_dense = score_dense.masked_fill(~valid_dense, float("-inf"))
    k = min(positive_top_k, score_dense.size(1))
    topk_idx = torch.topk(score_dense, k=k, dim=1).indices
    selected_dense = torch.zeros_like(valid_dense)
    selected_dense.scatter_(1, topk_idx, True)
    selected_dense &= valid_dense
    positive_mask = selected_dense[dense_mask] & (node_labels == 1)
    if negative_supervision == "topk":
        negative_mask = selected_dense[dense_mask] & (node_labels == 0)
    elif negative_supervision == "all":
        negative_mask = valid_node_mask & (node_labels == 0)
    else:
        raise ValueError(
            f"Unsupported negative_supervision={negative_supervision}"
        )

    return positive_mask, negative_mask


def compute_experiment_c_consistency(
    args,
    logits_func_view1,
    logits_line_view1,
    logits_func_view2,
    logits_line_view2,
    batch,
):
    logits_func_view2 = logits_func_view2.detach()
    logits_line_view2 = logits_line_view2.detach()
    valid_node_mask = batch.valid_node_mask.view(-1).bool()
    zero = logits_line_view1.sum() * 0.0

    line_prob_view1 = torch.softmax(logits_line_view1, dim=-1)[:, 1]
    line_prob_view2 = torch.softmax(logits_line_view2, dim=-1)[:, 1]
    valid_float = valid_node_mask.to(line_prob_view1.dtype)
    loss_line_consistency = (
        (line_prob_view1 - line_prob_view2).square() * valid_float
    ).sum() / valid_float.sum().clamp_min(1.0)

    func_prob_view1 = torch.softmax(logits_func_view1, dim=-1)[:, 1]
    func_prob_view2 = torch.softmax(logits_func_view2, dim=-1)[:, 1]
    loss_func_consistency = F.mse_loss(func_prob_view1, func_prob_view2)

    # Preserve the within-function ranking under stochastic perturbations.
    # View 2 is a no-grad stochastic teacher during training.
    temperature = max(float(args.consistency_temperature), 1e-6)
    rank_mask = valid_node_mask & (batch.y_func[batch.batch] == 1)
    rank_batch = batch.batch[rank_mask]
    if rank_batch.numel() > 0:
        student_score = logits_line_view1[rank_mask, 1] / temperature
        teacher_score = logits_line_view2[rank_mask, 1] / temperature
        student_prob = pyg_softmax(
            student_score, rank_batch, num_nodes=batch.y_func.size(0)
        )
        teacher_prob = pyg_softmax(
            teacher_score, rank_batch, num_nodes=batch.y_func.size(0)
        )
        node_kl = teacher_prob * (
            teacher_prob.clamp_min(1e-8).log()
            - student_prob.clamp_min(1e-8).log()
        )
        graph_kl = scatter(
            node_kl,
            rank_batch,
            dim=0,
            dim_size=batch.y_func.size(0),
            reduce="sum",
        )
        graph_count = scatter(
            torch.ones_like(node_kl),
            rank_batch,
            dim=0,
            dim_size=batch.y_func.size(0),
            reduce="sum",
        )
        eligible_float = (graph_count > 1).to(graph_kl.dtype)
        loss_rank_consistency = (
            graph_kl * eligible_float
        ).sum() / eligible_float.sum().clamp_min(1.0)
    else:
        loss_rank_consistency = zero
    return (
        loss_line_consistency
        + loss_func_consistency
        + float(args.rank_consistency_weight) * loss_rank_consistency
    )


def compute_loss_experiment_c(
    args,
    logits_func_view1,
    logits_line_view1,
    logits_func_view2,
    logits_line_view2,
    batch,
):
    """
    Experiment C:
    - positive bag Top-1 pseudo positive;
    - all valid lines in negative bags are supervised as negative;
    - max-pooled function supervision;
    - consistency between two stochastic model views.
    """
    positive_mask, negative_mask = build_experiment_c_masks(
        batch,
        logits_line_view1,
        logits_line_view2,
        positive_top_k=getattr(args, "active_positive_top_k", 1),
        negative_supervision=args.negative_supervision,
    )
    zero = logits_line_view1.sum() * 0.0

    line_log_prob = F.log_softmax(logits_line_view1, dim=-1)
    positive_float = positive_mask.to(line_log_prob.dtype)
    negative_float = negative_mask.to(line_log_prob.dtype)
    loss_positive = -(
        line_log_prob[:, 1] * positive_float
    ).sum() / positive_float.sum().clamp_min(1.0)
    loss_negative = -(
        line_log_prob[:, 0] * negative_float
    ).sum() / negative_float.sum().clamp_min(1.0)

    if args.line_supervision_loss == "joint":
        selected_count = (
            positive_float.sum()
            + float(args.negative_line_loss_weight) * negative_float.sum()
        ).clamp_min(1.0)
        loss_line = -(
            (line_log_prob[:, 1] * positive_float).sum()
            + float(args.negative_line_loss_weight)
            * (line_log_prob[:, 0] * negative_float).sum()
        ) / selected_count
    elif args.line_supervision_loss == "balanced":
        loss_line = (
            loss_positive
            + float(args.negative_line_loss_weight) * loss_negative
        )
    else:
        raise ValueError(
            f"Unsupported line_supervision_loss={args.line_supervision_loss}"
        )

    y_func = batch.y_func.long()
    loss_func = focal_loss_with_beta(
        logits_func_view1, y_func, beta=float(args.focal_beta)
    )
    loss_consistency = compute_experiment_c_consistency(
        args,
        logits_func_view1,
        logits_line_view1,
        logits_func_view2,
        logits_line_view2,
        batch,
    )

    loss = (
        loss_line
        + float(args.func_loss_weight) * loss_func
        + float(getattr(args, "active_consistency_weight", args.consistency_weight))
        * loss_consistency
    )
    return (
        loss,
        loss_func.detach(),
        loss_line.detach(),
        loss_consistency.detach(),
    )


from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
)



def compute_rank_metrics_from_sorted_scores(score_g, true_g):
    """
    score_g: [n_lines]，每行漏洞分数，越大越可疑
    true_g:  [n_lines]，0/1，真实漏洞行标签

    返回：
        mfr_one: 该函数的 First vulnerable line rank（1-based）
        mar_one: 该函数所有真实漏洞行 rank 的平均值（1-based）
        ifa_one: 初始误报数 = mfr_one - 1
        has_pos: 是否存在真实漏洞行
    """
    pos_idx = np.where(true_g == 1)[0]
    if len(pos_idx) == 0:
        return None, None, None, False

    order0 = np.argsort(score_g)[::-1]  # 0-based, descending

    # 行下标 -> 排名（1-based）
    rank_map = np.empty(len(order0), dtype=np.int64)
    rank_map[order0] = np.arange(1, len(order0) + 1)

    pos_ranks = rank_map[pos_idx]   # 所有真实漏洞行的排名（1-based）

    mfr_one = float(np.min(pos_ranks))
    mar_one = float(np.mean(pos_ranks))
    ifa_one = float(mfr_one - 1.0)

    return mfr_one, mar_one, ifa_one, True

@torch.no_grad()
def evaluate(args, model, loader, split_name="eval", best_threshold=0.5, func_threshold=None):
    """
    函数级（所有样本）:
        - eval_accuracy
        - eval_precision
        - eval_recall
        - eval_f1
        - best_func_threshold

    行级（仅 vulnerable 函数 y_func=1）:
        - eval_IoU
        - eval_MAR
        - eval_MFR
        - eval_IFA
        - Top-5%_accuracy
        - Top-10%_accuracy
        - Top-1_accuracy
        - Top-3_accuracy
        - Top-5_accuracy
        - Top-10_accuracy

    注意：
    1. 行级指标只在“有效行”上统计；
    2. 函数级 F1 不再用 argmax，而是用当前 loader 上搜索得到的最佳阈值；
    3. 若传入 func_threshold，则直接用该阈值，不再搜索。
    """
    device = args.device
    model.eval()

    # 1. 函数级
    all_func_probs = []
    all_func_labels = []

    # 2. 行级
    IoUs = 0.0
    IoUs_num = 0

    top5_percent_hits = 0
    top10_percent_hits = 0

    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    top10_hits = 0

    mar_sum = 0.0
    mfr_sum = 0.0
    ifa_sum = 0.0
    rank_func_cnt = 0

    num_vul_funcs_for_acc = 0
    num_vul_tp_for_percent = 0

    for batch in loader:
        batch = batch.to(device, non_blocking=True)

        logits_func, logits_line = model(batch)

        # ------ 函数级累积：存正类概率 ------
        func_prob = torch.softmax(logits_func, dim=-1)[:, 1]   # [B]
        all_func_probs.append(func_prob.cpu())
        all_func_labels.append(batch.y_func.cpu())

        # ------ 行级处理 ------
        batch_index = batch.batch.cpu().numpy()
        y_func_batch = batch.y_func.cpu().numpy()

        line_prob = torch.softmax(logits_line, dim=-1)[:, 1]
        line_prob_np = line_prob.cpu().numpy()

        line_labels_np = batch.y_line.view(-1).cpu().numpy().astype(int)
        valid_node_mask = batch.valid_node_mask.view(-1).cpu().numpy().astype(bool)

        num_graphs = y_func_batch.shape[0]

        for g in range(num_graphs):
            if int(y_func_batch[g]) != 1:
                continue

            # 只取该函数的有效行
            mask = (batch_index == g) & valid_node_mask
            if not np.any(mask):
                continue

            prob_g = line_prob_np[mask]
            true_g = line_labels_np[mask]

            # 再过滤一次有效标签
            keep = (true_g >= 0)
            prob_g = prob_g[keep]
            true_g = true_g[keep]

            if len(prob_g) == 0:
                continue

            # ===== IoU =====
            pred_g = (prob_g > best_threshold).astype(int)

            union = np.logical_or(pred_g == 1, true_g == 1).sum()
            inter = np.logical_and(pred_g == 1, true_g == 1).sum()

            if union > 0:
                IoUs += inter / union
            else:
                IoUs += 1.0
            IoUs_num += 1

            num_vul_funcs_for_acc += 1

            # ===== 排序指标 =====
            mfr_one, mar_one, ifa_one, has_pos = compute_rank_metrics_from_sorted_scores(prob_g, true_g)
            if has_pos:
                mfr_sum += mfr_one
                mar_sum += mar_one
                ifa_sum += ifa_one
                rank_func_cnt += 1

            order0 = np.argsort(prob_g)[::-1]
            n_lines = len(order0)

            # 百分比版 top-k
            k5_percent = max(1, math.ceil(0.05 * n_lines))
            top5p_idx = order0[:k5_percent]

            k10_percent = max(1, math.ceil(0.10 * n_lines))
            top10p_idx = order0[:k10_percent]

            num_vul_tp_for_percent += 1
            if np.any(true_g[top5p_idx] == 1):
                top5_percent_hits += 1
            if np.any(true_g[top10p_idx] == 1):
                top10_percent_hits += 1

            # 行数版 top-k
            k1 = min(1, n_lines)
            k3 = min(3, n_lines)
            k5 = min(5, n_lines)
            k10 = min(10, n_lines)

            top1_idx = order0[:k1]
            top3_idx = order0[:k3]
            top5_idx = order0[:k5]
            top10_idx = order0[:k10]

            if np.any(true_g[top1_idx] == 1):
                top1_hits += 1
            if np.any(true_g[top3_idx] == 1):
                top3_hits += 1
            if np.any(true_g[top5_idx] == 1):
                top5_hits += 1
            if np.any(true_g[top10_idx] == 1):
                top10_hits += 1

    # ------------------------------------------------
    # 函数级整体指标：使用“搜索得到的最优阈值”
    # ------------------------------------------------
    func_probs = torch.cat(all_func_probs, dim=0).numpy()          # [N]
    func_labels = torch.cat(all_func_labels, dim=0).numpy().astype(int)

    # 如果没传入函数级阈值，则在当前 loader 上搜索 best threshold
    if func_threshold is None:
        precision, recall, thresholds = precision_recall_curve(func_labels, func_probs)
        f1_list = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)

        if len(thresholds) == 0:
            func_threshold = 0.5
        else:
            best_idx = int(np.argmax(f1_list))
            func_threshold = float(thresholds[best_idx])
    else:
        func_threshold = float(func_threshold)

    func_preds = (func_probs >= func_threshold).astype(int)

    eval_acc = accuracy_score(func_labels, func_preds)
    eval_rec = recall_score(func_labels, func_preds, zero_division=0)
    eval_pre = precision_score(func_labels, func_preds, zero_division=0)
    eval_f1 = f1_score(func_labels, func_preds, zero_division=0)

    # ------------------------------------------------
    # 行级整体指标
    # ------------------------------------------------
    eval_IoU = IoUs / IoUs_num if IoUs_num > 0 else 0.0

    if rank_func_cnt > 0:
        eval_MFR = mfr_sum / rank_func_cnt
        eval_MAR = mar_sum / rank_func_cnt
        eval_IFA = ifa_sum / rank_func_cnt
    else:
        eval_MFR = 0.0
        eval_MAR = 0.0
        eval_IFA = 0.0

    if num_vul_tp_for_percent > 0:
        eval_top_5_percent_acc = top5_percent_hits / num_vul_tp_for_percent
        eval_top_10_percent_acc = top10_percent_hits / num_vul_tp_for_percent
    else:
        eval_top_5_percent_acc = 0.0
        eval_top_10_percent_acc = 0.0

    if num_vul_funcs_for_acc > 0:
        eval_top_1_acc = top1_hits / num_vul_funcs_for_acc
        eval_top_3_acc = top3_hits / num_vul_funcs_for_acc
        eval_top_5_acc = top5_hits / num_vul_funcs_for_acc
        eval_top_10_acc = top10_hits / num_vul_funcs_for_acc
    else:
        eval_top_1_acc = 0.0
        eval_top_3_acc = 0.0
        eval_top_5_acc = 0.0
        eval_top_10_acc = 0.0

    result = {
        "eval_accuracy": float(eval_acc),
        "eval_recall": float(eval_rec),
        "eval_precision": float(eval_pre),
        "eval_f1": float(eval_f1),
        "best_func_threshold": float(func_threshold),

        "eval_IoU": float(eval_IoU),
        "eval_MAR": float(eval_MAR),
        "eval_MFR": float(eval_MFR),
        "eval_IFA": float(eval_IFA),

        "top_5%_accuracy": float(eval_top_5_percent_acc),
        "top_10%_accuracy": float(eval_top_10_percent_acc),

        "top_1_accuracy": float(eval_top_1_acc),
        "top_3_accuracy": float(eval_top_3_acc),
        "top_5_accuracy": float(eval_top_5_acc),
        "top_10_accuracy": float(eval_top_10_acc),
    }

    logger.info("    Accuracy            = %.4f", result["eval_accuracy"])
    logger.info("    Precision           = %.4f", result["eval_precision"])
    logger.info("    Recall              = %.4f", result["eval_recall"])
    logger.info("    F1                  = %.4f", result["eval_f1"])
    logger.info("    IoU                 = %.4f", result["eval_IoU"])
    logger.info("    MAR                 = %.4f", result["eval_MAR"])
    logger.info("    MFR                 = %.4f", result["eval_MFR"])
    logger.info("    IFA                 = %.4f", result["eval_IFA"])
    logger.info("    Top_5%%_accuracy     = %.4f", result["top_5%_accuracy"])
    logger.info("    Top_10%%_accuracy    = %.4f", result["top_10%_accuracy"])
    logger.info("    Top_1_accuracy      = %.4f", result["top_1_accuracy"])
    logger.info("    Top_3_accuracy      = %.4f", result["top_3_accuracy"])
    logger.info("    Top_5_accuracy      = %.4f", result["top_5_accuracy"])
    logger.info("    Top_10_accuracy     = %.4f", result["top_10_accuracy"])

    return result


def calculate_top_k_recall(labels_top_k, sort_ids, top_k):
    top_k_recall = 0
    for idx, x in enumerate(labels_top_k):
        for row in x:
            k = max(1, math.ceil(top_k * len(sort_ids[idx])))
            if row in sort_ids[idx][:k]:
                top_k_recall += 1
                break
    return top_k_recall / len(labels_top_k)

def main():

    parser = argparse.ArgumentParser()
    # parameters（全部保留）
    parser.add_argument("--train_data_file", default="./Dataset/Big-vul/train.csv", type=str,           
                        required=False,
                        help="The input training data file (a csv file).")
    parser.add_argument("--eval_data_file", default="./Dataset/Big-vul/val.csv", type=str,
                        help="Validation data file (a csv file).")
    parser.add_argument("--test_data_file", default="./Dataset/Big-vul/test.csv", type=str,
                        help="Test data file (a csv file).")
    parser.add_argument("--output_dir", default="./graph_model/", type=str, required=False,
                        help="The output directory where the model predictions and checkpoints will be written.")
    # parser.add_argument("--pretrained_model",type=str,default="microsoft/graphcodebert-base")
    # parser.add_argument("--pretrained_model",type=str,default="microsoft/unixcoder-base")
    parser.add_argument("--pretrained_model",type=str,default="microsoft/unixcoder-base-nine")
    
    parser.add_argument("--hidden_dim", type=int, default=384)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--train_batch_size", type=int, default=192)
    parser.add_argument("--eval_batch_size", type=int, default=192)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_steps", default=786, type=int,
                        help="Linear warmup over warmup_steps.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of update steps to accumulate before performing a backward/update pass.")
    parser.add_argument(
        "--evaluate_during_training",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run evaluation during training at each epoch.",
    )

    parser.add_argument("--block_size", default=512, type=int,
                        help="Optional input sequence length after tokenization.")
    parser.add_argument("--seg_num", type=int, default=1,
                        help="最大段数，每段约 block_size 的 token，总有效长度 ≈ block_size * seg_num")
    
    parser.add_argument(
        "--do_train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to run training.",
    )
    parser.add_argument(
        "--do_test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to run evaluation on the test set.",
    )

    parser.add_argument('--seed', type=int, default=12345,
                        help="random seed for initialization")
    parser.add_argument('--epochs', type=int, default=20,
                        help="training epochs")
    
    parser.add_argument("--early_stop_number", type=int, default=0,
                        help="If >0, stop training when eval_f1 does not improve for N consecutive epochs.")
    parser.add_argument("--num_workers", type=int, default=4,
                    help="DataLoader num_workers.")
    parser.add_argument("--prefetch_factor", type=int, default=2)
    
    parser.add_argument("--use_A1", type=int, default=0,
                        help="Use A1 sequential line edges (1=yes, 0=no).")
    parser.add_argument("--use_A2", type=int, default=0,
                        help="Use A2 token co-occurrence edges (1=yes, 0=no).")
    parser.add_argument("--use_A3", type=int, default=0,
                        help="Use A3 identifier same-name edges (1=yes, 0=no).")
    parser.add_argument("--gpu_id",type=int,default=0,
                        help="GPU id to use. -1 for CPU, 0 for cuda:0, 1 for cuda:1, etc.")
    parser.add_argument("--func_loss_weight", type=float, default=0.2)
    parser.add_argument("--negative_line_loss_weight", type=float, default=0.5)
    parser.add_argument(
        "--negative_supervision",
        choices=["all", "topk"],
        default="topk",
    )
    parser.add_argument(
        "--line_supervision_loss",
        choices=["joint", "balanced"],
        default="joint",
    )
    parser.add_argument("--consistency_weight", type=float, default=0.03)
    parser.add_argument("--rank_consistency_weight", type=float, default=2.0)
    parser.add_argument("--consistency_temperature", type=float, default=0.7)
    parser.add_argument(
        "--fixed_positive_top_k",
        type=int,
        default=6,
        help="If >0, use this positive pseudo-label TopK for every epoch.",
    )
    parser.add_argument("--consistency_start_epoch", type=int, default=1)
    parser.add_argument("--rank_f1_gate", type=float, default=0.82)
    parser.add_argument("--early_rank_stop", type=int, default=0)
    parser.add_argument("--early_rank_check_epoch", type=int, default=5)
    parser.add_argument("--early_rank_min_top1", type=float, default=0.08)
    parser.add_argument("--early_rank_max_ifa", type=float, default=9.5)
    parser.add_argument("--early_rank_min_f1", type=float, default=0.78)
    parser.add_argument(
        "--eval_checkpoint",
        type=str,
        default=None,
        help="Evaluate an existing checkpoint on test without training; thresholds are searched on val.",
    )
    # 注意：这里会在后面被自动计算覆盖
    parser.add_argument("--focal_beta", type=float, default=2.0)

    args = parser.parse_args()
    if args.eval_checkpoint:
        args.do_train = False

    # Setup CUDA, GPU
    if args.gpu_id == -1:
        device = torch.device("cpu")

    elif args.gpu_id == 0:
        device = torch.device("cuda:0")

    elif args.gpu_id == 1:
        device = torch.device("cuda:1")

    elif args.gpu_id == 2:
        device = torch.device("cuda:2")

    elif args.gpu_id == 3:
        device = torch.device("cuda:3")

    else:
        device = torch.device("cpu")

    args.device = device
    args.n_gpu = 1 
    
    # ====== 创建 run timestamp 子目录 ======
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    # ====== log 仍然放在 output_dir 根目录，不进子目录 ======
    log_name = f"log_{timestamp}.txt"
    logging.basicConfig(
        filename=os.path.join(args.output_dir, log_name),
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
    )

    logger.info(f"device: {device}")
    logger.info("Graph-SG-VUL Line-level Training")
    logger.info(f"Args: {args}")
    set_seed(args)
    exp_tag = f"A1{args.use_A1}_A2{args.use_A2}_A3{args.use_A3}"
    logger.info(f"Graph ablation setting: {exp_tag}")

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
    base_model = AutoModel.from_pretrained(args.pretrained_model)
    word_embeddings = base_model.get_input_embeddings().weight.data.cpu().numpy()
    hidden_dim = word_embeddings.shape[1]
    del base_model
    torch.cuda.empty_cache()

    build_num_workers = None
    train_graphs = build_graphs_from_csv(
        args.train_data_file,
        tokenizer,
        word_embeddings,
        max_len=args.block_size,      # 每段的长度（含CLS/SEP）
        seg_num=args.seg_num,         # ★ 新增
        window_size=3,
        same_name_weight=3.0,
        num_workers=build_num_workers,
        use_cache=True,
        use_A1=bool(args.use_A1),
        use_A2=bool(args.use_A2),
        use_A3=bool(args.use_A3),
        weak_train=True,
    ) if args.do_train else []

    eval_graphs = build_graphs_from_csv(
        args.eval_data_file,
        tokenizer,
        word_embeddings,
        max_len=args.block_size,
        seg_num=args.seg_num,         # ★ 新增
        window_size=3,
        same_name_weight=3.0,
        num_workers=build_num_workers,
        use_cache=True,
        use_A1=bool(args.use_A1),
        use_A2=bool(args.use_A2),
        use_A3=bool(args.use_A3),
    ) if (args.do_train and args.evaluate_during_training) or args.eval_checkpoint else []

    test_graphs = build_graphs_from_csv(
        args.test_data_file,
        tokenizer,
        word_embeddings,
        max_len=args.block_size,
        seg_num=args.seg_num,         # ★ 新增
        window_size=3,
        same_name_weight=3.0,
        num_workers=build_num_workers,
        use_cache=True,
        use_A1=bool(args.use_A1),
        use_A2=bool(args.use_A2),
        use_A3=bool(args.use_A3),
    ) if args.do_test else []

    g = torch.Generator()
    g.manual_seed(args.seed)

    loader_worker_kwargs = {}
    if args.num_workers > 0:
        loader_worker_kwargs = {
            "persistent_workers": True,
            "prefetch_factor": args.prefetch_factor,
        }

    train_loader = PyGDataLoader(
        train_graphs,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,   # 可以 > 0 仍可复现
        pin_memory=True,
        worker_init_fn=seed_worker,     # ★ 必需
        generator=g,                    # ★ 控制 shuffle
        **loader_worker_kwargs,
    ) if train_graphs else None

    eval_loader = PyGDataLoader(
        eval_graphs,
        # test_graphs,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
        **loader_worker_kwargs,
    ) if eval_graphs else None

    test_loader = PyGDataLoader(
        test_graphs,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
        **loader_worker_kwargs,
    ) if test_graphs else None

    # ===== 根据训练集函数级正样本比例自动生成 focal_beta =====
    num_pos = sum(int(g.y_func.item() == 1) for g in train_graphs)
    num_total = len(train_graphs)
    pos_ratio = num_pos / max(1, num_total)

    raw_beta = 0.25 / max(pos_ratio, 1e-6)
    args.focal_beta = float(min(4.0, max(1.0, raw_beta)))


    # === 模型输入维度，用图里的 x 自动推 ===
    in_dim = train_graphs[0].x.size(-1) if train_graphs else hidden_dim
    model = GraphDualBranch(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_gcn_layers=args.num_layers,
        dropout=args.dropout,
        use_ggnn=True,
        num_ggnn_steps=2,
        use_seq_branch=True,
        func_pool="noisy_or",
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        eps=args.adam_epsilon
    )
    scheduler = None

    if args.do_train and len(train_loader) > 0:
        # 每个 epoch 的 “更新步数”（考虑梯度累积）
        steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
        args.max_steps = args.epochs * steps_per_epoch

        # 如果没有手动给 warmup_steps，就默认用 10%
        warmup_steps = args.warmup_steps if args.warmup_steps > 0 else int(0.1 * args.max_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=args.max_steps
        )
        logger.info(f"Total training steps: {args.max_steps}, warmup_steps: {warmup_steps}")

    best_f1 = 0.0
    best_ckpt = os.path.join(run_dir, "checkpoint-best-func_f1.pt")
    if args.eval_checkpoint:
        best_ckpt = args.eval_checkpoint

    best_rank_ifa = float("inf")
    best_rank_top1 = -1.0
    best_rank_f1 = -1.0
    best_ckpt_rank = os.path.join(run_dir, "checkpoint-best-ifa-top1-under-f1.pt")

    no_improve_f1_epochs = 0

    fixed_threshold = 0.1

    if args.do_train and train_loader is not None:
        global_step = 0
        epoch_bar = tqdm(range(1, args.epochs + 1), desc="Epochs", position=0)

        for epoch in epoch_bar:

            args.active_positive_top_k = args.fixed_positive_top_k

            args.active_consistency_weight = (
                args.consistency_weight
                if epoch >= args.consistency_start_epoch
                else 0.0
            )

            model.train()
            epoch_loss = torch.zeros((), device=device)
            epoch_loss_func = torch.zeros((), device=device)
            epoch_loss_line = torch.zeros((), device=device)
            epoch_loss_consistency = torch.zeros((), device=device)
            epoch_grad_norm = 0.0
            grad_norm_steps = 0
            tr_nb = 0

            logger.info(
                f"******** Epoch {epoch}/{args.epochs} ******** "
                f"positive_top_k={args.active_positive_top_k}, "
                f"consistency_weight={args.active_consistency_weight:.4f}"
            )

            step_bar = tqdm(
                train_loader,
                total=len(train_loader),
                desc=f"Train Epoch {epoch}",
                position=1,
                leave=False
            )

            for step, batch in enumerate(step_bar):
                batch = batch.to(device, non_blocking=True)
                logits_func_view1, logits_line_view1 = model(batch)
                with torch.no_grad():
                    logits_func_view2, logits_line_view2 = model(batch)

                loss, loss_func, loss_line, loss_consistency = compute_loss_experiment_c(
                    args,
                    logits_func_view1,
                    logits_line_view1,
                    logits_func_view2,
                    logits_line_view2,
                    batch,
                )

                if args.n_gpu > 1:
                    loss = loss.mean()

                loss = loss / args.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % args.gradient_accumulation_steps == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    epoch_grad_norm += float(grad_norm.item())
                    grad_norm_steps += 1
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                epoch_loss += loss.detach()
                epoch_loss_func += loss_func
                epoch_loss_line += loss_line
                epoch_loss_consistency += loss_consistency
                tr_nb += 1

                if (step + 1) % 50 == 0:
                    step_bar.set_postfix(
                        loss=f"{(epoch_loss / max(1, tr_nb)).item():.4f}",
                        cons=f"{loss_consistency.item():.4f}",
                    )

            avg_loss = (epoch_loss / max(1, tr_nb)).item()
            avg_loss_func = (epoch_loss_func / max(1, tr_nb)).item()
            avg_loss_line = (epoch_loss_line / max(1, tr_nb)).item()
            avg_loss_consistency = (
                epoch_loss_consistency / max(1, tr_nb)
            ).item()
            avg_grad_norm = epoch_grad_norm / max(1, grad_norm_steps)
            logger.info(
                f"Epoch {epoch} finished. train_loss={avg_loss:.5f}, "
                f"line_loss={avg_loss_line:.5f}, func_loss={avg_loss_func:.5f}, "
                f"consistency_loss={avg_loss_consistency:.5f}, "
                f"grad_norm_pre_clip={avg_grad_norm:.5f}"
            )

            if args.evaluate_during_training and eval_loader is not None:
                eval_result = evaluate(
                    args,
                    model,
                    eval_loader,
                    split_name="eval",
                    best_threshold=fixed_threshold
                )

                func_f1 = eval_result["eval_f1"]

                # ====== 按“搜索阈值后的 val F1”保存 ======
                if func_f1 > best_f1:
                    best_f1 = func_f1
                    no_improve_f1_epochs = 0
                    torch.save(model.state_dict(), best_ckpt)
                    logger.info(
                        f"New best eval_f1={best_f1:.4f}, "
                        f"best_func_threshold={eval_result['best_func_threshold']:.4f}, "
                        f"saved to {best_ckpt}"
                    )
                else:
                    no_improve_f1_epochs += 1

                # Under the function-level quality gate, minimize IFA first,
                # then maximize Top-1 accuracy, then function F1.
                current_ifa = eval_result["eval_IFA"]
                current_top1 = eval_result["top_1_accuracy"]
                rank_improved = (
                    current_ifa < best_rank_ifa
                    or (
                        current_ifa == best_rank_ifa
                        and current_top1 > best_rank_top1
                    )
                    or (
                        current_ifa == best_rank_ifa
                        and current_top1 == best_rank_top1
                        and func_f1 > best_rank_f1
                    )
                )
                if func_f1 >= args.rank_f1_gate and rank_improved:
                    best_rank_ifa = current_ifa
                    best_rank_top1 = current_top1
                    best_rank_f1 = func_f1
                    torch.save(model.state_dict(), best_ckpt_rank)
                    logger.info(
                        f"New best ranking checkpoint under F1>={args.rank_f1_gate:.2f}: "
                        f"IFA={current_ifa:.4f}, "
                        f"Top1={current_top1:.4f}, "
                        f"F1={func_f1:.4f}, "
                        f"best_func_threshold={eval_result['best_func_threshold']:.4f}, "
                        f"saved to {best_ckpt_rank}"
                    )

                if (
                    args.early_rank_stop
                    and epoch == args.early_rank_check_epoch
                ):
                    failed_criteria = []
                    if current_top1 < args.early_rank_min_top1:
                        failed_criteria.append(
                            f"Top1={current_top1:.4f}<{args.early_rank_min_top1:.4f}"
                        )
                    if current_ifa > args.early_rank_max_ifa:
                        failed_criteria.append(
                            f"IFA={current_ifa:.4f}>{args.early_rank_max_ifa:.4f}"
                        )
                    if func_f1 < args.early_rank_min_f1:
                        failed_criteria.append(
                            f"F1={func_f1:.4f}<{args.early_rank_min_f1:.4f}"
                        )

                    if failed_criteria:
                        logger.info(
                            "Early ranking stop triggered at epoch %d: %s",
                            epoch,
                            ", ".join(failed_criteria),
                        )
                        break
                    logger.info(
                        "Early ranking gate passed at epoch %d: "
                        "Top1=%.4f, IFA=%.4f, F1=%.4f",
                        epoch,
                        current_top1,
                        current_ifa,
                        func_f1,
                    )

                if args.early_stop_number > 0 and no_improve_f1_epochs >= args.early_stop_number:
                    logger.info(
                        f"Early stopping triggered: no improvement in eval_f1 for "
                        f"{args.early_stop_number} consecutive epochs."
                    )
                    break

        if not args.evaluate_during_training:
            torch.save(model.state_dict(), best_ckpt)
            logger.info(f"Training finished without eval, saving final model to {best_ckpt}")

    if args.do_test and test_loader is not None:
        logger.info("======= Testing =======")

        if os.path.exists(best_ckpt):
            model.load_state_dict(torch.load(best_ckpt, map_location=device))
            logger.info(f"Loaded best checkpoint from {best_ckpt}")
        else:
            logger.warning(f"No best checkpoint found at {best_ckpt}, using current model weights.")

        if eval_loader is not None:
            best_t_func, meta_f = search_best_func_threshold_on_val(args, model, eval_loader, metric="f1")
            logger.info(f"Use best_t_func={best_t_func:.4f} for test evaluation. meta={meta_f}")

            best_t_line, meta_l = search_best_line_threshold_on_val(
                args, model, eval_loader,
                metric="iou",
                t_min=0.0, t_max=1.0, num_steps=101
            )
            logger.info(f"Use best_t_line={best_t_line:.4f} for test evaluation. meta={meta_l}")
        else:
            logger.warning("eval_loader is None, fall back to defaults for thresholds.")
            best_t_func = 0.5
            best_t_line = fixed_threshold

        # 3) 用阈值在 test 上 evaluate（F1 最优 ckpt）
        _ = evaluate_on_test(
            args, model, test_loader,
            split_name="test",
            func_threshold=best_t_func,
            line_threshold=best_t_line
        )

        # 4) Evaluate the IFA-first, Top1-second checkpoint.
        if os.path.exists(best_ckpt_rank):
            logger.info("======= Testing (IFA-Top1-under-F1 ckpt) =======")
            model.load_state_dict(torch.load(best_ckpt_rank, map_location=device))
            if eval_loader is not None:
                rank_t_func, rank_meta_f = search_best_func_threshold_on_val(
                    args, model, eval_loader, metric="f1"
                )
                rank_t_line, rank_meta_l = search_best_line_threshold_on_val(
                    args,
                    model,
                    eval_loader,
                    metric="iou",
                    t_min=0.0,
                    t_max=1.0,
                    num_steps=101,
                )
                logger.info(
                    f"Use rank_t_func={rank_t_func:.4f}, "
                    f"rank_t_line={rank_t_line:.4f} for ranking checkpoint. "
                    f"func_meta={rank_meta_f}, line_meta={rank_meta_l}"
                )
            else:
                rank_t_func = best_t_func
                rank_t_line = best_t_line
            _ = evaluate_on_test(
                args, model, test_loader,
                split_name="test_rank",
                func_threshold=rank_t_func,
                line_threshold=rank_t_line
            )
        else:
            logger.warning(f"No ranking checkpoint found at {best_ckpt_rank}, skip test_rank.")

if __name__ == "__main__":
    main()
