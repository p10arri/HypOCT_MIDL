from __future__ import annotations
from typing import Dict, Tuple, List, Union, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from loguru import logger
import numpy as np

from src.utils.hyperbolic_function import HyperbolicSpace
from src.utils.enums import NineClassesLabel, Space 

class Evaluator:
    def __init__(
        self, 
        device: torch.device, 
        space: Space = Space.EUCLIDEAN,
        hyp_c: float = 0.0, 
        k_list: List[int] = [1, 2, 4, 8, 16, 32]
    ):
        self.device = device
        self.space = space
        self.hyp_c = hyp_c
        self.k_list = k_list
        # Automatically get class count from Enum
        self.num_classes = NineClassesLabel.num_classes()

    @torch.no_grad()
    def get_embeddings(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        skip_head: bool = False,
        show_progress: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        all_embs, all_labels = [], []
        loader = tqdm(dataloader) if show_progress else dataloader

        for images, labels in loader:
            # Handle SimSiam multi-view lists by taking the first view for eval
            if isinstance(images, list):
                images = images[0]

            images = images.to(self.device)
            emb = model(images, skip_head=skip_head)

            all_embs.append(emb.cpu())
            all_labels.append(labels.cpu())

        return torch.cat(all_embs, dim=0), torch.cat(all_labels, dim=0)

    def _recall_at_k(self, T: torch.Tensor, Y: torch.Tensor, k: int) -> float:
        """T: targets, Y: top-k predictions"""
        T_expanded = T.view(-1, 1).expand(-1, k)
        Y_topk = Y[:, :k]
        correct = (T_expanded == Y_topk).any(dim=1).float()
        return correct.mean().item()

    def _recall_klist(self, x_emb: torch.Tensor, y_labels: torch.Tensor, return_list: bool = False):
        """Calculates recall@k list based on the chosen geometric Space."""
        
        # Integration of Space Enum
        if self.space == Space.HYPERBOLIC and self.hyp_c > 0:
            hyp_space = HyperbolicSpace(c=self.hyp_c)
            # Efficient hyperbolic distance matrix
            dist_m = torch.zeros((x_emb.size(0), x_emb.size(0)))
            for i in range(x_emb.size(0)):
                dist_m[i] = -hyp_space.distance(x_emb[i:i+1], x_emb)
        else:
            # Cosine similarity / Euclidean inner product
            dist_m = x_emb @ x_emb.T
        
        # Get top-k indices (excluding the self-match at index 0)
        max_k = max(self.k_list)
        _, indices = dist_m.topk(1 + max_k, largest=True)
        y_retrieved = y_labels[indices[:, 1:]]

        recalls = [self._recall_at_k(y_labels, y_retrieved, k) for k in self.k_list]
        return recalls if return_list else recalls[0]

    @torch.no_grad()
    def evaluate_recall(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, float]:
        emb, labels = self.get_embeddings(model, dataloader)
        recalls = self._recall_klist(emb, labels, return_list=True)
        return {f"recall@{k}": r for k, r in zip(self.k_list, recalls)}

    @torch.no_grad()
    def evaluate_knn(
        self,
        model: nn.Module,
        memory_loader: DataLoader,
        test_loader: DataLoader,
        knn_k: int = 200,
        knn_t: float = 0.1,
    ) -> Dict[str, float]:
        """Weighted kNN monitor using NineClassesLabel Enum."""
        model.eval()
        
        # 1. Build Feature Bank
        feature_bank, label_bank = [], []
        for x, y in memory_loader:
            if isinstance(x, list): x = x[0]
            feature = nn.functional.normalize(model(x.to(self.device)), dim=1)
            feature_bank.append(feature)
            label_bank.append(y)
        
        feature_bank = torch.cat(feature_bank, dim=0).t().contiguous()
        label_bank = torch.cat(label_bank, dim=0).to(self.device)

        # 2. Predict
        total, top1, top5 = 0, 0, 0
        for x, y in test_loader:
            if isinstance(x, list): x = x[0]
            x, y = x.to(self.device), y.to(self.device)
            feature = nn.functional.normalize(model(x), dim=1)

            # Use the Enum-derived num_classes
            pred_labels = self.knn_predict(
                feature, feature_bank, label_bank, 
                self.num_classes, knn_k, knn_t
            )

            total += y.size(0)
            top1 += (pred_labels[:, 0] == y).float().sum().item()
            top5 += (pred_labels[:, :5] == y.unsqueeze(-1)).any(1).float().sum().item()

        return {"knn/top1": 100 * top1 / total, "knn/top5": 100 * top5 / total}