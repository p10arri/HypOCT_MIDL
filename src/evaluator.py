from __future__ import annotations

from typing import Dict, Tuple, List, Optional, Union, Any
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from loguru import logger

from src.utils.hyperbolic_function import HyperbolicSpace
from src.utils.enums import Space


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

    @torch.no_grad()
    def get_embeddings(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        skip_head: bool = False,
        show_progress: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        logger.debug(f"Extracting embeddings | skip_head={skip_head}")
        model.eval()

        all_embs = []
        all_labels = []

        loader = tqdm(dataloader) if show_progress else dataloader

        for batch in loader:
            images = batch["img"]
            labels = batch["label"]

            if isinstance(images, list):
                images = torch.stack(images)

            images = images.to(self.device)
            emb = model(images, skip_head=skip_head)

            all_embs.append(emb.cpu())
            all_labels.append(labels.cpu())

        embeddings = torch.cat(all_embs, dim=0)
        labels = torch.cat(all_labels, dim=0)

        return embeddings, labels

    @staticmethod
    def embedding_basic_stats(emb: torch.Tensor) -> Dict[str, float]:
        """Computes basic statistics of embedding norms."""
        emb_norm = torch.norm(emb, dim=-1, keepdim=True)
        return {
            "N": emb.shape[0],
            "D": emb.shape[1],
            "norm_mean": emb_norm.mean().item(),
            "norm_std": emb_norm.std().item(),
            "norm_min": emb_norm.min().item(),
            "norm_max": emb_norm.max().item(),
        }

    @staticmethod
    def _recall_at_k(T: torch.Tensor, Y: torch.Tensor, k: int) -> float:
        """Vectorized computation of recall@k."""
        T_expanded = T.view(-1, 1).expand(-1, k)        # [num_samples, k]
        Y_topk = Y[:, :k]                               # [num_samples, k]
        correct = (T_expanded == Y_topk).any(dim=1).float()  # [num_samples]
        return correct.mean().item()

    def _recall_klist(
        self, 
        x_emb: torch.Tensor, 
        y_emb: torch.Tensor, 
        return_list: bool = False
    ) -> Union[float, List[float]]:
        """Calculates recall@k for the k_list using space-specific distance metrics."""
        
        if self.space == Space.HYPERBOLIC:
            hyp_space = HyperbolicSpace(c=self.hyp_c)
            dist_m = torch.stack([-hyp_space.distance(x_emb[i : i + 1], x_emb) for i in range(len(x_emb))])
        
        elif self.space == Space.SPHERICAL:
            # cosine similarity (dot product of normalized embs)
            x_norm = nn.functional.normalize(x_emb, p=2, dim=1)
            dist_m = x_norm @ x_norm.t()
            
        else: # Euclidean
            dist_m = x_emb @ x_emb.t()
        
        dist_m = dist_m.cpu()
        y_emb = y_emb.cpu() 
        
        _, topk_indices = dist_m.topk(1 + max(self.k_list), largest=True)
        y_cur = y_emb[topk_indices[:, 1:]]

        recall_list = [self._recall_at_k(y_emb, y_cur, k) for k in self.k_list]
        
        return recall_list if return_list else recall_list[0]

    @torch.no_grad()
    def evaluate_recall(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, float]:
        """Standard Recall@K evaluation."""
        logger.debug("Running Recall@K evaluation")
        emb, labels = self.get_embeddings(model, dataloader)
        recalls = self._recall_klist(emb, labels, return_list=True)

        return {f"recall@{k}": r for k, r in zip(self.k_list, recalls)}
    
    @torch.no_grad()
    def evaluate_head_body(self, model: nn.Module, dataloader: DataLoader):
        """Compares recall between the penultimate layer and the final output layer."""
        logger.debug("Running recall head-body evaluation")

        emb_head, labels = self.get_embeddings(model, dataloader, skip_head=False)
        emb_body, _ = self.get_embeddings(model, dataloader, skip_head=True)

        recall_head = self._recall_klist(emb_head, labels, return_list=True)
        recall_body = self._recall_klist(emb_body, labels, return_list=True)

        return recall_head, recall_body, emb_head, emb_body

    @staticmethod
    def _topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1, 5)) -> List[torch.Tensor]:
        """Computes top-k accuracy for categorical classification."""
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()  # (maxk, B)
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

    @torch.no_grad()
    def evaluate_topk(self, model: nn.Module, dataloader: DataLoader, topk=(1, 5)) -> Dict[str, float]:
        """Standard classification Top-K accuracy."""
        logger.debug("Running topk evaluation")
        model.eval()

        correct = {k: 0.0 for k in topk}
        total = 0

        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)

            logits = model(x)
            accs = self._topk_accuracy(logits, y, topk=topk)

            batch_size = x.size(0)
            for k, acc in zip(topk, accs):
                correct[k] += acc.item() * batch_size / 100.0

            total += batch_size
        return {f"top{k}": 100.0 * correct[k] / total for k in topk}

    @staticmethod
    @torch.no_grad()
    def knn_predict(
        feature: torch.Tensor,
        feature_bank: torch.Tensor,
        feature_labels: torch.Tensor,
        classes: int,
        knn_k: int,
        knn_t: float,
    ) -> torch.Tensor:
        """Weighted kNN prediction logic."""
        sim_matrix = torch.mm(feature, feature_bank)
        sim_weight, sim_indices = sim_matrix.topk(k=knn_k, dim=-1)
        
        sim_labels = torch.gather(
            feature_labels.expand(feature.size(0), -1),
            dim=-1,
            index=sim_indices,
        )
        sim_weight = (sim_weight / knn_t).exp()
        
        one_hot_label = torch.zeros(
            feature.size(0) * knn_k, classes, device=feature.device
        )
        one_hot_label = one_hot_label.scatter(
            dim=-1, index=sim_labels.view(-1, 1), value=1.0
        )
        
        pred_scores = torch.sum(
            one_hot_label.view(feature.size(0), -1, classes) * sim_weight.unsqueeze(dim=-1),
            dim=1,
        )
        return pred_scores.argsort(dim=-1, descending=True)

    @torch.no_grad()
    def evaluate_knn(
        self,
        model: nn.Module,
        memory_loader: DataLoader,
        test_loader: DataLoader,
        classes: int,
        knn_k: int = 200,
        knn_t: float = 0.1,
    ) -> Dict[str, float]:
        """kNN Monitor evaluation for self-supervised learning."""
        logger.debug("Running kNN evaluation")
        model.eval()

        # Build Feature Bank
        feature_bank = []
        feature_labels = []
        for x, y in memory_loader:
            if isinstance(x, list): x = torch.stack(x)
            x = x.to(self.device)
            feature = model(x)
            feature = nn.functional.normalize(feature, dim=1)
            feature_bank.append(feature)
            feature_labels.append(y)

        feature_bank = torch.cat(feature_bank, dim=0).t().contiguous() 
        feature_labels = torch.cat(feature_labels, dim=0).to(self.device)

        # Evaluate
        total, top1, top5 = 0.0, 0.0, 0.0
        for x, y in test_loader:
            if isinstance(x, list): x = torch.stack(x)
            x, y = x.to(self.device), y.to(self.device)
            
            feature = model(x)
            feature = nn.functional.normalize(feature, dim=1)

            pred_labels = self.knn_predict(
                feature, feature_bank, feature_labels, classes, knn_k, knn_t
            )

            total += y.size(0)
            top1 += (pred_labels[:, 0] == y).float().sum().item()
            top5 += (pred_labels[:, :5] == y.unsqueeze(dim=-1)).any(dim=-1).float().sum().item()
        
        return {"knn/top1": 100 * top1 / total, "knn/top5": 100 * top5 / total}