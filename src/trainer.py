from __future__ import annotations
from typing import Dict, List, Union, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import OneCycleLR

from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
import monai
import numpy as np
from loguru import logger
from pathlib import Path
import wandb

from src.utils.enums import TrainingMode, Space, NineClassesLabel
from src.evaluator import Evaluator

def seed_all(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    monai.utils.set_determinism(seed=seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set random seed to {seed}")


class Trainer:
    def __init__(self, 
                cfg: DictConfig, 
                model: nn.Module,
                loss_fn: nn.Module,
                optimizer: Optimizer,
                train_loader: DataLoader, 
                eval_loader: DataLoader,               
                scheduler: Optional[_LRScheduler] = None
                ):

        self.cfg = cfg
        seed_all(cfg.seed)
        self.device = self._setup_device()
        
        self.training_mode = TrainingMode(cfg.simsiam)
        self.space = Space(cfg.space.name)

        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        
        self.optimizer = optimizer

        self.train_loader = train_loader
        self.eval_loader = eval_loader
        
        self.scheduler = scheduler

        self.evaluator = Evaluator(
            device=self.device, 
            hyp_c=self.cfg.space.curvature,
            k_list = [1, 2, 4, 8, 16, 32])

        # Training strategy
        self.simsiam = cfg.simsiam
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.early_stopping_patience = self.cfg.get("early_stopping_patience", None)
        self.early_stop_counter = 0
        self.monitor_mode = "max" if self.training_mode == TrainingMode.SUPERVISED else "min"
        self.best_score = -float('inf') if self.monitor_mode == "max" else float('inf')

        self.model_save_path: Path = Path(cfg.model_path)
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        self._setup_wandb()
        logger.info(f"Trainer initialized for {self.training_mode.name} in {self.space.value} space")

    def _setup_device(self):
        return torch.device(self.cfg.device)

    def _setup_wandb(self):
        wandb.init(
            project=self.cfg.wandb.project,
            entity=self.cfg.wandb.entity,
            name=self.cfg.wandb.run_name,
            mode=self.cfg.wandb.mode,
            notes=self.cfg.wandb.notes,
            resume=self.cfg.wandb.resume,
            config=OmegaConf.to_container(
                self.cfg,
                resolve=True,
                # throw_on_missing=True,
            ),
        ) 
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="global_step")
        wandb.define_metric("eval/*", step_metric="epoch")

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]):
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(self.device)
        return batch

    def adjust_learning_rate(self, epoch: int, max_epoch: int):        
        if self.training_mode != TrainingMode.SIMSIAM:
            return  # only apply to SimSiam

        warmup_epochs = self.cfg.optimizer.warmup_epochs
        for param_group in self.optimizer.param_groups:
            # Save initial LR if not already saved
            init_lr = param_group.setdefault("initial_lr", param_group["lr"])
            fix_lr = param_group.get("fix_lr", False)

            # Linear warmup
            if epoch < warmup_epochs:
                lr = init_lr * (epoch + 1) / warmup_epochs
            else:
                # Cosine decay with floor
                min_lr = init_lr * 0.01
                decay_ratio = 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs) / (max_epoch - warmup_epochs)))
                lr = min_lr + (init_lr - min_lr) * decay_ratio

            param_group["lr"] = init_lr if fix_lr else lr


    def save_checkpoint(self, current_score: float):
        self.model.eval()
 
        if self.monitor_mode == "max":
            is_best = current_score > self.best_score
        else:
            is_best = current_score < self.best_score

        if is_best:
            self.best_score = current_score
            logger.info(f"New best model found! Score: {current_score:.4f}")

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_score': self.best_score,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'epoch': self.current_epoch,
            'global_step': self.global_step,
        }

        latest_path = self.model_save_path / "latest_model.pt"
        best_path = self.model_save_path / "best_model.pt"
        torch.save(checkpoint, latest_path)
        if is_best:
            torch.save(checkpoint, self.model_save_path / 'best_model.pt')
        
        self.model.train()
        return is_best

    def load_checkpoint(self, checkpoint_path: Path):
        checkpoint = torch.load(checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_score = checkpoint["best_score"]
        
        logger.info(f"Checkpoint loaded successfully! \n Resumed at epoch {self.current_epoch}")

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        self.model.train()

        batch = self._move_batch_to_device(batch)
        images = batch['img']
        targets = batch['label']
        self.optimizer.zero_grad()

        if isinstance(images, list):
            images = [img.to(self.device) for img in images]
            outputs = self.model(*images) # Pass x1, x2
            loss, stats = self.loss_fn(*outputs, targets)
        else:
            outputs = self.model(images.to(self.device))
            loss, stats = self.loss_fn(outputs, targets)
        
        loss.backward()
        self.optimizer.step()

        # Embeddings norm
        norm = torch.norm(outputs, dim=-1).mean().item()
        # gradient norm
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float('inf'))
        stats.update({"embedding_norm": norm, "grad_norm": grad_norm})

        return loss.item(), stats
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()

        total_loss, total_batches = 0.0, 0
        for batch in self.eval_loader:
            batch = self._move_batch_to_device(batch)
            
            inputs, targets = batch["image"], batch.get("label", None)
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            
            total_loss += loss.item()
            total_batches += 1
        avg_loss = total_loss /total_batches

        wandb.log({
                "eval/loss": avg_loss,
                "epoch": self.current_epoch,
            }, step=self.global_step)
        
        logger.info(f"Eval loss: {avg_loss:.4f}")
        return {"eval/loss": avg_loss}




    def train(self, num_epochs: int, resume_from: bool = False):
        logger.disable("src.evaluator")       

        logger.info("Starting training")
        progress_bar = tqdm(total=num_epochs * len(self.train_loader), desc="Training", dynamic_ncols=True)

        if resume_from:
            checkpoint_path = self.model_save_path / "latest_model.pt"
            logger.info(f"Resuming training from latest model of run: {cfg.wandb.run_name}")
        else:
            checkpoint_path = self.model_save_path/ 'best_model.pt'
            logger.info("Resuming training from best model of run: {cfg.wandb.run_name}")
        
        if checkpoint_path.exists():
            self.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, starting fresh")

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            epoch_loss = 0.0

            # Step sampler if using custom batch sampler
            if hasattr(self.train_loader.batch_sampler, "set_epoch"):
                self.train_loader.batch_sampler.set_epoch(epoch)

            self.adjust_learning_rate(epoch, num_epochs)
                
            for batch in self.train_loader:
                loss, stats = self._train_step(batch)
                epoch_loss += loss
                self.global_step += 1

                wandb.log({
                    "train/loss": loss, 
                    **{f"train/{k}": v for k, v in stats.items()}
                }, step=self.global_step)
                
                progress_bar.set_description(f"Epoch {epoch+1} Loss {loss:.4f}")
                progress_bar.update(1)

            avg_train_loss = epoch_loss / len(self.train_loader)
            wandb.log({
                "epoch": epoch,
                "train/epoch_loss": avg_train_loss
            }, step=self.global_step)



            if self.scheduler:
                self.scheduler.step()
                wandb.log({"train/lr": self.optimizer.param_groups[0]["lr"]}, step=self.global_step)
            
            # Evaluation checkpoint
            if (epoch + 1) % self.cfg.eval_frequency == 0:
                eval_metrics = {}

                if self.training_mode == TrainingMode.SUPERVISED:
                    recall_head, recall_body, _, _  = self.evaluator.evaluate_head_body(
                        self.model,
                        self.eval_loader,
                        )
                    eval_metrics.update({
                        "eval/recall_head": recall_head,
                        "eval/recall_body": recall_body
                    })
                    
                    eval_loss = recall_head["recall@1"] if isinstance(recall_head, dict) else recall_head

                    logger.debug(f"recall_head: {recall_head}")
                    logger.debug(f"eval_loss: {eval_loss}")

                else:
                    encoder = model.encoder
                    
                    # kNN monitoring
                    num_classes = len(self.train_loader.dataset.classes)
                    knn_predictions =self.evaluator.evaluate_knn(
                        model=encoder,
                        memory_loader=self.train_loader,
                        test_loader=self.val_loader,
                        classes=num_classes,
                    )
                    eval_metrics.update({"eval/knn": knn_predictions})
                    
                    # topk
                    topk_metrics = self.evaluator.evaluate_topk(
                        model=encoder,
                        dataloader= self.eval_loader,
                        )
                    eval_metrics.update({"eval/topk": topk_metrics})
                    eval_loss = topk_metrics["top1"]

                wandb_logs = {
                    "global_step": self.global_step,
                    "epoch": epoch
                }
                for k, v in eval_metrics.items():
                    if isinstance(v, list): # recall/topk
                        for i, val in v:
                            wandb_logs[f"{k}/{i}"] = val
                    else:
                         wandb_logs[k] = v
                wandb.log(wandb_logs, step=self.global_step)

                is_best = self.save_checkpoint(eval_loss)

                if self.early_stopping_patience:
                    if is_best:
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1
                        logger.warning(f"No improvement in eval_loss for {self.early_stop_counter} eval steps")
                        if self.early_stop_counter >= self.early_stopping_patience:
                            logger.warning(f"Early stopping triggered after {self.early_stop_counter} evaluations without improvement")
                            break  # exit training loop

        progress_bar.close()
        wandb.finish()
        logger.info("Training completed")