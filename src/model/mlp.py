import torch
import torch.nn as nn
from omegaconf import DictConfig
from src.utils.enums import Space  

class MLPClassifier(nn.Module):
    def __init__(self, cfg: DictConfig):
        super(MLPClassifier, self).__init__()

        self.cfg = cfg

        self.input_dim = tuple(cfg.model.input_dim) 
        self.num_classes = cfg.model.num_classes
        self.hidden_dim = cfg.model.hidden_dim
        self.dropout_rate = cfg.model.get("dropout", 0.2)
        
        self.space = Space(cfg.space.name)

        self.in_features = self.input_dim[0] * self.input_dim[1] * self.input_dim[2]

        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.in_features, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(inplace=True),
        )
        
        self.head = nn.Linear(self.hidden_dim // 2, self.num_classes)

    def forward(self, x, skip_head=False):
        features = self.backbone(x)
        if skip_head:
            return features
            
        return self.head(features)