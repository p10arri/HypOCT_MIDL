import torch
import torch.nn as nn
from omegaconf import DictConfig
from src.utils.enums import Space  

class MLPClassifier(nn.Module):
    def __init__(self, input_dim: tuple, num_classes: int, hidden_dim: int, dropout: float = 0.2, **kwargs):
        super(MLPClassifier, self).__init__()

        self.input_dim = tuple(input_dim) 
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        
        self.in_features = self.input_dim[0] * self.input_dim[1] * self.input_dim[2]

        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.in_features, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.LayerNorm(self.hidden_dim // 2),
        )
        
        self.head = nn.Linear(self.hidden_dim // 2, self.num_classes)

    def forward(self, x, skip_head=False):
        features = self.backbone(x)
        if skip_head:
            return features
            
        return self.head(features)