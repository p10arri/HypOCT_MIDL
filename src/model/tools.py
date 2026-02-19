import torch
import torch.nn as nn

class NormLayer(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=1)
    
class ModelConstructor(nn.Module):
    def __init__(self, backbone, head):
        '''  Wrapper class for combining a transformer-based backbone and a head module.
            Integrates a normalization layer into the forward pass.
        '''
        super(ModelConstructor, self).__init__()
        self.backbone = backbone
        self.head = head
        self.norm = NormLayer()

    def forward(self, x, skip_head=False):
        x = self.backbone(x)
        if type(x) == tuple:
            x = x[0]
            
        if not skip_head:
            x = self.head(x)
        else:
            x = self.norm(x)
        return x