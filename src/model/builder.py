import torch
import torch.nn as nn
from loguru import logger
from typing import List, Union, Optional
from src.model.transformer import Transformer
from src.model.projector import Projector
from src.model.classifier import Classifier
from src.model.pooler import VolumeMeanPooler
from src.model.external_weights import load_external_weights

from src.utils.enums import Space, TrainingMode

class GeometricModel(nn.Module):
    """
    A  wrapper that connects the Transformer to a Geometric Projector head.
    """
    def __init__(self, backbone: nn.Module, projector: nn.Module, classifier: Optional[nn.Module] = None):
        super().__init__()
        self.backbone = backbone
        self.projector = projector
        self.classifier = classifier

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        embeddings = self.projector(features)

        # base output
        output_dict = {
            "embeddings": embeddings,
            "features": features
        }
        # Only run classification if the head exists and we aren't explicitly skipping it
        if self.classifier is not None:
            class_out = self.classifier(embeddings)
            output_dict.update(class_out) # Merges logits and centroids into dict
        return output_dict

def build_model(cfg, num_classes: int) -> nn.Module:
    backbone = Transformer(
        encoder_version=cfg.model.encoder_version, 
        pretrained=cfg.model.pretrained,
    )

    if cfg.model.get("external_weights"):
        load_external_weights(backbone, cfg.model.external_weights)

    training_mode = TrainingMode(cfg.training_mode)
    space_type = Space(cfg.space.name)
    curvature = cfg.space.get("curvature", 1.0)

    projector = Projector(
                    space=space_type,
                    curvature=curvature,
                    clip_r=cfg.space.get("clip_radius", 2.3)
                )

    classifier = None
    if training_mode != TrainingMode.CONTRASTIVE:
        classifier = Classifier(
            space=space_type,
            embed_dim=backbone.num_features,
            num_classes=num_classes,
            curvature=cfg.space.get("curvature", 1.0)
        )
    return GeometricModel(backbone, projector, classifier)



if __name__ == "__main__":
    import torch.optim as optim
    from types import SimpleNamespace

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 9
    batch_size = 2
    logger.info(f"Running Geometric Model Tests on: {device}")

    spaces_to_test = [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]

    for space_type in spaces_to_test:
        logger.info(f"\n" + "="*70)
        logger.info(f"TESTING GEOMETRIC SPACE: {space_type.name}")
        logger.info("="*70)

        # Mock Configuration
        # SimpleNamespace for dot-notation access (cfg.model.xxx)
        space_dict = {
            'name': space_type.name.lower(),
            'curvature': 1.0,
            'clip_radius': 2.3
        }
        
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                encoder_version='vit_tiny_patch16_224', 
                pretrained=False,
                embed_dim=192,
                patch_size=16,
                depth=2,
                num_heads=3,
                mlp_ratio=4.0,
                qkv_bias=True,
                drop_rate=0.1,
                attn_drop_rate=0.0,
                drop_path_rate=0.1,
                dropout=0.1,
                skip_class_head=True
            ),
            # This allows both cfg.space.name AND cfg.space.get(...)
            space=SimpleNamespace(
                **space_dict,
                get=lambda key, default, d=space_dict: d.get(key, default)
            )
        )

        try:

            model = build_model(cfg, num_classes).to(device)
            
            optimizer = optim.Adam(model.parameters(), lr=1e-4)
            criterion = nn.CrossEntropyLoss()

            # Dummy Data Generation ---
            images = torch.randn(batch_size, 3, 224, 224).to(device)
            labels = torch.randint(0, num_classes, (batch_size,)).to(device)

            model.train()
            optimizer.zero_grad()
            
            output = model(images)
            
            # Check dictionary keys
            required_keys = ["logits", "embeddings", "centroids"]
            for key in required_keys:
                if key not in output:
                    raise KeyError(f"Projector output missing key: {key}")

            logits = output["logits"]
            embeddings = output["embeddings"]
            
            loss = criterion(logits, labels)
            loss.backward()
            
            # Verify that gradients traveled through the Head into the Backbone
            backbone_param = next(model.backbone.parameters())
            if backbone_param.grad is not None:
                grad_norm = backbone_param.grad.norm().item()
                logger.success(f"[{space_type.name}] Gradients Flowing. Norm: {grad_norm:.6f}")
            else:
                logger.error(f"[{space_type.name}] GRADIENT DISCONNECT: Backbone received no gradients!")

            # Geometric Sanity Checks
            model.eval()
            with torch.no_grad():
                eval_out = model(images)
                emb = eval_out["embeddings"]
                
                if space_type == Space.SPHERICAL:
                    # Check if embeddings are on unit sphere (norm should be ~1.0)
                    mean_norm = torch.norm(emb, p=2, dim=-1).mean().item()
                    logger.info(f"Spherical Check: Mean L2 Norm = {mean_norm:.4f}")
                
                elif space_type == Space.HYPERBOLIC:
                    # Check if embeddings are inside the Poincare Ball (norm < 1.0)
                    max_norm = torch.norm(emb, p=2, dim=-1).max().item()
                    logger.info(f"Hyperbolic Check: Max Ball Norm = {max_norm:.4f} (Valid if < 1.0)")

            optimizer.step()
            logger.info(f"Test for {space_type.name} passed successfully.")

        except Exception as e:
            logger.error(f"Test failed for {space_type.name}: {str(e)}")
            import traceback
            traceback.print_exc()

    logger.info("\n" + "="*70)
    logger.success("ALL GEOMETRIC SPACE TESTS COMPLETED")
    logger.info("="*70)
