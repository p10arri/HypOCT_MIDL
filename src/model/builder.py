import torch
import torch.nn as nn
from loguru import logger
from typing import List, Union, Optional
from src.model.transformer import Transformer
from src.model.projector import Projector
from src.model.classifier import Classifier
from src.model.pooler import VolumeMeanPooler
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


class GeometricModel3d(nn.Module):
    """
    A  wrapper that connects the Transformer to a Geometric Projector head.
    """
    def __init__(self, backbone: nn.Module, pooler: nn.Module, projector: nn.Module, classifier:Optional[nn.Module] = None):
        super().__init__()
        self.backbone = backbone
        self.pooler = pooler 
        self.projector = projector
        self.classifier = classifier
    
    def forward(self, x: Union[torch.Tensor, List[torch.Tensor]], n_slices: Optional[torch.Tensor] = None):
        """
        Args:
            x: [Slices, C, H, W] -> The 4D tensor for ONE volume
            n_slices: Optional, defaults to x.shape[0]
        """
        s = x.shape[0] if n_slices is None else n_slices
        # Input: [S, C, H, W] -> Output: [S, Embed_Dim]
        slice_features = self.backbone(x)

         # Pool: Mean embedding of volume
        pooled = self.pooler(slice_features, num_slices=s) # Output: [1, Embed_Dim] 

        embeddings = self.projector(pooled)

        # base output
        output_dict = {
            "embeddings": embeddings,
            "features": slice_features,
            "pooled": pooled,
        }

        # Only run classification if the head exists and we aren't explicitly skipping it
        if self.classifier is not None:
            class_out = self.classifier(embeddings)
            output_dict.update(class_out) # Merges logits and centroids into dict
        return output_dict
    
    def load_2d_weights(self, checkpoint_path:str, device="cpu", strict_backbone:bool =True):
        """
        Load weights from a trained 2D GeometricModel checkpoint into this 3D model.
        It loads backbone + projector weights (pooler has no params).

        Args:
            checkpoint_path: path to .pt checkpoint containing model_state_dict
            device: torch device mapping for loading
            strict_backbone: if True, backbone must match exactly
        """
        ckpt = torch.load(checkpoint_path, map_location=device)

        if "model_state_dict" not in ckpt:
            raise KeyError("Checkpoint does not contain 'model_state_dict'")

        state_2d = ckpt.get("model_state_dict", ckpt)

        def filter_state(prefix: str):
            """Helper to extract and strip prefix from keys."""
            return {k.replace(f"{prefix}.", "", 1): v 
                    for k, v in state_2d.items() if k.startswith(f"{prefix}.")}

        # --- Load Backbone ---
        backbone_state = filter_state("backbone")
        missing_b, unexpected_b = self.backbone.load_state_dict(
            backbone_state, strict=strict_backbone
        )

        # --- Load Projector ---
        projector_state = filter_state("projector")
        missing_p, unexpected_p = self.projector.load_state_dict(
            projector_state, strict=False
        )

        # --- Load Classifier ---
        missing_c, unexpected_c = [], []
        if self.classifier is not None:
            classifier_state = filter_state("classifier")
            if classifier_state:
                missing_c, unexpected_c = self.classifier.load_state_dict(
                    classifier_state, strict=False
                )

        logger.info(f"Loaded 2D weights from {checkpoint_path}")

        return {
            "backbone": {"missing": missing_b, "unexpected": unexpected_b},
            "projector": {"missing": missing_p, "unexpected": unexpected_p},
            "classifier": {"missing": missing_c, "unexpected": unexpected_c}
        }
        
def build_model3d(cfg, num_classes: int) -> nn.Module:
    backbone = Transformer(
        encoder_version=cfg.model.encoder_version, 
        pretrained=cfg.model.pretrained,
    )

    training_mode = TrainingMode(cfg.training_mode)
    space_type = Space(cfg.space.name)
    curvature = cfg.space.get("curvature", 1.0)
    
    pooler = VolumeMeanPooler()

    projector = Projector(
                    space=space_type,
                    curvature=curvature,
                    clip_r=cfg.space.get("clip_radius", 2.3)
                )

    classifier = None
    if training_mode != TrainingMode.CONTRASTIVE3D:
        classifier = Classifier(
            space=space_type,
            embed_dim=backbone.num_features,
            num_classes=num_classes,
            curvature=cfg.space.get("curvature", 1.0)
        )

    model = GeometricModel3d(backbone, pooler, projector, classifier)
    return model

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



    ## ---- 3D Test ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 9
    batch_size = 2
    num_slices = 8  # Testing with 8 slices per volume
    logger.info(f"Running 3D Geometric Model Tests on: {device}")

    spaces_to_test = [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]

    for space_type in spaces_to_test:
        logger.info(f"\n" + "="*70)
        logger.info(f"TESTING 3D {space_type.name} SETUP")
        logger.info("="*70)

        space_dict = {
            'name': space_type.name.lower(),
            'curvature': 1.0,
            'clip_radius': 2.3
        }
        
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                encoder_version='vit_tiny_patch16_224', 
                pretrained=False,
            ),
            space=SimpleNamespace(
                **space_dict,
                get=lambda key, default, d=space_dict: d.get(key, default)
            )
        )

        try:
            # 1. Build 3D Model
            model = build_model3d(cfg, num_classes).to(device)
            optimizer = optim.Adam(model.parameters(), lr=1e-4)
            criterion = nn.CrossEntropyLoss()

            # 2. Generate 3D Dummy Data: [Batch, Slices, C, H, W]
            images = torch.randn(batch_size, num_slices, 3, 224, 224).to(device)
            labels = torch.randint(0, num_classes, (batch_size,)).to(device)

            # 3. Training Step
            model.train()
            optimizer.zero_grad()
            
            output = model(images)
            logits = output["logits"]
            
            # Verify Output Shape: Should be [Batch, Num_Classes]
            if logits.shape != (batch_size, num_classes):
                raise ValueError(f"Logits shape mismatch: {logits.shape}")

            loss = criterion(logits, labels)
            loss.backward()
            
            # 4. Gradient Flow Check
            backbone_param = next(model.backbone.parameters())
            if backbone_param.grad is not None:
                logger.success(f"[{space_type.name}] Gradients flowed from 3D Head to Backbone.")
            else:
                logger.error(f"[{space_type.name}] Gradient Disconnect!")

            # 5. Geometric Integrity Checks
            model.eval()
            with torch.no_grad():
                eval_out = model(images)
                emb = eval_out["embeddings"] # Should be [Batch, Embed_Dim]
                
                if space_type == Space.SPHERICAL:
                    norm = torch.norm(emb, p=2, dim=-1).mean().item()
                    logger.info(f"Spherical check: Pooled Norm = {norm:.4f}")
                elif space_type == Space.HYPERBOLIC:
                    max_n = torch.norm(emb, p=2, dim=-1).max().item()
                    logger.info(f"Hyperbolic check: Max Pooled Norm = {max_n:.4f}")

            logger.info(f"Test for 3D {space_type.name} passed.")

        except Exception as e:
            logger.error(f"Test failed for {space_type.name}: {str(e)}")
            import traceback
            traceback.print_exc()

    logger.info("\n" + "="*70)
    logger.success("ALL 3D GEOMETRIC TESTS COMPLETED")
    logger.info("="*70)