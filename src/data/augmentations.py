# HeavyAugmentations-> https://github.com/facebookresearch/vicreg/blob/main/augmentations.py#L37

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from PIL import ImageOps, ImageFilter
import numpy as np
import torch
from torchvision.transforms import (
                    Compose, ToPILImage, Lambda, Resize, CenterCrop, 
                    ToTensor, Normalize, ConvertImageDtype, InterpolationMode,
                    RandomAffine, RandomRotation, RandomHorizontalFlip, 
                    RandomResizedCrop, RandomGrayscale, RandomSolarize, 
                    RandomApply, RandomChoice, ColorJitter, GaussianBlur,
                )
import PIL
from PIL import ImageFilter
import random
from src.data.oct_trasnformations import (
    DownUpSample, IntensityPerturbation, IntensityQuantization,
    CLAHE, TranslatedCenterCrop, UnsharpMasking, BrightnessAdjust, ContrastAdjust, SharpnessAdjust, GammaAdjust,
    MedianBlur, Speckler,
    BatchWrapper
)
from src.utils.enums import Augmentation, TrainingMode

def get_augmentations(transform_size:int, aug_mode:str=None, training_mode:TrainingMode=None):

    # use two augmentations for PairwiseCELoss
    two_views = False
    train_transform = None
    if training_mode and aug_mode:
        two_views = True if training_mode in [TrainingMode.SIMSIAM, TrainingMode.CONTRASTIVE] else False
        mode = Augmentation(aug_mode)
        if mode == Augmentation.NORMAL:
            train_transform = NormalAugmentations(transform_size=transform_size, two_views=two_views)
        elif mode == Augmentation.HEAVY:
            train_transform = HeavyAugmentations(transform_size=transform_size, two_views=two_views)
        elif mode == Augmentation.OCT_NORMAL:
            train_transform = OCTNormalAugmentations(transform_size=transform_size, two_views=two_views)
        elif mode == Augmentation.OCT_HEAVY:
            train_transform = OCTHeavyAugmentations(transform_size=transform_size, two_views=two_views)  
        else:
            raise ValueError(f"Unsupported augmentation mode: {aug_mode}")

    test_transform = TestTransform(transform_size=transform_size, two_views=two_views)
    return train_transform, test_transform

# # classification OCT Taha
# train_transform = Compose([RandomAffine(0,(0.05,0.05),fill=0, interpolation=InterpolationMode.BILINEAR),
#                                       RandomRotation(degrees=rotation, interpolation=InterpolationMode.BILINEAR),
#                                       RandomHorizontalFlip(),
#                                       ConvertImageDtype(torch.float32),
#                                       Normalize(*NORM)])

class OCTNormalAugmentations(object):
    def __init__(self, transform_size=224, rotation=15, two_views: bool = False):
        self.two_views = two_views

        self.transform = Compose([
            ToPILImage(),
            # Ensure 3 channels for ViT/DINO compatibility
            Lambda(lambda x: x.convert('RGB')), 
            # Resize to consistent input size before geometric transforms
            Resize((transform_size, transform_size), interpolation=InterpolationMode.BILINEAR),
            # Taha's specific geometric augmentations
            RandomAffine(
                degrees=0, 
                translate=(0.05, 0.05), 
                fill=0, 
                interpolation=InterpolationMode.BILINEAR
            ),
            RandomRotation(
                degrees=rotation, 
                interpolation=InterpolationMode.BILINEAR
            ),
            RandomHorizontalFlip(p=0.5),
            # Convert to Tensor and apply normalization
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet
                std=[0.229, 0.224, 0.225], 
                )
        ])
    
    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)

class NormalAugmentations(object):
    def __init__(self, transform_size=224, two_views: bool = False):
        self.two_views = two_views

        self.transform = Compose([
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
            RandomResizedCrop(
                transform_size,
                scale=(0.2, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            RandomHorizontalFlip(p=0.5),
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet
                std=[0.229, 0.224, 0.225], 
            ),
        ])
    
    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)


class GaussianBlurProbabilistic(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            sigma = np.random.rand() * 1.9 + 0.1
            return img.filter(ImageFilter.GaussianBlur(sigma))
        else:
            return img


class Solarization(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            return ImageOps.solarize(img)
        else:
            return img

class HeavyAugmentations(object):
    def __init__(self, transform_size=224, two_views=False):
        self.two_views = two_views
        self.transform = Compose(
            [
                ToPILImage(),
                Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
                RandomResizedCrop(
                    transform_size, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC, # mod -> bigger crop avoid background only imgs
                ),
                RandomHorizontalFlip(p=0.5),
                RandomApply(
                    [
                        ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                RandomGrayscale(p=0.2),
                GaussianBlurProbabilistic(p=1.0),
                Solarization(p=0.0),
                ToTensor(),
                Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet
                    std=[0.229, 0.224, 0.225], 
                ),
            ]
        )
        self.transform_prime = Compose(
            [
                ToPILImage(),
                Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
                RandomResizedCrop(
                    transform_size, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC # mod -> bigger crop avoid background only imgs
                ),
                RandomHorizontalFlip(p=0.5),
                RandomApply(
                    [
                        ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                RandomGrayscale(p=0.2),
                GaussianBlurProbabilistic(p=0.1),
                Solarization(p=0.2),
                ToTensor(),
                Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet
                    std=[0.229, 0.224, 0.225], 
                ),
            ]
        )

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform_prime(sample)
        else:
            return self.transform(sample)
    
class TestTransform(object):
    def __init__(self, transform_size=224, two_views=False):
            self.two_views = two_views
            # slightly larger resize to maintain aspect ratio before crop
            resize_dim = int((256 / 224) * transform_size)

            self.transform = Compose([
                ToPILImage(),                 
                Lambda(lambda x: x.convert('RGB')),
                Resize(
                    resize_dim, # Dynamic resize
                    interpolation=InterpolationMode.BICUBIC,
                ),
                CenterCrop(transform_size),  # Final output will be 64x64
                ToTensor(),
                Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet
                    std=[0.229, 0.224, 0.225],  
                ),
            ])

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)






class OCTHeavyAugmentations(object):
    def __init__(self, transform_size=224, two_views: bool = False):
        self.two_views = two_views
        self.transform = self.define_transform_pipeline(transform_size)

    def define_transform_pipeline(self, transform_size=224):
        # Geometric & Cropping
        crop_chooser = RandomChoice(
            [TranslatedCenterCrop(size=transform_size, horiz_translation=0.2, 
                                    vert_translation=0.2, prob=1.0),
            RandomResizedCrop(size=transform_size, scale=[0.2, 1.0], antialias=True)],
            p=[0.2, 0.8])

        # Sharpness
        sharpener_chooser = RandomChoice(
            [BatchWrapper(
                UnsharpMasking(kernel_size=5, sigma=[0.1, 2.0], border_pad='reflect', prob=0.2)
            ),
            SharpnessAdjust(sharpness_factor_min=0.5, sharpness_factor_max=1.5, prob= 0.2)],
            p=[0.6, 0.4]
            )
        
        # Blur
        blur_chooser = RandomChoice(
            [BatchWrapper(
                MedianBlur(kernel_size=5, prob=0.0)
                ),
            GaussianBlur(kernel_size=5, sigma=[0.1, 2.0]),
            BatchWrapper(
                DownUpSample(scale_factor=0.5, prob=0.0)
                )
            ],
            p=[1.0, 0.0, 0.0]
            )

        # Histogram/Contrast
        histogram_chooser = RandomChoice(
            [IntensityQuantization(num_bits= 6, prob=0.2),
            BatchWrapper(
                CLAHE(grid_size=[4, 8, 16], clip_limit_min=1, clip_limit_max=8, prob=0.2)
                )
            ],
            p=[1.0, 1.0])
        
        # Noise & Color
        speckle = BatchWrapper(Speckler(shape_param_min=1, shape_param_max=3,
                            scale_param_min=0.1, scale_param_max=0.3,
                            depth_factor_min=1, depth_factor_max=2,
                            intensity_factor_min=0.8, intensity_factor_max=1.1,
                            prob=0.1)
                    )
        
        flip = RandomHorizontalFlip(p=0.5)
        brightness = BrightnessAdjust(brightness_factor_min=0.5, brightness_factor_max=1.5, prob=0.25)
        contrast = ContrastAdjust(contrast_factor_min=0.5, contrast_factor_max=1.5, prob=0.25)
        intensity = IntensityPerturbation(scale=[0.9, 1.1], shift=[-0.1, 0.1], prob=0.25)
        gamma = GammaAdjust(gamma_factor_min=0.5, gamma_factor_max=1.5, prob=0.2)
        solarize = RandomSolarize(threshold=0.42, p=0.3)
        
        dtype = ConvertImageDtype(torch.float32)
        normalize = Normalize(mean=0.485, std=0.229)

        return Compose([
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')),
            ToTensor(),
            # dtype,
            crop_chooser,
            flip,
            sharpener_chooser,
            speckle,
            blur_chooser,
            histogram_chooser,
            brightness,
            contrast,
            intensity,
            solarize,
            gamma,
            normalize,
            dtype
        ])

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)
        