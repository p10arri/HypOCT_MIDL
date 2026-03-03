# HeavyTrainTransform-> https://github.com/facebookresearch/vicreg/blob/main/augmentations.py#L37

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from PIL import ImageOps, ImageFilter
import numpy as np
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import PIL
from PIL import ImageFilter
import random

from src.utils.enums import Augmentation

def get_augmentations(transform_size:int, aug_mode:str, two_views:bool):
    mode = Augmentation(aug_mode)
    if mode == Augmentation.NORMAL:
        train_aug = NormalTrainTransform(transform_size=transform_size, two_views=two_views)
    elif mode == Augmentation.HEAVY:
        train_aug = HeavyTrainTransform(transform_size=transform_size, two_views=two_views)
    
    else:
        raise ValueError(f"Unsupported augmentation mode: {aug_mode}")

    test_aug = TestTransform(transform_size=transform_size, two_views=two_views)
    return train_aug, test_aug


class NormalTrainTransform(object):
    def __init__(self, transform_size=224, two_views: bool = False):
        self.two_views = two_views

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
            transforms.RandomResizedCrop(
                transform_size,
                scale=(0.2, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet
                std=[0.229, 0.224, 0.225],
            ),
        ])
    
    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)


class GaussianBlur(object):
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

class HeavyTrainTransform(object):
    def __init__(self, transform_size=224, two_views=False):
        self.two_views = two_views
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
                transforms.RandomResizedCrop(
                    transform_size, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC, # mod -> bigger crop avoid background only imgs
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(p=1.0),
                Solarization(p=0.0),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        self.transform_prime = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Lambda(lambda x: x.convert('RGB')), # duplicate channel if grayscale -> compatibility with ImageNet
                transforms.RandomResizedCrop(
                    transform_size, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC # mod -> bigger crop avoid background only imgs
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(p=0.1),
                Solarization(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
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

            self.transform = transforms.Compose([
                transforms.ToPILImage(),                 
                transforms.Lambda(lambda x: x.convert('RGB')),
                transforms.Resize(
                    resize_dim, # Dynamic resize
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(transform_size),  # Final output will be 64x64
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet
                    std=[0.229, 0.224, 0.225],  
                ),
            ])

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)


# class GaussianBlurSimSiam(object):
#     """Gaussian blur augmentation for SimSiam"""
#     def __init__(self, p=0.5, sigma=[0.1, 2.0]):
#         self.p = p
#         self.sigma = sigma

#     def __call__(self, x):
#         if random.random() < self.p:
#             sigma = random.uniform(self.sigma[0], self.sigma[1])
#             x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
#         return x

# class TrainTransformSimSiam(object):
#     """
#     Official SimSiam augmentation pipeline.
#     Generates two differently augmented views of the same image.
#     """
#     def __init__(self):
#         self.normalize = transforms.Normalize(
#             mean=[0.485, 0.456, 0.406],
#             std=[0.229, 0.224, 0.225]
#         )

#         self.base_transform = transforms.Compose([
#             transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
#             transforms.RandomApply([
#                 transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
#             ], p=0.8),
#             transforms.RandomGrayscale(p=0.2),
#             GaussianBlurSimSiam(p=0.5, sigma=[0.1, 2.0]),
#             transforms.RandomHorizontalFlip(),
#             transforms.ToTensor(),
#             self.normalize
#         ])

#     def __call__(self, sample):
#         view1 = self.base_transform(sample)
#         view2 = self.base_transform(sample)
#         return view1, view2