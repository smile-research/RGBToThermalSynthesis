import torch
from torch import nn

mse = nn.MSELoss()


def weighted_l1_loss(generated, target, weight_map):
    return (torch.abs(generated - target) * weight_map).sum() / weight_map.sum()


def generator_loss(disc_on_fake, generated, target, weight_map, l1_lambda=100.0):
    adversarial = mse(disc_on_fake, torch.ones_like(disc_on_fake))
    l1 = weighted_l1_loss(generated, target, weight_map)
    return adversarial + l1_lambda * l1, adversarial, l1


def discriminator_loss(disc_on_real, disc_on_fake):
    real = mse(disc_on_real, torch.ones_like(disc_on_real))
    fake = mse(disc_on_fake, torch.zeros_like(disc_on_fake))
    return 0.5 * (real + fake)
