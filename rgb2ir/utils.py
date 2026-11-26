import random

import numpy as np
import torch
from matplotlib import cm


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopper:
    def __init__(self, patience=1, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.epochs_without_improvement = 0
        self.best_loss = float("inf")

    def early_stop(self, loss):
        if loss < self.best_loss:
            self.best_loss = loss
            self.epochs_without_improvement = 0
        elif loss > self.best_loss + self.min_delta:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                return True
        return False


def ir_to_uint8(ir):
    mapper = cm.ScalarMappable(cmap="gray")
    mapper.set_clim(float(ir.min()), float(ir.max()))
    return mapper.to_rgba(ir, bytes=True)[..., 0]


def load_state(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
