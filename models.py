import logging
import os

import torch
import torch.nn.functional as F
import torchvision
from robustbench.utils import load_model

import timm

from config import DEVICE, ROBUST_CACHE, DATASET, CUB_MODEL_DIR, CUB_NUM_CLASSES
logger = logging.getLogger(__name__)


class TimmModel(torch.nn.Module):

    def __init__(self, name, dataset=DATASET):
        super().__init__()

        self.name = name
        if dataset == "cub":
            # CUB-trained weights from train_cub.py: 200-way head; EVA-02 was fine-tuned at 224
            path = os.path.join(CUB_MODEL_DIR, name.split(".")[0] + ".pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"No CUB-trained weights for {name} at {path} (train it with train_cub.py)")
            kw = dict(img_size=224) if "eva" in name else {}
            model = timm.create_model(name, pretrained=False, num_classes=CUB_NUM_CLASSES, **kw)
            model.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            model = timm.create_model(name, pretrained=True)
        self.model = model.to(DEVICE).eval()
        con_fig = timm.data.resolve_data_config({}, model=self.model)   # same mean/std as training (checked)

        self.mean = torch.tensor(con_fig["mean"],device=DEVICE).view(1,3,1,1)
        self.std = torch.tensor(con_fig["std"],device=DEVICE).view(1,3,1,1)
        self.size = None if dataset == "cub" else con_fig["input_size"][-1]   # ImageNet EVA runs at 448/560

    def forward(self,x):
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(x, size=self.size, mode="bicubic", align_corners=False)
        return self.model((x - self.mean) / self.std)


class SurrogateModel(torch.nn.Module):
    """Wraps a torchvision classifier with its matching preprocessing and a predict(."""

    def __init__(self, name, dataset=DATASET):
        super().__init__()
        self.name = name
        logger.info("Loading surrogate model %s (%s weights) on %s", name, dataset, DEVICE)
        weights = torchvision.models.get_model_weights(name).DEFAULT
        self.transform = weights.transforms()   # same resize/crop/normalization for CUB models
        if dataset == "cub":
            # Paper: models trained on the CUB train split, 200-way head
            path = os.path.join(CUB_MODEL_DIR, f"{name}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"No CUB-trained weights for {name} at {path} (train it with train_cub.py)")
            model = torchvision.models.get_model(name, num_classes=CUB_NUM_CLASSES)
            model.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            model = torchvision.models.get_model(name, weights=weights)
        self.model = model.to(DEVICE).eval()

        self.mean = torch.tensor(self.transform.mean, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(self.transform.std, device=DEVICE).view(1, 3, 1, 1)
        logger.info("Loaded surrogate model %s", name)

    @torch.no_grad()
    def predict(self, image):
        """
        Predict a single image 
        
        :param image: A single image 
        """
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)   # some CUB images are grayscale
        logits = self.model(x)
        return logits.argmax(dim=1).item() 
    
    def forward(self,x):
        x = (x - self.mean) / self.std
        return self.model(x)

class Ensemble(torch.nn.Module):

    def __init__(self,models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)   
        self.name = "+".join(i.name for i in models)
        self.eval()   # start in eval mode like the models inside; otherwise torchattacks restores "train" and BatchNorm breaks

    def forward(self, x):
        """
        averaging the logist makes it seem like only doing one model to everything else

        return shape (N,1000)
        """
        return torch.stack([m(x) for m in self.models]).mean(0)


def load_surrogate(name, dataset=DATASET):
    """ImageNet weights by default; CUB-trained weights when dataset == "cub" (e.g. COMGS_DATASET=cub)."""
    return SurrogateModel(name, dataset).eval()


def load_robust(name, model_dir=ROBUST_CACHE):
    """RobustBench ImageNet L-inf model; takes [0,1] input, normalizes internally."""
    logger.info("Loading robust model %s on %s", name, DEVICE)
    model = load_model(model_name=name, dataset="imagenet", threat_model="Linf", model_dir=model_dir)
    model = model.to(DEVICE).eval()
    model.name = name
    logger.info("Loaded robust model %s", name)
    return model


TARGET = {
    #CNN
    "mobilenet_v2": lambda: load_surrogate("mobilenet_v2"),
    "resnet50": lambda: load_surrogate("resnet50"),
    "densenet121": lambda: load_surrogate("densenet121"),
    "resnext50_32x4d": lambda: load_surrogate("resnext50_32x4d"),
    "regnet_x_400mf": lambda: load_surrogate("regnet_x_400mf"),

    # ViTs
    "vit_b_16": lambda: load_surrogate("vit_b_16"),
    "swin_t": lambda: load_surrogate("swin_t"),
    "swin_tiny": lambda: TimmModel("swin_tiny_patch4_window7_224.ms_in1k"),
    "deit_s":    lambda: TimmModel("deit3_small_patch16_224.fb_in1k"),
        
    # MLPs
    "mixer_b16": lambda: TimmModel("mixer_b16_224.goog_in21k_ft_in1k"),
    "resmlp_12": lambda: TimmModel("resmlp_12_224.fb_in1k"),

    # EVA-02 (CUB targets; fine-tuned at 224 by train_cub.py)
    "eva02_t": lambda: TimmModel("eva02_tiny_patch14_336.mim_in22k_ft_in1k"),
    "eva02_s": lambda: TimmModel("eva02_small_patch14_336.mim_in22k_ft_in1k"),
    "eva02_b": lambda: TimmModel("eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"),
    "eva02_l": lambda: TimmModel("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"),
    "eva_g":   lambda: TimmModel("eva_giant_patch14_560.m30m_ft_in22k_in1k"),
    
    # Robust models 
    "Salman2020Do_R50": lambda: load_robust("Salman2020Do_R50"),
    "Engstrom2019Robustness": lambda: load_robust("Engstrom2019Robustness"),
    "Wong2020Fast": lambda: load_robust("Wong2020Fast"),
    "Salman2020Do_50_2": lambda: load_robust("Salman2020Do_50_2"),   # Wide-ResNet-50-2
}

def load_target(name):
    if name not in TARGET:
        raise ValueError(f"Unknown target {name!r}. Options: {list(TARGET)}")
    return TARGET[name]()

if __name__ == "__main__":
    t = load_target("Salman2020Do_R50")
    print(t.name, t.training)