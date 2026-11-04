import logging

import torch
import torchvision
from robustbench.utils import load_model

from config import DEVICE, ROBUST_CACHE
logger = logging.getLogger(__name__)


class SurrogateModel(torch.nn.Module):
    """Wraps a torchvision classifier with its matching preprocessing and a predict(."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        logger.info("Loading surrogate model %s on %s", name, DEVICE)
        weights = torchvision.models.get_model_weights(name).DEFAULT
        self.transform = weights.transforms()
        self.model = torchvision.models.get_model(name, weights=weights).to(DEVICE).eval()
        
        self.mean = torch.tensor(self.transform.mean, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(self.transform.std, device=DEVICE).view(1, 3, 1, 1)
        logger.info("Loaded surrogate model %s", name)

    @torch.no_grad()
    def predict(self, image):
        """
        Predict a single image 
        
        :param image: A single image 
        """
        x = self.transform(image).unsqueeze(0).to(DEVICE)
        logits = self.model(x)
        return logits.argmax(dim=1).item() 
    
    def forward(self,x):
        x = (x - self.mean) / self.std
        return self.model(x)
        

def load_surrogate(name):
    return SurrogateModel(name).eval()


def load_robust(name, model_dir=ROBUST_CACHE):
    """RobustBench ImageNet L-inf model; takes [0,1] input, normalizes internally."""
    logger.info("Loading robust model %s on %s", name, DEVICE)
    model = load_model(model_name=name, dataset="imagenet", threat_model="Linf", model_dir=model_dir)
    model = model.to(DEVICE).eval()
    model.name = name
    logger.info("Loaded robust model %s", name)
    return model


TARGET = {
    "mobilenet_v2": lambda: load_surrogate("mobilenet_v2"),
    "resnet50": lambda: load_surrogate("resnet50"),
    "densenet121": lambda: load_surrogate("densenet121"),
    "resnext50_32x4d": lambda: load_surrogate("resnext50_32x4d"),
    "regnet_x_400mf": lambda: load_surrogate("regnet_x_400mf"),
    # ViTs
    "vit_b_16": lambda: load_surrogate("vit_b_16"),
    "swin_t": lambda: load_surrogate("swin_t"),
    # "deit_s":          
    # # MLPs
    # "mixer_b":         
    # "resmlp":
    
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