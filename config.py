import datetime
import os

import torch


# Every run gets its own timestamped folder under results
RESULTS_ROOT = "results"
RUN_ID = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
RUN_DIR = os.path.join(RESULTS_ROOT, RUN_ID)


def results_dir(*parts):
    """Directory inside this run's results folder (results/<run_id>/parts...), created if missing."""
    path = os.path.join(RUN_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path

def setting_tag(variant, setting):
    """('base', {'N': 20, 'gen': 10, ...}) -> 'base_N20_gen10_...'; one output folder per run."""
    return "_".join([variant] + [f"{k}{v}" for k, v in setting.items()])


OUTPUT_ROOT = "outputs"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Loading in the data sets

IMAGENET = "benjamin-paine/imagenet-1k-256x256"
# CUB-200-2011, as in the paper: 11,788 images, 200 species, official train_test_split.txt
CUB = "bentrevett/caltech-ucsd-birds-200-2011"
CUB_NUM_CLASSES = 200
CUB_MODEL_DIR = "cache/cub_models"   # <name>.pt state_dicts from train_cub.py (torchvision layout, 200 classes)
NIPS17 = "data/nips17"   # NIPS 2017 ImageNet-compatible dev set, the paper's 1000 images
IMAGENET_CACHE = "cache/{model}/imagenet_test_suite.json"
CUB_CACHE = "cache/{model}/caltech_test_suite.json"
NIPS17_CACHE = "cache/{model}/nips17_test_suite.json"
ROBUST_CACHE = "cache/robustbench"
DATA_SIZE = 1000

# Which data set the attack runs use: "imagenet", "nips17" or "cub" (cub needs CUB-trained models)
DATASET = os.environ.get("COMGS_DATASET", "imagenet")
TRACE_IDX = {"imagenet": [2104, 23182, 9363], "nips17": [418], "cub": []}  # image to keep track of in the data set (418 = trench coat)

SURROGATE_MODELS = ["resnet50", "resnext50_32x4d"]
POOL = ["resnet50", "resnext50_32x4d", "wide_resnet50_2", "vgg16_bn", "efficientnet_b0", "regnet_x_400mf"] # Currentlly all CNN 
MAX_EN_SIZE = 3 

# Which datasets to build test suites for / run experiments on: "imagenet", "cub"
ACTIVE_DATASETS = ["imagenet"]


# Baseline 
EPS = 16/255
STEPS = 10 
ALPHA = EPS / STEPS

# Mutations
POP_SIZE = 20
MAX_GEN = 10
NEIGHBORS = 20
KAPPA = 5 # the margin need to fool the model 
ELITE = 10 # # of Pa slots go to the most mutally different solutions

# what each variant turns on; VARIANT picks one row
# See ReadMe for what each of these means 
VARIANTS = {
    "s2q":       dict(select="s2q",  pool=False, ray=False),  
    "s2qB":      dict(select="s2qB", pool=False, ray=False),  
    "FD0":       dict(select="cap",  pool=False, ray=False),  
    "FD0-RS":    dict(select="cap",  pool=True,  ray=False),  
    "FD0-RAYRS": dict(select="cap",  pool=True,  ray=True),   # To be looke at later 
}

VARIANT = os.environ.get("COMGS_VARIANT", "FD0-RS")   # override: COMGS_VARIANT=FD0 python run_comgs.py
SPEC = VARIANTS[VARIANT]      
QUANTIZES = True    # Turn 32 bit to 8 bit this is needed to match L2 on the paper 
# keys match comgs()'s parameter names so comgs(..., **SETTINGS) works
SETTINGS = dict(N=POP_SIZE, gen=MAX_GEN, K=NEIGHBORS, T=STEPS)
TAG = setting_tag(VARIANT, SETTINGS)   #"base_N20_gen10_K20_T10"

SCALES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]   
ETA_SHRINK = 0.5             # AGD shrink rate
MU = 1.0                
HV_REF = (25.0, 0.0)

