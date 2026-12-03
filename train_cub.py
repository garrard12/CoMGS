"""
Fine-tune ImageNet models on CUB-200-2011 (the paper's "CUB-trained models", Supp. Table S-I).

    python train_cub.py resnet50 resnext50_32x4d                                  # torchvision CNNs (SGD)
    python train_cub.py timm:deit3_small_patch16_224.fb_in1k --opt adamw --lr 1e-4 # ViTs / MLPs (AdamW)

How it works (transfer learning):
  1. Start from the model's ImageNet weights: it already knows edges, textures, feathers, beaks.
  2. Replace the final 1000-way layer with a fresh 200-way layer (one output per bird species).
  3. Train everything on the 5,994 CUB train images. The new head gets a 10x larger learning rate
     because it starts from random; the backbone only needs small adjustments.
  4. After each epoch, measure accuracy on the 5,794 CUB test images (the split the attack test suite
     is drawn from) and keep the best epoch, as the paper reports "Best Val. Acc.".

Writes CUB_MODEL_DIR/<name>.pt (state_dict, 200 classes) and <name>.json (per-epoch log + normalization).

Settings used for the models in cache/cub_models (78.7-88.1% test accuracy):
    CNNs                 --epochs 30                       (SGD, lr 0.01)
    ViTs, MLPs, EVA-02   --opt adamw --lr 1e-4
    EVA02-L              --opt adamw --lr 1e-4 --bs 16 --epochs 10   (memory and time)
"""
import argparse
import json
import os
import time

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from datasets import load_dataset

from config import CUB, CUB_NUM_CLASSES, CUB_MODEL_DIR, DEVICE, SEED

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet stats the torchvision backbones use

# Training: random crops + flips + colour jitter, so the model can't memorise exact pixels (~30 images per class)
TRAIN_TF = [T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor()]
# Evaluation: resize 256 -> centre crop 224, the same preprocessing the attack pipeline uses
TEST_TF = [T.Resize(256), T.CenterCrop(224), T.ToTensor()]


class HFImages(torch.utils.data.Dataset):
    """Wrap a Hugging Face split so a DataLoader gets (tensor, label)."""
    def __init__(self, split, tf):
        self.split, self.tf = split, tf

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        row = self.split[i]
        return self.tf(row["image"].convert("RGB")), row["label"]     # some CUB images are greyscale


def new_head(model, n_classes):
    """Swap a torchvision model's final layer for an n_classes one; returns that layer's parameters."""
    for attr in ["fc", "classifier", "heads", "head"]:
        if hasattr(model, attr):
            layer = getattr(model, attr)
            if isinstance(layer, nn.Linear):
                setattr(model, attr, nn.Linear(layer.in_features, n_classes))
                return list(getattr(model, attr).parameters())
            layer[-1] = nn.Linear(layer[-1].in_features, n_classes)   # Sequential: densenet, mobilenet, vgg, vit
            return list(layer[-1].parameters())
    raise ValueError("don't know where the classifier is for this model")


def build(name, n_classes):
    """'resnet50' -> torchvision; 'timm:<name>' -> timm. Returns model, head params, (mean, std)."""
    if name.startswith("timm:"):
        import timm
        kw = dict(img_size=224) if "eva" in name else {}    # EVA-02 is 336/448 natively; resample to the attack's 224
        model = timm.create_model(name[5:], pretrained=True, num_classes=n_classes, **kw)   # timm resets the head
        cfg = timm.data.resolve_data_config({}, model=model)
        return model, list(model.get_classifier().parameters()), (tuple(cfg["mean"]), tuple(cfg["std"]))
    model = torchvision.models.get_model(name, weights="DEFAULT")
    return model, new_head(model, n_classes), (MEAN, STD)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = n = 0
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return correct / n


def train(name, epochs, bs, lr, opt_name="sgd"):
    torch.manual_seed(SEED)
    ds = load_dataset(CUB)

    # 1 + 2: ImageNet-pretrained backbone, new 200-way head; the model's own normalization
    model, head, (mean, std) = build(name, CUB_NUM_CLASSES)
    train_dl = DataLoader(HFImages(ds["train"], T.Compose(TRAIN_TF + [T.Normalize(mean, std)])), bs, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    test_dl = DataLoader(HFImages(ds["test"], T.Compose(TEST_TF + [T.Normalize(mean, std)])), 128,
                         num_workers=4, persistent_workers=True)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    model.to(DEVICE)
    name = name.replace("timm:", "").split(".")[0]          # file name, e.g. deit3_small_patch16_224

    # 3: head at 10x lr, one-cycle cosine schedule. SGD + Nesterov for CNNs, AdamW for ViTs / MLPs
    groups = [{"params": backbone, "lr": lr}, {"params": head, "lr": lr * 10}]
    opt = (torch.optim.AdamW(groups, weight_decay=0.05) if opt_name == "adamw" else
           torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-4, nesterov=True))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 10], total_steps=epochs * len(train_dl),
                                                pct_start=0.1, anneal_strategy="cos")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler()                          # mixed precision: ~2x faster

    os.makedirs(CUB_MODEL_DIR, exist_ok=True)
    log, best = [], 0.0
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)

        # 4: test accuracy, keep the best epoch
        acc = evaluate(model, test_dl)
        log.append(dict(epoch=ep, loss=tot / n, train_acc=correct / n, test_acc=acc, sec=time.time() - t0))
        saved = acc > best
        if saved:
            best = acc
            torch.save(model.state_dict(), os.path.join(CUB_MODEL_DIR, f"{name}.pt"))
        print(f"[{name}] epoch {ep:2d}/{epochs}  loss {tot/n:.3f}  train {correct/n:6.2%}  test {acc:6.2%}  "
              f"({time.time()-t0:.0f}s){'  *saved*' if saved else ''}", flush=True)
        with open(os.path.join(CUB_MODEL_DIR, f"{name}.json"), "w") as f:
            json.dump(dict(model=name, best_test_acc=best, mean=mean, std=std, optimizer=opt_name, lr=lr, epochs=log), f, indent=1)
    print(f"[{name}] best test accuracy {best:.2%}", flush=True)


if __name__ == "__main__":                    # guard needed for DataLoader workers on Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--opt", choices=["sgd", "adamw"], default="sgd")
    a = ap.parse_args()
    for m in a.models:
        train(m, a.epochs, a.bs, a.lr, a.opt)
