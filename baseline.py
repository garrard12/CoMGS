import random

import torch
import torchattacks
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from config import EPS, ALPHA , STEPS, DEVICE

DECAY = 1.0 #MI-FSGM 
BSR_COPIES = 20 #transformed copies per steps
DI_PROB, DI_OUT = 0.5, 246   # DI (Xie 2019): p=0.5, resize to [224, 246), pad to 246, resize back
TI_LEN, TI_NSIG = 7, 3       # TI (Dong 2019): 7x7 Gaussian





def _split(n, k):
    cuts = sorted(random.sample(range(1,n),k-1))
    return [ b - a for a,b in zip([0] + cuts, cuts + [n])]

def bsr(x,blocks=3,angle=24):
    """
        Use papers setting arXiv 2308.10299
    """
    dims = [2, 3]
    random.shuffle(dims)
    strips = list(torch.split(x, _split(x.shape[dims[0]], blocks), dim=dims[0]))
    random.shuffle(strips)
    rows = []
    for s in strips:
        parts = list(torch.split(s, _split(s.shape[dims[1]], blocks), dim=dims[1]))
        random.shuffle(parts)
        parts = [TF.rotate(p,random.uniform(-angle, angle), interpolation=TF.InterpolationMode.BILINEAR)
                 for p in parts]
        rows.append(torch.cat(parts, dim=dims[1]))
    return torch.cat(rows, dim=dims[0])

def di(x, p=DI_PROB, out=DI_OUT):
    if random.random() >= p:
        return x
    h = x.shape[-1]
    r = random.randint(h, out - 1)
    x = F.interpolate(x, size=(r, r), mode="nearest")
    top, left = random.randint(0, out - r), random.randint(0, out - r)
    x = F.pad(x, (left, out - r - left, top, out - r - top))
    return F.interpolate(x, size=(h, h), mode="bilinear", align_corners=False)  # resize back (torchattacks does not)

def ti_kernel(k=TI_LEN, nsig=TI_NSIG):
    ax = torch.linspace(-nsig, nsig, k)
    g = torch.exp(-ax ** 2 / 2)
    g2 = torch.outer(g, g)
    return (g2 / g2.sum()).expand(3, 1, k, k).contiguous().to(DEVICE)

class TransformMIFGSM:
    # BSR: transform=bsr, copies=20.   DI-TI: transform=di, copies=1, ti=True
    def __init__(self, model, transform, copies=1, ti=False, eps=EPS, alpha=ALPHA, steps=STEPS, decay=DECAY):
        self.model, self.transform, self.copies = model, transform, copies
        self.eps, self.alpha, self.steps, self.decay = eps, alpha, steps, decay
        self.kernel = ti_kernel() if ti else None

    def __call__(self, x, y):
        self.model.eval()   # BatchNorm must use its stored statistics during the attack
        x, y = x.to(DEVICE), y.to(DEVICE)
        d = torch.zeros_like(x)
        momentum = torch.zeros_like(x)

        for _ in range(self.steps): # MI-FGSM loop
            grad = torch.zeros_like(x)

            for _ in range(self.copies): # transformed copies
                dd = d.clone().requires_grad_(True)
                loss = F.cross_entropy(self.model(self.transform(x + dd)), y)
                grad += torch.autograd.grad(loss, dd)[0]
            grad /= self.copies # average the graden over # copies
            if self.kernel is not None: # TI: smooth the gradient
                grad = F.conv2d(grad, self.kernel, padding=self.kernel.shape[-1] // 2, groups=3)

            with torch.no_grad(): # update the momentum 
                momentum = self.decay * momentum + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
                d = (d + self.alpha * momentum.sign()).clamp(-self.eps, self.eps)
                d = (x + d).clamp(0, 1) - x

        return (x + d).detach()


    

BASELINE = {
    "FGSM":          lambda m: torchattacks.FGSM(m, eps=EPS),
    "I-FGSM":        lambda m: torchattacks.BIM(m, eps=EPS, alpha=ALPHA, steps=STEPS),
    "MI-FGSM":       lambda m: torchattacks.MIFGSM(m, eps=EPS, alpha=ALPHA, steps=STEPS, decay=DECAY),
    "DI-TI-MI-FGSM": lambda m: TransformMIFGSM(m, di, copies=1, ti=True),  # torchattacks' DI does not resize back to 224
    "BSR-MI-FGSM":   lambda m: TransformMIFGSM(m, bsr, copies=BSR_COPIES),  # BSR has no torchattacks version
}

def run_attack(attack,x,y,batch_size=32):

    deltas = []
    for chunk in range(0,len(x),batch_size):
        xb = x[chunk : chunk + batch_size].to(DEVICE)
        yb = y[chunk : chunk + batch_size].to(DEVICE)
        x_adv = attack(xb,yb)
        deltas.append((x_adv - xb).cpu())

    return torch.cat(deltas, dim=0)



if __name__ == "__main__":
    from models import load_surrogate
    from data import get_imagenet_val, get_test_suit, load_images, build_transform
    from config import DEVICE, IMAGENET_CACHE, SEED, DATA_SIZE

    m = load_surrogate("resnet50")
    dataset = get_imagenet_val()
    indices = get_test_suit(get_imagenet_val, m, IMAGENET_CACHE.format(model="resnet50"), SEED, DATA_SIZE)
    x, y = load_images(dataset, indices[:8], build_transform(m.transform))

    delta = run_attack(BASELINE["I-FGSM"](m), x, y, batch_size=4)
    print(delta.shape)                                
    print(delta.abs().max().item() <= EPS + 1e-6)     
    with torch.no_grad():
        print("surrogate ASR:", (m((x + delta).to(DEVICE)).argmax(1).cpu() != y).float().mean().item()) 
    print(m.training) 