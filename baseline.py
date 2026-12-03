import random

import torch
import torchattacks
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from config import EPS, ALPHA , STEPS, DEVICE

DECAY = 1.0 #MI-FSGM 
BSR_COPIES = 20 #transformed copies per steps  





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

class BSRMIFGSM:
    def __init__(self, model, eps=EPS, alpha=ALPHA, steps=STEPS, decay=DECAY, copies=BSR_COPIES):
        self.model, self.eps, self.alpha, self.steps = model, eps, alpha, steps
        self.decay, self.copies = decay, copies

    def __call__(self, x, y):
        self.model.eval()   # BatchNorm must use its stored statistics during the attack
        x, y = x.to(DEVICE), y.to(DEVICE)
        d = torch.zeros_like(x)
        momentum = torch.zeros_like(x)

        for _ in range(self.steps): # MI-FGSM loop 
            grad = torch.zeros_like(x)

            for _ in range(self.copies): # make BSR _copies 
                dd = d.clone().requires_grad_(True)
                loss = F.cross_entropy(self.model(bsr(x + dd)), y)
                grad += torch.autograd.grad(loss, dd)[0]
            grad /= self.copies # average the graden over # copies
            
            with torch.no_grad(): # update the momentum 
                momentum = self.decay * momentum + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
                d = (d + self.alpha * momentum.sign()).clamp(-self.eps, self.eps)
                d = (x + d).clamp(0, 1) - x

        return (x + d).detach()


    

BASELINE = {
    "FGSM":          lambda m: torchattacks.FGSM(m, eps=EPS),
    "I-FGSM":        lambda m: torchattacks.BIM(m, eps=EPS, alpha=ALPHA, steps=STEPS),
    "MI-FGSM":       lambda m: torchattacks.MIFGSM(m, eps=EPS, alpha=ALPHA, steps=STEPS, decay=DECAY),
    "DI-TI-MI-FGSM": lambda m: torchattacks.TIFGSM(m, eps=EPS, alpha=ALPHA, steps=STEPS, decay=DECAY,
                                                   len_kernel=7, nsig=3, resize_rate=1.1, diversity_prob=0.5),
    "BSR-MI-FGSM":   lambda m: BSRMIFGSM(m), # Had to read code base off paper since pytorch does have it 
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