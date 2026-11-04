
import random

import torch  
from config import EPS, QUANTIZES
from objectives import l2_norm,margin_loss

def smoothed_grad(model,x,y,delta,R,sample):

    # equation 6
    xi = torch.empty(sample, *delta.shape, device=delta.device).uniform_(-R, R)
    d = (delta + xi).detach().requires_grad_(True) 
    loss = margin_loss(model(d+x),y.repeat(sample)).sum()
    grad = torch.autograd.grad(loss,d)[0]
    return grad.mean(dim=0)
        
def h_msge(model,x,y,P,S,eps,samples,T,alpha,mu):
    out = []
    for delta in P:
        R = random.choice(S) * eps
        m = torch.zeros_like(delta)
        for i in range(T):
            g = smoothed_grad(model=model,x=x,y=y,delta=delta,R=R,sample=samples)
            # equation 7 
            m = mu * m + g / (g.abs().sum() + 1e-12)
            delta = project(x,delta - alpha * m.sign(),eps)
        out.append(delta.detach())
    return torch.stack(out) 


def project(x,delta,eps):
    delta = delta.clamp(-eps,eps)
    adv = torch.clip(x + delta,0,1)
    delta = adv - x 
    if QUANTIZES: 
        delta = torch.round(delta * 255) / 255 
    return delta

def agd(x,pop,eps_shrink,eps):
    temp = pop
    delta = pop - eps_shrink * temp
    return project(x=x,delta=delta,eps=eps) 


if __name__ == "__main__":
    from models import load_surrogate
    from data import get_imagenet_val, get_test_suit, load_images, build_transform 
    from comgs import init_population
    from config import DEVICE, IMAGENET_CACHE, SEED, DATA_SIZE, SCALES, ALPHA, MU

    x = torch.rand(3,224,224)
    P = project(x,(torch.rand(4,3,224,224) * 2 - 1) * EPS, EPS)
    agd_out = agd(x,P,0.5,EPS)
    print(l2_norm(agd_out) / l2_norm(P))

      # --- real model + one correctly classified image ---
    model = load_surrogate("resnet50")
    dataset = get_imagenet_val()
    indices = get_test_suit(get_imagenet_val, model, IMAGENET_CACHE.format(model="resnet50"), SEED, DATA_SIZE)
    xs, ys = load_images(dataset, indices[:1], build_transform(model.transform))
    x = xs[0].to(DEVICE)         
    y = ys[0].to(DEVICE)          

    delta = torch.zeros_like(x)
    g = smoothed_grad(model, x, y, delta, R=EPS, sample=4)
    print("grad shape:", g.shape)                        
    print("nonzero:", g.abs().sum().item() > 0)          

    # --- direction check: stepping against g should LOWER the margin ---
    with torch.no_grad():
        before = margin_loss(model((x + delta).unsqueeze(0)), y.view(1))
        after = margin_loss(model((x + delta - 0.01 * g.sign()).unsqueeze(0)), y.view(1))
    print("margin before/after:", before.item(), after.item())

    P = init_population(x, 2, EPS)
    with torch.no_grad():
        before = margin_loss(model(x + P), y.repeat(2))
    P2 = h_msge(model, x, y, P, SCALES, EPS, samples=4, T=5, alpha=ALPHA, mu=MU)
    with torch.no_grad():
        after = margin_loss(model(x + P2), y.repeat(2))

    print("shape:", P2.shape)                              # (2, 3, 224, 224)
    print("within eps:", (P2.abs().max() <= EPS + 1e-6).item())
    print("margin before:", before.tolist())               # positive
    print("margin after: ", after.tolist())                # much lower, likely negative


