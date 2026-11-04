import torch
import torchattacks

from config import EPS, ALPHA , STEPS, DEVICE

BASELINE = {
    "FGSM" : lambda m: torchattacks.FGSM(m,eps=EPS),
    "I-FGSM": lambda m: torchattacks.BIM(m,eps=EPS,alpha=ALPHA,steps=STEPS)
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