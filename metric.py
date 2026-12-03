import torch
import lpips
from skimage.metrics import structural_similarity
from config import DEVICE
from objectives import margin_loss


_lpips = None 

@torch.no_grad()
def attack_success_rate(target,x,delta,y,batch_size=32):

    wrong = 0 
    for chunk in range(0,len(x),batch_size):
        x_adv = (x[chunk : chunk+batch_size] + delta[chunk : chunk+batch_size]).to(DEVICE)
        yb = y[chunk : chunk+batch_size].to(DEVICE)
        preds = target(x_adv).argmax(1)
        wrong += (preds != yb).sum().item()

    return wrong / len(x)

def _lpips_model():
    global _lpips
    if _lpips is None:
        _lpips = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
    return _lpips

@torch.no_grad()
def visibility(x,deltas):
    x = x.float().to(DEVICE)
    x_adv = (x + deltas.float().to(DEVICE)).clamp(0, 1)
    d = x_adv - x

    lp = _lpips_model()(x_adv, x.expand_as(x_adv), normalize=True).flatten()
    mse = d.pow(2).flatten(1).mean(1).clamp_min(1e-12)

    x_np = x.permute(1, 2, 0).cpu().numpy()
    ssim = [structural_similarity(x_np, a.permute(1, 2, 0).cpu().numpy(), channel_axis=2, data_range=1.0)
            for a in x_adv]

    return {"L2": d.flatten(1).norm(dim=1).tolist(),
            "Linf255": (d.flatten(1).abs().max(1).values * 255).tolist(),
            "LPIPS": lp.tolist(),
            "SSIM": ssim,
            "PSNR": (10 * torch.log10(1 / mse)).tolist()}


@torch.no_grad()
def front_eval(target,x,Pa,y):
    """
    Docstring for front_eval
    
    :param traget: Description
    :param x: Description
    :param Pa: on cpu
    :param y: Description
    """

    Pa = Pa.to(DEVICE)
    x = x.to(DEVICE)

    predict = target(x + Pa).argmax(1)
    n_fooled = (predict != y).sum().item()
    fooled = n_fooled > 0 
    return n_fooled, fooled

@torch.no_grad()
def solution_eval(target,x,Pa,y):

    Pa = Pa.to(DEVICE)
    x = x.to(DEVICE)
    y = torch.as_tensor(y, device=DEVICE)

    predict = target((x + Pa).clamp(0, 1)) 
    n_fooled = (predict.argmax(1) != y)
    margin = margin_loss(predict,y.repeat(Pa.shape[0]))
    return n_fooled.cpu(), margin.cpu()

if __name__ == "__main__":
    from models import load_surrogate, load_target
    from baseline import BASELINE, run_attack
    from data import get_imagenet_val, get_test_suit, load_images, build_transform
    from config import IMAGENET_CACHE, SEED, DATA_SIZE

    from results import load_result, result_path
    from plotting import load_clean

    surrogate = load_surrogate("resnet50")
    dataset = get_imagenet_val()
    indices = get_test_suit(get_imagenet_val, surrogate, IMAGENET_CACHE.format(model="resnet50"), SEED, DATA_SIZE)
    x, y = load_images(dataset, indices[:8], build_transform(surrogate.transform))

    delta = run_attack(BASELINE["I-FGSM"](surrogate), x, y)
    target = load_target("densenet121")

    # print("clean error  (DenseNet):", attack_success_rate(target, x, torch.zeros_like(x), y))
    # print("white-box ASR (Res50):  ", attack_success_rate(surrogate, x, delta, y))
    # print("transfer ASR (DenseNet):", attack_success_rate(target, x, delta, y))

    rec = load_result(result_path("comgs", "base_N20_gen10_K20_T10","resnet50", "imagenet", 2104))
    x1 = load_clean(rec["idx"])
    print("surrogate:", front_eval(surrogate, x1, rec["Pa"], rec["label"]))   # should fool: 8 of 10
    print("densenet: ", front_eval(target, x1, rec["Pa"], rec["label"])) 

    print(solution_eval(target, x, torch.zeros(1, *x1.shape), y))
    print("front:", solution_eval(target, x1, rec["Pa"], rec["label"]))
