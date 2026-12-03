import logging
import random
import time

import torch
import numpy as np

import pymoo 
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from pymoo.operators.crossover.sbx import cross_sbx


from mutation import project, agd, h_msge
from models import Ensemble
from objectives import l2_norm, margin_loss
from config import (POP_SIZE, EPS, MAX_GEN, ETA_SHRINK, SCALES, NEIGHBORS, STEPS, ALPHA, 
                    MU, DEVICE,TRACE_IDX, KAPPA,ELITE,SPEC,MAX_EN_SIZE)

logger = logging.getLogger(__name__)

def init_population(x,pop,eps):
    P = torch.empty(pop, *x.shape, device=x.device).uniform_(-eps, eps)
    return project(x, P, eps)

@torch.no_grad
def evaluate(model,x,y,P):
    f_norm = l2_norm(P)
    logits = model(x+P) # (N,1000)
    f_marg = margin_loss(logits,y.repeat(P.shape[0]))
    
    return torch.stack([f_norm,f_marg],dim=1)


def ranking_and_crowding(F_np):

    fronts = NonDominatedSorting().do(F_np)
    rank = np.zeros(len(F_np))
    crowd = np.zeros(len(F_np))

    for r, front in enumerate(fronts):
        rank[front] = r
        crowd[front] = calc_crowding_distance(F_np[front])

    return rank, crowd

def tournament(F,n_parnets):
    """
    Docstring for tournament
    Return the idx of the winners not the winners

    :param F: Description
    :param n_parnets: number of parents 
    """
    F_np = F.cpu().numpy()
    rank, crowd = ranking_and_crowding(F_np)

    winner = []
    for _ in range(n_parnets):
        a,b = np.random.randint(0,len(rank),2)
        
        if rank[a] < rank[b]:
            temp = a
        elif rank[b] < rank[a]:
            temp = b 
        elif crowd[a] > crowd[b]:  
            temp = a
        else:
            temp = b
        winner.append(temp)

    return torch.tensor(winner)



def sbx(x, parents, eps, eta=15.0, prob_var=0.5, prob_bin=0.5):

    n = parents.shape[0]
    d = parents[0].numel()  
    n_pairs = n // 2 

    X = parents.reshape(n_pairs,2,d).transpose(0, 1).cpu().numpy()
    xl, xu = np.full(d, -eps), np.full(d, eps)
    eta_arr, prob_var_arr, prob_bin_arr = np.full((n_pairs, 1), eta), np.full((n_pairs, 1), prob_var), np.full((n_pairs, 1), prob_bin) 
    Y = cross_sbx(X, xl, xu, eta_arr, prob_var_arr, prob_bin_arr)

    childern = torch.from_numpy(Y.reshape(parents.shape)).float().to(parents.device)

    return project(x,childern,eps) 


def env_select(P,F,N):
    F_np = F.cpu().numpy()

    fronts = NonDominatedSorting().do(F_np)
    keep = []
    for front in fronts:
        if len(front) + len(keep) <= N:
            keep.extend(front)
        else:
            ranking = calc_crowding_distance(F_np[front])
            ranking = np.argsort(-ranking)
            left = N - len(keep)
            keep.extend(front[ranking[:left]])
            break
    keep = torch.tensor(keep,device=P.device)
    return P[keep], F[keep]

def select_s(P,F,N):
    """
    Select the smallest L2 that fools the surrogate model
    """
    f = F.cpu().numpy()
    key = np.where(f[:, 1] < 0, f[:, 0], 1e6 + f[:, 1])
    keep = torch.as_tensor(np.argsort(key, kind="stable")[:N], device=P.device)
    return P[keep], F[keep]

def select_a_s2q(P, F, N):
    """Old Pa survival (s2q): the N lowest f_adv. Kept for comparison."""
    f_adv = F[:, 1].cpu().numpy()
    keep = torch.as_tensor(np.argsort(f_adv, kind="stable")[:N], device=P.device)
    return P[keep], F[keep]

def fill(keep, f, N):
    """Top up the kept indices with the lowest f_adv among the rest."""
    rest = [i for i in np.argsort(f[:, 1], kind="stable") if i not in set(keep)]
    return list(keep) + rest[:N - len(keep)]

def crowd(cand, F, n):
    """Pick n of the candidate indices by NSGA-II rank + crowding (env_select)."""
    if n <= 0 or len(cand) == 0:
        return []
    idx = torch.as_tensor(cand, device=F.device)
    return env_select(idx, F[idx], min(n, len(cand)))[0].tolist()


def select_cap(P,F,N):
    """De-overfit Pa survival: f_adv <= -KAPPA counts as fooled enough; keep ELITE most different
    deep solutions (max-min cosine), fill the rest by rank + crowding on capped margins"""

    f = F.cpu().numpy()
    L2, f_adv = f[:,0], f[:,1]

    fool_depth = np.flatnonzero(f_adv <= -KAPPA)

    # keep the most differnt pattern on the image
    keep = []
    if len(fool_depth):
        vecs = torch.nn.functional.normalize(P[fool_depth].flatten(1).float(),dim=1)
        cos = (vecs @ vecs.T).cpu().numpy()
        chosen = [int(np.argmin(L2[fool_depth]))]
        while len(chosen) < min(ELITE, len(fool_depth)): # there may not be enough that fooled the model
            closet = cos[:,chosen].max(axis=1)
            closet[chosen] = np.inf
            chosen.append(int(np.argmin(closet)))
        keep = fool_depth[chosen].tolist()

    F_capped = F.clone()
    F_capped[:,1] = F_capped[:,1].clamp_min(-KAPPA) # all values below beceme kappa 
    fooled = np.flatnonzero(f_adv < 0)
    rest = [i for i in fooled if i not in set(keep)]
    keep = keep + crowd(rest,F_capped, N - len(keep))

    keep = torch.as_tensor(fill(keep,f,N),device=P.device)
    return P[keep], F[keep]


def select_a(P, F, N, elite=10):
    """
    Pa survival: among solutions that fool the surrogate (f_adv < 0), keep the `elite`
    lowest f_adv, then fill the rest by rank + crowding so the front stays spread.
    If fewer than N fool the surrogate, fill with the lowest f_adv.
    """
    f = F.cpu().numpy()
    fool = np.flatnonzero(f[:, 1] < 0)
    ranked = fool[np.argsort(f[fool, 1], kind="stable")].tolist()
    keep = ranked[:elite] + crowd(ranked[elite:], F, N - min(elite, len(ranked)))
    keep = torch.as_tensor(fill(keep, f, N), device=P.device)
    return P[keep], F[keep]

# Pa selection choices 
SELECT_A = {"s2q": select_a_s2q, "s2qB": select_a, "cap": select_cap}

def pick_model(x,y,Ps,Pa,pool):
    k = np.random.randint(1,MAX_EN_SIZE + 1)
    pick = np.random.choice(len(pool), k, replace=False)
    model = Ensemble([pool[j] for j in pick])
    return model ,evaluate(model, x, y, Ps), evaluate(model, x, y, Pa)

def comgs(model,x,y, N = POP_SIZE, gen = MAX_GEN, K = NEIGHBORS, T = STEPS, trace = False, pool = False):
    
    base = model 

    Ps = init_population(x,N ,EPS)
    Pa = init_population(x,N,EPS)

    Fs = evaluate(model,x,y,Ps) 
    Fa = evaluate(model,x,y,Pa)

    history_a, history_s = [Fa.cpu()], [Fs.cpu()]
    snapshots = []
    if trace:
        snapshots.append({"gen": 0, "Pa": Pa.half().cpu(), "Ps": Ps.half().cpu()})

    # which selection Pa should be Pick This was not defined in the paper 
    # this one thing that was test on differnt ones
    select_pa = SELECT_A[SPEC["select"]]

    for i in range(gen):

        if pool:
           model, Fs, Fa = pick_model(x,y,Ps,Pa,pool)

        Ms = Ps[tournament(Fs,N)]
        Ma = Pa[tournament(Fa,N)]

        Os_prime = sbx(x,Ms,EPS)
        Oa_prime = sbx(x,Ma,EPS)

        Os = agd(x,Os_prime,ETA_SHRINK,EPS)
        Oa = h_msge(model,x,y,Oa_prime,SCALES,EPS,K,T,ALPHA,MU)
        F_Os, F_Oa = evaluate(model,x,y,Os), evaluate(model,x,y,Oa)

        Us, F_Us = torch.cat([Os, Oa]), torch.cat([F_Os, F_Oa])        
        Ps, Fs = select_s(torch.cat([Ps, Us]), torch.cat([Fs, F_Us]), N)
        Pa, Fa = select_pa(torch.cat([Pa, Us]), torch.cat([Fa, F_Us]), N)

        history_a.append(Fa.cpu()); history_s.append(Fs.cpu())
        if trace:
            snapshots.append({"gen": i + 1 , "Pa": Pa.half().cpu(), "Ps": Ps.half().cpu()})


    if pool:
        Fs, Fa = evaluate(base, x, y, Ps), evaluate(base, x, y, Pa)
        
    return {"Pa": Pa, "Fa": Fa, "Ps": Ps, "Fs": Fs,
            "history_a": history_a, "history_s": history_s,
            "snapshots": snapshots}
 


if __name__ == "__main__":

    from models import load_surrogate
    from baseline import BASELINE
    from data import get_imagenet_val, get_test_suit, load_images, build_transform
    from config import IMAGENET_CACHE, SEED, DATA_SIZE

    model = load_surrogate("resnet50")
    dataset = get_imagenet_val()
    indices = get_test_suit(get_imagenet_val, model, IMAGENET_CACHE.format(model="resnet50"), SEED, DATA_SIZE)
    xs, ys = load_images(dataset, indices[:8], build_transform(model.transform))

    x = xs[0].to(DEVICE)    
    y = ys[0].to(DEVICE)

    # P = init_population(x, 20, EPS)
    # print("P shape:", P.shape)                                   # (20, 3, 224, 224)
    # print("within eps:", (P.abs().max() <= EPS + 1e-6).item())   # True
    # print("valid image:", ((x + P) >= 0).all().item() and ((x + P) <= 1).all().item())  # True

    # # evaluate
    # F = evaluate(model, x, y, P)
    # print("F shape:", F.shape)                                   # (20, 2)
    # print(F[:3])     


    # F = torch.tensor([[1, 5], [2, 3], [3, 1], [2, 4], [4, 4]], dtype=torch.float)
    # P = torch.arange(5).float().view(5, 1, 1, 1)     # fake "perturbations" labeled 0..4
    # P_new, F_new = env_select(P, F, 4)
    # print(P_new.flatten())    # 0, 1, 2, 3   → all of rank 0, then rank 1
    # P_new, F_new = env_select(P, F, 2)
    # print(P_new.flatten())  

    # F = torch.tensor([[1, 5], [2, 3], [3, 1], [2, 4], [4, 4]], dtype=torch.float)
    # idx = tournament(F, 1000)
    # print(torch.bincount(idx, minlength=5))

    # x = torch.rand(3, 224, 224)
    # parents = init_population(x, 4, EPS)
    # kids = sbx(x, parents, EPS)
    # print(kids.shape)                                   # (4, 3, 224, 224)
    # print((kids.abs().max() <= EPS + 1e-6).item())      # True
    # print((kids != parents).float().mean().item())

    idx = []

    Pa, Fa = comgs(model, x, y, N=4, gen=2,trace=(idx in TRACE_IDX))       # plus K=2, T=2 if you add them as params
    print(Pa.shape, Fa.shape)                          # (4, 3, 224, 224), (4, 2)
    print(Fa)                                          # some rows with f_adv < 0 → fooled
    print((Pa.abs().max() <= EPS + 1e-6).item())