import torch

def margin_loss(logits,y):
    """
    Docstring for margin_loss
    
    :param logits: Description
    :param y: Description
    """
    other = logits.clone()
    target_logits = torch.gather(logits,1,y.unsqueeze(1)).squeeze(1)
    
    # Removing the true class 
    B = other.shape[0]
    other[torch.arange(B, device=logits.device),y] = float("-inf")

    return target_logits - other.max(dim=1).values
     

def l2_norm(delta):
    """
    Docstring for l2_norm
    
    :param delat: Description
    """
    return torch.linalg.norm(delta.flatten(1),dim=1)


if __name__ == "__main__":
    logits = torch.tensor([[2.0, 5.0, 1.0],
                        [-1.0, -3.0, -2.0]])
    y = torch.tensor([1, 0])
    print(margin_loss(logits, y))          # tensor([3., 1.])

    delta = torch.zeros(2, 3, 224, 224)
    delta[0] = 16/255                      # every pixel at the ε bound
    print(l2_norm(delta))  