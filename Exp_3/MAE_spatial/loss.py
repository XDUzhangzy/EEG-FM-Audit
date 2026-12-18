import torch
import torch.nn.functional as F
def masked_mse_loss(pred,target,mask):
    loss=F.mse_loss(pred.float(),target.float(),reduction="none").mean(-1); mask=mask.to(loss.dtype); return (loss*mask).sum()/mask.sum().clamp_min(1.0)
