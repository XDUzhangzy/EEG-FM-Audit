import torch
import torch.nn as nn
from loss import masked_mse_loss
from utils.checkpoint_masking import build_mask, resolve_mask_strategy

class MAEPretrainingTask(nn.Module):
    def __init__(self,backbone,cfg):
        super().__init__(); self.backbone=backbone; self.mask_ratio=float(cfg["mask_ratio"]); self.mask_strategy=resolve_mask_strategy(cfg); self.mask_span=int(cfg.get("mask_span",1))
    def forward(self,signal,mask=None,mask_generator=None):
        t=signal.shape[-1]//self.backbone.patch_size
        if mask is None: mask=build_mask(signal.shape[0],signal.shape[1],t,self.mask_ratio,self.mask_strategy,signal.device,self.mask_span,mask_generator)
        out=self.backbone.encode_visible(signal,mask); pred=self.backbone.decode(out.encoded_visible_tokens,out.visible_indices,t); loss=masked_mse_loss(pred,out.target_patches,mask)
        return {"loss":loss,"loss_mse":loss,"visible_indices":out.visible_indices}
