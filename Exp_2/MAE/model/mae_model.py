from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
from model.feature_extractor import LinearPatchFeatureExtractor
from model.transformer import TransformerEncoder
@dataclass
class MAEModelOutput:
    encoded_visible_tokens: torch.Tensor
    visible_indices: torch.Tensor
    target_patches: torch.Tensor
def _time_pos(n,d):
    p=torch.arange(n,dtype=torch.float32).unsqueeze(1); f=torch.exp(torch.arange(0,d,2,dtype=torch.float32)*(-math.log(10_000.0)/d))
    e=torch.zeros(n,d); e[:,0::2]=torch.sin(p*f); e[:,1::2]=torch.cos(p*f[:e[:,1::2].shape[1]]); return e.unsqueeze(0)
class MAEModel(nn.Module):
    def __init__(self,*,embed_dim,patch_size,num_channels,max_time_patches,dropout_input,encoder_cfg,decoder_cfg):
        super().__init__(); self.embed_dim,self.patch_size,self.num_channels,self.max_time_patches=map(int,(embed_dim,patch_size,num_channels,max_time_patches))
        self.feature_extractor=LinearPatchFeatureExtractor(patch_size=patch_size,embed_dim=embed_dim); self.input_dropout=nn.Dropout(dropout_input); self.channel_embedding=nn.Embedding(num_channels,embed_dim)
        self.register_buffer("time_embedding",_time_pos(max_time_patches,embed_dim),persistent=False); self.encoder=TransformerEncoder(dim=embed_dim,**encoder_cfg)
        dd=int(decoder_cfg.get("dim",embed_dim)); self.decoder_input=nn.Linear(embed_dim,dd) if dd!=embed_dim else nn.Identity(); self.decoder_mask_token=nn.Parameter(torch.zeros(1,1,dd)); self.decoder_pos=nn.Linear(embed_dim,dd,bias=False) if dd!=embed_dim else nn.Identity()
        dc={"depth":int(decoder_cfg["depth"]),"heads":int(decoder_cfg["heads"]),"mlp_ratio":float(decoder_cfg.get("mlp_ratio",4.0)),"dropout":float(decoder_cfg.get("dropout",0.0)),"checkpoint_activations":bool(decoder_cfg.get("checkpoint_activations",False))}
        self.decoder=TransformerEncoder(dim=dd,**dc); self.prediction_head=nn.Linear(dd,patch_size); nn.init.normal_(self.channel_embedding.weight,std=.02); nn.init.normal_(self.decoder_mask_token,std=.02)
    def _pos(self,t,device):
        if t>self.max_time_patches: raise ValueError(f"time patches={t} exceeds max_time_patches={self.max_time_patches}")
        return (self.channel_embedding(torch.arange(self.num_channels,device=device)).unsqueeze(1)+self.time_embedding[:,:t]).reshape(1,self.num_channels*t,self.embed_dim)
    def encode_visible(self,signal,mask):
        patches=self.feature_extractor.patchify(signal); b,c,t,_=patches.shape
        if c!=self.num_channels: raise ValueError(f"Expected {self.num_channels} channels, got {c}")
        tokens=self.input_dropout(self.feature_extractor.project_patches(patches).reshape(b,c*t,self.embed_dim)+self._pos(t,signal.device)); flat=mask.reshape(b,c*t); counts=(~flat).sum(1)
        if not torch.equal(counts,counts[:1].expand_as(counts)): raise ValueError("All samples must have the same number of visible tokens")
        ids=(~flat).nonzero().view(b,-1,2)[...,1]; visible=tokens.gather(1,ids.unsqueeze(-1).expand(-1,-1,self.embed_dim)); return MAEModelOutput(self.encoder(visible),ids,patches)
    def decode(self,visible,ids,t):
        b=visible.shape[0]; n=self.num_channels*t; visible=self.decoder_input(visible); full=self.decoder_mask_token.expand(b,n,-1).clone(); full.scatter_(1,ids.unsqueeze(-1).expand_as(visible),visible)
        pos=self.decoder_pos(self._pos(t,visible.device)).expand(b,-1,-1); return self.prediction_head(self.decoder(full+pos)).reshape(b,self.num_channels,t,self.patch_size)
