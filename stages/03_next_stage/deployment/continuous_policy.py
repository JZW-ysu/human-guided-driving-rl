"""Continuous learned acceleration policy. Requires only numpy and torch.
Generated from the exact training classes; no simulator or data import.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
LIMIT=4.0
OBS_DIM=49


class Encoder(nn.Module):
    def __init__(self,center,scale,width,entity=False,attention=False):
        super().__init__()
        self.entity=entity
        self.attention=attention
        self.neighbors=10 if len(center) in (94,98,114,134) else 5
        self.neighbor_features=11 if len(center)==114 else 9
        self.traffic_dim=4+self.neighbor_features*self.neighbors
        self.pose_dim=4 if len(center)==98 else 0
        self.map_count=(len(center)-self.traffic_dim-self.pose_dim)//2
        self.register_buffer('center',torch.as_tensor(center,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        if attention:
            token_width=width//2
            self.ego_token=nn.Linear(4+self.pose_dim,token_width)
            self.agent_token=nn.Linear(self.neighbor_features,token_width)
            if self.map_count:self.map_token=nn.Linear(2,token_width)
            self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(token_width,2,token_width*2,dropout=0.,batch_first=True,norm_first=True) for _ in range(2)])
            self.final_norm=nn.LayerNorm(token_width)
            inputs=token_width
        elif entity:
            self.neighbor=nn.Sequential(nn.Linear(4+self.neighbor_features,width//2),nn.SiLU(),nn.Linear(width//2,width//2),nn.SiLU())
            inputs=4+width//2+self.pose_dim
            if self.map_count:
                self.map_encoder=nn.Sequential(nn.Linear(2,width//2),nn.SiLU(),nn.Linear(width//2,width//2),nn.SiLU())
                inputs+=width//2
        else:
            inputs=len(center)
        self.body=nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())

    def forward(self,o):
        x=((o-self.center)/self.scale).clamp(-10,10)
        if self.attention:
            n=o[:,4:self.traffic_dim].reshape(-1,self.neighbors,self.neighbor_features)
            ego=torch.cat((x[:,:4],x[:,-self.pose_dim:]),-1) if self.pose_dim else x[:,:4]
            tokens=[self.ego_token(ego)[:,None],self.agent_token(n)]
            masks=[torch.zeros((len(o),1),device=o.device,dtype=torch.bool),n[:,:,-1]<.5]
            if self.map_count:
                tokens.append(self.map_token(o[:,self.traffic_dim:].reshape(-1,self.map_count,2)))
                masks.append(torch.zeros((len(o),self.map_count),device=o.device,dtype=torch.bool))
            sequence=torch.cat(tokens,1)
            mask=torch.cat(masks,1)
            for block in self.blocks:sequence=block(sequence,src_key_padding_mask=mask)
            x=self.final_norm(sequence[:,0])
        elif self.entity:
            n=o[:,4:self.traffic_dim].reshape(-1,self.neighbors,self.neighbor_features)
            ego=x[:,:4,None].transpose(1,2).expand(-1,self.neighbors,-1)
            f=self.neighbor(torch.cat((ego,n),dim=-1))
            f=f.masked_fill(n[:,:,-1:]<.5,-1e4).max(1).values
            f=torch.where((n[:,:,-1].sum(1)>0)[:,None],f,torch.zeros_like(f))
            x=torch.cat((x[:,:4],f),dim=-1)
            if self.pose_dim:x=torch.cat((x,o[:,-self.pose_dim:]),-1)
            if self.map_count:
                mapped=self.map_encoder(o[:,self.traffic_dim:].reshape(-1,self.map_count,2)).max(1).values
                x=torch.cat((x,mapped),dim=-1)
        return self.body(x)

class Actor(nn.Module):
    def __init__(self,center,scale,width=128,entity=False,mask_acc=False,attention=False):
        super().__init__()
        self.mask_acc=mask_acc
        self.encoder=Encoder(center,scale,width,entity,attention)
        self.mu=nn.Linear(width,1)
        self.logstd=nn.Linear(width,1)
        nn.init.uniform_(self.mu.weight,-.01,.01)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.logstd.weight)
        nn.init.constant_(self.logstd.bias,-3.)

    def distribution(self,o):
        if self.mask_acc:
            o=o.clone()
            o[:,1]=0
        h=self.encoder(o)
        return self.mu(h),self.logstd(h).clamp(-6,0)

    def forward(self,o):
        if self.mask_acc:
            o=o.clone()
            o[:,1]=0
        return self.mu(self.encoder(o)).tanh()

    def sample(self,o,count=1):
        mu,ls=self.distribution(o)
        mu,ls=mu[:,None],ls[:,None]
        e=torch.randn(len(o),count,1,device=o.device)
        z=mu+ls.exp()*e
        lp=-.5*(e.square()+math.log(2*math.pi))-ls-2*(math.log(2)-z-F.softplus(-2*z))
        return z.tanh(),lp

    def log_prob(self,o,a):
        mu,ls=self.distribution(o)
        z=torch.atanh(a.clamp(-.999999,.999999))
        return -.5*(((z-mu)/ls.exp()).square()+math.log(2*math.pi))-ls-2*(math.log(2)-z-F.softplus(-2*z))

    @torch.no_grad()
    def command(self,o):
        return LIMIT*self(torch.as_tensor(o,dtype=torch.float32)).squeeze(-1).numpy()

def load_actor(path):
    ckpt=torch.load(path,weights_only=True,map_location='cpu')
    cfg=ckpt['config']
    dim=cfg.get('observation_dim',OBS_DIM)
    actor=Actor(np.zeros(dim),np.ones(dim),cfg['width'],cfg['entity'],cfg.get('mask_acc',False),cfg.get('attention',False))
    actor.load_state_dict(ckpt['actor'])
    actor.yaw_obs=cfg.get('yaw_obs',False)
    return actor.eval()

class ContinuousPolicy:
    def __init__(self,checkpoint):
        self.checkpoint=Path(checkpoint)
        self.actor=load_actor(self.checkpoint)
        self.observation_dim=len(self.actor.encoder.center)
        schemas={49:'ego4_neighbor5x9_real_v2',89:'ego4_neighbor5x9_localmap20_v1',
                 94:'ego4_neighbor10x9_real_v1',98:'ego4_neighbor10x9_localization4_v1',
                 114:'ego4_neighbor10x11_motion_v1',134:'ego4_neighbor10x9_localmap20_v1'}
        self.observation_schema='ego4_yaw_neighbor10x9_real_v1' if self.actor.yaw_obs else schemas[self.observation_dim]
        self.action_unit='m/s^2'
        self.action_limits=(-4.,4.)
    def __call__(self,observation):
        x=np.asarray(observation,dtype=np.float32)
        scalar=x.ndim==1
        if scalar:x=x[None]
        if x.ndim!=2 or x.shape[1]!=self.observation_dim or not np.isfinite(x).all():
            raise ValueError(f'Expected finite observations with last dimension {self.observation_dim}')
        values=self.actor.command(x)
        return float(values[0]) if scalar else values

def load_policy(checkpoint):
    return ContinuousPolicy(checkpoint)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=Path(__file__).with_name('continuous_cql_actor.pt'))
    parser.add_argument('--verify',type=Path,default=Path(__file__).with_name('inference_verification.npz'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    policy=load_policy(args.checkpoint)
    with np.load(args.verify) as probe:
        actual=policy(probe['obs'])
        np.testing.assert_array_equal(actual,probe['acceleration_mps2'])
    print('Verified',len(actual),'continuous acceleration outputs; bounds',float(actual.min()),float(actual.max()),'m/s^2')
