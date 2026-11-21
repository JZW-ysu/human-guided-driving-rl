"""CQL and variational BC, adapted from the pinned author's Python sources.

Keep upstream networks, objective coefficients, and update order.  Remove dead
branches and per-layer DataParallel. Targets repeat an identical action ten
times upstream; a single evaluation is mathematically identical. No extra
reward shaping, normalization, BC warmup, or action clipping is used in learning.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(49, 256), nn.Linear(256, 256)
        self.mu, self.log_std_linear = nn.Linear(256, 1), nn.Linear(256, 1)

    def forward(self, state):
        h = F.relu(self.fc2(F.relu(self.fc1(state))))
        return self.mu(h), self.log_std_linear(h).clamp(-20, 2)

    def evaluate(self, state):
        mu, log_std = self(state)
        dist = Normal(mu, log_std.exp())
        u = dist.rsample()
        a = u.tanh()
        logp = (dist.log_prob(u)-torch.log(1-a.square()+1e-6)).sum(-1, keepdim=True)
        return a, logp


class Critic(nn.Module):
    def __init__(self, seed=1):
        super().__init__()
        # Match upstream's explicit critic initialization seeds.
        torch.manual_seed(seed)
        self.fc1, self.fc2, self.fc3 = nn.Linear(50, 256), nn.Linear(256, 256), nn.Linear(256, 1)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2):
                lim = 1/math.sqrt(layer.weight.shape[0])
                layer.weight.uniform_(-lim, lim)
            self.fc3.weight.uniform_(-.003, .003)

    def forward(self, state, action):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(torch.cat([state, action], -1))))))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2 = nn.Linear(50,256), nn.Linear(256,256)
        self.mean, self.log_std = nn.Linear(256,2), nn.Linear(256,2)
        self.d1, self.d2, self.d3 = nn.Linear(51,256), nn.Linear(256,256), nn.Linear(256,1)

    def decode(self, state, z=None):
        if z is None:
            z = torch.randn((len(state), 2), device=state.device).clamp(-.5,.5)
        return torch.tanh(self.d3(F.relu(self.d2(F.relu(self.d1(torch.cat([state,z], 1)))))))

    def forward(self, state, action):
        h = F.relu(self.e2(F.relu(self.e1(torch.cat([state,action],1)))))
        mean, std = self.mean(h), self.log_std(h).clamp(-4,15).exp()
        return self.decode(state, mean+std*torch.randn_like(std)), mean, std


class BC:
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.vae = VAE().to(self.device)
        self.optimizer = torch.optim.Adam(self.vae.parameters(), lr=.001)

    def update(self, batch):
        state, action = batch[:2]
        recon, mean, std = self.vae(state, action)
        mse = F.mse_loss(recon, action)
        kl = -.5*(1+torch.log(std.square())-mean.square()-std.square()).mean()
        loss = mse+.5*kl
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return dict(loss=loss.detach(), reconstruction=mse.detach(), kl=kl.detach())

    @torch.no_grad()
    def act(self, state, deterministic=False):
        state = torch.as_tensor(state, device=self.device, dtype=torch.float32).reshape(-1,49)
        # Main evaluations use the author's clipped random latent. z=0 is diagnostic only.
        z = torch.zeros((len(state),2),device=self.device) if deterministic else None
        return self.vae.decode(state,z)

    def checkpoint(self):
        return {'model':self.vae.state_dict(), 'optimizer':self.optimizer.state_dict()}

    def restore(self, state, optimizer=False):
        self.vae.load_state_dict(state['model'])
        if optimizer:
            self.optimizer.load_state_dict(state['optimizer'])


class CQL:
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.actor = Actor().to(self.device)
        self.q1, self.q2 = Critic(2).to(self.device), Critic(1).to(self.device)
        self.target1, self.target2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=.0005)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=.0005)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=.0005)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=.0005)

    def update(self, batch):
        s,a,ns,r,not_done = batch
        # 1. Improve policy using the smaller of two Q estimates.
        for q in (self.q1,self.q2):
            q.requires_grad_(False)
        pa, lp = self.actor.evaluate(s)
        actor_loss = (self.log_alpha.exp().detach()*lp-torch.minimum(self.q1(s,pa),self.q2(s,pa))).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for q in (self.q1,self.q2):
            q.requires_grad_(True)
        # Preserve upstream exp(log_alpha) objective, not the usual log_alpha variant.
        alpha_loss = -(self.log_alpha.exp()*(lp-1).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        # 2. Bellman target. Upstream code has NO entropy subtraction here.
        with torch.no_grad():
            na,_ = self.actor.evaluate(ns)
            target = r+.99*not_done*torch.minimum(self.target1(ns,na),self.target2(ns,na))
        q1, q2 = self.q1(s,a), self.q2(s,a)
        td1, td2 = .5*F.mse_loss(q1,target), .5*F.mse_loss(q2,target)
        # 3. Conservative penalty: 10 uniform + 10 current-policy + 10 next-policy proposals.
        n, count = len(s), 10
        random_a = torch.empty((n*count,1),device=self.device).uniform_(-1,1)
        ss = s.repeat_interleave(count,0)
        nss = ns.repeat_interleave(count,0)
        with torch.no_grad():
            ca,clp = self.actor.evaluate(ss)
            na,nlp = self.actor.evaluate(nss)
        states = torch.cat([ss,ss,ss])
        actions = torch.cat([random_a,ca,na])
        correction = torch.cat([torch.full_like(clp, math.log(.5)), clp, nlp])
        def penalty(critic,qdata):
            values = critic(states,actions)-correction
            # [3, batch, 10, 1] -> [batch, 30, 1].
            values = values.reshape(3,n,count,1).permute(1,0,2,3).reshape(n,30,1)
            return torch.logsumexp(values,dim=1).mean()-qdata.mean()
        c1,c2 = penalty(self.q1,q1),penalty(self.q2,q2)
        loss1,loss2 = td1+c1,td2+c2
        self.q1_opt.zero_grad(set_to_none=True)
        self.q2_opt.zero_grad(set_to_none=True)
        (loss1+loss2).backward()
        nn.utils.clip_grad_norm_(self.q1.parameters(),1.)
        nn.utils.clip_grad_norm_(self.q2.parameters(),1.)
        self.q1_opt.step()
        self.q2_opt.step()
        # 4. Slow target networks.
        with torch.no_grad():
            for target_net,net in ((self.target1,self.q1),(self.target2,self.q2)):
                for tp,p in zip(target_net.parameters(),net.parameters()):
                    tp.mul_(.99).add_(p,alpha=.01)
        return dict(loss=loss1.detach(), bellman=td1.detach(), conservative=c1.detach(),
                    actor_loss=actor_loss.detach(), q_mean=q1.mean().detach(),
                    alpha=self.log_alpha.exp().detach().squeeze())

    @torch.no_grad()
    def act(self, state, deterministic=True):
        state = torch.as_tensor(state,device=self.device,dtype=torch.float32).reshape(-1,49)
        return self.actor(state)[0].tanh() if deterministic else self.actor.evaluate(state)[0]

    def checkpoint(self):
        data={k:getattr(self,k).state_dict() for k in ['actor','q1','q2','target1','target2','actor_opt','q1_opt','q2_opt','alpha_opt']}
        data['log_alpha']=self.log_alpha.detach().cpu()
        return data

    def restore(self,state,optimizer=False):
        for k in ['actor','q1','q2','target1','target2']:
            getattr(self,k).load_state_dict(state[k])
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'].to(self.device))
        if optimizer:
            for k in ['actor_opt','q1_opt','q2_opt','alpha_opt']:
                getattr(self,k).load_state_dict(state[k])


def make_agent(name,device='cpu'):
    return {'bc':BC,'cql':CQL}[name](device)
