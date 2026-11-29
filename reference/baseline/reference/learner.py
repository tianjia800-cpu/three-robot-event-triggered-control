"""Independent, seed-batched learners. No parameter is shared by different runs."""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from simulation import ACTIONS,HISTORY_DIM,SLACK_WEIGHT

class GroupLinear(nn.Module):
    def __init__(self,di,do,seeds,offset):
        super().__init__()
        w=[];b=[]
        for seed in seeds:
            rng=np.random.default_rng(seed+offset)
            scale=di**-.5
            w.append(rng.uniform(-scale,scale,(di,do)))
            b.append(rng.uniform(-scale,scale,(1,do)))
        self.w=nn.Parameter(torch.tensor(np.stack(w),dtype=torch.float32))
        self.b=nn.Parameter(torch.tensor(np.stack(b),dtype=torch.float32))
    def forward(self,x):
        return torch.baddbmm(self.b,x,self.w)

class Network(nn.Module):
    def __init__(self,shape,seeds,offset):
        super().__init__()
        self.layers=nn.ModuleList([GroupLinear(a,b,seeds,offset+143*i) for i,(a,b) in enumerate(zip(shape,shape[1:]))])
    def forward(self,x):
        shape=x.shape
        x=x.reshape(shape[0],-1,shape[-1])
        for layer in self.layers[:-1]:
            x=F.relu(layer(x))
        return self.layers[-1](x).reshape(*shape[:-1],-1)

class JointActionValue(nn.Module):
    def __init__(self,seeds,mixer_outputs):
        super().__init__()
        self.local=Network([HISTORY_DIM,256,256,25],seeds,4312)
        self.mixer=Network([24,48,mixer_outputs],seeds,9461)
    def state_parameters(self,x):
        n=x.shape[-2]
        central=F.pad(x[...,:6].flatten(-2),(0,(4-n)*6))
        return self.mixer(central)
    def forward(self,x,a):
        q=self.local(x)
        vals=interpolate(q,a[...,0],((a[...,1]+2).round().long()).clamp(0,4))
        return self.mix_joint(x,vals.unsqueeze(-2)).squeeze(-1)

class Value(JointActionValue):
    def __init__(self,seeds):
        super().__init__(seeds,5)
    def mix_parameters(self,x):
        z=self.state_parameters(x)
        return torch.softmax(z[...,:x.shape[-2]],dim=-1),z[...,4]
    def mix_joint(self,x,values):
        w,b=self.mix_parameters(x)
        return (w.unsqueeze(-2)*values).sum(-1)+b.unsqueeze(-1)

def interpolate(table,v,iw):
    t=((v+1)*2).clamp(0,4)
    lo=t.long()
    hi=(lo+1).clamp_max(4)
    if v.ndim==table.ndim-1:
        w=t-lo
        q0=table.gather(-1,(5*lo+iw).unsqueeze(-1)).squeeze(-1)
        q1=table.gather(-1,(5*hi+iw).unsqueeze(-1)).squeeze(-1)
    else:
        w=t-lo
        q0=table.gather(-1,5*lo+iw)
        q1=table.gather(-1,5*hi+iw)
    return q0+(q1-q0)*w

def categorical(prob):
    return (torch.rand_like(prob[...,:1])>prob.cumsum(-1)).sum(-1).clamp_max(24)

def projected(t,neighbor_speeds,v,enabled):
    n=neighbor_speeds.shape[-1]
    a,b0,c,d,lo,hi,imp=t[...,:7].unbind(-1)
    b=b0-(t[...,7:7+n]*neighbor_speeds.unsqueeze(-2)).sum(-1)
    ratio=b/torch.where(a.abs()>1e-10,a,1.)
    low=torch.maximum(lo,torch.where(a>1e-10,ratio,-torch.inf))
    high=torch.minimum(hi,torch.where(a< -1e-10,ratio,torch.inf))
    bad=(low>high+1e-7)|((a.abs()<=1e-10)&(b>1e-7))|(imp>.5)
    if v.ndim==c.ndim+1:
        c,d,low,high,bad=[i.unsqueeze(-1) for i in (c,d,low,high,bad)]
    v1=torch.where(c*v+d>0,(v-SLACK_WEIGHT*c*d)/(1+SLACK_WEIGHT*c*c),v)
    ans=torch.minimum(torch.maximum(v1,low),high)
    return torch.where(enabled,torch.where(bad,0.,ans),v)

class Replay:
    def __init__(self,g,n):
        self.arrays={k:np.empty((g,10000,*s),np.float32) for k,s in {
            'x':(n,HISTORY_DIM),'t':(n,11),'a':(n,2),'r':(),'xx':(n,HISTORY_DIM),'tt':(n,11),'done':()
        }.items()}
        self.size=0;self.pos=0;self.g=g
    def add(self,**kw):
        count=kw['x'].shape[1]
        ix=(self.pos+np.arange(count))%10000
        for k,v in kw.items(): self.arrays[k][:,ix]=v
        self.pos=(self.pos+count)%10000;self.size=min(10000,self.size+count)
    def sample(self,rng,device,paired=None):
        if paired is None:
            ids=rng.integers(0,self.size,(self.g,256))
        else:
            ids=rng.integers(0,self.size,(int(np.max(paired))+1,256))[paired]
        g=np.arange(self.g)[:,None]
        return {k:torch.as_tensor(v[g,ids],device=device) for k,v in self.arrays.items()}

class Learner:
    def __init__(self,seeds,modes,device,pair_draws=False,*,critic_factory=None):
        self.seeds=list(seeds);self.device=device
        self.actor=Network([HISTORY_DIM,256,256,25],seeds,719).to(device)
        self.critic=(Value if critic_factory is None else critic_factory)(seeds).to(device)
        self.target_actor=copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=.0001,fused=device.type=='cuda',capturable=device.type=='cuda')
        self.co=torch.optim.Adam(self.critic.parameters(),lr=.0003,fused=device.type=='cuda',capturable=device.type=='cuda')
        self.enabled=torch.tensor(np.array(modes)!=0,device=device).view(-1,1,1)
        self.grid=torch.tensor(ACTIONS,dtype=torch.float32,device=device)
        self.paired=None
        if pair_draws:
            ids=[sorted(set(seeds)).index(s) for s in seeds]
            self.paired=torch.tensor(ids,device=device);self.unique_seeds=len(set(seeds))
        self.targets=list(self.target_actor.parameters())+list(self.target_critic.parameters())
        self.sources=list(self.actor.parameters())+list(self.critic.parameters())
    def distribution(self,x):
        with torch.no_grad():
            return torch.softmax(self.actor(torch.as_tensor(x,device=self.device)),dim=-1).cpu().numpy()
    def draw(self,p):
        if self.paired is None:return categorical(p)
        uniforms=torch.rand((self.unique_seeds,*p.shape[1:-1],1),device=self.device)
        return (uniforms[self.paired]>p.cumsum(-1)).sum(-1).clamp_max(24)
    def actor_action_values(self,x,t,choices):
        neighbor=self.grid[choices][...,0]
        candidate=self.grid[:,0].expand(*neighbor.shape,25)
        projected_v=projected(t,neighbor,candidate,self.enabled.unsqueeze(-1))
        indices=(self.grid[:,1]+2).long()
        q=interpolate(self.critic.local(x),projected_v,indices)
        mix,_=self.critic.mix_parameters(x)
        return q*mix.unsqueeze(-1)*x.shape[-2]
    def update(self,b):
        x,t,a,r,xx,tt,done=[b[k] for k in ('x','t','a','r','xx','tt','done')]
        with torch.no_grad():
            probs=self.target_actor(xx).softmax(-1)
            raw=self.grid[self.draw(probs)]
            nxt=torch.stack([projected(tt,raw[...,0],raw[...,0],self.enabled),raw[...,1]],-1)
            y=r+.99*(1-done)*self.target_critic(xx,nxt)
        pred=self.critic(x,a)
        # Mean within a run; sum across independent parameter banks preserves each optimizer's scale.
        loss=(pred-y).square().mean(dim=1).sum()
        self.co.zero_grad(set_to_none=True);loss.backward();self.co.step()
        logits=self.actor(x)
        logp=logits.log_softmax(-1);p=logp.exp()
        with torch.no_grad():
            local_gain=self.actor_action_values(x,t,self.draw(p))
        actor_loss=(p*(.2*logp-local_gain)).sum(-1).mean((1,2)).sum()
        self.ao.zero_grad(set_to_none=True);actor_loss.backward();self.ao.step()
        with torch.no_grad(): torch._foreach_lerp_(self.targets,self.sources,.005)
        return torch.stack([loss.detach(),actor_loss.detach()])
    def save(self,path):
        torch.save({k:getattr(self,k).state_dict() for k in ('actor','critic','target_actor','target_critic')},path)
    def load_indices(self,path,indices,*,actor_only=False):
        state=torch.load(path,map_location=self.device,weights_only=True)
        for name in (('actor',) if actor_only else state):
            model=state[name]
            getattr(self,name).load_state_dict({k:v[indices] for k,v in model.items()})

class CapturedUpdate:
    """Replay the same fixed-shape optimizer operations; only minibatch contents change."""
    def __init__(self,learner):
        self.learner=learner
        self.warmup=0
        self.graph=None

    def __call__(self,batch):
        if self.warmup<4:
            self.warmup+=1
            return self.learner.update(batch)
        if self.graph is None:
            self.inputs={k:torch.empty_like(v) for k,v in batch.items()}
            for k,v in batch.items():self.inputs[k].copy_(v)
            torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output=self.learner.update(self.inputs)
        else:
            for k,v in batch.items():self.inputs[k].copy_(v)
        self.graph.replay()
        return self.output
