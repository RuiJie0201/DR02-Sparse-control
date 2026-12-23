import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

def mlp(i,o):
    return nn.Sequential(nn.Linear(i,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,o))

def features(q,dq,omega,gravity,last,start,goal,total,left,scale):
    return torch.cat([q,dq*.1,omega*.25,gravity,last,start,goal-q,
        total[:,None]/scale,left[:,None]/scale,(1-left/total)[:,None]],-1)

def gaussian(params):
    m,l=params.chunk(2,-1)
    return Normal(m,l.clamp(-5,1).exp())

class Student(nn.Module):
    def __init__(self,n,z=32):
        super().__init__()
        self.enc=mlp(5*n+9,128)
        self.gru=nn.GRU(2*n,128,batch_first=True)
        self.prior=mlp(128,2*z)
        self.post=mlp(256,2*z)
        self.dec=mlp(128+z,n)

    def latent(self,x):
        h=self.enc(x)
        return h,self.prior(h).chunk(2,-1)[0]

    def decode(self,h,z):
        return self.dec(torch.cat([h,z],-1))

    def loss(self,x,seq,length,label,beta):
        h=self.enc(x)
        out,_=self.gru(seq)
        # Unidirectional GRU: gather the last valid feature, ignore right padding.
        e=out[torch.arange(len(x),device=x.device),length-1]
        p=gaussian(self.prior(h))
        q=gaussian(self.post(torch.cat([h,e],-1)))
        bc=lambda d: (self.decode(h,d.rsample())-label).square().mean()
        return bc(q)+bc(p)+beta*kl_divergence(q,p).sum(-1).mean()

class Residual(nn.Module):
    def __init__(self,n,z=32):
        super().__init__()
        self.actor=mlp(128+z,z)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd=nn.Parameter(torch.full((z,),-1.5))
        self.value=mlp(128+z+2*n,1)

    def dist(self,u):
        return Normal(self.actor(u),self.logstd.clamp(-4,0).exp())

    def v(self,c):
        return self.value(c).squeeze(-1)

def optimize(net,opt,rows,bootstrap):
    u,c,d,old,v,r,done=[torch.stack(col) for col in zip(*rows)]
    adv=torch.zeros_like(r)
    gae=0.
    for t in reversed(range(len(r))):
        mask=(~done[t]).float()
        gae=r[t]+.99*mask*bootstrap-v[t]+.99*.95*mask*gae
        adv[t]=gae
        bootstrap=v[t]
    ret=(adv+v).flatten()
    adv=(adv.flatten()-adv.mean())/(adv.std(unbiased=False)+1e-6)
    u,c,d=[x.flatten(0,1) for x in (u,c,d)]
    old=old.flatten()
    for _ in range(4):
        for i in torch.randperm(len(old),device=u.device).split(1024):
            dist=net.dist(u[i])
            ratio=(dist.log_prob(d[i]).sum(-1)-old[i]).exp()
            pg=torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i])
            loss=-pg.mean()+.5*(net.v(c[i])-ret[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()

class Transition:
    """Batched command, time in seconds. State callback provides measured feedback."""
    def __init__(self,student,residual,dt,H,read_state,alpha=.2):
        self.s,self.r,self.dt,self.H,self.read,self.alpha=student,residual,dt,H,read_state,alpha

    def begin(self,q_start,q_end,T):
        if q_start.ndim!=2 or q_end.shape!=q_start.shape:
            raise ValueError('expected matching [batch,joints]')
        total=torch.as_tensor(T,device=q_start.device,dtype=q_start.dtype).expand(len(q_start))
        k=(total/self.dt).round()
        if not ((k>=1)&(k<=self.H)&torch.isfinite(total)).all():
            raise ValueError('duration outside training horizon')
        self.start,self.goal,self.total,self.t=q_start.clone(),q_end.clone(),k*self.dt,0
        return self.total

    @torch.no_grad()
    def step(self):
        state=self.read() # q,dq,omega_b,gravity_b,previous raw action
        left=(self.total-self.t*self.dt).clamp_min(0)
        x=features(*state,self.start,self.goal,self.total,left,self.H*self.dt)
        h,z=self.s.latent(x)
        if self.r is not None:
            z=z+self.alpha*self.r.actor(torch.cat([h,z],-1))
        a=self.s.decode(h,z)
        active=left>self.dt*.5
        self.t+=1
        return a,active # apply only to active rows, otherwise hand off to hold controller

