import torch
from plat_core import Student,Residual,Transition,optimize
torch.set_num_threads(1)
torch.manual_seed(3)
n,b=29,8
s=Student(n)
r=Residual(n)
x=torch.randn(b,154)
seq=torch.randn(b,6,58)
L=torch.arange(b)%6+1
loss=s.loss(x,seq,L,torch.randn(b,n),.001)
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in s.parameters())
s.requires_grad_(False)
before=[p.clone() for p in s.parameters()]
a0=r.actor[-1].weight.detach().clone()
rows=[]
with torch.no_grad():
    for t in range(5):
        h,z=s.latent(x)
        u=torch.cat([h,z],1)
        c=torch.cat([u,seq[:,t]],1)
        p=r.dist(u)
        d=p.sample()
        rows.append((u,c,d,p.log_prob(d).sum(1),r.v(c),torch.randn(b),torch.rand(b)<.3))
optimize(r,torch.optim.Adam(r.parameters()),rows,torch.zeros(b))
assert all(torch.equal(a,p) for a,p in zip(before,s.parameters()))
assert not torch.equal(a0,r.actor[-1].weight)
q=torch.zeros(b,n)
g=torch.zeros(b,3)
controller=Transition(s,r,.02,50,lambda:(q,q,g,g,q))
controller.begin(q,q+1,.1)
for i in range(6):
    a,active=controller.step()
    assert a.shape==q.shape and active.eq(i<5).all()
print('PASS CVAE backward, residual PPO, frozen decoder, batched timed inference')



