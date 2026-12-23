import os
import torch
from plat_core import Student,Residual,features,optimize
H=int(os.getenv("PLAT_H","50"))
stage=int(os.getenv("PLAT_STAGE","2"))

def cmd(env):
    return env.command_manager.get_term("motion")

def deadline(env):
    return env.episode_length_buf>=cmd(env).span

def arrival(env):
    m=cmd(env)
    target=m.motion.joint_pos[m.first+m.span]
    err=(m.robot.data.joint_pos-target).square().mean(-1)
    # Isaac Lab multiplies reward terms by step_dt.
    return deadline(env).float()*torch.exp(-err/.04)/env.step_dt

def configure(cfg):
    from isaaclab.managers import TerminationTermCfg,RewardTermCfg
    from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
    assert stage in (2,3)

    cfg.commands.motion.joint_position_range=(0.,0.)
    cfg.commands.motion.motion_file=os.environ['PLAT_MOTION']
    cfg.episode_length_s=max(cfg.episode_length_s,(H+3)*cfg.sim.dt*cfg.decimation)

    cfg.rewards.plat_goal=RewardTermCfg(func=arrival,weight=3.)

def train(env,teacher):
    raw=env.unwrapped
    obs,_=env.reset()
    m=cmd(raw)
    dev=raw.device
    dt=raw.step_dt
    assert abs(float(m.motion.fps.item())*dt-1)<1e-3
    q,dq=m.motion.joint_pos,m.motion.joint_vel
    n=q.shape[1]
    S=Student(n).to(dev)
    R=Residual(n).to(dev)
    if stage==3:
        ck=torch.load('student.pt',map_location=dev,weights_only=True)
        assert ck['H']==H and ck['names']==list(m.robot.joint_names) and ck['dt']==dt
        S.load_state_dict(ck['student'])
        S.eval().requires_grad_(False)
    model=S if stage==2 else R
    opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    def inputs():
        b=m.robot.data
        i=m.first
        j=i+m.span
        left=m.span-raw.episode_length_buf
        x=features(b.joint_pos,b.joint_vel,b.root_ang_vel_b,b.projected_gravity_b,
                   raw.action_manager.action,q[i],q[j],m.span*dt,left*dt,H*dt)
        return x,i+raw.episode_length_buf,j

    @torch.no_grad()
    def frozen():
        x,k,j=inputs()
        h,z=S.latent(x)
        u=torch.cat([h,z],-1)
        c=torch.cat([u,q[k],dq[k]*.1],-1)
        return h,z,u,c

    replay=[]
    for it in range(int(os.getenv('PLAT_ITERS','1000'))):
        rows=[]
        score=0.
        for t in range(24):
            with torch.no_grad():
                if stage==2:
                    x,k,j=inputs()
                    h,z=S.latent(x)
                    a=S.decode(h,z)
                    label=teacher(obs).detach().clone()
                    base=m.motion.offset-m.first
                    replay.append((x,k+base,j+base,label))
                else:
                    h,z,u,c=frozen()
                    p=R.dist(u)
                    d=p.sample()
                    a=S.decode(h,z+.2*d)
                    lp=p.log_prob(d).sum(-1)
                    v=R.v(c)
                obs,r,done,_=env.step(a)
                if stage==3:
                    r=r.flatten()-.001*d.square().mean(-1)
                    rows.append((u,c,d,lp,v,r,done.flatten().bool().clone()))
                    score=score+r.mean()
        if stage==2:
            replay=replay[-24:]
            X,K,J,A=[torch.cat(b) for b in zip(*replay)]
            for _ in range(24):
                idx=torch.randint(len(X),(min(512,len(X)),),device=dev)
                k,j=K[idx],J[idx]
                ids=torch.minimum(k[:,None]+torch.arange(H+1,device=dev),j[:,None])
                seq=m.motion.sequence(ids)
                loss=S.loss(X[idx],seq,j-k+1,A[idx],.001*min(1,(it+1)/100))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(S.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            score=loss.detach()
        else:
            optimize(R,opt,rows,R.v(frozen()[-1]).detach())
        if it%10==0:
            print('iteration',it,'loss' if stage==2 else 'rollout return',float(score))
        if (it+1)%50==0 or it+1==int(os.getenv('PLAT_ITERS','1000')):
            data=dict(student=S.state_dict(),names=list(m.robot.joint_names),dt=dt,H=H)
            if stage==3:
                data['residual']=R.state_dict()
            torch.save(data,'student.pt' if stage==2 else 'plat.pt')


