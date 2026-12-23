"""CPU disk-backed corpus and bounded GPU windows."""
import json, os
from pathlib import Path
import numpy as np
import torch

BODIES=['base_link']+[s+'_'+k+'_link' for s in ('left','right') for k in ('hip_x','knee','ankle_x')]+['body']+[s+'_'+k+'_link' for s in ('left','right') for k in ('shoulder_x','elbow','wrist_x')]
FIELDS={'joint_pos':1,'joint_vel':1,'body_pos_w':3,'body_quat_w':4,'body_lin_vel_w':3,'body_ang_vel_w':3}

def pack(src,dest):
    files=sorted(Path(src).rglob('*.npz'))
    if not files: raise ValueError('No npz clips')
    dst=Path(dest)
    dst.mkdir(parents=True,exist_ok=False)
    clips=[]
    with (dst/'data.bin').open('wb') as out:
        for f in files:
            with np.load(f,allow_pickle=False) as a:
                names=list(map(str,a['joint_names'].tolist()))
                bodies=list(map(str,a['body_names'].tolist()))
                hz=float(a['fps'].item())
                if not clips: joints=names; fps=hz
                if len(names)!=29 or len(set(names))!=29 or set(names)!=set(joints) or hz!=fps or len(set(bodies))!=len(bodies):
                    raise ValueError(f'Inconsistent DR02 labels or fps: {f}')
                n=len(a['joint_pos'])
                if n<4: raise ValueError(f'Too short: {f}')
                arr=[]
                for key,k in FIELDS.items():
                    labels,keep=(names,joints) if k==1 else (bodies,BODIES)
                    x=a[key]
                    shape=(n,len(labels)) if k==1 else (n,len(labels),k)
                    if x.shape!=shape: raise ValueError(f'{f} {key} expected {shape}')
                    x=x[:,[labels.index(s) for s in keep]]
                    if k==4 and not np.allclose(np.linalg.norm(x,axis=-1),1,atol=.02):
                        raise ValueError(f'Invalid quaternion: {f}')
                    arr.append(x.reshape(n,-1))
                x=np.concatenate(arr,1).astype('<f4')
                if not np.isfinite(x).all(): raise ValueError(str(f))
                x.tofile(out)
                clips.append([str(f),n])
    (dst/'index.json').write_text(json.dumps(dict(clips=clips,joints=joints,bodies=BODIES,fps=fps)),encoding='utf8')

class Bank:
    def __init__(self,path,names,envs,dt,device,H=50,stage=1):
        root=Path(path)
        meta=json.loads((root/'index.json').read_text(encoding='utf8'))
        self.fps=np.asarray(meta['fps'])
        self.device=device
        self.stage=stage
        if abs(dt*float(self.fps)-1)>1e-4 or BODIES!=meta['bodies']: raise ValueError('fps/body mismatch')
        if len(names)!=29 or set(names)!=set(meta['joints']): raise ValueError('Wrong robot or joint names')
        self.order=np.array([meta['joints'].index(k) for k in names])
        self.cols=np.r_[self.order,self.order+29]
        self.lengths=np.array([n for _,n in meta['clips']],dtype=np.int64)
        self.starts=self.lengths.cumsum()-self.lengths
        self.width=58+13*len(BODIES)
        self.disk=np.memmap(root/'data.bin',mode='r',dtype='<f4',shape=(int(self.lengths.sum()),self.width))
        self.H=H
        self.W=H+2
        self.time_step_total=envs*self.W
        mb=self.time_step_total*self.width*4/2**20
        limit=float(os.getenv('DR_CACHE_MB','512'))
        if H<2 or mb>limit: raise ValueError(f'Window {mb:.1f} MiB exceeds budget or invalid H. Reduce num_envs or horizon.')
        print(f'{len(self.lengths)} clips; {mb:.2f} MiB reference cache; {self.W} frames/env')
        self.data=torch.zeros(envs,self.W,self.width,device=device,dtype=torch.float32)
        self.data[:,:,58+3*len(BODIES):58+7*len(BODIES):4]=1
        self.offset=torch.zeros(envs,dtype=torch.long,device=device)
        self.span=torch.ones_like(self.offset)
        self.first=torch.arange(envs,device=device)*self.W
        j=0
        for key,k in FIELDS.items():
            w=29 if k==1 else len(BODIES)*k
            v=self.data.view(-1,self.width)[:,j:j+w]
            setattr(self,key,v if k==1 else v.view(-1,len(BODIES),k))
            j+=w

    def refill(self,ids):
        # Size of each transient staging batch is capped separately.
        for chunk in ids.split(64):
            if not len(chunk): continue
            c=np.random.randint(len(self.lengths),size=len(chunk))
            n=self.lengths[c]
            cap=np.minimum(n-2,self.H)
            span=cap if self.stage==1 else np.random.randint(2,cap+1)
            start=self.starts[c]+np.random.randint(0,n-span-1)
            indices=start[:,None]+np.minimum(np.arange(self.W),span[:,None]+1)
            a=self.disk[indices]
            a[:,:,:58]=a[:,:,self.cols]
            self.data[chunk]=torch.as_tensor(a,device=self.device)
            self.offset[chunk]=torch.as_tensor(start,device=self.device)
            self.span[chunk]=torch.as_tensor(span,dtype=torch.long,device=self.device)

    def sequence(self,idx):
        # Replay uses immutable disk indices even after a cache slot is reused.
        a=self.disk[idx.cpu().numpy()[...,None],self.cols]
        a[...,29:]*=.1
        return torch.as_tensor(a,device=self.device)

if __name__=='__main__':
    import sys
    pack(*sys.argv[1:])



