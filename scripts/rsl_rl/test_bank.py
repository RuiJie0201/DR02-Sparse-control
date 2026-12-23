from dr_bank import *
import tempfile,sys
from xml.etree import ElementTree as ET
tree=ET.parse(sys.argv[1])
names=[j.get('name') for j in tree.findall('joint') if j.get('type')!='fixed']
assert len(names)==29 and set(BODIES)<=set(x.get('name') for x in tree.findall('link'))
np.random.seed(42)
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    for i,n in enumerate([6,30,71]):
        data={}
        for key,k in FIELDS.items():
            if k==1:
                a=np.broadcast_to(np.arange(29)+100*i,(n,29))
                data[key]=a[:,::-1] if i==1 else a
            else:
                a=np.zeros((n,len(BODIES),k))
                a[:,:,0]=1
                data[key]=a
        np.savez(tmp/f'{i}.npz',fps=50,joint_names=names[::-1] if i==1 else names,body_names=BODIES,**data)
    pack(tmp,tmp/'bank')
    for stage in (1,2,3):
        b=Bank(tmp/'bank',names[::-1],128,.02,'cpu',12,stage)
        ids=torch.arange(128)
        b.refill(ids)
        orig=b.joint_pos[b.first].clone()
        disk=b.offset.clone()
        assert set(orig[:,0].tolist())=={28,128,228}
        assert torch.equal(orig,b.joint_pos[b.first+b.span+1])
        b.refill(ids[::2])
        assert torch.equal(orig[1::2],b.joint_pos[b.first[1::2]])
        assert torch.equal(orig,b.sequence(disk)[:,:29])
        del b
    print('PASS multi-clip, short clips, joint reorder, reset isolation, replay')



