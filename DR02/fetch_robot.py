"""Fetch only DR02 Pro URDF and its referenced meshes from upstream."""
from pathlib import Path
import urllib.request as url
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
root=Path('DR02/urdf/pro')
base='https://raw.githubusercontent.com/DeepRoboticsLab/deep_robotics_model/main/DR02/urdf/pro/'
def fetch(name):
    p=root/name
    if not p.resolve().is_relative_to(root.resolve()): raise ValueError(name)
    p.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        try:
            with url.urlopen(base+name,timeout=60) as r:
                data=r.read()
            if len(data)<84 or data.startswith(b'version https://git-lfs'): raise ValueError(name)
            p.write_bytes(data)
            return p
        except Exception:
            if attempt==2: raise
if __name__=='__main__':
    (root/'meshes').mkdir(parents=True,exist_ok=True)
    urdf=fetch('DR02-pro.urdf')
    names={str(Path(m.get('filename')).as_posix()) for m in ET.parse(urdf).iter('mesh')}
    with ThreadPoolExecutor(6) as ex: list(ex.map(fetch,sorted(names)))
    print(urdf.resolve(),len(names),'meshes')


