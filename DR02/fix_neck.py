from pathlib import Path
import xml.etree.ElementTree as ET
import sys
def convert(src):
    src=Path(src)
    tree=ET.parse(src)
    for name in ('neck_z_joint','neck_y_joint'):
        j=tree.find(f"joint[@name='{name}']")
        assert j is not None
        j.set('type','fixed')
        for tag in ('axis','limit','dynamics','safety_controller'):
            if j.find(tag) is not None: j.remove(j.find(tag))
    assert len([j for j in tree.findall('joint') if j.get('type')!='fixed'])==29
    out=src.with_name('DR02-pro-29dof.urdf')
    tree.write(out,encoding='utf-8',xml_declaration=True)
    return out
if __name__=='__main__': print(convert(sys.argv[1]))
