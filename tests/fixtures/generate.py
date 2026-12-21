"""Generate synthetic images, not patient data."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np

def make_demo(path):
    """Write six deterministic frames with a moving guidewire and empty catheter masks."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    with ZipFile(path,'w') as archive:
        for i,n in enumerate(range(201,261,10)):
            im=rng.integers(80,210,(48,48),dtype=np.uint8); x=14+i
            im[7:47,x:x+2]=15
            guide=np.full(im.shape,255,np.uint8); guide[7:47,x]=0
            cath=np.full(im.shape,255,np.uint8)
            for name,array,ext in [(f'frame_{n}.png',im,'.png'),(f'{n}_GuideWire.tiff',guide,'.tiff'),(f'{n}_MicroCath.tiff',cath,'.tiff')]:
                ok,encoded=cv2.imencode(ext,array)
                if not ok: raise OSError(name)
                archive.writestr(ZipInfo(f'catheter/{name}'),encoded.tobytes())
    return path
if __name__=='__main__': make_demo('tests/fixtures/acquisition.zip')
