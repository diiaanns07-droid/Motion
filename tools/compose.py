"""Composite actual 3D passes using camera projection, then encode via FFmpeg."""
import argparse
import subprocess
from pathlib import Path
import math
import sys
import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
from contract import ROOT, SPEC, pose, spans, screen_x

parser=argparse.ArgumentParser()
parser.add_argument("--folder",type=Path,default=ROOT/"build")
parser.add_argument("--out",type=Path,default=ROOT/"build/preview.mp4")
parser.add_argument("--checks",action="store_true")
parser.add_argument("--full-rate",action="store_true",help="Read every source frame at 60 fps")
parser.add_argument("--clean",action="store_true",help="No atmospheric pass")
opt=parser.parse_args()
cv.setNumThreads(3)
src=opt.folder
opt.out.parent.mkdir(parents=True,exist_ok=True)
def read(stage,frame):
    path=src/stage/f"{frame:04d}.png"
    if not path.exists(): raise FileNotFoundError(path)
    return cv.imdecode(np.fromfile(path,dtype=np.uint8),cv.IMREAD_COLOR)
H,W=read("shell",1).shape[:2]
scale=W/960
focal=W*SPEC["camera"]["lens"]/SPEC["camera"]["sensor"]
Y,X=np.ogrid[-1:1:H*1j,-1:1:W*1j]
vignette=(1-.16*X**2-.135*Y**2-.06*(X*Y)**2).astype("float32")[:,:,None]
rng=np.random.default_rng(SPEC["seed"])
snow=rng.uniform([ -5.7,-1.58,.0,.0,.35,.15],[5.7,-.10,3.3,6,1.16,.78],(2030,6))
# Virtual emitters reflected in the plane y=0 share one clock across all rooms.
city=[]
for x0 in np.arange(-25,27,4.8):
    y=rng.uniform(24,46)
    for j in range(rng.integers(4,10)):
        for k in range(5):
            if rng.random()>.445: continue
            city.append((x0+.64*k,y,(j-3)*1.07+.2,float(rng.uniform(.5,1.8)),int(rng.choice([0,0,1,2]))))
city=np.array(city)
tints=[(44,132,219),(147,112,74),(200,190,136)]
def blur(a,r):
    if r>5:
        ds=cv.resize(a,(W//4,H//4),interpolation=cv.INTER_AREA)
        return cv.resize(cv.GaussianBlur(ds,(0,0),r/4),(W,H),interpolation=cv.INTER_LINEAR)
    return cv.GaussianBlur(a,(0,0),r)
def atmosphere(frame,im):
    t=(frame-1)/SPEC['fps']
    cx,cy,cz,shift=pose(frame)
    offset=(.5-shift)*W
    base=im.astype('float32')/255
    # The central aluminium posts occlude objects on the far side of the glass.
    glass=np.ones((1,W,1),np.float32)
    for post in SPEC['panes']['edges']:
        l=round(W*screen_x(frame,post-.057))
        r=round(W*screen_x(frame,post+.057))
        glass[:,max(0,l):max(0,r)]=0
    lights=np.zeros_like(base)
    for x,y,z,r,k in city:
        u=round(offset+focal*(x-cx)/(y-cy))
        v=round(H/2-focal*(z-cz)/(y-cy))
        if -6<u<W+6 and 0<v<H:
            cv.circle(lights,(u,v),max(1,round(r*scale)),tints[int(k)],-1)
    for j in range(2):
        u=round(offset+focal*(6.5-2.11*t+.49*j-cx)/(14-cy))
        v=round(H/2-focal*(-.74-cz)/(14-cy))
        cv.circle(lights,(u,v),round(4*scale),(182,212,248),-1)
        cv.line(lights,(u-45,v),(u+45,v),(7,12,21),1)
    refl=(blur(lights,3.1*scale)*.42+blur(lights,13*scale)*1.35)/255
    base=base*(1-.045*glass)+glass*(refl+np.array([.029,.018,.011],np.float32))
    bright=np.maximum(base-.69,0)
    base+=.43*blur(bright,6*scale)+.63*blur(bright,24*scale)
    base*=vignette
    # Fixed world positions, gravity and wind. Near flakes have larger circles of confusion.
    x,y,z,a,v,mag=snow.T
    drift=.078*np.sin(a+1.45*t)+.205*t
    dist=y-cy
    sx=offset+focal*(x+drift-cx)/dist
    sy=H/2-focal*((z-v*t)%3.3-cz)/dist
    px,py,pz,ps=pose(frame-.74)
    prev=(.5-ps)*W+focal*(x+drift-.0025-px)/(y-py)
    delta_y=(cz-pz+v*.74/SPEC['fps'])*focal/dist
    sel=np.where((sx>-32)&(sx<W+32)&(sy>-15)&(sy<H+15))[0]
    dust=np.zeros((H,W),np.float32)
    for low,high,radius,opacity in ((1.09,3,.94,.51),(.57,1.09,1.95,.36),(.0,.57,4.15,.235)):
        layer=np.zeros_like(dust)
        for j in sel:
            if low<=dist[j]<high:
                x1,y1,x2,y2=round(sx[j]),round(sy[j]),round(prev[j]),round(sy[j]-delta_y[j])
                cv.line(layer,(x1,y1),(x2,y2),float(mag[j]),max(1,round(radius*scale)))
        dust+=blur(layer,radius*scale)*opacity
    base=base*(1-dust[:,:,None])+dust[:,:,None]*np.array([1,.92,.82],np.float32)
    base*=np.array([1.012,.987,.987],np.float32)
    return np.clip(base*255+.5,0,255).astype('uint8')

def composite(frame):
    result=np.zeros((H,W,3),np.uint8)
    last=0
    for stage,(a,b) in spans(frame).items():
        left,right=round(W*a),round(W*b)
        assert last==left
        part=read(stage,frame)
        assert result.shape==part.shape
        result[:,left:right]=part[:,left:right]
        last=right
    assert last==W
    return result if opt.clean else atmosphere(frame,result)

if __name__=="__main__":
    step=1 if opt.full_rate else SPEC["preview_step"]
    fps=SPEC["fps"]//step
    frames=range(1,SPEC["frames"]+1,step)
    # Short GOPs keep seeks responsive in the interactive player.
    command=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgr24",
             "-s",f"{W}x{H}","-r",str(fps),"-i","pipe:0","-c:v","libx264","-threads","6",
             "-crf","15","-preset","fast","-g","8","-bf","0","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(opt.out)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
        for frame in frames:
            image=composite(frame)
            if opt.checks and frame in (1,69,115,143,177,207,235,287):
                cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,94])[1].tofile(src/f"review-{frame:03}.jpg")
            enc.stdin.write(image.tobytes())
        enc.stdin.close()
        if enc.wait(): raise RuntimeError("Encoding failed")
    print("Encoded",len(frames),"frames",W,H,fps,"fps")
