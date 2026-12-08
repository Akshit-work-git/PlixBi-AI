import numpy as np, os
from PIL import Image, ImageFilter, ImageDraw
import sys
SRC=sys.argv[1] if len(sys.argv)>1 else 'assets/plixbi-male.png'
OUT=sys.argv[2] if len(sys.argv)>2 else 'frames_out'; os.makedirs(OUT,exist_ok=True)
base=Image.open(SRC).convert('RGBA'); W,H=base.size
a=np.array(base).astype(np.float32); rgb=a[...,:3]; al=a[...,3]/255.0
lum=0.299*rgb[...,0]+0.587*rgb[...,1]+0.114*rgb[...,2]
yy,xx=np.mgrid[0:H,0:W]

# ---------------- hair mask
thr=np.where(yy<480,118,62)
dark=(lum<thr)&(al>.5)
face_core=((xx-627)/230.0)**2+((yy-690)/330.0)**2<1.0
mask=dark&((~face_core)|(yy<508))&(yy<860)
mask&=~((xx>=395)&(xx<=885)&(yy>=508)&(yy<=640))     # keep eyes/nose/mouth natural; brows follow the hair
mi=Image.fromarray((mask*255).astype('uint8')).filter(ImageFilter.MedianFilter(5))
hm=np.array(mi.filter(ImageFilter.GaussianBlur(1.3))).astype(np.float32)/255.0
hm=np.clip(hm*1.4,0,1)*al
lo,hi=np.percentile(lum[hm>.6],[2,98])
t=np.clip((lum-lo)/(hi-lo),0,1)**0.85
PAL={'pink':((70,14,54),(255,142,204)),'blue':((12,26,86),(112,168,255)),'blonde':((128,88,34),(255,232,160))}
def recolor(name):
    c0,c1=[np.array(c,dtype=np.float32) for c in PAL[name]]
    col=c0[None,None,:]*(1-t[...,None])+c1[None,None,:]*t[...,None]
    out=rgb*(1-hm[...,None])+col*hm[...,None]
    r=np.dstack([out,a[...,3]]).clip(0,255).astype('uint8')
    return Image.fromarray(r,'RGBA')

# ---------------- eyes
EYES={
 'L':[(95,150),(140,128),(190,112),(240,106),(290,112),(330,132),(352,160),(330,168),(280,170),(220,168),(160,164),(110,158)],
 'R':[(640,160),(670,135),(710,112),(760,98),(810,102),(850,120),(885,138),(870,148),(820,152),(760,152),(700,155),(655,160)]}
def to_orig(p): return [(380+x/2.0,470+y/2.0) for x,y in p]
rng=np.random.default_rng(3)
def lid(img,pts,closed=1.0):
    P=to_orig(pts); xs=[p[0] for p in P]; ys=[p[1] for p in P]
    x0,x1,y0,y1=min(xs),max(xs),min(ys),max(ys)
    A=np.array(img).astype(np.float32)
    # polygon mask (top portion only for half-closed)
    m=Image.new('L',(W,H),0); d=ImageDraw.Draw(m)
    d.polygon(P,fill=255)
    m=m.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2.2))
    M=np.array(m).astype(np.float32)/255.0
    ycut=y0+(y1-y0)*(0.30+0.70*closed)             # closed=1 -> whole eye, 0.45 -> upper part
    M=M*np.clip((ycut-yy)/6.0+0.5,0,1) if closed<1 else M
    # skin colours above and below the eye (ignore very dark / very bright pixels)
    def med(ya,yb):
        reg=(xx>=x0+20)&(xx<=x1-20)&(yy>=ya)&(yy<=yb)&(lum>110)&(lum<235)&(al>.5)
        return np.median(rgb[reg],axis=0)
    top=med(y0-16,y0-5); bot=med(y1+5,y1+17)
    top=top*0.97; bot=bot*0.97
    g=np.clip((yy-y0)/max(1,(y1-y0)),0,1)[...,None]
    fill=top[None,None,:]*(1-g)+bot[None,None,:]*g
    fill=fill+rng.normal(0,2.0,fill.shape)
    A[...,:3]=A[...,:3]*(1-M[...,None])+fill*M[...,None]
    out=Image.fromarray(A.clip(0,255).astype('uint8'),'RGBA')
    # lash line along the (cut) lower lid margin
    S=3; ov=Image.new('RGBA',(W*S//1,H*S//1),(0,0,0,0)) if False else Image.new('RGBA',(W,H),(0,0,0,0))
    dd=ImageDraw.Draw(ov)
    bottom=[p for p in P if p[1]>=y0+(y1-y0)*0.55]
    bottom.sort(key=lambda p:p[0])
    if closed>=1:
        line=[(x0-2,P[0][1] if False else sorted(P,key=lambda p:p[0])[0][1])]+bottom+[(x1+2,sorted(P,key=lambda p:p[0])[-1][1])]
    else:
        yc=ycut; line=[(x0+6,yc+2),((x0+x1)/2,yc+5),(x1-6,yc+2)]
    dd.line(line,fill=(40,26,24,215),width=4,joint='curve')
    ov=ov.filter(ImageFilter.GaussianBlur(1.0))
    out.alpha_composite(ov)
    # soft lid crease above the line
    cr=Image.new('RGBA',(W,H),(0,0,0,0)); dc=ImageDraw.Draw(cr)
    dc.line([(x,y-9) for x,y in line],fill=(110,70,60,70),width=3,joint='curve')
    out.alpha_composite(cr.filter(ImageFilter.GaussianBlur(2.0)))
    return out

def blink(closed):
    img=base.copy()
    for k in ('L','R'): img=lid(img,EYES[k],closed)
    return img

IRIS={'L':((497,538),25),'R':((754,532),24)}
GAZE={'right':0,'ene':22.5,'upright':45,'nne':67.5,'up':90,'nnw':112.5,'wnw':157.5,'left':180,'wsw':202.5,'downleft':225,'ssw':247.5,'down':270,'sse':292.5,'downright':315,'ese':337.5}
def gaze(img,key,deg,reach=(15,6)):
    import math
    A=np.array(img).astype(np.float32)
    for k in ('L','R'):
        (cx,cy),r=IRIS[k]; P=to_orig(EYES[k])
        # opening mask (slightly eroded polygon)
        m=Image.new('L',(W,H),0); ImageDraw.Draw(m).polygon(P,fill=255)
        m=m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))
        M=np.array(m).astype(np.float32)/255.0
        # soft iris disc
        d=np.sqrt((xx-cx)**2+(yy-cy)**2)
        disc=np.clip((r+1.5-d)/2.5,0,1)
        xs=[p[0] for p in P]; ys=[p[1] for p in P]
        # sclera colour from bright pixels in the opening
        reg=(M>.9)&(lum>150)&(d>r+3)
        scl=np.percentile(rgb[reg],90,axis=0) if reg.sum()>20 else np.array([228,220,214.])
        scl=np.maximum(scl,np.array([222,214,208.]))
        top,bot=min(ys),max(ys)
        g=np.clip((yy-top)/max(1,(bot-top)),0,1)[...,None]
        sclera=(scl*0.86)[None,None,:]*(1-g)+(scl*1.0)[None,None,:]*g
        # erase iris -> sclera
        er=(disc*M)[...,None]
        B=A.copy(); B[...,:3]=B[...,:3]*(1-er)+sclera*er
        # iris patch shifted
        dx=math.cos(math.radians(deg))*reach[0]; dy=-math.sin(math.radians(deg))*reach[1]
        if deg in(0,180): dy=0
        if deg in(90,270): dx=0
        sh=np.zeros_like(A[...,:3]); sa=np.zeros((H,W),np.float32)
        ix,iy=int(round(dx)),int(round(dy))
        src=A[...,:3]; srcd=disc
        y0,y1=int(cy-r-4),int(cy+r+5); x0,x1=int(cx-r-4),int(cx+r+5)
        patch=src[y0:y1,x0:x1]; pd=srcd[y0:y1,x0:x1]
        sh[y0+iy:y1+iy,x0+ix:x1+ix]=patch; sa[y0+iy:y1+iy,x0+ix:x1+ix]=pd
        w=(sa*M)[...,None]
        B[...,:3]=B[...,:3]*(1-w)+sh*w
        # keep upper-lid shadow over the iris
        shade=np.clip(1-((yy-top)/max(1,(bot-top)))*2.4,0,1)*0.22*M
        B[...,:3]*= (1-shade[...,None])
        A=B
    return Image.fromarray(A.clip(0,255).astype('uint8'),'RGBA')

# ---------------- mouth + brow frames (talking, thinking)
def smooth(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def vwarp(img,dyfun):
    A=np.array(img).astype(np.float32)
    dy=dyfun(yy.astype(np.float32),xx.astype(np.float32))
    sy=np.clip(yy-dy,0,H-1); y0=np.floor(sy).astype(int); y1=np.clip(y0+1,0,H-1); f=(sy-y0)[...,None]
    out=A[y0,xx]*(1-f)+A[y1,xx]*f
    return Image.fromarray(out.clip(0,255).astype('uint8'),'RGBA')
def mouth(s_open,rx,teeth):
    wxf=lambda x: np.clip(1-((x-638)/rx)**2,0,1)**1.25
    img=vwarp(base,lambda y,x: s_open*smooth(y,812,828)*(1-smooth(y,872,975))*wxf(x))
    A=np.array(img).astype(np.float32)
    seam=813.0
    gh=s_open*wxf(xx.astype(np.float32))                      # gap height per column
    t=(yy-seam)/np.maximum(gh,1e-3)
    M=((yy>=seam)&(yy<=seam+gh)&(gh>1.5)).astype(np.float32)
    Mi=Image.fromarray((M*255).astype('uint8')).filter(ImageFilter.GaussianBlur(1.3))
    M=np.array(Mi).astype(np.float32)/255.0
    dark=np.array([52,19,27.]); tongue=np.array([150,72,86.]); tooth=np.array([226,219,212.])
    col=np.zeros((H,W,3),np.float32)+dark
    if teeth:
        tw=(smooth(0.34-t,-0.04,0.10)*smooth(gh,7,12))[...,None]   # upper teeth only where the mouth is open enough
        col=col*(1-tw)+tooth*tw
        tg=smooth(t,0.55,0.9)[...,None]*0.85
        col=col*(1-tg)+tongue*tg
    else:
        tg=smooth(t,0.6,1.0)[...,None]*0.55
        col=col*(1-tg)+tongue*tg
    A[...,:3]=A[...,:3]*(1-M[...,None])+col*M[...,None]
    return Image.fromarray(A.clip(0,255).astype('uint8'),'RGBA')
def raised():
    wx=lambda x: np.clip(1-((x-640)/260.0)**2,0,1)
    return vwarp(base,lambda y,x: -8.0*np.exp(-((y-480)/26.0)**2)*wx(x))

frames={'rest':base,'closed':blink(1.0),'half':blink(0.45),'grin':mouth(24,120,True),'puff':mouth(11,105,False),'raised':raised()}
for key,deg in GAZE.items(): frames[key]=gaze(base,key,deg)
for n in PAL: frames[n]=recolor(n)
SIZE=768
for n,im in frames.items():
    im.resize((SIZE,SIZE),Image.LANCZOS).save(f'{OUT}/{n}.png')
    # composite on lilac for quick preview
    bg=Image.new('RGBA',im.size,(236,232,248,255)); bg.alpha_composite(im)
    bg.convert('RGB').resize((500,500),Image.LANCZOS).save(f'{OUT}/prev_{n}.jpg',quality=88)
print('ok',list(frames))
