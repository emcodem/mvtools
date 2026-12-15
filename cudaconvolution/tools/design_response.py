# Response of the any-ratio design filters (Kaiser-windowed sinc, src/core/design.cpp rule) at some ratios: gains in
# units of the output Nyquist frequency, -6 dB point, alias leak above 1.2, step overshoot.
import numpy as np
def i0(x): return np.i0(x)
def design(fc,taps,beta,frac=0.0):
    c=taps//2-1; t=np.arange(taps)-c-frac; R=taps/2
    u=1-(t/R)**2; w=np.where(u>=0, i0(beta*np.sqrt(np.clip(u,0,None)))/i0(beta),0)
    h=fc*np.sinc(fc*t)*w; return h/h.sum()
def spec(k,slope,zeros,beta,r,kfull=0.99,mn=8,mx=30):
    kr=k-slope*(1-min(r,1)); fc=min(min(kr*r,kfull),1.0)
    want=max(mn,2*int(np.ceil(zeros/fc-1e-9))); taps=max(2,min(mx,want)); return fc,taps,beta
def stats(h,ratio):
    # response vs f as share of OUTPUT nyquist (input nyquist * ratio)
    t=np.arange(len(h)); t=t-(len(h)-1)/2
    ff=np.linspace(0,1,4001); R=np.abs([np.sum(h*np.exp(-1j*np.pi*f*t)) for f in ff])
    fo=ff/ratio  # in output-nyquist units
    g=lambda x: np.interp(x,fo,R)
    i=np.argmax(R<0.5); s=np.cumsum(h)
    return g(0.4),g(0.7),g(0.9),g(1.0),fo[i],R[fo>=1.2].max() if (fo>=1.2).any() else 0,(s.max()-1)*100
print("ratio role           gain@0.4 @0.7 @0.9 @1.0(outNyq) -6dB(outNyq) alias>1.2 overshoot%")
roles={'H':(0.99,0,8,4.5),'Pnormal':(0.925,0.11,8,5),'Psoft':(0.74,0,8,7.5)}
for r in (0.5,0.5333,0.75):
    for n,(k,sl,z,b) in roles.items():
        fc,taps,beta=spec(k,sl,z,b,r); h=design(fc,taps,beta)
        print("%.4f %-8s fc=%.3f taps=%2d"%(r,n,fc,taps)+"  %.3f %.3f %.3f %.3f  %.3f  %.4f  %.1f"%stats(h,r))
