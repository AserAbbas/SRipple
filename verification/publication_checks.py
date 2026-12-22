"""Run against an installed SRipple 0.6.1. No files from the prior analysis required."""
import csv

import numpy as np
from disba import PhaseDispersion
from scipy.optimize import brentq

import sripple as sr
from sripple.decomposition import _modes

assert sr.__version__=='0.6.1'

def speeds(a,f):
    # The same guided mode calculation as decompose_wavefield, without receiver integration.
    return 2*np.pi*f/_modes(a,f,0).real

def table(name,columns,rows):
    with open(name+'.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow(columns.split());w.writerows(rows)

# Liang et al. 2022, Sensors 22, 5344, Tables 1 and 2. H1 and H2 are depths.
ref=np.array([1489.741,1500.537,1502.139,1504.784,1508.457])
rows=[]
for f in [10]:
    a=sr.SeabedProfile((sr.Layer(100,2500,5250,2700),),sr.HalfSpace(4000,6500,3280),sr.Water(3000))
    v=speeds(a,f)
    print('Liang',len(v),v[:5],v[:5]-ref)
    for i,c in enumerate(ref): rows.append([i,c,v[i],v[i]-c,100*(v[i]-c)/c])
table('Liang','mode KRAKENC_m_s SRipple_m_s difference_m_s percent',rows)
def secular(v, vp, vs, rho, c):
    """Scholte secular equation (Carcione et al., 2018, Eq. 9)."""
    z = (v / vs)**2
    p = np.sqrt(1 - (v / vp)**2)
    return (2 - z)**2 - 4*p*np.sqrt(1 - z) + 1000/rho*z**2*p/np.sqrt(1 - (v/c)**2)


# Carcione & Helle (2004) Table 1, Carcione et al. (2018) Eq. 9 and Table 1, Shukla et al. (2020) Table II.
rows=[]
for vp,vs,rho,c,reported in [(2745,1390,1180,1480,1058),(2745,1390,1180,1500,1058),(5712,3356,2500,1500,1496)]:
    exact=brentq(secular, .4*min(c, vs), min(c, vs)*.999999, args=(vp, vs, rho, c))
    for h in (500,1000,3000):
        a=sr.SeabedProfile((),sr.HalfSpace(vs,vp,rho),sr.Water(h,c,1000))
        speed=speeds(a,10)[0]
        rows.append([c,vp,vs,rho,h,reported,exact,speed,speed-exact])
table('interfaces','water_speed_m_s vp_m_s vs_m_s density_kg_m3 water_depth_m reported_m_s halfspace_root_m_s SRipple_m_s difference_from_root_m_s',rows)
# Dong et al. 2021, Table 1 and Figure 3. Approximate marker centers in PDF points.
centers={5:[204.75,278.92,320.33],10:[203.75,227.67,261.92,296.67,333.08],20:[203.75,217.17,223.75,237.08,255.83,270.83,308.58,329.67]}
rows=[]
for h in (50,40,39,41,45,55):
    a=sr.SeabedProfile((sr.Layer(70,500,1800,1500),sr.Layer(h,800,2400,1900)),sr.HalfSpace(1200,2800,2300),sr.Water(100))
    arr=np.array([[100,1500,0,1000],[70,1800,500,1500],[h,2400,800,1900],[0,2800,1200,2300]])
    dunkin=PhaseDispersion(*(arr.T/1000),algorithm="dunkin",dc=.0001)
    err=[];dif=[]
    for f,marks in centers.items():
        v=speeds(a,f)
        expected=300+1100*(np.array(marks)-181.1667)/(368.5-181.1667)
        print(h,f,len(v),v) if h in (40,50) else None
        for j,c in enumerate(expected):
            if j>=len(v):rows.append([h,f,j,c,None,None,None,None]);continue
            alt=dunkin(np.array([1./f]),mode=j).velocity*1000 if h in [40,50] else []
            alt=alt[0] if len(alt) else None
            delta=(v[j]-alt) if alt is not None else None
            if delta is not None:dif.append(abs(delta))
            rows.append([h,f,j,c,v[j],v[j]-c,alt,delta])
            err.append(v[j]-c)
    print('Dong',h,len(err),np.max(np.abs(err)),np.sqrt(np.mean(np.square(err))),max(dif,default=None),flush=True)
table('Dong','thickness_m frequency_Hz rank marker_m_s SRipple_m_s difference_m_s disba_m_s SRipple_minus_disba_m_s',rows)
