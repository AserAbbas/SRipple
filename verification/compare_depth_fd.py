"""Independent FD/SRipple comparison for a buried vertical unit force.

Run with Python, NumPy, Numba, Matplotlib and SRipple installed. Outputs go
to a user-specified directory. This optional check is separate from the solver.
"""
from pathlib import Path

import numpy as np
from numba import njit

X = np.array([4., 8., 12., 8.])
Z = np.array([4., 6., 8., 12.])
DT = .0005
N = 361
F = 22.
CENTER = .060
D = .002
ZS = 6.
WATER = 8.


def sripple_traces(wet, duration=2.):
    import sripple as sr
    model = sr.SeabedProfile((sr.Layer(10., 250., 450., 1800., D, D),),
        sr.HalfSpace(350., 650., 2000., D, D), sr.Water(WATER) if wet else None,
        damping_model='kelvin_voigt', reference_frequency_hz=F)
    pulse = sr.prepare_source(frequency=F, center_time=CENTER, peak_force=1.,
        sample_interval=DT, record_duration=duration, max_frequency=120.)
    f = pulse.active_frequencies
    response = sr.synthetic_sensor_records(model, f, X, components='uz',
        source_depth_m=ZS, receiver_depth_m=Z, rtol=1e-5)['uz']
    t, traces, _ = sr.synthesize_source_records(response, f, pulse, profile=model)
    np.testing.assert_allclose(t[:N], np.arange(N)*DT, atol=1.e-12)
    return traces[:N]


@njit(cache=True)
def _advance(nr, nz, h, sub, iw, js, ix, jz, rho, mu, lam, tau):
    # Vertical displacement at (r=i*h, z=j*h), radial displacement
    # half a cell away in both directions. The axis encloses a disk
    # of radius h/2. No SRipple functions or source samples are used.
    dt = DT/sub
    ur = np.zeros((nz+1, nr+1))
    uz = np.zeros_like(ur)
    vr = np.zeros_like(ur)
    vz = np.zeros_like(ur)
    rr = np.zeros_like(ur)
    tt = np.zeros_like(ur)
    zz = np.zeros_like(ur)
    rz = np.zeros_like(ur)
    ar = np.zeros_like(ur)
    az = np.zeros_like(ur)
    records = np.empty((N, len(ix)))
    load = dt/(np.pi*h**3*.25*rho[js])
    inv = 1./np.arange(1., 2*nr+3.)
    for k in range((N-1)*sub+1):
        if k % sub == 0:
            for m in range(len(ix)):
                records[k//sub,m] = uz[jz[m],ix[m]]
        # Kelvin-Voigt stress is the elastic stress evaluated on u + tau*v.
        # There is no viscosity in the water. The shared vertical interface
        # displacement enters each side's constitutive equation separately.
        for j in range(nz+1):
            for i in range(nr+1):
                ar[j,i] = ur[j,i]+tau*vr[j,i]
                az[j,i] = uz[j,i]+tau*vz[j,i]
        for j in range(nz):
            a = lam[j]/h
            b = 2*mu[j]/h
            if j < iw:
                for i in range(nr+1):
                    horiz = 4*ur[j,0] if i == 0 else (ur[j,i]-ur[j,i-1]+
                            .5*inv[i-1]*(ur[j,i]+ur[j,i-1]))
                    stress = a*(horiz+uz[j+1,i]-uz[j,i])
                    rr[j,i] = tt[j,i] = zz[j,i] = stress
                continue
            # Normal stresses at z=(j+1/2)h. On the axis e_rr=e_theta.
            for i in range(nr+1):
                if i == 0:
                    er = et = 2*ar[j,0]
                else:
                    er = ar[j,i]-ar[j,i-1]
                    et = .5*inv[i-1]*(ar[j,i]+ar[j,i-1])
                ez = az[j+1,i]-az[j,i]
                common = a*(er+et+ez)
                rr[j,i] = common+b*er
                tt[j,i] = common+b*et
                zz[j,i] = common+b*ez
            # Harmonic shear modulus. Shear vanishes at water or air.
            if j > iw:
                c = 2*mu[j]*mu[j-1]/((mu[j]+mu[j-1])*h)
                for i in range(nr):
                    rz[j,i] = c*(az[j,i+1]-az[j,i]+ar[j,i]-ar[j-1,i])
        for j in range(nz):
            a = dt/(rho[j]*h)
            b = 2*dt/((rho[j]+(rho[j-1] if j else 0.))*h)
            for i in range(nr):
                hoop = (rr[j,i]+rr[j,i+1]-tt[j,i]-tt[j,i+1])*inv[2*i]
                vr[j,i] += a*(rr[j,i+1]-rr[j,i]+hoop+rz[j+1,i]-rz[j,i])
                shear = (4*rz[j,0] if i == 0 else rz[j,i]-rz[j,i-1]+
                         .5*inv[i-1]*(rz[j,i]+rz[j,i-1]))
                vz[j,i] += b*(shear+zz[j,i]-(zz[j-1,i] if j else 0.))
        t = np.pi*F*(k*dt-CENTER)
        vz[js,0] += load*(1-2*t*t)*np.exp(-t*t)
        for j in range(nz):
            for i in range(nr):
                ur[j,i] += dt*vr[j,i]
                uz[j,i] += dt*vz[j,i]
    return records


def fd_traces(wet, h):
    water = WATER if wet else 0.
    # Rigid far edges lie past the earliest return in this comparison.
    nr, nz = round((150. if wet else 75.)/h), round((75.+water)/h)
    sub = int(np.ceil(DT*(1500. if wet else 650.)/(.35*h)))
    z = (np.arange(nz)+.5)*h-water
    rho = np.where(z<0., 1000., np.where(z<10., 1800., 2000.))
    vs = np.where(z<0., 0., np.where(z<10., 250., 350.))
    vp = np.where(z<0., 1500., np.where(z<10., 450., 650.))
    ix = np.rint(X/h).astype(np.int64)
    jz = np.rint((Z+water)/h).astype(np.int64)
    assert np.all(ix*h == X) and np.all(jz*h-water == Z)
    return _advance(nr, nz, h, sub, round(water/h), round((ZS+water)/h),
                    ix, jz, rho, rho*vs**2, rho*(vp**2-2*vs**2), D/(np.pi*F))


def errors(a, ref):
    return 100*np.linalg.norm(a-ref, axis=0)/np.linalg.norm(ref, axis=0)


GRIDS = (.5, .25, .125)


def summarize(out, records):
    import csv

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out.mkdir(exist_ok=True, parents=True)
    t = np.arange(N)*DT
    np.savez_compressed(out/'records.npz', time_s=t, offset_m=X, depth_m=Z, **records)
    plots = []
    with (out/'trace_comparison.csv').open('w', newline='') as stream:
        table = csv.writer(stream)
        table.writerow(['model', 'offset_m', 'depth_m', 'mesh_m', 'relative_L2_percent',
                        'max_abs_difference_m', 'sripple_peak_m', 'fd_peak_m',
                        'sripple_period_change_percent'])
        for case in ('land','water','water_minus_land'):
            def get(key, case=case):
                if case == 'water_minus_land':
                    return records['water_'+key]-records['land_'+key]
                return records[case+'_'+key]
            ref = get('sr4')
            duration = errors(get('sr2'), ref)
            for h in GRIDS:
                other = get('fd'+str(round(h*1000)))
                err = errors(other, ref)
                print(case, h, 'm, relative L2 (%)', np.round(err, 5), flush=True)
                for i in range(len(X)):
                    table.writerow([case,X[i],Z[i],h,err[i],np.max(abs(other[:,i]-ref[:,i])),
                        np.max(abs(ref[:,i])),np.max(abs(other[:,i])),duration[i]])
            plots.append((ref, other, err))
    blue, rust, ink = '#154569', '#ce592f', '#1b3246'
    with plt.rc_context({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#9cadb8', 'text.color':ink, 'axes.labelcolor':ink,
                         'ytick.color':ink, 'xtick.color':ink, 'pdf.fonttype':42}):
        fig, axes = plt.subplots(4, 2, figsize=(10, 8), sharex=True, sharey='row')
        fig.subplots_adjust(left=.105,right=.975,bottom=.14,top=.78,hspace=.53,wspace=.09)
        fig.text(.055,.94,'Buried source and receivers', fontsize=21, weight='bold')
        fig.text(.055,.902,'Vertical displacement from a 1 N Ricker pulse at 6 m depth  •  22 Hz  •  10 m of soil above a stiffer half-space', fontsize=10)
        fig.legend(handles=[Line2D([],[],color=blue,lw=2.3,label='SRipple'),
            Line2D([],[],color=rust,lw=1.35,ls='--',label='Finite differences (0.125 m grid)')],
            loc='center',bbox_to_anchor=(.49,.866),frameon=False,ncol=2,fontsize=10)
        for j,(ref, other, err) in enumerate(plots[:2]):
            for i, ax in enumerate(axes[:,j]):
                ax.plot(t*1000, ref[:,i]*1e12,color=blue,lw=2.2)
                ax.plot(t*1000, other[:,i]*1e12,color=rust,lw=1.3,ls='--')
                ax.set_xlim(0,180)
                ax.set_xticks(np.arange(0,181,30))
                ax.grid(alpha=.20)
                ax.set_title(f'{X[i]:g} m offset, {Z[i]:g} m depth',loc='left',fontsize=9)
                ax.set_title(f'{err[i]:.3f}% difference',loc='right',fontsize=9,color=rust)
                if i == 3:
                    ax.set_xlabel('Time (ms)')
        for j, title in enumerate(['Land','Same ground under 8 m of water']):
            axes[0,j].text(.5,1.37,title,transform=axes[0,j].transAxes,ha='center',fontsize=12,weight='bold')
        fig.text(.023,.465,'Vertical displacement (pm)',rotation=90,ha='center',fontsize=11)
        fig.text(.055,.045,'Differences use the full 180 ms trace, relative to the SRipple trace norm. No amplitude scaling or time shift was applied.',fontsize=9)
        fig.text(.055,.023,'Depth is measured below the ground or seabed. Each row uses the same vertical scale for both profiles.',fontsize=9)
        fig.savefig(out/'Buried waveform comparison.pdf')
        fig.savefig(out/'waveforms.png',dpi=130)
        plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='New output folder for records, figures and tables')
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for wet, case in [(False,'land'),(True,'water')]:
        print('Computing', case, flush=True)
        for sec in (2, 4):
            records[f'{case}_sr{sec}'] = sripple_traces(wet, sec)
        for h in GRIDS:
            print('FD spacing',h,'m',flush=True)
            records[f'{case}_fd{round(h*1000)}'] = fd_traces(wet,h)
    summarize(out, records)


if __name__ == '__main__':
    main()
