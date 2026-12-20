"""Simulation notebook workflow: shared responses, acquisition previews and exports.

Sources and receivers are at the seabed/free surface, on the x line.
Vertical and inline sources use the same receiver types. Transverse
horizontal sources act in +y; their selected sensor components also use +y.
"""
import hashlib
import json
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import helpers as ui

_IMPORTED_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
from sripple.waveform_io import SENSOR_TYPES, WaveformExportError, export_waveforms


def check_helpers():
    """Check that simulation helpers belong to this release and kernel.
    
    Returns
    -------
    None
        Raises RuntimeError if a restart is needed.
    """
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=_IMPORTED_SHA:
        raise RuntimeError('Simulation helpers changed. Restart the kernel and Run All.')
    if ui.PACKAGE_DIR!=Path(__file__).resolve().parents[1]:
        raise RuntimeError('Helpers belong to different releases. Restart the kernel.')


def receiver_groups(profile,groups,source_x_m=0.,*,source_direction='vertical'):
    """Validate and copy source/receiver geometry and sensor settings.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Required fields: label, type, x_m. Types: vertical_displacement,
        radial_displacement (m); vertical_velocity, radial_velocity (m/s);
        vertical_acceleration, radial_acceleration (m/s^2); inline_strain
        (dimensionless), strain_rate (1/s); pressure (Pa);
        transverse_displacement (m), transverse_velocity (m/s),
        transverse_acceleration (m/s^2). Transverse force accepts transverse
        sensors only; vertical force accepts the others. Pressure needs water.
        Optional gauge_length_m=L>0 applies to strain/rate only:
        [ux(r+L/2)-ux(r-L/2)]/L; None is point strain. Positions x_m are signed
        absolute coordinates, not offsets.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Sources and receivers are fixed at
        the seabed/free surface; receivers/gauges cannot touch the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    list of dict
        Sorted positions, positive offsets, component codes and units.
    
    Notes
    -----
    Copy and validate groups; x is signed position, offset is abs(x-source).
    """
    if not isinstance(source_direction,str) or source_direction not in ('vertical','radial','transverse'):
        raise ValueError("SOURCE_DIRECTION must be vertical, radial (inline +x) or transverse (+y).")
    if not np.isfinite(source_x_m):raise ValueError('source_x_m must be finite')
    if not groups:raise ValueError('Define at least one receiver group')
    result=[];labels=set()
    for i,item in enumerate(groups):
        if not isinstance(item,dict) or not {'type','x_m'} <= set(item):
            raise ValueError(f'Receiver group {i+1} needs type and x_m. Supply positions in metres, e.g. x_m=[2, 4, 6].')
        unknown=set(item)-{'label','type','x_m','gauge_length_m'}
        if unknown:raise ValueError(f'Unknown receiver group field {unknown} in group {i+1}. Use label, type, x_m and optional gauge_length_m.')
        kind=item.get('type');label=str(item.get('label',kind))
        if kind not in SENSOR_TYPES:raise ValueError('Receiver type must be one of '+', '.join(SENSOR_TYPES))
        if not label or label in labels:raise ValueError('Receiver group labels must be nonempty and unique')
        labels.add(label)
        x=np.array(item['x_m'],float,copy=True)
        if x.ndim!=1 or not x.size or not np.isfinite(x).all() or len(np.unique(x))!=len(x):
            raise ValueError('Each group needs finite, distinct x_m positions')
        x=np.sort(x);r=abs(x-source_x_m)
        if np.any(r<=0):raise ValueError(f'{label}: A point receiver cannot coincide with the point source at x = {source_x_m:g} m. Move the receiver or change SOURCE_X_M.')
        component,order,unit=SENSOR_TYPES[kind];gauge=item.get('gauge_length_m')
        if (component=='ut')!=(source_direction=='transverse'):
            raise ValueError('Select transverse sensors for a transverse source; vertical/radial/strain/pressure sensors for a vertical or radial source')
        if component=='p' and profile.water is None:raise ValueError('Pressure receivers require water')
        if gauge is not None:
            from sripple.tlm import _positive_gauge_length
            gauge = _positive_gauge_length(gauge)
            if component!='exx':raise ValueError('A positive gauge_length_m applies only to strain or strain_rate')
            if np.any(r<=gauge/2):raise ValueError('A strain gauge cannot touch or cross the point source')
        result.append({'label': label,'type': kind,'x_m': x,'offset_m': r,'component': component,
                           'source_direction': source_direction,'source_side': np.sign(x-source_x_m),
                           'derivative_order': order,'unit': unit,'gauge_length_m': gauge})
    return result


def _plan(groups):
    queries=[];components=set()
    for group in groups:
        r=group['offset_m'];gauge=group['gauge_length_m']
        queries.extend(r if gauge is None else np.r_[r-gauge/2,r+gauge/2])
        components.add(group['component'] if gauge is None else 'ux')
    offsets=np.unique(queries);mapping=[]
    for group in groups:
        r=group['offset_m'];gauge=group['gauge_length_m']
        mapping.append((group['component'] if gauge is None else 'ux',
            tuple(np.searchsorted(offsets,r if gauge is None else r-gauge/2)),
            None if gauge is None else tuple(np.searchsorted(offsets,r+gauge/2)),gauge))
    return offsets,tuple(sorted(components)),tuple(mapping)


def _mapped(data,mapping):
    out={}
    for i,(component,left,right,gauge) in enumerate(mapping):
        value=data[component][list(left)]
        if right is not None:value=(data[component][list(right)]-value)/gauge
        out[str(i)]=value
    return out


class ResponseCache:
    """Bounded in-memory cache of converged mechanical transfer responses.
    
    Parameters
    ----------
    max_bytes : int, optional
        Positive approximate memory budget in bytes; default 128*1024**2 (128 MiB).
        Least recently used entries are discarded when this budget is reached.
    
    Notes
    -----
    Keys include model, force direction, geometry, components, gauges and numerical
    settings. Waveform, amplitude and temporal derivatives are excluded for reuse.
    Only complete successful calculations enter the cache. Restart for a fresh cache.
    """
    def __init__(self,max_bytes=128*1024**2):
        if not np.isfinite(max_bytes) or max_bytes<1:raise ValueError('max_bytes must be positive')
        self.max_bytes=int(max_bytes);self.entries=OrderedDict();self.bytes=0
    def get(self,key):
        if key not in self.entries:return None
        data,info,size=self.entries.pop(key);self.entries[key]=(data,info,size)
        return {c:a.copy() for c,a in data.items()},deepcopy(info)
    def put(self,key,data,info):
        size=sum(a.nbytes for a in data.values())+len(json.dumps(info))+256
        if size>self.max_bytes:return
        if key in self.entries:self.bytes-=self.entries.pop(key)[2]
        while self.entries and self.bytes+size>self.max_bytes:self.bytes-=self.entries.popitem(last=False)[1][2]
        self.entries[key]=({c:a.copy() for c,a in data.items()},deepcopy(info),size);self.bytes+=size


def run_simulation(profile,groups,source,*,source_x_m=0.,rtol=1e-4,max_refine=10,
                   max_samples=2000000,max_seconds=None,cache=None,progress=None,source_direction='vertical'):
    """Compute shared responses and synthesize the selected receiver quantities.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (distinct signed positions, m), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Sources and receivers are fixed at
        the seabed/free surface; receivers/gauges cannot touch the source.
    rtol : float, optional
        Default: 0.0001.
        Positive dimensionless relative integration tolerance. Smaller values
        generally require more samples; this controls numerical convergence, not
        uncertainty in soil properties.
    max_refine : int, optional
        Default: 10.
        Maximum integration range/step refinements per frequency. Failure to
        converge raises; failed results never enter the cache.
    max_samples : int, optional
        Default: 2000000.
        Maximum wavenumber integration intervals per frequency, not the time-
        record sample count.
    max_seconds : float or None, optional
        Default: None (no deadline).
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    cache : ResponseCache or None, optional
        Default: None.
        Bounded converged mechanical-response cache. Compatible source
        waveforms, force amplitudes and temporal derivatives can reuse
        responses.
    progress : callable or None, optional
        Default: None.
        Callback receiving an event dict with phase, elapsed_seconds, and
        frequency/index/count when available; return value ignored.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    dict
        Executed profile/source, groups, integration checks, timings and settings. Base transfer is per unit force; derivatives are applied to spectra/traces.
    
    Notes
    -----
    Run only excited frequencies; reuse shared components across sensor groups.
    """
    from sripple import (
        RunControl,
        __version__,
        synthesize_source_records,
        synthetic_sensor_records,
    )
    check_helpers();groups=receiver_groups(profile,groups,source_x_m,source_direction=source_direction)
    offsets,components,mapping=_plan(groups)
    # Group derivative orders/labels do not affect mechanical response convergence.
    signature=(profile,source_direction,tuple(offsets),components,mapping,float(rtol),max_refine,max_samples)
    f=source.active_frequencies;rows={c:[] for c in components};info=[];missing=[];hits=0
    control=RunControl(max_seconds=max_seconds,progress=progress);start=time.monotonic()
    for frequency in f:
        control.check();key=(signature,float(frequency));stored=None if cache is None else cache.get(key)
        if stored is None:missing.append(float(frequency))
    pending=[]
    if missing:
        # The observable callback checks finite-gauge cancellation directly.
        observer=(lambda values,frequency:_mapped(values,mapping)) if any(g['gauge_length_m'] is not None for g in groups) else None
        values,checks=synthetic_sensor_records(profile,missing,offsets,components=components,rtol=rtol,
            max_refine=max_refine,max_samples=max_samples,observables=observer,return_info=True,control=control,source_direction=source_direction)
        for i,frequency in enumerate(missing):
            pending.append(((signature,frequency),{c:values[c][i] for c in components},checks[i]))
    newly={key:(data,check) for key,data,check in pending}
    for frequency in f:
        control.check();key=(signature,float(frequency));stored=newly.get(key)
        if stored is None:stored=cache.get(key);hits+=1
        data,check=stored
        for c in components:rows[c].append(data[c])
        # Gauge callbacks index the requested groups, not the endpoint grid.
        # Annotate a copy because users may rename groups between cache hits.
        check = deepcopy(check)
        for steps in check.get("convergence_drivers", {}).values():
            for entry in steps:
                if entry["offset_m"] is None:
                    group = groups[int(entry["observable"])]
                    entry["offset_m"] = float(group["offset_m"][entry["index"]])
                    entry["component"] = group["component"]
                    entry["group"] = group["label"]
        info.append(check)
    control.check()
    mechanical={c:np.asarray(values) for c,values in rows.items()};outputs=[]
    for i,group in enumerate(groups):
        H=np.stack([_mapped({c:mechanical[c][j] for c in components},mapping)[str(i)] for j in range(len(f))])
        # Cache only positive distances. A fixed +x point load reverses the
        # outward receiver, vertical, pressure and inline strain across x=0.
        if source_direction=='radial':
            H *= group['source_side'][None,:]
        t,traces,spectra=synthesize_source_records(H,f,source,derivative_order=group['derivative_order'],profile=profile)
        outputs.append(dict(**group,transfer=H,time_s=t,traces=traces,spectra=spectra))
    control.check()
    if cache is not None:
        for key,data,check in pending:cache.put(key,data,check)
    return {'profile': profile,'source_x_m': float(source_x_m),'source_direction': source_direction,'source': source,'groups': outputs,
        'frequency_hz': f.copy(),'integration_checks': info,'rtol': float(rtol),
        'version': __version__,'elapsed_seconds': time.monotonic()-start,
        'integration_settings': {'scalar_damping_fallback': None,'rtol': float(rtol),'max_refine': int(max_refine),'max_samples': int(max_samples),'max_seconds': max_seconds},
        'solved_frequencies': len(missing),'reused_frequencies': hits,'components': components}


def plot_geometry(profile,groups,source_x_m=0.,*,source_direction='vertical',
                  show_identical_rows=False):
    """Plot a cross-section and compare sensor layouts when positions differ.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (distinct signed positions, m), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Sources and receivers are fixed at
        the seabed/free surface; receivers/gauges cannot touch the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    show_identical_rows : bool, optional
        Default: False.
        Show separate rows even when all groups share the same positions.
        One group always uses a single panel. Different positions always
        produce a second panel. The comparison ignores input order.

    Returns
    -------
    matplotlib.figure.Figure
        The optional second panel shows one row per group and the receiver count.
    """
    import matplotlib.pyplot as plt
    checked=receiver_groups(profile,groups,source_x_m,source_direction=source_direction)
    if not isinstance(show_identical_rows, (bool, np.bool_)):
        raise ValueError("SHOW_IDENTICAL_RECEIVER_ROWS must be True or False without quotes.")
    # receiver_groups sorts signed coordinates. Equal absolute offsets can
    # still refer to receivers on opposite sides of the source.
    first = checked[0]['x_m']
    same = all(np.array_equal(first, g['x_m']) for g in checked[1:])
    show_rows = len(checked) > 1 and (not same or show_identical_rows)
    if show_rows:
        row_height = 0.8 + 0.42 * len(checked)
        fig, (ax, tracks) = plt.subplots(
            2, 1, figsize=(11, 4.4 + row_height), sharex=True,
            gridspec_kw={'height_ratios': [3.4, row_height]}, constrained_layout=True)
    else:
        fig, ax = plt.subplots(figsize=(11, 4.3), constrained_layout=True)
    xs = np.unique(np.concatenate([g['x_m'] for g in checked]))
    positions = np.r_[source_x_m, xs]
    pad=max(2.,np.ptp(positions)*.06);lo=positions.min()-pad;hi=positions.max()+pad
    base=sum(l.thickness for l in profile.layers);end=max(20.,base*1.4);top=0.
    earth = ('#F3CF93', '#D5E5C1', '#E7BBA7', '#E1D6EC', '#EDE1B9')
    for i,layer in enumerate(profile.layers):
        bottom=top+layer.thickness
        ax.axhspan(top,bottom,facecolor=earth[i%len(earth)],edgecolor='#938875',linewidth=.6)
        ax.text(hi-.012*(hi-lo),bottom-min(.018*end, .12*layer.thickness),f'Layer {i+1}',ha='right',va='bottom',fontsize=9);top=bottom
    ax.axhspan(top,end,color='0.8',alpha=.5);ax.text(hi-.012*(hi-lo),end-.018*end,'Half-space',ha='right',va='bottom',fontsize=9)
    water=0 if profile.water is None else profile.water.depth
    if water:ax.axhspan(-water,0,color='#B9E3FA');ax.text(lo+.035*(hi-lo),-water/2,'Water',ha='left',va='center',clip_on=True)
    ax.axhline(0,color='0.3');ax.plot(source_x_m,0,'r>' if source_direction=='radial' else 'r*',ms=14,
        label={'vertical':'Vertical point force','radial':'Inline point force (+x)','transverse':'Horizontal +y force (out of section)'}[source_direction])
    # Draw each location once so a later group cannot hide a co-located one.
    if len(checked) == 1:
        label = f"{checked[0]['label']} ({len(xs)})"
    elif same:
        label = f"{len(xs)} shared positions · {len(checked)} groups"
    else:
        label = f"Receiver positions ({len(xs)})"
    ax.plot(xs, np.zeros_like(xs), 'v', color='#146a9c', ms=6, label=label)
    ax.set(xlim=(lo, hi), ylim=(end, -max(water, 2.)),
           ylabel='Depth below seabed (m)' if water else 'Depth below ground (m)',
           title='Source and receivers at the seabed' if water else 'Source and receivers at the ground surface')
    # Keep the legend clear of the surface, including for dry or shallow sites.
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=9, frameon=False, handletextpad=0.5)
    ax.set_title(ax.get_title(), y=1., pad=29)
    xlabel = 'Horizontal position x (m)'
    if not show_rows:
        ax.set_xlabel(xlabel)
        return fig

    from textwrap import fill
    labels = []
    for i, g in enumerate(checked):
        x = g['x_m']
        tracks.plot(x, np.full(len(x), i), 'o', color=f'C{i % 10}', ms=4.5)
        labels.append(fill(f"{g['label']} ({len(x)})", width=32))
    tracks.axvline(source_x_m, color='r', ls=':', label='Source x')
    tracks.set(yticks=np.arange(len(checked)), yticklabels=labels, xlabel=xlabel,
               ylim=(len(checked) - 0.4, -0.6))
    tracks.set_title('Receiver layout by sensor type', fontsize=10)
    tracks.grid(axis='x', alpha=.2)
    return fig


def plot_source(source,*,source_direction='vertical'):
    """Preview requested and actually used forces in time and frequency.
    
    Parameters
    ----------
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    matplotlib.figure.Figure
        Time (s), force (N), frequency (Hz), force spectrum (N s).
    """
    import matplotlib.pyplot as plt
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,3.7))
    ax.plot(source.time,source.requested_force,color='0.55',ls='--',label='Requested force')
    ax.plot(source.time,source.force,color='C0',label='Force actually used')
    ax.set(xlabel='Time (s)',ylabel={'vertical':'Vertical','radial':'Inline +x','transverse':'Transverse +y'}[source_direction]+' force (N)',title=source.kind.replace('_',' ').title());ax.legend(fontsize=8)
    requested=abs(np.fft.rfft(source.requested_force))*source.dt
    bx.plot(source.frequency,requested,color='0.55',ls='--',label='Requested spectrum')
    bx.plot(source.frequency,abs(source.spectrum),color='C0',label='Used spectrum')
    bx.plot(source.active_frequencies,abs(source.spectrum[source.active]),'.',ms=3,color='C0')
    bx.axvline(source.metadata['max_simulation_frequency_hz'],color='C3',ls=':',label='Simulation band limit')
    bx.set(xlabel='Frequency (Hz)',ylabel='Force spectrum (N s)',xlim=(0,min(source.frequency[-1],1.5*source.metadata['max_simulation_frequency_hz'])))
    bx.legend(fontsize=8)
    for a in (ax,bx):a.grid(alpha=.2)
    fig.suptitle('DC removed; filtered force normalized to the specified peak. Dots are frequencies to be solved.',fontsize=10)
    fig.tight_layout();return fig


def sampling_notes(profile,groups,source,source_x_m=0.,*,source_direction='vertical'):
    """Explain periodic records, bandwidth and a rough arrival window.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (distinct signed positions, m), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Sources and receivers are fixed at
        the seabed/free surface; receivers/gauges cannot touch the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    list of str
        Displayed notes; not a guarantee that all late arrivals fit.
    """
    checked=receiver_groups(profile,groups,source_x_m,source_direction=source_direction)
    offsets, _, _ = _plan(checked)
    far = float(offsets.max())
    active = source.active_frequencies
    speed = profile.vs_min
    work = 0.0
    largest = 0.0
    # Initial split-integration grid in sripple.synthetics. The pole
    # interval spans 6*w/v with dk <= (w/v)*Dmin/10. Extra refinements,
    # tails, layers and cache hits make this a workload indicator only.
    for hz in active:
        resolved = profile.at_frequency(float(hz), 0.)
        vmin = resolved.vs_min
        if resolved.water is not None:
            vmin = min(vmin, resolved.water.sound_speed)
        speed = min(speed, vmin)
        loss = resolved.min_damping(0.)
        intervals = max(60./loss if loss > 0 else float('inf'), 240.*hz*far/vmin)
        work += intervals
        largest = max(largest, intervals)
    estimate = source.metadata['energy_end_s'] + 1.25*far/speed
    messages = []

    def show(text, warning=False):
        messages.append(text)
        ui.notice(text, 'warning' if warning else 'info')

    if source.metadata.get('bandwidth_warning'):
        show(source.metadata['bandwidth_warning'], True)
    show(f"{len(active):,} excited frequencies at {1/source.duration:g} Hz spacing. "
         f"Sample interval {source.dt:g} s. Smaller time steps alone do not add "
         "mechanical solves at a fixed record duration and source band.")
    if len(active) >= 500 or work >= 10_000_000 or largest >= 500_000:
        show(f"Potentially expensive simulation. {len(active):,} frequencies, "
             f"about {work:,.0f} initial integration intervals before refinement "
             "on a fresh run. Low damping can require fine spacing. Check the "
             "duration and frequency range. For a preview, consider a positive "
             "SOURCE_AMPLITUDE_FLOOR and inspect the resulting pulse.", True)
    if source.periodic:
        show("Periodic steady-state source. The record repeats every period.")
    else:
        if estimate >= source.duration:
            show(f"Record duration may be insufficient. The estimated arrival window "
                 f"reaches {estimate:.3g} s at {far:g} m, compared with a "
                 f"{source.duration:g} s record. Late arrivals may wrap into the "
                 "beginning. Increase RECORD_DURATION_S and compare the traces.", True)
        else:
            show(f"Fourier records repeat every {source.duration:g} s. "
                 f"The estimated arrival window reaches {estimate:.3g} s. "
                 "Check for later arrivals by repeating with a longer record.")
        if source.metadata['edge_peak_fraction'] > .02:
            show("The used source has noticeable amplitude near the record edges. "
                 "Check its timing, frequency range and record duration.", True)
    if source.metadata['band_energy_fraction_before_peak_renormalization'] < .9:
        show("Bandlimiting or mean removal changes the requested source appreciably. "
             "Inspect the force preview.", True)
    return messages


def plot_waterfall(group,*,time_limits=None,position_limits=None,normalization='trace',max_traces=35):
    """Plot normalized traces alongside the physical-amplitude time map.
    
    Parameters
    ----------
    group : dict
        Calculated group from run_simulation(...)["groups"], containing
        positions, spectra, time_s, traces, component, type and unit.
    time_limits : pair of float or None, optional
        Default: None.
        Displayed (start, end) in seconds; None uses the full record.
    position_limits : pair of float or None, optional
        Default: None.
        Displayed (x_min, x_max) in metres; None uses all receivers.
    normalization : {'trace', 'global'}, optional
        Default: 'trace'.
        trace uses each trace peak; global uses a shared peak. Physical-
        amplitude panel and exports retain their units.
    max_traces : int, optional
        Default: 35.
        Positive maximum displayed waterfall traces; all receivers remain in
        calculations/maps/exports.
    
    Returns
    -------
    matplotlib.figure.Figure
        Display normalization changes no stored samples.
    """
    import matplotlib.pyplot as plt
    if normalization not in ('trace','global'):raise ValueError('normalization must be trace or global')
    if isinstance(max_traces,bool) or int(max_traces)!=max_traces or max_traces<1:raise ValueError('max_traces must be a positive integer')
    t=group['time_s'];traces=group['traces'];x=group['x_m'];peak=np.max(abs(traces))
    for name,limits,samples in [('TIME_LIMITS_S',time_limits,t),('POSITION_LIMITS_M',position_limits,x)]:
        if limits is None:continue
        try:
            bounds=np.asarray(limits,float)
        except (ValueError,TypeError) as exc:
            raise ValueError(f'{name} needs two numbers or None for the full range.') from exc
        if bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0]>=bounds[1] or not np.any((samples>=bounds[0]) & (samples<=bounds[1])):
            raise ValueError(f'{name} = {limits!r}. Choose increasing limits containing data in [{min(samples):g}, {max(samples):g}] or use None.')
    spacing=float(np.min(np.diff(x))) if len(x)>1 else 1.
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.8))
    for j in np.unique(np.linspace(0,len(x)-1,min(len(x),int(max_traces))).astype(int)):
        scale=np.max(abs(traces[:,j])) if normalization=='trace' else peak
        line=np.zeros_like(t) if scale==0 else traces[:,j]/scale
        ax.plot(x[j]+.45*spacing*line,t,color='C0',lw=.7)
    ax.set(xlabel='Receiver x (m)',ylabel='Time (s)',title=f'Waterfall - {normalization} normalization',ylim=(t[-1],0))
    image=bx.pcolormesh(x,t,traces,cmap='RdBu_r',vmin=-max(peak,1e-300),vmax=max(peak,1e-300),shading='nearest',rasterized=True)
    bx.set(xlabel='Receiver x (m)',ylabel='Time (s)',title='Physical amplitudes',ylim=(t[-1],0))
    fig.colorbar(image,ax=bx,label=group['unit'])
    for a in (ax,bx):
        if time_limits is not None:a.set_ylim(time_limits[1],time_limits[0])
        if position_limits is not None:a.set_xlim(position_limits)
    direction={'ut':'  |  Transverse +y','ux':'  |  Radial, positive outward'}.get(group['component'],'')
    if group.get('source_direction')=='radial':direction+='  |  Inline force +x'
    fig.suptitle(f"{group['label']}  |  {len(x)} receivers  |  Peak {peak:.3g} {group['unit']}{direction}",fontsize=11)
    fig.tight_layout();return fig


def plot_dispersion(group,frequencies,*,velocity_min=80.,velocity_max=600.,velocity_step=2.,modal=None,min_aperture_wavelengths=1.,
                    steering="plane",weighting="none",normalize_traces=True):
    """Plot steered array power and optional theoretical-mode overlays.
    
    Parameters
    ----------
    group : dict
        Calculated group from run_simulation(...)["groups"], containing
        positions, spectra, time_s, traces, component, type and unit.
    frequencies : array_like, shape (nf,)
        Solved response frequencies, Hz, matching group spectra.
    velocity_min : float, optional
        Default: 80.0.
        Positive lower trial speed, m/s. Also sets the spacing frequency limit
        velocity_min/(2*largest receiver gap).
    velocity_max : float, optional
        Default: 600.0.
        Upper trial speed, m/s, greater than velocity_min.
    velocity_step : float, optional
        Default: 2.0.
        Positive trial-speed increment, m/s; finer steps cost more plotting time
        without adding mechanical solves.
    modal : ModalResult or LoveModeResult or None, optional
        Default: None.
        Checked theoretical modes for the same model; Love for transverse
        sensors. Largest modal coefficient differs from array-image maximum.
        This image does not measure attenuation.
    steering : {"plane", "cylindrical"}, optional
        Phase alignment. The example notebook sets cylindrical explicitly.
    weighting : {"none", "sqrt"}, optional
        Unit weights or square root of source distance in metres.
    normalize_traces : bool, optional
        Normalize each spectrum to unit magnitude before weighting (default True).
    min_aperture_wavelengths : float, optional
        Default: 1.0.
        Minimum wavelengths across the receiver aperture for displayed image
        picks. Default 1.0; 0 disables this aperture screen. Grid-boundary
        maxima remain hidden. This is a display heuristic, not a resolution
        guarantee. With one to two wavelengths across the aperture the
        array wavenumber resolution (about 2*pi/L) is comparable to the
        wavenumber itself, so displayed maxima there can still be biased;
        use 2 or more when markers will be interpreted as picks.
    
    Returns
    -------
    tuple or None
        Figure and data dict, or None with too few distances/bins. Data include power, frequency_hz, velocity_m_s, screened picks_m_s, raw_picks_m_s, pick_usable and aperture_wavelengths.
    
    Notes
    -----
    Steered array power, limited to the conservatively unaliased band.
    """
    import matplotlib.pyplot as plt

    from sripple import fdbf_power, pick_maximum
    if not all(np.isfinite(v) for v in (velocity_min,velocity_max,velocity_step)) or not 0<velocity_min<velocity_max or velocity_step<=0:
        raise ValueError('Dispersion velocity bounds and step must be positive and increasing')
    if velocity_step>velocity_max-velocity_min:raise ValueError('IMAGE_VELOCITY_STEP_M_S exceeds the plotted range. Reduce it to sample at least two velocities.')
    if (velocity_max-velocity_min)/velocity_step>10000:raise ValueError('Too many trial velocities; increase velocity_step')
    r,index=np.unique(group['offset_m'],return_index=True)
    if len(r)<3:ui.notice('Dispersion image skipped: need at least three distinct source distances.','warning');return None
    f=np.asarray(frequencies);limit=velocity_min/(2*np.max(np.diff(r)))
    signal=np.max(abs(group['spectra']),axis=1);selected=(f<=limit)&(signal>signal.max()*1e-6)
    if not np.any(selected):ui.notice('Dispersion image skipped: no excited frequencies within the receiver-spacing limit.','warning');return None
    f=f[selected];v=np.arange(velocity_min,velocity_max+velocity_step*.01,velocity_step)
    spectra=group['spectra'][selected][:,index]
    if group.get('source_direction')=='radial':
        # Align opposite-side polarity only in the unsigned-distance image.
        spectra=spectra*group['source_side'][index]
    if modal is not None and group.get('source_direction') in ('radial','vertical') and getattr(modal,'source_direction',None)!=group['source_direction']:
        raise ValueError('The modal reference must use the same source direction as the records.')
    power = fdbf_power(spectra, r, f, v, normalize_traces=normalize_traces,
                       steering=steering, weighting=weighting)
    raw_picks = pick_maximum(power, v)
    weights = "√r weights" if weighting == "sqrt" else "unit weights"
    amplitude = "phase only" if normalize_traces else "trace amplitudes"
    subtitle = f"{steering.capitalize()} steering · {weights} · {amplitude}"
    picks,usable,cycles=ui._screen_image_picks(raw_picks,f,r,v,min_aperture_wavelengths)
    pick_info={'raw_picks_m_s': raw_picks,'pick_usable': usable,'aperture_wavelengths': cycles,
        'min_aperture_wavelengths': float(min_aperture_wavelengths),'aperture_m': float(np.ptp(r))}
    pick_info.update(steering=steering, weighting=weighting,
                     normalize_traces=normalize_traces, offset_m=r,
                     receiver_weights=np.sqrt(r) if weighting == "sqrt" else np.ones_like(r, dtype=float))
    if not usable.all():
        ui.notice(f"Hidden {int((~usable).sum())} image maxima: fewer than {min_aperture_wavelengths:g} wavelengths across the array, or a maximum at a trial-velocity boundary. This display screen is not an uncertainty estimate.")
    maximum=np.nanmax(power,axis=1,keepdims=True)
    normalized=np.divide(power,maximum,out=np.zeros_like(power),where=maximum>0)
    if len(f)==1:
        fig,ax=plt.subplots(figsize=(8,3.7))
        ax.plot(v,normalized[0],color='0.25',label=f'Array power at {f[0]:g} Hz')
        if np.isfinite(picks[0]):ax.axvline(picks[0],color='C3',ls=':',label='Image maximum')
        if modal is not None:
            ui.require_verified(modal)
            matched=np.flatnonzero(np.isclose(modal.frequency,f[0],rtol=1e-10,atol=1e-12))
            if len(matched):
                row=int(matched[0])
                for j,speed in enumerate(modal.velocity[row]):
                    if np.isfinite(speed):ax.axvline(speed,color='C0',alpha=.3,lw=1,label='Checked theoretical modes' if j==0 else None)
                pred,_=modal.predominant(group['component'],group['gauge_length_m'])
                if np.isfinite(pred[row]):ax.axvline(pred[row],color='C2',ls='--',label='Largest modal coefficient')
        ax.set(xlabel='Trial phase speed (m/s)',ylabel='Normalized array power',xlim=(velocity_min,velocity_max),ylim=(0,1.05),title=f"{group['label']} · {f[0]:g} Hz\n{subtitle}")
        ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
        ui.notice('Only one usable image frequency: showing array power versus trial velocity, not a broadband dispersion curve.')
        return fig,dict(frequency_hz=f,velocity_m_s=v,power=power,picks_m_s=picks,**pick_info)
    fig,ax=plt.subplots(figsize=(9,4));image=ax.pcolormesh(f,v,normalized.T,cmap='cividis',shading='nearest',vmin=0,vmax=1,rasterized=True)
    ax.plot(f,picks,'o',color='#bc3e1c',mec='white',mew=.7,ms=4.7,label=f'Screened maximum ({usable.sum()}/{len(f)})')
    if modal is not None:
        ui.require_verified(modal)
        for j in range(modal.velocity.shape[1]):ax.plot(modal.frequency,modal.velocity[:,j],color='C0',alpha=.3,lw=1,label='Checked theoretical modes' if j==0 else None)
        pred,_=modal.predominant(group['component'],group['gauge_length_m'])
        ax.plot(modal.frequency,pred,'o',ms=3,color='C2',label='Largest modal coefficient (not image maximum)')
    ax.set(xlabel='Frequency (Hz)',ylabel='Phase speed (m/s)',ylim=(velocity_min,velocity_max),title=f"{group['label']}\n{subtitle}")
    ax.legend(fontsize=8,loc='upper right')
    fig.colorbar(image,ax=ax,label='Power normalized at each frequency')
    fig.tight_layout()
    ui.notice(f'Image uses {len(f)} excited bins, up to {f.max():g} Hz. Receiver-spacing limit: {limit:g} Hz at {velocity_min:g} m/s. Sparse/narrowband images do not establish a broadband dispersion curve.')
    return fig,dict(frequency_hz=f,velocity_m_s=v,power=power,picks_m_s=picks,**pick_info)


def tighter_check(result,*,max_seconds=None,max_samples=2000000):
    """Repeat up to three selected frequencies at half the integration tolerance.
    
    Parameters
    ----------
    result : dict
        Successful run_simulation result to check.
    max_seconds : float or None, optional
        Default: None (no deadline).
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    max_samples : int, optional
        Default: 2000000.
        Maximum wavenumber integration intervals per frequency, not the time-
        record sample count.
    
    Returns
    -------
    dict
        Frequencies, per-group changes and integration checks, also stored in result. Raises if disagreement exceeds the comparison threshold.
    """
    from sripple import RunControl, synthetic_sensor_records
    groups=result['groups'];offsets,components,mapping=_plan(groups)
    f=result['frequency_hz'];indices=np.unique(np.linspace(0,len(f)-1,min(3,len(f))).astype(int));chosen=f[indices]
    observer=(lambda values,frequency:_mapped(values,mapping)) if any(g['gauge_length_m'] is not None for g in groups) else None
    fine,checks=synthetic_sensor_records(result['profile'],chosen,offsets,components=components,
        rtol=result['rtol']/2,source_direction=result.get('source_direction','vertical'),max_refine=result['integration_settings']['max_refine'],max_samples=max_samples,observables=observer,return_info=True,control=RunControl(max_seconds=max_seconds))
    changes={}
    for i,group in enumerate(groups):
        values=np.stack([_mapped({c:fine[c][j] for c in components},mapping)[str(i)] for j in range(len(chosen))])
        if result.get('source_direction')=='radial':
            values *= group['source_side'][None,:]
        scale=np.maximum(abs(values),np.maximum(1e-6*np.max(abs(values),axis=1,keepdims=True),np.finfo(float).tiny))
        change=float(np.max(abs(group['transfer'][indices]-values)/scale));changes[group['label']]=change
        if change>5*result['rtol']:raise RuntimeError('Tighter integration disagrees for '+group['label']+'; reduce rtol before interpreting this run')
    report={'frequencies_hz': chosen.tolist(),'relative_changes': changes,'integration_checks': checks}
    result['tighter_check']=report;return report


def export_simulation(result,folder,*,waveform_formats=None,waveform_groups=None):
    """Save the executed inputs and outputs and verify numeric reload.
    
    Parameters
    ----------
    result : dict
        Successful run_simulation snapshot, rather than edited but unexecuted
        inputs.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    waveform_formats : sequence or str, optional
        Additional time series to save. Choose csv, dat, miniseed or su.
    waveform_groups : sequence of int, optional
        Zero-based groups. The default includes all receiver groups.
    
    Returns
    -------
    dict
        Metadata written alongside simulation_records.npz. Existing files are not overwritten.
    
    Notes
    -----
    Export the exact executed inputs and samples; no executable pickle or stale UI state.
    """
    folder=Path(folder);source=result['source']
    arrays={'time_s': source.time,'source_requested_force_N': source.requested_force,'source_used_force_N': source.force,
        'source_frequency_hz': source.frequency,'source_spectrum_Ns': source.spectrum,'source_active': source.active,
        'response_frequency_hz': result['frequency_hz']}
    groups=[]
    for i,g in enumerate(result['groups']):
        prefix=f'group_{i}_'
        for key in ('x_m','offset_m','transfer','spectra','traces'):arrays[prefix+key]=g[key]
        groups.append({k:g[k] for k in ('label','type','component','derivative_order','unit','gauge_length_m')})
    payload={'version': result['version'],'profile': asdict(result['profile']),'source_x_m': result['source_x_m'],'source_direction': result.get('source_direction','vertical'),
        'source': source.metadata,'receiver_groups': groups,'rtol': result['rtol'],'integration_settings': result['integration_settings'],'integration_checks': result['integration_checks'],
        'elapsed_seconds': result['elapsed_seconds'],'solved_frequencies': result['solved_frequencies'],
        'reused_frequencies': result['reused_frequencies'],'tighter_check': result.get('tighter_check'),
        'physics': {'vertical':'Vertical point force; radial outward',
                 'radial':'Fixed horizontal +x point force; radial outward; full P-SV and SH angular projection',
                 'transverse':'Horizontal +y point force; receivers on x line; transverse +y; full SH plus P-SV angular projection'}[result.get('source_direction','vertical')]+'; source and receivers at seabed/free surface',
        'transfer_definition': 'Base mechanical component per unit selected-direction force; temporal derivative applied in group spectra and traces',
        'array_sha256': {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}}
    text=json.dumps(payload,indent=2,allow_nan=False)
    with (folder/'simulation_settings.json').open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
    with (folder/'simulation_records.npz').open('xb') as stream:np.savez_compressed(stream,**arrays)
    with np.load(folder/'simulation_records.npz',allow_pickle=False) as saved:
        for k,value in arrays.items():np.testing.assert_array_equal(saved[k],value)
    if waveform_formats is not None and not (isinstance(waveform_formats,(tuple,list)) and not waveform_formats):
        payload['waveform_export'] = save_waveforms(result,folder,waveform_formats,waveform_groups)
    return payload


def save_waveforms(result,folder,formats,groups=None):
    """Report individual failures without losing a valid native run.

    Parameters
    ----------
    result : dict
        Completed simulation with physical time records.
    folder : path
        Parent folder for a new waveform subfolder.
    formats : sequence or str
        Choose csv, dat, miniseed and/or su.
    groups : sequence of int, optional
        Zero-based group indices. None selects all groups.

    Returns
    -------
    dict
        The files saved and any errors reported for individual formats.
    """
    try:
        report = export_waveforms(result, folder, formats=formats, groups=groups, strict=False)
    except WaveformExportError as error:
        report = {'files': [], 'errors': [str(error)]}
    for item in report['files']:
        print('Saved', Path(report['folder'])/item['name'])
        for note in item.get('notes',[]):
            print('  Check',note)
    for error in report['errors']:
        print('Waveform export skipped —',error)
    if report['errors']:
        print('Native time histories remain in',Path(folder)/'simulation_records.npz')
    return report



def integration_summary(result, count=5):
    """Summarize the last controlling receiver for each integration stage.

    Parameters
    ----------
    result : dict
        Executed output of run_simulation, including integration_checks.
    count : int, optional
        Number of frequencies to show, ranked by interval count. Default 5.

    Returns
    -------
    list of dict
        One entry per checked stage, including the component, receiver offset
        in metres, refinement count and final relative change.
    """
    rows = []
    for rec in sorted(result["integration_checks"], key=lambda x: -x["n_k"])[:count]:
        for stage, steps in rec.get("convergence_drivers", {}).items():
            d = steps[-1]
            rows.append({'frequency_hz': float(rec["frequency"]), 'intervals': int(rec["n_k"]),
                             'stage': stage, 'refinements': len(steps),
                             'component': d.get("component", d["observable"]),
                             'group': d.get("group", ""), 'offset_m': d["offset_m"],
                             'relative_change': d["relative_change"]})
    return rows
