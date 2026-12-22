"""Time-sample, geometry, header, partial failure and persistence checks."""
import builtins
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sripple as sr
from sripple.notebook import simulation as sim
from sripple.waveform_io import SENSOR_TYPES


def record(n=400,dt=.0025,x=(-10.125,-2.5,8.),sx=2.25,kinds=('vertical_displacement',)):
    x=np.array(x)
    t=np.arange(n)*dt
    groups=[]
    for i,kind in enumerate(kinds):
        comp,order,unit=SENSOR_TYPES[kind]
        y=np.sin(2*np.pi*8*t[:,None])*(i+1)*np.arange(1,len(x)+1)*1.e-9
        groups.append({'label': 'sensor '+str(i),'component': comp,'derivative_order': order,
                           'unit': unit,'gauge_length_m': 1. if comp=='exx' else None,
                           'type': kind,'traces': y,'time_s': t,'x_m': x,'offset_m': abs(x-sx)})
    return {'source': SimpleNamespace(time=t),'source_x_m': sx,'groups': groups,
                'source_direction': 'transverse' if kinds[0].startswith('transverse') else 'vertical'}


def test_native_headers_and_no_overwrite(tmp_path):
    a=record()
    report=sr.export_waveforms(a,tmp_path,formats=['.DAT','seg2','SU'])
    assert len(report['files'])==2
    folder=Path(report['folder'])
    dat=next(folder.glob('*.dat')).read_bytes()
    assert struct.unpack_from('<4H',dat)==(0x3a55,1,12,3)
    for i,p in enumerate(struct.unpack_from('<3I',dat,32)):
        assert p%4==0
        code,size,length,n,fmt=struct.unpack_from('<HHIIB',dat,p)
        assert (code,length,n,fmt)==(0x4422,1600,400,4)
        assert size%4==0
        np.testing.assert_array_equal(np.frombuffer(dat,'<f4',400,p+size),
                                      a['groups'][0]['traces'][:,i].astype('f4'))
    su=next(folder.glob('*.su')).read_bytes()
    assert len(su)==3*(240+4*400)
    assert struct.unpack_from('<HH',su,114)==(400,2500)
    assert struct.unpack_from('<hiii',su,70)==(-1000,2250,0,-10125)
    second=sr.export_waveforms(a,tmp_path,formats='su')
    assert report['folder']!=second['folder']
    assert next(folder.glob('*.su')).read_bytes()==su


@pytest.mark.parametrize('dt,n,pattern',[(.0000005,100,'integer'),(.0000105,16,'integer'),
                                         (.065536,8,'integer'),(.001,65536,'65,535')])
def test_incompatible_su(tmp_path,dt,n,pattern):
    a=record(n,dt)
    with pytest.raises(sr.WaveformExportError,match=pattern):
        sr.export_waveforms(a,tmp_path,formats=['dat','su'])
    assert not list(tmp_path.iterdir())
    d=sr.export_waveforms(a,tmp_path,formats=['dat','su'],strict=False)
    assert len(d['errors'])==1 and len(d['files'])==1
    assert d['files'][0]['name'].endswith('.dat')
    assert not list(Path(d['folder']).glob('*.su'))


def test_position_precision_and_selection(tmp_path):
    a=record(x=[.123456,2,3],kinds=('pressure','vertical_velocity'))
    with pytest.raises(sr.WaveformExportError,match='scale'):
        sr.export_waveforms(a,tmp_path,formats='su')
    d=sr.export_waveforms(a,tmp_path,formats='seg-2',groups=[1])
    assert d['groups'][0]['unit']=='m/s' and d['files'][0]['group']==1
    for kw in [{'formats': []},{'formats': 'ascii'},{'groups': [-1]},
               {'groups': [1,1]},{'groups': [2]},{'groups': [True]}]:
        with pytest.raises(sr.WaveformExportError):
            sr.export_waveforms(a,tmp_path,**kw)


def test_missing_optional_library(tmp_path,monkeypatch):
    base=builtins.__import__
    def block(name,*args,**kw):
        if name=='obspy':
            raise ModuleNotFoundError(name)
        return base(name,*args,**kw)
    monkeypatch.setattr(builtins,'__import__',block)
    out=sr.export_waveforms(record(),tmp_path,strict=False)
    assert len(out['files'])==2 and 'Install obspy' in out['errors'][0]


@pytest.mark.parametrize('v',[np.inf,np.nan,1e60,1e-60])
def test_never_clip_or_rescale(tmp_path,v):
    a=record()
    a['groups'][0]['traces'][-1,-1]=v
    with pytest.raises(sr.WaveformExportError,match='finite|float32'):
        sr.export_waveforms(a,tmp_path,formats=['dat','su'])
    assert not list(tmp_path.iterdir())


def test_missing_time_records(tmp_path):
    with pytest.raises(sr.WaveformExportError,match='simulation_records.npz'):
        sr.export_waveforms(tmp_path)
    with pytest.raises(sr.WaveformExportError,match='time traces'):
        sr.export_waveforms({'velocity': [200]},tmp_path)
    a=record()
    a['source'].time[-1]+=1
    with pytest.raises(sr.WaveformExportError,match='uniform'):
        sr.export_waveforms(a,tmp_path)


@pytest.mark.parametrize('direction',['vertical','transverse','radial'])
def test_every_sensor_roundtrip(tmp_path,direction):
    import obspy  # Required by the standard installation. Never skip a broken reader.
    kinds=[k for k in SENSOR_TYPES if k.startswith('transverse')==(direction=='transverse')]
    a=record(n=1600,kinds=kinds)
    a['source_direction']=direction
    report=sr.export_waveforms(a,tmp_path)
    folder=Path(report['folder'])
    assert len(report['files'])==3*len(kinds)
    saved=json.loads((folder/'waveforms.json').read_text())
    assert saved['source_direction']==direction
    for file in saved['files']:
        p=folder/file['name']
        source=a['groups'][file['group']]
        data=obspy.read(str(p))
        assert len(data)==3
        values=np.column_stack([t.data for t in data])
        code='f8' if p.suffix=='.miniseed' else 'f4'
        np.testing.assert_array_equal(values,source['traces'].astype(code))
        assert all(tr.stats.delta==.0025 for tr in data)
        if p.suffix=='.dat':
            for tr,x in zip(data,source['x_m']):
                h=tr.stats.seg2
                assert float(h.SOURCE_LOCATION)==2.25
                assert float(h.RECEIVER_LOCATION)==x
                assert float(tr.stats.calib)==1
        elif p.suffix=='.su':
            for tr,x in zip(data,source['x_m']):
                h=tr.stats.su.trace_header
                assert h.group_coordinate_x/1000==x and h.source_coordinate_x==2250
        else:
            assert [tr.id for tr in data]==file['seed_ids']
        assert saved['groups'][file['group']]['unit']==source['unit']


def test_real_simulation_and_reexport(tmp_path):
    p=sr.SeabedProfile((),sr.HalfSpace(200.,400.,1800.,dp=.02,ds=.02))
    src=sr.prepare_source('sinusoid',frequency=8.)
    run=sim.run_simulation(p,[{'type': 'vertical_displacement','x_m': [2.,8.,10.,12.]}],src)
    previous=run['groups'][0]['traces'].copy()
    m=sim.export_simulation(run,tmp_path,waveform_formats=['su','dat','csv'])
    actual=m['waveform_export']
    repeat=sr.export_waveforms(tmp_path,formats=['su','dat','csv'])
    assert len(repeat['files']) == 3
    for info in repeat['files']:
        name=info['name']
        assert (Path(actual['folder'])/name).read_bytes()==(Path(repeat['folder'])/name).read_bytes()
    np.testing.assert_array_equal(previous,run['groups'][0]['traces'])
    settings=tmp_path/'simulation_settings.json'
    doc=json.loads(settings.read_text())
    doc['array_sha256']['group_0_traces']='0'*64
    settings.write_text(json.dumps(doc))
    with pytest.raises(sr.WaveformExportError,match='Checksum mismatch'):
        sr.export_waveforms(tmp_path,formats='dat')


def test_invalid_notebook_format_does_not_lose_native_files(tmp_path,capsys):
    p=sr.SeabedProfile((),sr.HalfSpace(200.,400.,1800.,dp=.02,ds=.02))
    run=sim.run_simulation(p,[{'type': 'vertical_velocity','x_m': [5.]}],
                           sr.prepare_source('sinusoid',frequency=8.))
    m=sim.export_simulation(run,tmp_path,waveform_formats=['bad'])
    assert 'Unknown waveform format' in capsys.readouterr().out
    assert m['waveform_export']['errors']
    assert (tmp_path/'simulation_records.npz').is_file()


@pytest.mark.parametrize("direction", ["vertical", "radial", "transverse"])
def test_csv_all_receivers(tmp_path, direction):
    import csv
    kinds = [k for k in SENSOR_TYPES if k.startswith("transverse") == (direction == "transverse")]
    run = record(n=24, x=[9., -4.125, .25], sx=1.25, kinds=kinds)
    run["source_direction"] = direction
    run["source"].time[11] = np.nextafter(run["source"].time[11], np.inf)
    report = sr.export_waveforms(run, tmp_path, formats=[".CSV", "csv"])
    folder = Path(report["folder"])
    manifest = json.loads((folder/"waveforms.json").read_text(encoding="utf8"))
    assert len(manifest["files"]) == len(kinds)
    for item, g in zip(manifest["files"], run["groups"]):
        assert item["name"] == f"group_{item['group']:02}_{g['type']}.csv"
        with (folder/item["name"]).open(newline="", encoding="utf8") as stream:
            rows = csv.reader(stream)
            header = next(rows)
            assert header == item["columns"] == [
                "time_s", *[f"R{j:04d}_x={x}m [{g['unit']}]" for j, x in enumerate(g["x_m"], 1)]
            ]
            values = np.array(list(rows), dtype=float)
        np.testing.assert_array_equal(values[:, 0], run["source"].time)
        np.testing.assert_array_equal(values[:, 1:], g["traces"])


def test_csv_preserves_range_and_selection(tmp_path, monkeypatch):
    base = builtins.__import__
    def block(name, *args, **kwargs):
        if name == "obspy":
            raise AssertionError("CSV must not import ObsPy")
        return base(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", block)
    run = record(n=12, kinds=("pressure", "vertical_velocity"))
    y = run["groups"][1]["traces"]
    y[0] = [1.e-150, -1.e130, np.nextafter(1., 2.)]
    for expected in ("waveforms", "waveforms_001"):
        report = sr.export_waveforms(run, tmp_path, formats="csv", groups=[1])
        assert Path(report["folder"]).name == expected
        assert len(report["files"]) == 1 and report["files"][0]["group"] == 1
        path = tmp_path/expected/"group_01_vertical_velocity.csv"
        np.testing.assert_array_equal(np.loadtxt(path, delimiter=",", skiprows=1)[:,1:], y)


def test_csv_with_incompatible_su(tmp_path):
    run = record(n=8, dt=.0000105)
    with pytest.raises(sr.WaveformExportError, match="integer"):
        sr.export_waveforms(run, tmp_path, formats=["csv", "su"])
    assert not list(tmp_path.iterdir())
    report = sr.export_waveforms(run, tmp_path, formats=["csv", "su"], strict=False)
    assert len(report["errors"]) == 1 and len(report["files"]) == 1
    assert report["files"][0]["name"].endswith(".csv")


def test_csv_without_saved_run_corruption(tmp_path):
    path = Path(__file__).resolve().parents[1]/"verification"/"waveform_examples"
    report = sr.export_waveforms(path/"simulation_records.npz", tmp_path, formats="csv")
    csv_path = Path(report["folder"])/report["files"][0]["name"]
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    with np.load(path/"simulation_records.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(data[:,0], z["time_s"])
        np.testing.assert_array_equal(data[:,1:], z["group_0_traces"])


def test_csv_nonfinite_record(tmp_path):
    run = record(n=8)
    run["groups"][0]["traces"][3, 1] = np.nan
    with pytest.raises(sr.WaveformExportError, match="finite"):
        sr.export_waveforms(run, tmp_path, formats="csv")
    assert not list(tmp_path.iterdir())
