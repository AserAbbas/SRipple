"""Run SRipple's installed Synthetic Simulation notebook with the current Python kernel, away from source."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from importlib.metadata import version

SAMPLES = {
    'synthetic_simulation': "traces=simulation_result['groups'][0]['traces'],f=simulation_result['frequency_hz'],spectra=simulation_result['groups'][0]['spectra'],picks=dispersion_outputs[0][1]['picks_m_s']",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="New output directory")
    parser.add_argument("--reference",type=Path,default=Path(__file__).resolve().parent/"python_reference",
                        help="Directory with the synthetic reference NPZ file. Defaults to the supplied Python 3.12 run.")
    options = parser.parse_args()
    dest = options.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    for key in ("JUPYTER_RUNTIME_DIR","JUPYTER_DATA_DIR","JUPYTER_CONFIG_DIR","IPYTHONDIR","MPLCONFIGDIR","NUMBA_CACHE_DIR"):
        os.environ[key] = str(dest/key)
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]='1'
    os.environ["SRIPPLE_NOTEBOOK_OUTPUT_PARENT"]=str(dest/"outputs")
    os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH","")
    import nbformat as nb
    import numpy as np
    from nbclient import NotebookClient
    import sripple
    package = Path(sripple.__file__).resolve()
    assert Path(sys.prefix).resolve() in package.parents, "Run from the wheel environment, outside any SRipple checkout."
    installed = Path(sys.prefix)/'share'/'sripple'
    directory = dest/'standalone notebook'
    directory.mkdir()
    shutil.copy2(installed/'examples'/'synthetic_simulation.ipynb', directory)
    meta = {k:version(k) for k in ("sripple","numpy","scipy","matplotlib","ipykernel","jupyterlab","disba","numba","obspy")}
    meta['python']=sys.version.split()[0]
    print(meta,flush=True)
    report={"environment":meta,"cases":{}}
    errors=[]
    for name,expr in SAMPLES.items():
        book=nb.read(directory/(name+'.ipynb'),4)
        start=time.monotonic()
        print(name,'started',flush=True)
        probe = ("import sys, pathlib\n"
                 f"assert sys.version_info[:3] == {tuple(sys.version_info[:3])!r}, sys.version\n"
                 "import sripple\n"
                 f"assert pathlib.Path(sripple.__file__).resolve() == pathlib.Path({str(package)!r})")
        book.cells.insert(0,nb.v4.new_code_cell(probe))
        book.cells.append(nb.v4.new_code_cell(f"np.savez({str(dest/(name+'.npz'))!r},"+expr+")"))
        def progress(cell,cell_index,**kw):
            if cell.cell_type=='code':
                print(cell_index,end=' ',flush=True)
        runner=NotebookClient(book,timeout=720,kernel_name='python3',resources={'metadata':{'path':str(directory)}},on_cell_start=progress)
        try:
            runner.execute()
            figures=sum('image/png' in o.get("data",{}) for c in book.cells for o in c.get("outputs",[]))
            expected = dict(synthetic_simulation=5)
            assert figures==expected[name], f"Expected {expected[name]} figures, got {figures}."
            print('figures',figures,'seconds',round(time.monotonic()-start,1),flush=True)
            case=report["cases"][name]={"figures":figures,"arrays":{}}
            if options.reference:
                with np.load(options.reference/(name+'.npz')) as a, np.load(dest/(name+'.npz')) as b:
                    assert set(a.files)==set(b.files)
                    for key in a.files:
                        x,y=a[key],b[key]
                        assert x.shape==y.shape, (key,x.shape,y.shape)
                        if x.dtype.kind in 'biu' or key in ('frequency','f','picks'):
                            np.testing.assert_array_equal(x,y)
                            delta=relative=0.
                        else:
                            np.testing.assert_array_equal(np.isfinite(x),np.isfinite(y))
                            scale=float(np.nanmax(abs(x)))
                            delta=float(np.nanmax(abs(y-x)))
                            relative=delta/scale if scale else delta
                            # Different BLAS/LAPACK versions can perturb near-zero values.
                            # Use relative tolerance plus a small floor in this array's units.
                            np.testing.assert_allclose(y,x,rtol=1e-5,atol=1e-8*scale,equal_nan=True)
                        case["arrays"][key]={"shape":list(x.shape),"max_abs":delta,"max_abs_over_reference_peak":relative}
                        print(key,x.shape,delta,relative,flush=True)
        except Exception as error:
            import traceback
            traceback.print_exc()
            errors.append(name)
        finally:
            nb.write(book,dest/(name+'.ipynb'))
            (dest/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if errors:
        raise SystemExit('Failed checks: '+', '.join(errors))
    print('Synthetic Simulation checks passed.')


if __name__=='__main__':
    main()
