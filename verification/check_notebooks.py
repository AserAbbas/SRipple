"""Run SRipple's installed simulation and decomposition notebooks with the current Python kernel, away from source."""
import argparse
import json
import os
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

SAMPLES = {
    'wavefield_decomposition': "accept=np.stack([o.receiver_accepted for o in results.values()]),total=np.stack([o.total for o in results.values()]),R=np.stack([o.rayleigh for o in results.values()]),P=np.stack([o.p for o in results.values()]),SV=np.stack([o.sv for o in results.values()])",
    'synthetic_simulation': "traces=simulation_result['groups'][0]['traces'],f=simulation_result['frequency_hz'],spectra=simulation_result['groups'][0]['spectra'],picks=dispersion_outputs[0][1]['picks_m_s']",
}


def combine_notebook_coverage(checkout, files):
    """Map only byte-equivalent Python sources back to the tested checkout."""
    from coverage import Coverage, CoverageData

    src = (checkout / "src" / "sripple").resolve()
    suite = Coverage(config_file=False)
    suite.load()
    data = suite.get_data()
    expected = {p.resolve() for p in src.rglob("*.py")}
    if not expected or {Path(p).resolve() for p in data.measured_files()} != expected:
        raise RuntimeError("Test coverage is missing or does not match the checkout")
    before = sum(len(data.lines(str(p)) or []) for p in expected)
    if not before:
        raise RuntimeError("The test suite did not exercise the checkout")
    for f in files:
        other = CoverageData(basename=str(f))
        other.read()
        mapped = {}
        for filename in other.measured_files():
            installed = Path(filename)
            parts = installed.parts
            # Match the installed package under site-packages, never by basename.
            indices = [i for i, part in enumerate(parts) if part == "site-packages"]
            if not indices:
                raise RuntimeError(f"Unexpected kernel package path: {installed}")
            source = (src.parent / Path(*parts[indices[-1]+1:])).resolve()
            if source not in expected or source.read_text(encoding="utf-8") != installed.read_text(encoding="utf-8"):
                raise RuntimeError(f"Source mismatch for {installed}")
            if str(source) in mapped:
                raise RuntimeError(f"Duplicate source path for {source}")
            mapped[str(source)] = other.lines(filename) or []
        backend = {
            ".coverage.wavefield_decomposition": "wavefield.py",
            ".coverage.synthetic_simulation": "steps.py",
        }.get(f.name)
        if not backend or not mapped.get(str(src / "notebook" / backend)):
            raise RuntimeError(f"Notebook backend was not exercised in {f}")
        data.add_lines(mapped)
    suite.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="New output directory")
    parser.add_argument("--reference",type=Path,default=Path(__file__).resolve().parent/"python_reference",
                        help="Directory with reference arrays for both examples. Defaults to the supplied Python 3.12 run.")
    parser.add_argument("--coverage", action="store_true",
                        help="Record package line hits inside the kernel (requires coverage.py).")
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
    for example in SAMPLES:
        shutil.copy2(installed / 'examples' / (example+'.ipynb'), directory)
    meta = {k:version(k) for k in ("sripple","numpy","scipy","matplotlib","ipykernel","jupyterlab","disba","numba","obspy")}
    meta['python']=sys.version.split()[0]
    print(meta,flush=True)
    report={"environment":meta,"cases":{}}
    errors=[]
    for name,expr in SAMPLES.items():
        os.environ["SRIPPLE_NOTEBOOK_OUTPUT_PARENT"] = str(dest / "outputs" / name)
        book=nb.read(directory/(name+'.ipynb'),4)
        if name == 'wavefield_decomposition':
            for cell in book.cells:
                if cell.cell_type=='code' and cell.source.startswith('EXPORT = False'):
                    cell.source=cell.source.replace('EXPORT = False', 'EXPORT = True', 1)
        start=time.monotonic()
        print(name,'started',flush=True)
        probe = ("import sys, pathlib\n"
                 f"assert sys.version_info[:3] == {tuple(sys.version_info[:3])!r}, sys.version\n"
                 "import sripple\n"
                 f"assert pathlib.Path(sripple.__file__).resolve() == pathlib.Path({str(package)!r})")
        book.cells.insert(0,nb.v4.new_code_cell(probe))
        book.cells.append(nb.v4.new_code_cell(f"np.savez({str(dest/(name+'.npz'))!r},"+expr+")"))
        if options.coverage:
            # A parent process tracer cannot see the separate Jupyter kernel.
            cov_path = dest / (".coverage." + name)
            book.cells.insert(0, nb.v4.new_code_cell(
                "from coverage import Coverage as _Coverage\n"
                f"_tracker = _Coverage(source=[{str(package.parent)!r}], "
                f"data_file={str(cov_path)!r}, config_file=False)\n_tracker.start()"))
            book.cells.append(nb.v4.new_code_cell("_tracker.stop()\n_tracker.save()"))
        def progress(cell,cell_index,**kw):
            if cell.cell_type=='code':
                print(cell_index,end=' ',flush=True)
        runner=NotebookClient(book,timeout=720,kernel_name='python3',resources={'metadata':{'path':str(directory)}},on_cell_start=progress)
        try:
            runner.execute()
            figures=sum('image/png' in o.get("data",{}) for c in book.cells for o in c.get("outputs",[]))
            expected = {'synthetic_simulation': 5, 'wavefield_decomposition': 3}
            if options.coverage:
                from coverage import CoverageData
                hits = CoverageData(basename=str(cov_path))
                hits.read()
                steps = package.parent / "notebook" / ("wavefield.py" if name == "wavefield_decomposition" else "steps.py")
                assert hits.lines(str(steps)), "No notebook backend lines were measured"
            required = ("simulation_records.npz", "simulation_settings.json",
                             "notebook_settings.json", "dispersion_group_0.npz",
                             "profile.png", "geometry.png", "source.png",
                             "waterfall_group_0.png", "dispersion_group_0.png")
            if name == "wavefield_decomposition":
                required = ("components.png", "profile.png", "survey.png", "wavefield_components.csv", "notebook_settings.json")
            for filename in required:
                files = list((dest / "outputs" / name).rglob(filename))
                assert any(f.stat().st_size > 0 and "dry_comparison" not in f.parts for f in files), filename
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
        except Exception:
            import traceback
            traceback.print_exc()
            errors.append(name)
        finally:
            nb.write(book,dest/(name+'.ipynb'))
            (dest/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if errors:
        raise SystemExit('Failed checks: '+', '.join(errors))
    print('Both installed notebook checks passed.')


if __name__=='__main__':
    main()
