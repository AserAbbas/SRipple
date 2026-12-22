# Saving synthetic waveforms

From 0.6.1 onward, SRipple checks that saved settings belong to the records and that exported arrays retain their sample types, dimensions and values. Keep the JSON and NPZ files together and unedited. Older files lack some of these checks. Rerun the simulation to change the acquisition or source.

For depth runs, keep the geometry manifest with the exported records. See [depth and file conventions](DEPTH.md#scope-and-checks).

Open the [sample CSV](verification/waveform_examples/group_00_vertical_displacement.csv) or compare [all four formats](verification/waveform_examples). This compatibility example was saved with SRipple 0.5.0. It uses a 31-receiver surface simulation with Kjartansson damping and a reference frequency of 20 Hz. Each trace has 400 samples at a 5 ms interval. The original NPZ and settings are included for comparison.

## From the simulation notebook

Open [synthetic_simulation.ipynb](examples/synthetic_simulation.ipynb). After a successful simulation, go to Section 7. Change the two assignments in the export settings and run the remaining cells.

```python
WAVEFORM_FORMATS = ["csv"]
WAVEFORM_GROUPS = None
```

For all four formats, set `WAVEFORM_FORMATS = ["csv", "dat", "miniseed", "su"]`. For a single SEG-2 file, set the first option to `["dat"]` and the second to `[0]`. Group indices start at zero. The default empty format list saves only the original SRipple outputs. Each save creates a new run folder. If the optional dry comparison ran, it exports the corresponding selected groups that exist in that simulation.

SRipple writes and checks the native simulation first. Extra files appear in the **waveforms** folder. Each file holds all receivers in one group. Keep **waveforms.json** alongside the files. It gives the sensor quantity, SI unit, source location, sample interval, receiver order, coordinates, offsets, gauge length and MiniSEED IDs. The receiver order is the same as the executed simulation. Keep source and receiver depths with the records, even at zero depth. Modern results with missing depths cannot be exported. Earlier surface-only records remain readable. Each trace contains the full physical time history, including the simulated source. Plot normalization has no effect on the export.

## Reading the CSV

Open `waveforms/group_00_vertical_displacement.csv` in a spreadsheet or read it as a comma-separated table. The file has one header row and one row per time sample. `time_s` gives time in seconds. `R0001_x=20.0m [m]` is the first receiver at $x=20$ m and its column contains displacement in metres. For velocity, column units are `[m/s]`. The receiver number starts at one within each group. The position is the signed $x$ coordinate. The source location and absolute offsets are in `waveforms.json`.

The following reads the example without rescaling or rounding its samples.

```python
import numpy as np

data = np.loadtxt("verification/waveform_examples/group_00_vertical_displacement.csv",
                  delimiter=",", skiprows=1)
time_s = data[:, 0]
traces = data[:, 1:]  # rows are samples, columns are receivers
```

The text contains enough digits to reconstruct the float64 samples. Some spreadsheets round long numbers on import or resave. Keep the original CSV or native files for calculations. If all values appear in one column, import the file with a comma delimiter and a decimal point. CSV export requires no additional packages.

## From a saved run

A completed run from version 0.4.0 with `simulation_records.npz` and `simulation_settings.json` can be converted without solving again. Use the new package in a fresh kernel.

```python
import sripple as sr

report = sr.export_waveforms(
    r"D:/runs/shot_01",
    formats="csv",
    groups=[0],
    strict=False,
)
print(report["folder"])
for message in report["errors"]:
    print(message)
```

You can also pass the in-memory result of `sripple.notebook.simulation.run_simulation`. Specify `formats="csv"` explicitly. Omitting `formats` in Python keeps the previous selection of DAT, MiniSEED and SU.

```python
report = sr.export_waveforms(simulation_result, r"D:/runs/shot_02", formats="csv")
```

With `strict=True` (the Python default), an incompatible request raises `WaveformExportError` and publishes no partial set. With `strict=False`, as used in the notebook, the report lists each failure and keeps the successful files. Invalid paths, malformed global inputs and unknown format names raise an error in either mode. Every export uses a new subfolder, such as `waveforms_001` on a repeat. Existing files remain intact.

## Choosing a format

| Format | Samples | Geometry and timing | Common limitations |
| --- | --- | --- | --- |
| .csv | UTF-8 decimal text, float64 precision | Time in seconds, one column per receiver with $x$ in metres and sensor unit | Large tables can exceed spreadsheet limits. Read them with a numerical tool. |
| .dat | Little-endian SEG-2 revision 1, float32 | Source and receiver $x$ in metres, sampling period in seconds, zero delay and unity calibration | 16,383 receiver pointers per file and 32-bit file offsets. Split large groups. |
| .miniseed | MiniSEED 2, float64 through ObsPy | One trace per receiver, with synthetic UTC origin 2000-01-01 00:00:00. The JSON table maps trace IDs to position and units. | Requires ObsPy. An unrepresentable sample rate or split trace fails verification. |
| .su | Little-endian Seismic Unix, float32 | Signed source and receiver coordinates with `scalco`, `ns` samples and `dt` in microseconds | 1–65,535 whole microseconds and at most 65,535 samples per trace. Some readers use signed 16-bit fields and work only up to 32,767. |

The exporter uses the actual sample count. For example, a 16 s run at 0.001 s gives 16,000 samples. A 16 s run at 0.0002 s gives 80,000 samples and exceeds the SU limit. Choose another format to keep all samples. If $\Delta t=0.0000625$ s, the SU header cannot express 62.5 microseconds. The exporter does not round $\Delta t$, decimate or truncate the data.

SEG-2 and SU convert to float32. Extremely large values or nonzero samples that would become zero are rejected. Use native NPZ or MiniSEED to retain double precision. In SU, recover $x$ by dividing `sx` and `gx` by the absolute value of a negative `scalco`. Positions must fit signed 32-bit integers with a common scale down to 0.0001 m. If the separate integer offset field cannot express an exact distance it is left zero. The manifest flags this case. Compute the offset from the scaled coordinates.

MiniSEED exports use local synthetic identifiers. XX is the network, R0001 is the first receiver, and the location code is the two-digit group index. The channel reflects nominal sampling rate and component. The JSON file is authoritative for physical quantity and direction. For example, vertical displacement and vertical velocity may have the same channel suffix. The time origin serves only to anchor relative time. SRipple generates no surveyed geographic coordinates, instrument response or actual acquisition timestamp.

The records can contain vertical, radial and transverse displacement, velocity or acceleration, pressure, inline strain or strain rate. The file format alone cannot guarantee that a downstream method supports the simulated observable. In particular, use the MASW Toolkit Rayleigh notebooks with a **vertical displacement or velocity** group and specify its record type. A zero-delay synthetic record has no measured pretrigger noise. Use the native SRipple input for workflows requiring synthetic noise assumptions or theoretical overlays. For field-format imports, select the correct .dat file when several groups share a folder.

## Troubleshooting

- If MiniSEED is unavailable, install ObsPy in the active kernel with `%pip install "obspy>=1.5.2"`, restart and rerun the notebook. SEG-2 and SU use NumPy and the standard library. The standard SRipple installation includes ObsPy.
- If the selections are invalid, use an exact format name and a list of valid group indices. The word dat means SEG-2 binary here.
- If a native checksum fails, restore the matching NPZ and JSON from the same run.
- If a group has invalid time sampling, missing observations or nonfinite amplitudes, check the simulation output. Modal results and dispersion images alone contain no receiver time histories.

## Format references

The SEG-2 blocks and trace pointers follow the [SEG engineering seismograph format](https://seg.org/wp-content/uploads/2025/11/seg_2.pdf). For SU see the [ObsPy SU reader documentation](https://docs.obspy.org/packages/obspy.io.segy.html). For the waveform identifiers see the [FDSN channel codes](https://docs.fdsn.org/projects/source-identifiers/en/latest/channel-codes.html).
