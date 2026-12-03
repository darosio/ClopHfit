"""Flag the broken wells of an EnSpire export, per (sample, temperature, scan).

No model is fitted: each corrected scan is projected, well by well, onto the
two-state subspace spanned by the *other* wells, and the residual root mean
square is compared to ``median + z * MAD`` (``clophfit.prenspire.spectral_run.scan_outliers``).

Run from the repo root, e.g. on the E08 chloride plate whose em278 readout
inflates the van't Hoff errors:

    uv run python scripts/scan_outliers_diagnostic.py \
        /path/Meas-0.16.1.csv /path/E08_note.csv --scans exc em278 --z 6

How to read it
--------------
- A well flagged in **one scan only** is a measurement fault of that readout
  (bubble, focus, an air gap). ``peak_nm`` says where the residual lives: a
  peak in 380-480 nm on em278 is the broken-well signature of that detector.
- A well flagged in **every scan** is a bad well or a bad axis value, not a
  scan fault.
- Wells with no flag anywhere are fine; ``--top`` still prints the worst few
  per group so the margin can be judged.

The flagged wells are exactly what ``ppr enspire --global-qc`` would drop
before the fit, and ``scan_outliers`` names them the same way.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clophfit.prenspire import EnspireFile, Note
from clophfit.prenspire.spectral_run import sample_spectra, scan_outliers

SCANS = {
    "exc": ("exc_anionic", "exc_neutral"),
    "em420": ("em_exc420",),
    "em278": ("em_exc278",),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="flag broken wells per (sample, temperature, scan) without fitting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("ensp_file", type=Path)
    parser.add_argument("note_csv", type=Path)
    parser.add_argument("--scans", nargs="+", default=["exc", "em278"], choices=sorted(SCANS))
    parser.add_argument("--no-buffer", dest="buffer", action="store_false", default=True)
    parser.add_argument("--z", type=float, default=6.0)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    ef = EnspireFile(args.ensp_file, verbose=0)
    note = Note(args.note_csv).note
    bands = tuple(b for scan in args.scans for b in SCANS[scan])
    samples = note[note["Name"] != "buffer"]
    buffers = note[note["Name"] == "buffer"]
    for (name, temp), group in samples.groupby(["Name", "Temp"], sort=True, dropna=False):
        one = group.drop_duplicates("Well")
        is_ph = bool(one["pH"].nunique() > one["Cl"].nunique())
        wells = one["Well"].tolist()
        x = np.asarray(one["pH" if is_ph else "Cl"], dtype=np.float64)
        buf = (
            buffers.loc[buffers["Temp"] == temp, "Well"].tolist()
            if args.buffer
            else []
        )
        spectra, wells, x, _peaks = sample_spectra(
            ef, wells, x, str(temp), is_ph=is_ph, buffer_wells=buf, bands=bands
        )
        if not spectra:
            print(f"{name} at {temp}: no spectra for bands {bands}")
            continue
        table = scan_outliers(spectra, wells, x, z=args.z)
        print(
            f"\n=== {name} at {temp} (is_ph={is_ph}, n_wells={len(wells)}, "
            f"scans={sorted(spectra)}) ==="
        )
        flagged = table[table["flagged"]]
        if flagged.empty:
            print(f"  no well above z={args.z}")
        for row in flagged.itertuples(index=False):
            print(
                f"  FLAGGED {row.well} (x={row.x:g}): {row.scan} "
                f"z={row.robust_z:.1f} peak={row.peak_nm:.0f} nm"
            )
        print("  worst wells:")
        for row in table.head(args.top).itertuples(index=False):
            print(
                f"    {row.well} (x={row.x:g}) {row.scan} "
                f"z={row.robust_z:7.2f} peak={row.peak_nm:.0f} nm"
            )
    return None


if __name__ == "__main__":
    sys.exit(main())
