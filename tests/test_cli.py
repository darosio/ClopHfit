"""Test ``clop`` cli."""

import csv
import filecmp
import json
import logging
import re
import tempfile
import types
from pathlib import Path
from typing import IO, cast

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from PIL import Image

from clophfit import __main__ as cli_module
from clophfit.__main__ import (
    clop,
    fit_titration,
    note2csv,
    ppr,
)
from clophfit.fitting.data_structures import DataArray, Dataset
from clophfit.prenspire import bands as bands_module
from clophfit.prenspire.runs.bayes_band import plot_bayes

# tests path
tpath = Path(__file__).parent


@pytest.mark.parametrize(
    ("value", "expected"),
    [("em278:350", "em278:350"), ("em420:650", "em420:650")],
)
def test_parse_isosbestic_reference_scan(value: str, expected: str) -> None:
    """An explicit emission scan selects the source for a fixed reference."""
    assert cli_module._parse_isosbestic(value) == expected  # ruff: ignore[private-member-access]


@pytest.fixture(name="runner")
def runner_setup() -> CliRunner:
    """Fixture for invoking command-line interfaces."""
    return CliRunner()


def create_temp_tsv_file(content: str) -> IO[str]:
    """Create a temporary TSV file and populate it with content."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", delete=False, mode="w+", suffix=".tsv"
    ) as temp_file:
        temp_file.write(content)
        temp_file.seek(0)
        return cast("IO[str]", temp_file)


def test_default_case(runner: CliRunner) -> None:
    """Test default case for note2csv function."""
    temp_file = create_temp_tsv_file("Well\tpH\tCl\tName\nD01\t9.15\t0\tNTT-G10\n")
    result = runner.invoke(note2csv, [temp_file.name])
    assert result.exit_code == 0
    # Read the output CSV and check its contents
    output_path = Path(temp_file.name).with_suffix(".csv")
    with output_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["Well", "pH", "Cl", "Name", "Temp", "Labels"]
        row = next(reader)
        assert row == ["D01", "9.15", "0", "NTT-G10", "37.0", "A B"]


def test_custom_output(runner: CliRunner) -> None:
    """Test custom case for note2csv function."""
    temp_file = create_temp_tsv_file("Well\tpH\tCl\tName\nD01\t9.15\t0\tNTT-G10\n")

    with tempfile.NamedTemporaryFile(
        encoding="utf-8", delete=False, mode="w+", suffix=".csv"
    ) as output_file:
        output_file.write("Well,pH,Cl,Name,Temp,Labels" + "\n")
        output_file.seek(0)  # Important to rewind the file to the beginning
        result = runner.invoke(
            note2csv,
            [temp_file.name, "-o", output_file.name, "-t", "22.3", "-l", "A F G"],
        )

    assert result.exit_code == 0

    # Read the output CSV and check its contents
    output_path = Path(output_file.name)
    with output_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["Well", "pH", "Cl", "Name", "Temp", "Labels"]
        row = next(reader)
        assert row == ["D01", "9.15", "0", "NTT-G10", "22.3", "A F G"]


def test_eq1() -> None:
    """It runs XXX pr.tecan and generates correct results and graphs."""
    runner = CliRunner()
    result = runner.invoke(clop, ["eq1", "2", "2", "2"])
    assert result.exit_code == 0
    assert "4." in result.output


def test_prenspire(tmp_path: Path) -> None:
    """Test prenspire command with actual data and validate output."""
    expected = tpath / "EnSpire" / "cli" / "output"
    input_csv = tpath / "EnSpire" / "cli" / "NTT_37C_pKa.csv"
    out = tmp_path / "E"
    out.mkdir()
    runner = CliRunner()
    result = runner.invoke(ppr, ["--out", str(out), "enspire", str(input_csv)])
    assert result.exit_code == 0
    # validate output files
    assert (out / "NTT_37C_pKa_A.csv").exists()
    assert (out / "NTT_37C_pKa_B.csv").exists()
    # validate output images
    for stem in ["NTT_37C_pKa_A", "NTT_37C_pKa_B"]:
        fp = out / f"{stem}.png"
        assert fp.exists()
        img = Image.open(fp)
        assert img.width > 0
        assert img.height > 0
        assert fp.stat().st_size > 1000
    # validate output file contents
    assert filecmp.cmp(out / "NTT_37C_pKa_A.csv", expected / "NTT_37C_pKa_A.csv")
    assert filecmp.cmp(out / "NTT_37C_pKa_B.csv", expected / "NTT_37C_pKa_B.csv")


def test_prenspire_join_passes_additional_export_and_note(
    tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--join`` forwards each additional export:note pair to input preparation."""
    calls: list[tuple[Path, Path | None, list[tuple[Path, Path]]]] = []

    # Match prepare_inputs' interface so the test exercises CLI wiring.
    def prepare_inputs(  # ruff: ignore[too-many-arguments]
        csv_f: Path,
        note_f: Path | None,
        joins: list[tuple[Path, Path]],
        out: Path,
        *,
        export: str,
        verbose: int,
    ) -> types.SimpleNamespace:
        del out, export, verbose
        calls.append((csv_f, note_f, joins))
        return types.SimpleNamespace(ef=None, note=None, messages=())

    monkeypatch.setattr(cli_module, "prepare_inputs", prepare_inputs)
    data = tpath / "EnSpire"
    extra_csv = tmp_path / "second.csv"
    extra_note = tmp_path / "second_note.csv"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(tmp_path),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--join",
            f"{extra_csv}:{extra_note}",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        (
            data / "G10.csv",
            data / "NTT-G10_note.csv",
            [(extra_csv, extra_note)],
        )
    ]


def test_prenspire_global(tmp_path: Path, runner: CliRunner) -> None:
    """``--method global`` writes the whole-spectrum K table and the species figure."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    # the 20 C wells only, to keep the jackknife short
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    args = ["--out", str(out), "enspire", str(data / "G10.csv"), str(note)]
    result = runner.invoke(ppr, [*args, "--method", "global"])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_global.csv")
    whole = table[table.subset == "all"]
    assert len(whole) == 1
    assert whole.K.between(7.0, 9.0).all()
    assert (whole.se > 0).all()
    assert {"row D", "row E", "row F"} <= set(table.subset)
    # one panel figure per group carries the data, the model and the species; the
    # separate species figure was redundant with it and is gone
    panels = sorted(out.glob("*_panels.pdf"))
    assert panels, sorted(p.name for p in out.iterdir())
    assert all(p.stat().st_size > 1000 for p in panels)
    assert not (out / "NTT-G10_species.pdf").exists()


def test_prenspire_all(tmp_path: Path, runner: CliRunner) -> None:
    """``--method all`` runs band, svd and global in one invocation.

    The guard a user asked for when comparing readouts: one call must leave
    behind the band table, at least one svd figure, and the global K table -
    the three artifacts that the separate ``band``, ``svd`` and ``global``
    choices produce individually.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    # the 20 C wells only, to keep the global jackknife short
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    args = ["--out", str(out), "enspire", str(data / "G10.csv"), str(note)]
    result = runner.invoke(ppr, [*args, "--method", "all"])
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K.csv").exists()  # band table
    assert (out / "NTT-G10_bands.pdf").exists()  # band figure
    assert (out / "NTT-G10_K_global.csv").exists()  # global table
    # every method leaves the record of the invocation that produced it
    for stem in ("NTT-G10_K.json", "NTT-G10_svd.json", "NTT-G10_K_global.json"):
        prov = json.loads((out / stem).read_text())
        assert prov["clophfit_version"], stem
        assert prov["options"]["method"] == "all", stem
        assert prov["inputs"]["note"].endswith("NTT-G10_note.csv"), stem
    assert sorted(out.glob("*_panels.pdf"))  # global panel figure
    assert not (out / "NTT-G10_species.pdf").exists()
    svd_pdfs = sorted(p.name for p in out.glob("NTT-G10_20*_*.pdf"))
    assert svd_pdfs  # at least one svd figure


def test_prenspire_vanthoff(tmp_path: Path, runner: CliRunner) -> None:
    """``--method vanthoff-band`` joins the temperatures in band space."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(data / "NTT-G10_note.csv"),
    ]
    result = runner.invoke(ppr, [*args, "--method", "vanthoff-band"])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_vanthoff.csv")
    assert set(table.temp.astype(float)) == {20.0, 37.0}
    assert table.K.between(7.0, 9.5).all()
    assert (table.se > 0).all()
    assert (table.se < 0.5).all()
    assert table.dH_J_mol.notna().all()
    pdf = out / "NTT-G10_K_vanthoff.pdf"
    assert len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) == 1
    assert not list(out.glob("*_vanthoff_spectra_panels.pdf"))


def test_prenspire_vanthoff_global(tmp_path: Path, runner: CliRunner) -> None:
    """The raw-spectrum van't Hoff fit writes one joint result across temperatures."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(data / "NTT-G10_note.csv"),
        "--method",
        "vanthoff-global",
    ]
    result = runner.invoke(ppr, args)
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_vanthoff_global.csv")
    assert set(table.temp.astype(float)) == {20.0, 37.0}
    assert table.K.between(7.0, 9.5).all()
    assert table.dH_J_mol.notna().all()
    assert table.dH_kJ_mol.notna().all()
    panels = list(out.glob("*_vanthoff_global_panels.pdf"))
    assert len(panels) == 1
    assert panels[0].stat().st_size > 1000
    assert not list(out.glob("*_vanthoff_global_thermo.pdf"))


@pytest.mark.parametrize(
    ("free_option", "expected_mode"),
    [((), "joint-free-pKa"), (("--no-free-k",), "joint-vanthoff-line")],
)
def test_prenspire_global_bayes_routes_multiple_temperatures_jointly(
    tmp_path: Path,
    runner: CliRunner,
    free_option: tuple[str, ...],
    expected_mode: str,
) -> None:
    """`global-bayes` routes a multi-temperature sample to its selected joint model."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--method",
            "global-bayes",
            "--x-sigma",
            "auto",
            "--draws",
            "120",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "5",
            *free_option,
        ],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_global_bayes.csv")
    assert set(table.temp.astype(float)) == {20.0, 37.0}
    assert table.K.between(7.0, 9.5).all()
    assert (table.hdi03 < table.K).all()
    assert (table.hdi97 > table.K).all()
    assert table.dH_J_mol.notna().all()
    assert table.dH_kJ_mol.notna().all()
    assert table.free_k.eq(expected_mode == "joint-free-pKa").all()
    assert table.screen_pass.isin([True, False]).all()
    assert table.screen_message.notna().all()
    assert set(table.fit_mode) == {expected_mode}
    joint_out = out / "global_bayes_multiple_temperatures"
    assert list(joint_out.glob("*_global_bayes_joint.nc"))
    panels = list(joint_out.glob("*_global_bayes_joint_panels.pdf"))
    assert len(panels) == 1
    assert panels[0].stat().st_size > 1000
    assert not list(joint_out.glob("*_global_bayes_joint_thermo.pdf"))


def test_global_bayes_routes_samples_independently_by_temperature_count(
    tmp_path: Path, runner: CliRunner
) -> None:
    """One note can route a 1-temperature and a 2-temperature sample differently."""
    data = tpath / "EnSpire"
    note = pd.read_csv(data / "NTT-G10_note.csv")
    single = note[
        (note["Name"] == "NTT-G10") & (note["Temp"].astype(str) == "20.0")
    ].copy()
    single["Name"] = "NTT-SINGLE"
    note = pd.concat([note, single], ignore_index=True)
    note_path = tmp_path / "mixed_note.csv"
    note.to_csv(note_path, index=False)
    out = tmp_path / "mixed"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note_path),
            "--method",
            "global-bayes",
            "--x-sigma",
            "0.1",
            "--draws",
            "40",
            "--chains",
            "1",
            "--cores",
            "1",
            "--target-accept",
            "0.99",
        ],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "mixed_K_global_bayes.csv")
    modes = table.groupby("sample").fit_mode.unique().to_dict()
    assert modes["NTT-SINGLE"].tolist() == ["single-temperature"]
    assert modes["NTT-G10"].tolist() == ["joint-free-pKa"]
    assert len(table[table["sample"] == "NTT-SINGLE"]) == 1
    assert len(table[table["sample"] == "NTT-G10"]) == 2


@pytest.mark.parametrize("method", ["vanthoff-global-bayes", "vanthoff-quench-bayes"])
def test_prenspire_joint_method_names_are_not_cli_aliases(
    method: str, runner: CliRunner
) -> None:
    """Use global-bayes/quench-bayes; temperature count selects joint routing."""
    result = runner.invoke(
        ppr,
        ["enspire", "unused.csv", "unused_note.csv", "--method", method],
    )
    assert result.exit_code != 0
    assert "Invalid value for '--method'" in result.output


@pytest.mark.parametrize(
    ("free_option", "expected_mode"),
    [((), "joint-free-Kd"), (("--no-free-kd",), "joint-vanthoff-line")],
)
def test_prenspire_quench_bayes_routes_multitemperature_samples_jointly(
    tmp_path: Path,
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    free_option: tuple[str, ...],
    expected_mode: str,
) -> None:
    """The public quench-bayes name routes a multi-temperature sample jointly."""
    data = tpath / "EnSpire"
    called: dict[str, object] = {}

    def no_single_fit(*_args: object, **_kwargs: object) -> object:
        pytest.fail("a sample with two temperatures must not run independently")

    def joint_fit(*args: object, **kwargs: object) -> pd.DataFrame:
        called.update(kwargs)
        called["out_dir"] = args[2]
        return pd.DataFrame([
            {
                "sample": "NTT-G10",
                "temp": "20.0",
                "Kd": 11.0,
                "free_k": kwargs["free_k"],
            },
            {
                "sample": "NTT-G10",
                "temp": "37.0",
                "Kd": 10.5,
                "free_k": kwargs["free_k"],
            },
        ])

    monkeypatch.setattr(cli_module, "run_quench_bayes", no_single_fit)
    monkeypatch.setattr(cli_module, "run_vanthoff_quench_bayes", joint_fit)
    out = tmp_path / "auto-quench"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--method",
            "quench-bayes",
            "--scan",
            "exc",
            "--scan",
            "em420",
            *free_option,
        ],
    )
    assert result.exit_code == 0, result.output
    assert called["sample_filter"] == ("NTT-G10",)
    assert called["free_k"] is (expected_mode == "joint-free-Kd")
    assert called["output_suffix"] == "quench_bayes_joint"
    table = pd.read_csv(out / "NTT-G10_K_quench_bayes.csv")
    assert set(table.fit_mode) == {expected_mode}
    assert len(table) == 2


def test_prenspire_vanthoff_bayes(tmp_path: Path, runner: CliRunner) -> None:
    """``--method vanthoff-bayes`` samples the joint model across temperatures."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(data / "NTT-G10_note.csv"),
    ]
    result = runner.invoke(
        ppr,
        [
            *args,
            "--method",
            "vanthoff-bayes",
            "--x-pool",
            "free",
            "--x-sigma",
            "auto",
            "--draws",
            "200",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_vanthoff_bayes.csv")
    assert set(table.temp.astype(str)) == {"20", "37"}
    assert table.K.between(7.0, 9.5).all()
    assert (table.hdi03 < table.K).all()
    assert (table.hdi97 > table.K).all()
    assert table.dH_J_mol.notna().all()
    pdf = out / "NTT-G10_K_vanthoff_bayes.pdf"
    assert len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) == 1
    assert not list(out.glob("*_vanthoff_spectra_panels.pdf"))
    assert (table.x_sigma > 0).all()
    # one trace per sample, and the latent-axis table of the --x-sigma run
    assert list(out.glob("*_vanthoff_bayes.nc"))
    x_table = pd.read_csv(out / "NTT-G10_x_vanthoff_bayes.csv")
    assert set(x_table.temp.astype(str)) == {"20", "37"}
    assert (x_table.hdi03 <= x_table.x_median).all()
    assert (x_table.x_median <= x_table.hdi97).all()
    assert (out / "NTT-G10_K_vanthoff_bayes.pdf").stat().st_size > 1000


def test_prenspire_vanthoff_fits_a_chloride_note_on_its_own_axis(
    tmp_path: Path, runner: CliRunner
) -> None:
    """A chloride note is fitted as a Langmuir, and the figure shows it.

    The G10 plate is a pH titration; swapping the two titrant columns of
    its note makes the same wells a chloride titration. The fit must then
    report a Kd in mM rather than a pKa, and the figure must be drawn on
    the chloride axis - a Henderson-Hasselbalch curve over a millimolar
    axis would not pass through the data.
    """
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    note = pd.read_csv(data / "NTT-G10_note.csv")
    # the wells of the pH ladder become a chloride ladder that spans the
    # same signal range, so the Langmuir has a transition to find
    note["Cl"] = (9.15 - note["pH"]) * 500.0
    note["pH"] = 5.2
    note_fp = tmp_path / "NTT-G10_note.csv"
    note.to_csv(note_fp, index=False)
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note_fp),
            "--method",
            "vanthoff-band",
        ],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_vanthoff.csv")
    # a Kd on the millimolar scale, not a pKa
    assert table.K.gt(100.0).all()
    assert table.K.lt(5000.0).all()
    assert (out / "NTT-G10_K_vanthoff.pdf").exists()
    assert "Kd" in result.output


def test_prenspire_global_scans(tmp_path: Path, runner: CliRunner) -> None:
    """``--scan`` lets the whole-spectrum global fit take more than the excitation scan."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    args = ["--out", str(out), "enspire", str(data / "G10.csv"), str(note)]
    result = runner.invoke(
        ppr,
        [*args, "--method", "global", "--scan", "exc", "--scan", "em420"],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_global.csv")
    assert table.scans.eq("excitation;emission 420").all()


def test_prenspire_emission_only_auto_uses_excitation_isosbestic(
    tmp_path: Path, runner: CliRunner
) -> None:
    """An emission-only fit uses the excitation scan as its normalization reference."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global",
            "--scan",
            "em420",
            "--normalise-isosbestic",
            "auto",
        ],
    )

    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_global.csv")
    assert table.isosbestic_nm.between(450, 500).all()
    assert table.scans.eq("emission 420").all()


def test_prenspire_scan_refuses_a_scan_the_export_does_not_measure(
    tmp_path: Path, runner: CliRunner
) -> None:
    """A requested scan that is absent must fail, not be dropped.

    ``sample_spectra`` selects the scans whose bands were asked for and silently
    omits any it cannot find, so ``--scan em420`` on an excitation-only export
    fitted exactly the same data as a run without it while the command line
    claimed a second readout.
    """
    data = tpath / "EnSpire"
    note = tmp_path / "single_note.csv"
    source = (data / "NTT-G10_note.csv").read_text().splitlines()
    note.write_text(
        "\n".join([source[0], *(line for line in source[1:] if ",20.0," in line)])
        + "\n"
    )
    out = tmp_path / "E"
    result = runner.invoke(
        ppr,
        [
            "--out", str(out), "enspire",
            str(data / "h148g-spettroC.csv"), str(note),
            "--method", "global-bayes", "--scan", "exc", "--scan", "em420",
            "--x-sigma", "0.1", "--draws", "20", "--chains", "1", "--cores", "1",
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "does not measure it" in result.output
    assert "emission 420" in result.output


def test_prenspire_scan_rejects_readout_band_names(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--scan`` accepts physical scans, not bands within the excitation scan."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--method",
            "global",
            "--scan",
            "exc_neutral",
        ],
    )
    assert result.exit_code != 0
    assert "not one of 'exc', 'em420', 'em278'" in result.output


@pytest.mark.slow
def test_prtecan(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Test prtecan command with actual data."""
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")
    scheme_f = str(tpath / "Tecan" / "140220" / "scheme.txt")
    out = str(tmp_path)
    runner = CliRunner()
    # Ensure we're capturing warnings at the appropriate level
    with caplog.at_level(logging.WARNING):
        result = runner.invoke(
            ppr,
            ["--out", out, "tecan", list_f, "--fit", "--sch", scheme_f, "--bg"],
        )
    assert any("OVER" in record.message for record in caplog.records)
    assert result.exit_code == 0


def test_prtecan_raw_dir(tmp_path: Path, runner: CliRunner) -> None:
    """It finds Tecan files via --raw-dir when they are not next to the list file."""
    data_dir = tpath / "Tecan" / "140220"
    list_f = tmp_path / "list.pH.csv"
    list_f.write_text((data_dir / "list.pH.csv").read_text())
    args = ["--out", str(tmp_path / "out"), "tecan", str(list_f), "--dry-run"]
    result = runner.invoke(ppr, [*args, "--raw-dir", str(data_dir)])
    assert result.exit_code == 0
    assert f"✓ Tecan files found: 7 in {data_dir}" in result.output


def test_prtecan_missing_tecan_files(tmp_path: Path, runner: CliRunner) -> None:
    """It blames the missing Tecan files, not the list file, and suggests --raw-dir."""
    list_f = tmp_path / "list.pH.csv"
    list_f.write_text((tpath / "Tecan" / "140220" / "list.pH.csv").read_text())
    args = ["--out", str(tmp_path / "out"), "tecan", str(list_f)]
    for extra in ([], ["--dry-run"]):
        result = runner.invoke(ppr, [*args, *extra])
        assert result.exit_code != 0
        assert "pH9.1_200214.xls" in result.output
        assert "--raw-dir" in result.output
        assert "List file not found" not in result.output


@pytest.mark.slow
def test_prtecan_cl(tmp_path: Path) -> None:
    """Test prtecan command with actual data."""
    list_f = str(tpath / "Tecan" / "140220" / "list.cl.csv")
    scheme_f = str(tpath / "Tecan" / "140220" / "scheme.txt")
    adds_f = str(tpath / "Tecan" / "140220" / "additions.cl")
    out = tmp_path / "out4"
    out.mkdir()
    runner = CliRunner()
    base_args = ["--out", str(out), "tecan", list_f, "--no-fit", "--sch", scheme_f]
    base_args.extend(["--add", adds_f, "--bg", "--cl", "1000.0"])
    result = runner.invoke(ppr, base_args)
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("csv_file", "output", "opts"),
    [
        ("A04 Cl_A.csv", " K :  13.64  14.28  14.86  15.44  16.04  16.71  17.51", None),
        ("A04 Cl_A.csv", " K :  13.52  14.11  14.66  15.20", ["-b", "480", "530"]),
        ("A04 Cl_B.csv", " K :  12.73  13.46  14.14  14.82  15.54  16.35  17.32", None),
        ("A04 Cl_B.csv", " K :  12.93  13.66  14.34  15.02", ["-b", "480", "530"]),
    ],
)
def test_fit_titration(
    csv_file: str, output: str, opts: list[str], tmp_path: Path
) -> None:
    """Test the old ``fit_titration.py`` script with actual data and validate output."""
    note_fp = tpath / "spec" / "NTT-A04-Cl_note"
    csv_fp = tpath / "spec" / "Meas" / csv_file
    out = tmp_path / "tit_fit"
    out.mkdir()
    runner = CliRunner()
    base_args = ["--no-is-ph", "-o", str(out), "spec", str(csv_fp), str(note_fp)]
    if opts:
        base_args.extend(opts)
        sbands = f"({opts[1]}, {opts[2]})"
    else:
        sbands = "None"
    result = runner.invoke(fit_titration, base_args)
    assert result.exit_code == 0
    expected_output = re.sub(r" ", r"\\s+", output.strip())
    # Assert that the pattern appears in the output
    assert re.search(expected_output, result.output) is not None
    # Asserting that PDF is created
    expected_pdf_filename = out / f"{csv_fp.stem}_{sbands}_{note_fp.stem}.pdf"
    assert expected_pdf_filename.exists()


@pytest.mark.parametrize(
    ("dat_f", "ph_opt", "output", "opts"),
    [
        ("pH_D05.dat", "--is-ph", "K: 7.5313", ["-b", "78"]),
        ("pH_D05.dat", "--is-ph", "K: 7.65166", ["--no-weight"]),
        ("Cl_B05-20130628-cor.dat", "--no-is-ph", "K: 6.4537", None),
    ],
)
def test_fit_titration_glob(dat_f: str, ph_opt: str, output: str, opts: str) -> None:
    """Fit K correctly, generate png files as the old ``fit_titration_global.py``."""
    dat_fp = tpath / "glob" / dat_f
    base_args = ["-v", ph_opt, "glob", str(dat_fp)]
    if opts:
        base_args.extend(opts)
    runner = CliRunner()
    result = runner.invoke(fit_titration, base_args)
    assert result.exit_code == 0
    expected_output = re.sub(r" ", r"\\s+", output.strip())
    assert re.search(expected_output, result.output) is not None
    # assert that the png files are generated
    pngs = [dat_fp.with_suffix(".png")]
    if opts and "-b" in opts:
        pngs.append(dat_fp.with_stem(dat_fp.stem + "-emcee").with_suffix(".png"))
        if "--is-ph" in ph_opt:
            pngs.append(
                dat_fp.with_stem(dat_fp.stem + "-emc-ratios").with_suffix(".png")
            )
    for file in pngs:
        assert file.exists(), f"{file} does not exist!"
    # delete the png files
    for file in pngs:
        file.unlink()


def test_prtecan_accepts_multi_mcmc(tmp_path: Path, runner: CliRunner) -> None:
    """--mcmc multi is offered again, now that it is wired to the joint fit.

    It was retired because it had been a no-op since 01735f12: accepted and
    silently doing nothing. It is back because it now routes to
    fit_binding_pymc_multi, which is the model a shared control K requires and
    which the CLI previously had no way to express.
    """
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(tmp_path / "out"),
            "tecan",
            list_f,
            "--mcmc",
            "multi",
            "--dry-run",
        ],
    )
    assert "not a valid choice" not in result.output.lower()


def test_prtecan_offers_odr_and_ye_mag_knobs(runner: CliRunner) -> None:
    """The axes the science actually varies must be reachable from the CLI.

    ODR is the best classical arm on held-out controls, and the per-well
    ye_mag structure is what the noise factorial turned on; neither could be
    expressed here before.
    """
    out = runner.invoke(ppr, ["tecan", "--help"]).output
    assert "[lm|huber|irls|odr]" in out
    assert "--per-well-ye-mags" in out
    assert "[centered|hierarchical|separable|separable_step]" in out


def test_odr_reaches_the_global_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner: CliRunner
) -> None:
    """--fit-method odr must select ODR, not fall through to lm.

    The mapping from params.fit_method to the plate fit used to collapse
    anything unrecognised to "lm", so a newly offered method would be accepted
    and silently ignored - the failure that left --mcmc multi a no-op for
    months. This captures the method the plate fit actually receives, rather
    than asserting the flag parses.
    """
    from clophfit.fitting.data_structures import (  # ruff: ignore[import-outside-top-level]
        Dataset,
    )
    from clophfit.prtecan.titration import (  # ruff: ignore[import-outside-top-level]
        Titration,
        TitrationResults,
    )

    methods: list[str] = []
    real = Titration.fit_plate

    def spy(
        self: Titration,
        datasets: dict[str, Dataset] | None = None,
        method: str = "",
        *,
        label: str | None = None,
        **kwargs: object,
    ) -> TitrationResults:
        methods.append(method)
        return real(self, datasets, method, label=label, **kwargs)

    monkeypatch.setattr(Titration, "fit_plate", spy)
    runner.invoke(
        ppr,
        [
            "--out",
            str(tmp_path / "out"),
            "tecan",
            str(tpath / "Tecan" / "140220" / "list.pH.csv"),
            "--fit-method",
            "odr",
            "--no-png",
        ],
    )
    assert methods, "the plate fit was never reached"
    assert "odr" in methods, f"odr never reached the plate fit; saw {set(methods)}"


def test_prtecan_rejects_retired_mcmc_modes(tmp_path: Path, runner: CliRunner) -> None:
    """The multi-noise modes were no-ops after 01735f12; they stay unoffered."""
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")
    for mode in ("multi-noise", "multi-noise-xrw"):
        result = runner.invoke(
            ppr,
            [
                "--out",
                str(tmp_path / "out"),
                "tecan",
                list_f,
                "--mcmc",
                mode,
                "--dry-run",
            ],
        )
        assert result.exit_code != 0, f"{mode} was accepted"
        assert "single-refit" in result.output


def test_prtecan_ctr_free_k_is_live_not_retired(runner: CliRunner) -> None:
    """--ctr-free-k is offered again, and this time it changes the model.

    It was withdrawn once because it was written to ``params`` and read by
    nobody, so a run that asked for free control K quietly fitted pooled K. The
    flag is back only because it now reaches ``fit_binding_pymc_multi`` -- see
    ``test_mcmc_spec_knobs_reach_the_multi_model``, which pins that call. Here
    the weaker but independent claim: the option exists and it moves the
    analysis signature, so a free-K run cannot be mistaken for a pooled one.
    """
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")

    def sig(*extra: str) -> str:
        out = runner.invoke(ppr, ["tecan", list_f, "--print-spec", *extra]).output
        return next(ln for ln in out.splitlines() if ln.startswith("signature:"))

    assert sig("--mcmc", "multi", "--ctr-free-k") != sig("--mcmc", "multi")
    assert sig("--mcmc", "multi", "--mcmc-robust") != sig("--mcmc", "multi")
    assert sig("--mcmc", "multi", "--mcmc-robust", "--student-t-nu", "2") != sig(
        "--mcmc", "multi", "--mcmc-robust"
    )


def test_prtecan_x_error_model_moves_the_signature(runner: CliRunner) -> None:
    """A per-well pH axis is a different model and must sign as one.

    The call-level claim is ``test_mcmc_x_error_model_reaches_the_multi_model``;
    here, that the options exist and that a per-well run cannot be mistaken for
    a shared-axis one, nor two per-well runs with different offset SDs for
    each other.
    """
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")

    def sig(*extra: str) -> str:
        out = runner.invoke(ppr, ["tecan", list_f, "--print-spec", *extra]).output
        return next(ln for ln in out.splitlines() if ln.startswith("signature:"))

    base = ("--mcmc", "multi")
    per_well = (*base, "--mcmc-x-error", "per_well")
    assert sig(*per_well) != sig(*base)
    assert sig(*per_well, "--mcmc-x-start-between", "0.028") != sig(*per_well)


def test_prtecan_x_start_between_needs_the_per_well_axis(
    runner: CliRunner, tmp_path: Path
) -> None:
    """An offset SD on the shared axis would be accepted and ignored: refuse it."""
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")
    result = runner.invoke(
        ppr,
        [
            "-o",
            str(tmp_path / "out"),
            "tecan",
            list_f,
            "--mcmc",
            "multi",
            "--mcmc-x-start-between",
            "0.028",
        ],
    )
    assert result.exit_code != 0
    assert "--mcmc-x-error per_well" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--fit-method", "odr", "--fit-noise", "gain"), "lm or huber"),
        (("--plate-noise", "gain"), "--plate-fit lm"),
        (("--plate-fit", "odr", "--plate-noise", "floor-gain"), "--plate-fit lm"),
    ],
)
def test_prtecan_gain_calibration_needs_a_fitter_it_can_weight(
    runner: CliRunner, tmp_path: Path, args: tuple[str, ...], message: str
) -> None:
    """A gain calibration on a fit that would ignore it is refused, not dropped."""
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")
    result = runner.invoke(ppr, ["-o", str(tmp_path / "out"), "tecan", list_f, *args])
    assert result.exit_code != 0
    assert message in result.output


def test_prtecan_fit_noise_moves_the_signature(runner: CliRunner) -> None:
    """Calibrated single-well weights are a different analysis and sign as one."""
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")

    def sig(*extra: str) -> str:
        out = runner.invoke(ppr, ["tecan", list_f, "--print-spec", *extra]).output
        return next(ln for ln in out.splitlines() if ln.startswith("signature:"))

    assert sig("--fit-noise", "gain") != sig()
    assert sig("--fit-noise", "floor-gain") != sig("--fit-noise", "gain")


def test_print_spec_signs_the_resolved_analysis(runner: CliRunner) -> None:
    """The signature depends on resolved values, not on how flags were typed.

    The option surface is large enough that two invocations can describe one
    analysis while looking different, and different analyses can look alike.
    Signing resolved values answers "have I run this before" without anyone
    having to remember the flags.
    """
    list_f = str(tpath / "Tecan" / "140220" / "list.pH.csv")

    def sig(*extra: str) -> str:
        out = runner.invoke(ppr, ["tecan", list_f, "--print-spec", *extra]).output
        return next(ln for ln in out.splitlines() if ln.startswith("signature:"))

    reordered = sig("--mcmc", "multi", "--fit-method", "odr")
    assert sig("--fit-method", "odr", "--mcmc", "multi") == reordered
    assert sig("--fit-method", "lm", "--mcmc", "multi") != reordered
    assert (
        sig("--fit-method", "odr", "--mcmc", "multi", "--per-well-ye-mags") != reordered
    )


def test_prenspire_bayes(tmp_path: Path, runner: CliRunner) -> None:
    """``--method bayes`` returns a seeded posterior with a 94 % HDI per temp."""
    data = tpath / "EnSpire"
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(data / "NTT-G10_note.csv"),
    ]
    result = runner.invoke(
        ppr, [*args, "--method", "bayes", "--draws", "400", "--seed", "11"]
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_bayes.csv")
    assert set(table.temp.astype(str)) == {"20", "37"}
    assert table.K.between(7.0, 9.5).all()
    assert (table.hdi03 < table.K).all()
    assert (table.hdi97 > table.K).all()
    # ESS and r_hat are both asserted outright: the run has two chains,
    # so the convergence diagnostic is defined. A guard that skipped the
    # assertion on an undefined r_hat would pass even if the chains had
    # collapsed to one.
    assert (table.ess_bulk > 100).all()
    assert table.r_hat.notna().all()
    assert (table.r_hat < 1.1).all()
    assert (out / "NTT-G10_K_bayes.pdf").stat().st_size > 1000
    # the posterior's own screening numbers travel with it, so a reader can see
    # that the estimate was sampled rather than assume it
    assert {
        "n_divergences",
        "rhat_max",
        "ess_bulk_min",
        "ess_tail_min",
        "bfmi",
        "max_treedepth",
        "n_reached_max_treedepth",
        "sampler",
    } <= set(table.columns)
    assert (table.n_divergences == 0).all()
    assert table.sampler.isin(["pymc", "nutpie"]).all()
    assert table.bfmi.notna().all()
    # and the sampling stack is recorded beside it
    prov = json.loads((out / "NTT-G10_K_bayes.json").read_text())
    assert {"pymc", "arviz"} <= set(prov["environment"])


def test_plot_bayes_skips_a_sample_the_sampler_could_not_fit(
    tmp_path: Path,
) -> None:
    """A band with no posterior must not abort the figure.

    ``fit_bands_bayes`` returns a null trace when the sampler produced
    nothing, so the figure writer has to skip such a sample instead of
    asking ArviZ to extract from a missing trace.
    """
    nan = float("nan")
    unfitted = bands_module.BandBayes(nan, nan, nan, nan, nan, None)
    data = {"exc_anionic": (np.array([6.0, 7.0, 8.0]), np.array([0.9, 0.6, 0.2]))}
    # nothing drawable: no crash, and no empty figure either
    plot_bayes([("sample", "20", data, unfitted, True)], tmp_path / "none.pdf")
    assert not (tmp_path / "none.pdf").exists()

    # a fitted sample next to the unfitted one: the figure is written and
    # holds the fitted sample only
    x = np.linspace(5.0, 9.5, 12)
    frac = 1.0 / (1.0 + np.power(10.0, 7.4 - x))
    ds = Dataset(
        {"exc_anionic": DataArray(x, 0.05 + 0.95 * frac)},
        is_ph=True,
    )
    fitted = bands_module.fit_bands_bayes(ds, seed=1, draws=200, chains=1)
    out = tmp_path / "K_bayes.pdf"
    plot_bayes(
        [
            ("unfitted", "20", data, unfitted, True),
            ("fitted", "20", {"exc_anionic": (x, 0.05 + 0.95 * frac)}, fitted, True),
        ],
        out,
    )
    assert out.exists()
    assert out.stat().st_size > 1000


def test_prenspire_bayes_writes_a_table_when_nothing_fits(
    tmp_path: Path, runner: CliRunner
) -> None:
    """A note whose bands do not titrate is reported, not a traceback.

    With no row to report the table has no columns at all, so the writer
    must not index a column that does not exist.
    """
    data = tpath / "EnSpire"
    note = tmp_path / "NTT-G10_note.csv"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    # one well per sample and temperature: too few points to carry a K
    kept = [lines[0]]
    seen: dict[tuple[str, str], int] = {}
    for line in lines[1:]:
        parts = line.split(",")
        key = (parts[3], parts[4])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= 1:
            kept.append(line)
    note.write_text("\n".join(kept))
    out = tmp_path / "E"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "bayes",
            "--x-pool",
            "free",
            "--draws",
            "50",
            "--seed",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_bayes.csv").exists()


def test_prenspire_bayes_screen_drops_a_well_from_every_band(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--bayes-screen`` removes the flagged well from all bands, keeping the axis shared.

    The posterior carries one latent axis per well across the bands, so bands
    must keep the same wells: a point removed from one band alone leaves the
    others longer and the model cannot be built. The screen therefore takes the
    union of the flagged wells, and the reported ``n`` counts what survived.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    args = ["--out", str(tmp_path), "enspire", str(data / "G10.csv"), str(note)]
    plain = tmp_path / "plain"
    plain.mkdir()
    screened = tmp_path / "screened"
    screened.mkdir()
    common = [
        "--method", "bayes", "--x-sigma", "auto",
        "--draws", "120", "--chains", "2", "--cores", "1", "--seed", "3",
    ]  # fmt: skip
    first = runner.invoke(ppr, ["--out", str(plain), *args[2:], *common])
    second = runner.invoke(
        ppr,
        ["--out", str(screened), *args[2:], *common,
         "--bayes-screen", "mad:1.5:5"],
    )  # fmt: skip
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    n_plain = pd.read_csv(plain / "NTT-G10_K_bayes.csv")["n"].iloc[0]
    n_screened = pd.read_csv(screened / "NTT-G10_K_bayes.csv")["n"].iloc[0]
    # mad:1.5 drops the points beyond 1.5 robust sigma; the default studentized
    # screen is conservative and flags nothing on this clean plate
    assert n_screened < n_plain
    table = pd.read_csv(screened / "NTT-G10_K_bayes.csv")
    assert table.K.notna().all()


def test_iso_window_accepts_any_width_and_reaches_the_fit(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--iso-window`` takes any width in nm, and the width must reach the fit.

    Two widths that fallback to the same reference (0 and 1 nm on this plate's
    grid) give the same K, but a wider one is not allowed to be silently ignored:
    the reference is computed over the points the band really holds. A negative
    width is meaningless and must be refused rather than read as "no window".
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    args = ["enspire", str(data / "G10.csv"), str(note), "--method", "global"]
    args = [*args, "--normalise-isosbestic", "auto"]
    ks: dict[float, float] = {}
    for width in (0.0, 1.0, 7.5):
        out = tmp_path / f"w{width}"
        out.mkdir()
        result = runner.invoke(
            ppr, ["--out", str(out), *args, "--iso-window", str(width)]
        )
        assert result.exit_code == 0, result.output
        table = pd.read_csv(out / "NTT-G10_K_global.csv")
        ks[width] = float(table[table.subset == "all"].K.iloc[0])
    assert all(7.0 < k < 9.0 for k in ks.values()), ks
    result = runner.invoke(
        ppr, ["--out", str(tmp_path / "neg"), *args, "--iso-window", "-1"]
    )
    assert result.exit_code != 0, "a negative window must be refused"


def test_iso_window_refuses_to_be_inert(tmp_path: Path, runner: CliRunner) -> None:
    """``--iso-window`` without a normalisation is an error, not a no-op.

    The width only shapes the isosbestic reference; passing it alone used to look
    like a knob that changed nothing (three runs, one K), which is how it was
    reported. The same for the species floor outside the whole-spectrum fit.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    base = ["--out", str(out), "enspire", str(data / "G10.csv"), str(note)]
    result = runner.invoke(ppr, [*base, "--method", "global", "--iso-window", "3"])
    assert result.exit_code != 0
    assert "--normalise-isosbestic" in result.output
    result = runner.invoke(ppr, [*base, "--method", "band", "--species-min", "0"])
    assert result.exit_code != 0
    assert "--species-min" in result.output


def test_species_min_bounds_the_species_and_says_so_in_inspect(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--species-min 0`` reaches the fit, and the dump proves it took effect."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(note),
        "--method",
        "global",
        "--scan",
        "exc",
        "--scan",
        "em420",
        "--species-min",
        "0",
        "--inspect",
    ]
    result = runner.invoke(ppr, args)
    assert result.exit_code == 0, result.output
    text = (out / "NTT-G10_global_inspect.txt").read_text()
    counts = re.findall(r"\((\d+) pts < 0\)", text)
    assert counts, text[:400]
    assert set(counts) == {"0"}, f"a species still dips below the floor: {counts}"


def test_global_table_records_the_options_that_moved_it(
    tmp_path: Path, runner: CliRunner
) -> None:
    """Two runs that differ only in a fit option must not leave identical files.

    The K table carries the options that shape its numbers (scans, isosbestic
    wavelength and window, species floor) and a JSON sidecar carries the whole
    invocation and the library version, so a folder of results can be traced back
    to the command that made it.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "E"
    out.mkdir()
    args = [
        "--out",
        str(out),
        "enspire",
        str(data / "G10.csv"),
        str(note),
        "--method",
        "global",
        "--normalise-isosbestic",
        "auto",
        "--iso-window",
        "5",
        "--species-min",
        "0",
    ]
    result = runner.invoke(ppr, args)
    assert result.exit_code == 0, result.output

    table = pd.read_csv(out / "NTT-G10_K_global.csv")
    whole = table[table.subset == "all"]
    assert {"scans", "isosbestic_nm", "iso_window_nm", "species_min"} <= set(
        table.columns
    )
    assert (whole.iso_window_nm == 5.0).all()
    assert (whole.species_min == 0.0).all()
    assert whole.isosbestic_nm.notna().all(), "an auto crossing must be recorded"

    prov = json.loads((out / "NTT-G10_K_global.json").read_text())
    assert prov["clophfit_version"]
    assert prov["inputs"]["note"].endswith("NTT-G10_note.csv")
    assert prov["options"]["iso_band"] == 5.0
    assert prov["options"]["species_min"] == 0.0
    assert prov["options"]["isosbestic"] == "auto"
    # the record must be reproducible byte for byte
    first = (out / "NTT-G10_K_global.json").read_bytes()
    result = runner.invoke(ppr, args)
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_global.json").read_bytes() == first


def test_dph_buffer_reads_the_ph_per_temperature_not_per_well() -> None:
    """A note that reuses well labels at two temperatures must still give offsets.

    These notes list the same wells (A01..) at 20 and at 37 C with different pH.
    Keying the lookup by well alone returns one temperature's pH for both, every
    offset comes out zero, and the tie then silently deletes the buffer's shift
    from the axis instead of imposing it - which moved pKa(37) by 0.25 pH before
    it was caught.
    """
    from clophfit.prenspire.runs.vanthoff import _vanthoff_axis_tie  # ruff: ignore[import-outside-top-level, import-private-name]

    note = pd.DataFrame({
        "Well": ["A01", "A02", "A01", "A02"],
        "pH": [8.85, 8.53, 8.70, 8.39],
        "Cl": [0, 0, 0, 0],
        "Name": ["X"] * 4,
        "Temp": [20.0, 20.0, 37.0, 37.0],
    })
    wells = {"20": ["A01", "A02"], "37": ["A01", "A02"]}
    tie = _vanthoff_axis_tie(note, "X", wells, ["20", "37"], "auto", [])
    assert tie is not None
    pair, offset = tie["37"]
    assert list(pair) == [0, 1]
    assert np.allclose(offset, [-0.15, -0.14]), offset
    # a fixed offset ignores the note but keeps the pairing
    fixed = _vanthoff_axis_tie(note, "X", wells, ["20", "37"], "0.25", [])
    assert fixed is not None
    assert np.allclose(fixed["37"][1], [0.25, 0.25])


@pytest.mark.parametrize(
    "method",
    [
        "vanthoff-bayes",
        "band",
        "svd",
        "bayes",
    ],
)
def test_residual_plots_is_refused_by_methods_that_do_not_draw_them(
    tmp_path: Path, runner: CliRunner, method: str
) -> None:
    """``--residual-plots`` must fail, not be silently ignored.

    Every whole-spectrum method now writes residual panels; the band-level ones
    cannot, because they fit one amplitude per band and have no per-wavelength
    residual to show. The option used to be accepted by every method, so a run
    that asked for them got nothing and no warning.
    """
    data = tpath / "EnSpire"
    args = [
        "--out", str(tmp_path), "enspire",
        str(data / "G10.csv"), str(data / "NTT-G10_note.csv"),
        "--method", method, "--residual-plots",
    ]  # fmt: skip
    if method.startswith("global-bayes"):
        args += ["--x-sigma", "auto", "--draws", "40", "--chains", "1", "--cores", "1"]
    result = runner.invoke(ppr, args)
    assert result.exit_code != 0
    assert "--residual-plots" in result.output
    assert "does not draw them" in result.output


@pytest.mark.parametrize("method", ["bayes", "vanthoff-bayes"])
def test_x_pool_is_refused_by_the_band_level_posters(
    tmp_path: Path, runner: CliRunner, method: str
) -> None:
    """``--x-pool`` must fail where the fitter never receives it.

    Only the whole-spectrum fitters build the pooled latent axis. The band-level
    ``bayes`` and ``vanthoff-bayes`` fit named bands on their own axis, so the
    guard used to accept ``--x-pool shared`` and the run then fitted the free
    axis while the table recorded whatever structure the caller believed in -
    the same silent-ignore failure the other options are refused for.
    """
    data = tpath / "EnSpire"
    args = [
        "--out", str(tmp_path), "enspire",
        str(data / "G10.csv"), str(data / "NTT-G10_note.csv"),
        "--method", method, "--x-pool", "shared", "--x-sigma", "auto",
        "--draws", "40", "--chains", "1", "--cores", "1",
    ]  # fmt: skip
    result = runner.invoke(ppr, args)
    assert result.exit_code != 0
    assert "--x-pool" in result.output
    assert "would ignore them" in result.output


def test_quench_bayes_writes_the_residual_figure(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--residual-plots`` is honoured by the quench path, not merely accepted.

    The figure is the only place the fit's own diagnostics surface: the ladder
    against the posterior curve, the per-well protein factors whose spread is
    ``sigma_protein``, the latent chloride against the supplied ``u_vol``, and
    the residuals.
    """
    data = Path(
        "/home/dati/arslanbaeva/data/raw/titrations/L8_verification/NTT-A08_0_/Kd"
    )
    if not (data / "A08 Cl.csv").exists():
        pytest.skip("the A08 Cl verification plate is not available")
    out = tmp_path / "q"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out", str(out), "enspire",
            str(data / "A08 Cl.csv"), str(data / "A08 Cl_note.csv"),
            "--method", "quench-bayes", "--residual-plots",
            "--draws", "200", "--chains", "2", "--cores", "1",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    figures = list(out.rglob("*_residuals.pdf"))
    assert len(figures) == 1, (
        "a shared multi-temperature residual figure should be written once"
    )
    assert figures[0].stat().st_size > 1000
    assert "quench_bayes_joint_residuals" in figures[0].name
