import io

import numpy as np
import pandas as pd
import pytest

from kika.UQ import fastTMC, read_tmc_table, suggest_pairs


def _write(tmp_path, name, text, newline="\n"):
    path = tmp_path / name
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return path


VALUES = "SampleID,104_flux_r1_e0.1,104_flux_r2_e0.1,104_flux_r1_etot\n1,10.0,20.0,30.0\n2,11.0,21.0,31.0\n3,12.0,22.0,32.0\n"
SIGMAS = "SampleID,104_flux_r1_e0.1,104_flux_r2_e0.1,104_flux_r1_etot\n1,0.01,0.02,0.03\n2,0.01,0.02,0.03\n3,0.01,0.02,0.03\n"


def test_samples_are_aligned_by_id_not_by_row(tmp_path):
    reversed_sigmas = "SampleID,104_flux_r1_e0.1,104_flux_r2_e0.1,104_flux_r1_etot\n3,0.03,0.02,0.03\n2,0.02,0.02,0.03\n1,0.01,0.02,0.03\n"
    table = read_tmc_table(_write(tmp_path, "res.csv", VALUES), _write(tmp_path, "sig.csv", reversed_sigmas))
    y, sigma = table.series("104_flux_r1_e0.1")
    assert y.tolist() == [10.0, 11.0, 12.0]
    assert sigma.tolist() == [0.01, 0.02, 0.03]
    assert table.report.index == "SampleID"


def test_a_sample_missing_from_one_file_is_left_out_and_reported(tmp_path):
    short = "\n".join(SIGMAS.splitlines()[:3]) + "\n"
    table = read_tmc_table(_write(tmp_path, "res.csv", VALUES), _write(tmp_path, "sig.csv", short))
    assert table.report.n_samples == 2
    assert table.report.samples_only_in_values == ["3"]
    assert "no uncertainties" in table.report.warnings()[0]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_crlf_and_semicolon_tables_read_the_same(tmp_path, newline):
    def semicolon(text):
        header, *rows = text.splitlines()
        return "\n".join([header.replace(",", ";"), *(r.replace(",", ";").replace(".", ",") for r in rows)]) + "\n"

    plain = read_tmc_table(_write(tmp_path, "a.csv", VALUES), _write(tmp_path, "b.csv", SIGMAS))
    other = read_tmc_table(
        _write(tmp_path, "c.csv", semicolon(VALUES), newline), _write(tmp_path, "d.csv", semicolon(SIGMAS), newline),
    )
    pd.testing.assert_frame_equal(plain.values, other.values)
    pd.testing.assert_frame_equal(plain.sigmas, other.sigmas)


def test_one_table_pairs_by_uncertainty_words_only_when_the_base_exists():
    columns = ["run", "keff", "keff_unc", "Flux_Uncollided", "sigma_total", "dose", "err_dose"]
    assert suggest_pairs(columns) == [("keff", "keff_unc"), ("dose", "err_dose")]


def test_a_single_table_with_both_columns():
    text = "run,keff,keff_sigma,leak\n1,1.00,0.001,0.5\n2,1.01,0.001,0.6\n3,0.99,0.001,0.4\n"
    table = read_tmc_table(io.StringIO(text))
    assert list(table.values.columns) == ["keff", "leak"]
    assert table.report.unpaired_values == ["leak"]
    assert table.series("leak")[1] is None
    assert table.series("keff")[1].tolist() == [0.001] * 3


@pytest.mark.parametrize("unit, raw", [("percent", 1.0), ("absolute", None)])
def test_sigma_units_are_converted_to_relative_fractions(unit, raw):
    values = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0]})
    sigmas = pd.DataFrame({"id": [1, 2], "x": [raw, raw] if raw is not None else [0.1, 0.2]})
    table = read_tmc_table(values, sigmas, sigma_unit=unit)
    assert table.series("x")[1] == pytest.approx([0.01, 0.01])


def test_percent_left_as_relative_is_flagged():
    values = pd.DataFrame({"id": [1, 2, 3], "x": [10.0, 11.0, 12.0]})
    sigmas = pd.DataFrame({"id": [1, 2, 3], "x": [1.5, 1.4, 1.6]})
    table = read_tmc_table(values, sigmas)
    assert any("probably in percent" in w for w in table.report.warnings())


def test_an_empty_cell_drops_that_sample_from_that_column_only():
    values = pd.DataFrame({"id": [1, 2, 3, 4], "a": [1.0, np.nan, 1.2, 0.9], "b": [2.0, 2.1, 1.9, 2.2]})
    sigmas = pd.DataFrame({"id": [1, 2, 3, 4], "a": [0.01] * 4, "b": [0.01, 0.01, None, 0.01]})
    table = read_tmc_table(values, sigmas)
    assert table.report.empty_cells == {"a": 1, "b": 1}
    y, _ = table.series("a")
    assert np.isfinite(fastTMC(y_val=y, y_sigma=table.series("a")[1], n_bootstrap=50, verbose=False)["percent_unc_observed"])


def test_repeated_sample_ids_are_refused():
    values = pd.DataFrame({"SampleID": [1, 1, 2], "x": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="repeats sample ids"):
        read_tmc_table(values, values)


def test_without_an_index_the_row_counts_must_match():
    values = pd.DataFrame({"x": [1.5, 2.5, 3.5]})
    with pytest.raises(ValueError, match="cannot be aligned"):
        read_tmc_table(values, values.iloc[:2], index=None)


def test_coordinates_come_from_name_tokens_without_a_bins_table(tmp_path):
    table = read_tmc_table(_write(tmp_path, "res.csv", VALUES), _write(tmp_path, "sig.csv", SIGMAS))
    assert set(table.tallies()) == {"104"}
    assert table.axes("104") == {"e": [0.1, "total"], "r": [1.0, 2.0]}


def test_name_tokens_accept_an_explicit_sign():
    values = pd.DataFrame({"id": [1, 2], "7_dose_th+12": [1.0, 2.0], "7_dose_th-12": [1.5, 2.5]})
    assert read_tmc_table(values).axes("7") == {"th": [-12.0, 12.0]}


def test_coordinates_come_from_the_bins_table(tmp_path):
    bins = (
        "column,tally,response,r,r_low,r_high,theta_deg,energy_low,energy_high,energy_total\n"
        "104_flux_r1_e0.1,104,Flux,1.0,0.5,1.5,-37.5,0.0,0.1,False\n"
        "104_flux_r2_e0.1,104,Flux,2.0,1.5,2.5,-37.5,0.0,0.1,False\n"
        "104_flux_r1_etot,104,Flux,1.0,0.5,1.5,-37.5,,,True\n"
    )
    table = read_tmc_table(
        _write(tmp_path, "res.csv", VALUES), _write(tmp_path, "sig.csv", SIGMAS), bins=_write(tmp_path, "bins.csv", bins),
    )
    assert table.columns[2].coords == {"response": "Flux", "r": 1.0, "theta_deg": -37.5, "energy": "total"}
    assert table.axes("104") == {"energy": [0.1, "total"], "r": [1.0, 2.0]}


def test_fast_tmc_is_quiet_unless_verbose(capsys):
    rng = np.random.default_rng(1)
    fastTMC(y_val=1 + 0.01 * rng.standard_normal(20), y_sigma=np.full(20, 0.5), n_bootstrap=20, verbose=False)
    assert capsys.readouterr().out == ""


def test_two_tables_pair_differing_names_when_told():
    values = pd.DataFrame({"id": [1, 2, 3], "114_Flux_Neutron": [1.0, 1.1, 0.9]})
    sigmas = pd.DataFrame({"id": [1, 2, 3], "114_FluxN_DEG": [0.01, 0.02, 0.03]})
    table = read_tmc_table(values, sigmas, pairs={"114_Flux_Neutron": "114_FluxN_DEG"})
    assert table.series("114_Flux_Neutron")[1].tolist() == [0.01, 0.02, 0.03]
    assert table.report.unpaired_values == [] and table.report.unused_sigmas == []


def test_explicit_pairs_add_to_those_the_names_give_in_one_table():
    text = "run,keff,keff_unc,dose,mc_err\n1,1.0,0.001,5.0,0.01\n2,1.1,0.001,5.1,0.01\n"
    table = read_tmc_table(io.StringIO(text), pairs={"dose": "mc_err"})
    assert {c.name: c.sigma for c in table.columns} == {"keff": "keff_unc", "dose": "mc_err"}
