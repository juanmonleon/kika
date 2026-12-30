"""A deck keeps the material it is given, and LEAPR takes its options as text."""

import pytest

from kika.njoy import get_mat_number, load_isotopes
from kika.njoy.modules import generate_module, parse_module


@pytest.mark.parametrize("given, mat", [
    ("U235", 9228), ("Fe56", 2631), (2631, 2631), ("2631", 2631), (9999, 9999), (-2631, -2631),
])
def test_a_name_or_a_mat_number(given, mat):
    assert get_mat_number(given) == mat


@pytest.mark.parametrize("name", ["Fe-56", "u235", "Xx1", ""])
def test_an_unknown_name_is_an_error_and_not_u235(name):
    with pytest.raises(ValueError, match="Unknown isotope"):
        get_mat_number(name)


@pytest.mark.parametrize("isomer, mat", [
    ("Co62m", 2735), ("Ag106m", 4723), ("Ag118m", 4759), ("Te127m", 5247),
    ("Te129m", 5253), ("Ho166m", 6729), ("Ir194m", 7735), ("Am242m", 9547), ("Es254m", 9915),
])
def test_an_isomer_has_its_name_with_or_without_a_ground_state(isomer, mat):
    names = load_isotopes()
    assert names[isomer] == mat
    assert names.get(isomer[:-1]) != mat


def test_no_mat_is_lost_from_the_names():
    from kika._constants import ENDF_MAT_TO_ZAID
    assert sorted(load_isotopes().values()) == sorted(ENDF_MAT_TO_ZAID)


MATERIAL_CARDS = [
    ("RECONR", "mat", {}), ("BROADR", "mat", {}), ("HEATR", "matd", {}), ("PURR", "matd", {}),
    ("UNRESR", "matd", {}), ("GROUPR", "matb", {"ign": 3, "iwt": 3}), ("ERRORR", "matd", {"ign": 3, "iwt": 3}),
    ("THERMR", "matdp", {}), ("GAMINR", "matb", {"igg": 7, "iwt": 3}), ("WIMSR", "mat", {}),
    ("COVR", "matb", {"nin": -33, "nout": 34}), ("ACER", "matd", {"iopt": 1}),
]


@pytest.mark.parametrize("module, key, rest", MATERIAL_CARDS)
def test_every_module_writes_the_mat_number_it_is_given(module, key, rest):
    tapes = {k: 20 + i for i, k in enumerate(("nendf", "npend", "nin", "nout", "nace", "ndir", "ngout2", "ngam2"))}
    lines = generate_module(module, {**tapes, "tempd": 300, "suff": 0.03, **rest, key: 2631})
    words = " ".join(lines).split()
    assert "2631" in words and "9228" not in words


@pytest.mark.parametrize("module, rest", [("GAMINR", {"igg": 7, "iwt": 3}), ("WIMSR", {})])
def test_no_material_is_a_placeholder(module, rest):
    text = "\n".join(generate_module(module, rest))
    assert "{MAT}" in text and "9228" not in text


LEAPR = {
    "nout": 24, "mat": 1, "za": 1001, "awr": 0.99917, "spr": 20.478, "npr": 2, "iel": 0, "ncold": 0, "nsk": 0,
    "nss": 1, "b7": 0, "aws": 15.858, "sps": 3.742, "mss": 1, "lat": 1, "isabt": 0, "ilog": 0, "nphon": 100,
    "alphas": [0.1, 0.2], "betas": [0.0, 0.5],
    "temperatures": [{"temp": 296.0, "delta": 0.00255, "ni": 2, "rho": [0.0, 1.0],
                      "twt": 0.0, "c": 0.0, "tbeta": 1.0, "nd": 0}],
    "secondary_temperatures": [{"temp": 296.0, "delta": 0.00255, "ni": 2, "rho": [0.0, 0.7],
                                "twt": 0.0, "c": 0.0, "tbeta": 1.0, "nd": 0}],
}


@pytest.mark.parametrize("change", [
    {}, {"nss": 0}, {"b7": 1}, {"iel": 1}, {"ncold": 2}, {"nsk": 2}, {"lat": 0}, {"isabt": 1}, {"ilog": 1},
])
def test_leapr_options_as_text_give_the_deck_of_the_numbers(change):
    params = {**LEAPR, **change}
    text = {k: str(v) if k in ("iel", "ncold", "nsk", "nss", "b7", "lat", "isabt", "ilog") else v
            for k, v in params.items()}
    lines = generate_module("LEAPR", text)
    assert lines == generate_module("LEAPR", params)
    read = parse_module("leapr", lines[2:])
    for key, value in change.items():
        assert read[key] == value
