"""Every module writes the cards NJOY 2016 reads, whatever way its fields are given.

The decks of ``DECKS`` were run with NJOY 2016.78 (Mn-55 and H micro-tapes) when
this file was written: what is checked here is what made them run.
"""

import warnings
from pathlib import Path

import pytest

from kika.njoy import (
    Curve, DataPoint2D, EndfSource, InputDeck, LegendStyle, Plot, PlotrCurve, PlotrJob, PlotrPlot, ViewrPlot,
    read_deck, read_deck_file,
)
from kika.njoy.modules import GENERATORS, PARSERS, generate_module, parse_module
from kika.njoy.modules._base import fmt_number, number_list, quoted, quoted_strings
from kika.njoy.reader import NJOY_MODULE_NAMES

DATA = Path(__file__).parent / "data"
SPECTRUM = {"temp": 296, "delta": 0.00255, "rho": [0, 0.5, 1], "tbeta": 1}

DECKS = [
    ("LEAPR", dict(nout=24, mat=1, za=1001, awr=0.99917, spr=20.478, npr=2, nss=1, b7=0, aws=15.858, sps=3.74, mss=1,
                   nsk=2, alphas=[0.1, 0.2], betas=[0, 0.5, 1], comments=["one", "", "three"],
                   temperatures=[{**SPECTRUM, "kappas": [1, 2], "dka": 0.05, "cfrac": 1},
                                 {"temp": 350}],
                   secondary_temperatures=[{**SPECTRUM, "energies": [0.2], "weights": [0.4], "tbeta": 0.6},
                                           {"temp": 350}])),
    ("DTFR", dict(nin=-40, nout=50, nlmax=2, ng=30, edit_names=["ngam", "el"],
                  edits=[dict(jpos=1, mt=102, mult=1), [2, 2, 1]], materials=[dict(mat="Mn55", dtemp=300)])),
    ("DTFR", dict(nin=-40, nout=50, iedit=1, nlmax=2, ng=30, materials=[dict(name="mn", mat=2525, dtemp=300)])),
    ("CCCCR", dict(nin=-40, nisot=50, nbrks=51, ngroup=2, ichix=1, spec=[0.5, 0.5], huse="kika app",
                   isotopes=[dict(imat="Mn55", xspo=2.2, amass=54.47, temp=300)], atem=[300], asig=[1e10])),
    ("MATXSR", dict(ngen1=-40, nmatx=50, huse="kika", hsetid=["one", "two"], particles=[dict(name="n", ngrp=30)],
                    data_types=[dict(name="nscat", jinp=1, joutp=1)], materials=[dict(matno="Mn55")])),
    ("RESXSR", dict(nout=50, materials=[dict(mat="Mn55", unit=-23)], comments=["hello"])),
    ("MIXR", dict(nout=50, mtn=[1, 2, 102], temp=300, matd=100, za=25055, awr=54.47,
                  materials=[dict(tape=-23, mat="Mn55", weight=0.5), dict(tape=-24, mat="Mn55", weight=0.5)])),
    ("WIMSR", dict(ngendf=-40, nout=50, mat="Mn55", mti=221, ntemp=1, nsigz=2, ires=1, iverw=5, iburn=1, efiss=200,
                   capture_id=100, capture_yield=1, fission_products=[{"ident": 200, "yield": 0.5}])),
    ("POWR", dict(ngendf=-40, nout=50, lib=1, materials=[dict(matd="Mn55", word="mn 55")])),
    ("POWR", dict(ngendf=-40, nout=50, lib=2, materials=[dict(matd="Mn55", mti=221, kc=7.2)])),
    ("POWR", dict(ngendf=-40, nout=50, lib=3, mode=2, if5=1, fissionable=[77, 78],
                  nuclides=[dict(mat="Mn55"), dict(mat="Fe56", nina=1)],
                  burnup_nuclides=[dict(ident=88, decay=1e-3, yields=[0.5, 0.25])])),
    ("COVR", dict(nin=-33, nplot=60, icolor=2, tlev=[0.1, 0.5], cases=[[2525]])),
    ("GAMINR", dict(nendf=20, npend=20, ngam2=-40, matb=100, igg=1, egg=[1e3, 1e5, 2e7], iwt=3, lord=3,
                    reactions=[dict(mfd=23, mtd=501, mtname="tot")])),
    ("GROUPR", dict(nendf=20, npend=21, ngout2=-40, matb="Mn55", ign=1, egn=[1e-5, 1.284025, 2e7], iwt=4, lord=1,
                    eb=0.1, tb=0.025, ec=8e5, tc=1.4e6, temperatures="300 600", reactions=[dict(mfd=3), dict(mfd=6)])),
    ("ACER", dict(nendf=20, npend=21, ngend=0, nace=31, ndir=32, iopt=1, matd="Mn55", tempd=300, suff=0.03,
                  nxtra=[dict(iza=1001, awr=0.99917)])),
    ("ACER", dict(nendf=20, npend=21, ngend=0, nace=31, ndir=32, iopt=2, matd="Mn55", tempd=300, suff=0.03,
                  tname="lwtr", iza=[1001, 8016], mti=222)),
    ("RECONR", dict(nendf=20, npend=21, mat="Mn55", err=0.001)),
    ("BROADR", dict(nendf=20, nin=21, nout=22, mat="Mn55", errthn=0.001, temp2="293.6 600", istart="yes", istrap="no")),
    ("HEATR", dict(nendf=20, nin=21, nout=22, matd="Mn55", mtk="302 402", local="Deposited", iprint="check")),
    ("THERMR", dict(nendf=0, nin=21, nout=22, matdp="Mn55", temperatures="293.6 600", tol=0.01, emax=4)),
    ("PURR", dict(nendf=20, nin=21, nout=22, matd="Mn55", temp="293.6 600", sigz="1e10 100", nbin=20, nladr=64)),
    ("UNRESR", dict(nendf=20, nin=21, nout=22, matd="Mn55", temp="293.6 600", sigz="1e10 100")),
    ("ERRORR", dict(nendf=20, npend=21, ngout=0, nout=33, nin=0, matd="Mn55", ign=1, egn=[1e-5, 1, 2e7], iwt=3,
                    tempin="293.6", mfcov=33)),
    ("PLOTR", dict(nplt=60, plots=[
        dict(title1="one", itype=4, ileg=2, xmin=1, xmax=100, curves=[
            dict(nin=-23, matd=2525, mtd=1, legend="total", xtag=1, ytag=2, xpoint=3), dict(nin=-23, matd=2525, mtd=2)]),
        dict(iplot=-1, itype=1, ymin=0, ymax=30, ylabel="y", curves=[dict(nin=-23, matd=2525, mtd=102)]),
    ])),
]
IDS = [f"{name}-{i}" for i, (name, _) in enumerate(DECKS)]


def cards(module, params):
    return generate_module(module, params)[2:]


def test_every_module_of_njoy_is_written_and_read():
    assert {name.lower() for name in GENERATORS} == set(PARSERS) == NJOY_MODULE_NAMES


def _values(lines):
    """The cards with their numbers as numbers: 1e10, 1e+10 and 10000000000 are one."""
    def value(token):
        try:
            return float(token)
        except ValueError:
            return token
    # The generated titles say the name of the isotope, and a deck has only its MAT
    return [[value(t) for t in line.split()] for line in lines if " @ " not in line and " for " not in line]


@pytest.mark.parametrize("module, params", DECKS, ids=IDS)
def test_what_is_read_writes_the_same_deck(module, params):
    lines = generate_module(module, params)
    again = generate_module(module, parse_module(module, lines[2:]))
    assert _values(again) == _values(lines)


def _as_text(value):
    """What a form sends: numbers as text, lists of numbers as one pasted text."""
    if isinstance(value, dict):
        return {key: _as_text(v) for key, v in value.items()}
    if isinstance(value, list):
        if value and all(isinstance(v, (int, float)) for v in value):
            return "\n".join(str(v) for v in value)
        return [_as_text(v) if isinstance(v, dict) else v for v in value]
    return str(value)


@pytest.mark.parametrize("module, params", DECKS, ids=IDS)
def test_text_writes_the_deck_of_the_numbers(module, params):
    text = {key: value if key == "cases" else _as_text(value) for key, value in params.items()}
    assert generate_module(module, text) == generate_module(module, params)


@pytest.mark.parametrize("module", ["LEAPR", "DTFR", "CCCCR", "MATXSR", "RESXSR", "MIXR", "WIMSR", "POWR", "PLOTR",
                                    "VIEWR"])
def test_an_empty_form_marks_what_is_missing(module):
    text = "\n".join(generate_module(module, {}))
    assert "None" not in text and "[" not in text
    if module != "PLOTR":  # a PLOTR without plots only copies a tape
        assert "{" in text


# --- LEAPR ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tsl-026_Fe_056.leapr", "tsl-SiO2-beta.leapr"])
def test_a_distributed_leapr_deck_survives_kika(name):
    """The tapes NJOY writes from both decks, the original and kika's, are identical."""
    read = read_deck_file(DATA / name)["leapr"].params
    lines = generate_module("LEAPR", read)
    assert lines[-1] == "/"
    again = parse_module("leapr", lines[2:])
    for params in (read, again):
        params.pop("_line_map")
    assert again == read
    assert read["comments"]


def test_the_whole_deck_of_fe56_is_read():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deck = read_deck_file(DATA / "tsl-026_Fe_056.leapr")
    assert [len(p["curves"]) for p in deck["plotr"].params["plots"]] == [5, 3, 6]
    assert deck["acer"].params["tname"] == "fe56"


def test_leapr_writes_its_grid_option():
    """NJOY takes lat=0 when it is left out, which is another grid."""
    leapr = dict(DECKS[0][1])
    assert cards("LEAPR", leapr)[6] == "2 3 1 /"
    assert cards("LEAPR", {**leapr, "lat": 0})[6] == "2 3 0 /"
    assert parse_module("leapr", ["24/", "'t'/", "0/", "1 1001/", "1 20/", "0/", "1 1/", "1/", "1/", "/"])["lat"] == 0


def test_leapr_reuses_a_spectrum_and_completes_the_weights():
    base = {k: v for k, v in DECKS[0][1].items() if k not in ("nsk", "nss", "comments")}
    block = {"temp": 296, "delta": 0.002, "rho": [0, 1], "twt": 0.1, "energies": [0.2, 0.4], "weights": [0.2, 0.3]}
    lines = cards("LEAPR", {**base, "temperatures": [block, {"temp": 400}, {**block, "temp": 500}]})
    assert "1e-1 0 4e-1 /" in lines and "-400 /" in lines and "500 /" in lines
    with pytest.raises(ValueError, match="1 oscillator energies and 2 weights"):
        cards("LEAPR", {**base, "temperatures": [{**block, "energies": [0.2]}]})


def test_a_secondary_scatterer_is_not_read_when_it_is_a_free_gas():
    leapr = dict(DECKS[0][1])
    assert len(cards("LEAPR", {**leapr, "b7": 1})) < len(cards("LEAPR", leapr))


def test_a_long_comment_goes_on_in_the_next_card():
    lines = cards("LEAPR", {"comments": "a" * 70 + "\n\nit's"})
    assert lines[-5:] == [f"'{'a' * 66}'/", "'aaaa'/", "' '/", "'it''s'/", "/"]


# --- The other modules --------------------------------------------------------


def test_dtfr_table_ends_at_the_last_group_and_its_edits_are_one_card():
    lines = cards("DTFR", DECKS[1][1])
    assert lines[2] == "2 30 5 6 35 2 0 /"
    assert lines[4] == "1 102 1 2 2 1 /"
    with pytest.raises(ValueError, match="edit name"):
        cards("DTFR", {**DECKS[1][1], "iptotl": 4})


@pytest.mark.parametrize("module, params", [DECKS[3], DECKS[8], DECKS[9]])
def test_names_go_between_quotes(module, params):
    """NJOY 2016 copies asterisks into the name."""
    assert "*" not in "".join(generate_module(module, params))
    line = cards(module, params)[-2 if module == "POWR" else 4]
    assert "'" in "".join(cards(module, params)) and line


def test_old_decks_with_asterisks_are_still_read():
    deck = ["-40 50 0 0", "0 0 *kika*/", "*set*/", "30 0 1 1 1", "*mn55* *mn55* *endf* *2525* 2525 2.2", "1 0 30 -1",
            "0 54.47 0 7.27 300 2.2 0"]
    read = parse_module("ccccr", deck)
    assert (read["huse"], read["hsetid"], read["isotopes"][0]["hisnm"]) == ("kika", "set", "mn55")
    assert read["isotopes"][0]["amass"] == 54.47


def test_cpm_library_writes_nuclides_then_burnup_then_lambdas():
    lines = cards("POWR", DECKS[10][1])
    assert lines[2] == "1 0 2 0 2 1 1 /"
    assert lines[3] == "2525 2631 /"
    assert lines[6] == "1 2 /" and lines[8] == "88 1e-3 5e-1 2.5e-1 /"
    assert lines[9:] == ["0 0 0 0 0 0 0 0 0 0 0 0 0 /"]


def test_a_negative_mat_would_end_powr():
    with pytest.raises(ValueError, match="negative MAT"):
        cards("POWR", {"lib": 1, "materials": [{"matd": -2525}]})


def test_custom_wims_groups_set_the_number_of_lambdas():
    custom = dict(igroup=9, ngnd=30, nfg=10, nrg=4)
    assert cards("WIMSR", custom)[-1] == "0 0 0 0 /"
    with pytest.raises(ValueError, match="13 lambdas for 4"):
        cards("WIMSR", {**custom, "lambdas": "13*0.5"})


def test_covr_colour_levels_as_text():
    assert "2 1e-1 5e-1 /" in cards("COVR", dict(nin=-33, icolor="2", tlev="0.1 0.5"))


def test_group_limits_keep_their_digits():
    assert "1.284025e+0" in "".join(cards("GROUPR", DECKS[13][1])).lower()


def test_a_blank_title_is_not_the_word_none():
    for module, key in (("GROUPR", "matb"), ("GAMINR", "matb")):
        lines = cards(module, {"title": None, key: "Mn55", "ign": 3, "iwt": 3, "igg": 3})
        assert "Mn55" in lines[2]


def test_mixr_in_a_deck():
    deck = InputDeck().mixr(materials=[dict(tape=-23, mat="Mn55", weight=1)], mtn=[2], matd=1, za=1, awr=1, nout=50)
    assert read_deck(deck.render())["mixr"].params["materials"] == [{"tape": -23, "mat": 2525, "weight": 1.0}]
    with pytest.raises(ValueError, match="up to 10"):
        generate_module("MIXR", {"materials": [dict(tape=1, mat=1, weight=1)] * 11})


# --- Plots --------------------------------------------------------------------


def _tape(mt):
    return PlotrCurve(source=EndfSource(iverf=6, nin=-23, matd=2525, mfd=3, mtd=mt), legend=f"MT{mt}")


def test_curves_on_the_same_axes_count_from_two():
    """1 would open a new page and make NJOY read a title where the curve is."""
    job = PlotrJob(plots=[PlotrPlot(legend_style=LegendStyle.LEGEND_BOX, curves=[_tape(1), _tape(2), _tape(102)])])
    lines = InputDeck().plotr(nplt=60, plot_def=job).render().splitlines()
    assert [line for line in lines if line in ("2 /", "3 /")] == ["2 /", "3 /"]
    plots = parse_module("plotr", lines[2:-1])["plots"]
    assert [c["legend"] for c in plots[0]["curves"]] == ["MT1", "MT2", "MT102"]


def test_a_scale_has_a_step_and_a_log_one_starts_above_zero():
    lines = cards("PLOTR", DECKS[-1][1])
    assert "1 100 1 /" in lines and "0 30 5 /" in lines
    with pytest.raises(ValueError, match="x axis is logarithmic"):
        cards("PLOTR", {"plots": [dict(itype=4, xmin=0, xmax=10)]})


def test_an_apostrophe_does_not_reach_the_plot_tape():
    assert "'Mn`s'/" in cards("PLOTR", {"plots": [dict(title1="Mn's")]})


def test_plots_njoy_cannot_draw_are_announced():
    points = [DataPoint2D(1, 1), DataPoint2D(2, 3, 0.1)]
    with pytest.warns(UserWarning, match="cannot read the plots of VIEWR"):
        text = InputDeck().viewr(nps=61, plot_def=ViewrPlot(plots=[Plot(curves=[Curve(data_2d=points)])])).render()
    with pytest.warns(UserWarning):
        assert "\n".join([*generate_module("VIEWR", read_deck(text)["viewr"].params), "stop"]) == text.strip()
    own = PlotrJob(plots=[PlotrPlot(curves=[PlotrCurve(source=EndfSource(iverf=0), data_2d=points)])])
    with pytest.warns(UserWarning, match="may hang"):
        InputDeck().plotr(nplt=60, plot_def=own)


# --- Fields -------------------------------------------------------------------


@pytest.mark.parametrize("value, text", [
    (0.040375, "4.0375e-2"), ("0.0253", "2.53e-2"), (1e10, "10000000000"), ("5.569960-3", "5.56996e-3"), ("{MAT}", "{MAT}"),
])
def test_a_number_keeps_its_digits_and_has_no_bare_decimal(value, text):
    assert fmt_number(value) == text


def test_a_pasted_list():
    assert number_list("0.1, 0.2;3*1.5\n4 1d-3") == [0.1, 0.2, 1.5, 1.5, 1.5, 4, 1e-3]
    with pytest.raises(ValueError, match="rho.*'x' is not a number"):
        number_list("1 x", "rho")


def test_quotes_survive():
    assert quoted_strings(quoted("it's") + "/") == ["it's"]


def _cards_or_error(module, params):
    try:
        return generate_module(module, params)
    except ValueError as error:
        return str(error)


@pytest.mark.parametrize("module, params", DECKS, ids=IDS)
def test_a_field_that_is_cleared_is_a_field_not_given(module, params):
    # It used to be written as "None" or as a gap, and NJOY then read the numbers
    # after it one place to the left.
    for key in params:
        rest = {k: v for k, v in params.items() if k != key}
        without = _cards_or_error(module, rest)
        assert "None" not in str(without), key
        for empty in ("", None, []):
            assert _cards_or_error(module, {**rest, key: empty}) == without, key


@pytest.mark.parametrize("module", sorted(GENERATORS))
def test_a_missing_tape_is_a_placeholder_and_never_a_gap(module):
    cards = _cards_or_error(module, {"iwt": 3})
    assert not any(card != card.strip() or "  " in card for card in cards), cards


def test_leapr_secondary_scatterer_takes_the_temperatures_of_the_principal_one():
    spectrum = {"delta": 0.01, "rho": [0, 1, 2]}
    deck = {**DECKS[0][1], "nss": 1, "b7": 0, "temperatures": [{"temp": 296, **spectrum}, {"temp": 350}]}
    given = {**deck, "secondary_temperatures": [{"temp": 296, **spectrum}, {"temp": 350}]}
    assert generate_module("LEAPR", {**deck, "secondary_temperatures": [spectrum]}) == generate_module("LEAPR", given)
    with pytest.raises(ValueError, match="one of each per temperature"):
        generate_module("LEAPR", {**deck, "secondary_temperatures": [spectrum] * 3})


@pytest.mark.parametrize("matb, mat", [("U235", 9200), ("H1", 100), ("H", 100), (2600, 2600), ("2600", 2600)])
def test_gaminr_takes_the_material_of_the_element(matb, mat):
    deck = generate_module("GAMINR", {"nendf": 20, "npend": 21, "ngam2": 22, "igg": 7, "iwt": 3, "matb": matb})
    assert deck[3].split()[0] == str(mat)
