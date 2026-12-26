"""What an EXFOR entry says of its flight path, quoted from the free text."""

from kika.exfor.database import _flight_path_statements


def test_the_sentence_is_quoted_whole_with_its_range():
    text = " Pulsed beam time of flight. \r\n Flight path of 5 to 5.5 meters. Detectors shielded."
    assert _flight_path_statements([text]) == ["Flight path of 5 to 5.5 meters"]


def test_a_decimal_does_not_cut_the_sentence():
    assert _flight_path_statements(["Neutron flight path length of about 8.3 m fixed at 85 deg."]) == [
        "Neutron flight path length of about 8.3 m fixed at 85 deg"
    ]


def test_an_entry_that_says_nothing_gives_nothing():
    """11321 (Hill 1958): a D-D source and a biased scintillator, no time of flight."""
    assert _flight_path_statements([" Scatterers were cylinders, one-half of a mean \r\n free path", None]) == []


def test_a_text_without_stops_is_cut_around_the_mention():
    (quote,) = _flight_path_statements(["beam " * 80 + "flight path 30 m " + "sample " * 80])
    assert quote.startswith("…") and quote.endswith("…")
    assert "flight path 30 m" in quote and len(quote) < 350


def test_the_direction_of_a_flight_path_is_not_its_length():
    """23365 (Pirovano 2019)."""
    assert _flight_path_statements(["Flight path direction: 108 deg from the electron beam direction"]) == []
