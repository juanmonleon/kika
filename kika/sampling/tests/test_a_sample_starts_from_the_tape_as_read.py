"""Each MF34 sample starts from the tape as read, though the tape is read once per process."""
from pathlib import Path

import numpy as np

from kika.sampling import endf_perturbation as ep
from kika.sampling.utils import resolve_signed_request

STRUCTURAL = str(Path(__file__).resolve().parents[2] / "endf" / "tests" / "data" / "micro_fe56_structural.endf")


def _written(directory: Path) -> dict:
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file() and p.suffix == ".endf"}


def test_a_sample_does_not_carry_into_the_next(tmp_path):
    carrier = ep.load_mf34_covariance(STRUCTURAL)
    mts, _ = resolve_signed_request([2], sorted(carrier.reactions))
    orders, _ = resolve_signed_request(list(range(1, 7)), sorted(carrier.legendre_indices))
    mapping, grids = ep._create_parameter_mapping(ep._filter_mf34_covariance(carrier, mts, orders))
    rng = np.random.default_rng(7)
    first, second = (1.0 + 0.05 * rng.standard_normal(len(mapping)) for _ in range(2))

    ep._SOURCE_TAPES.clear()
    ep._process_sample(STRUCTURAL, first, 0, grids, mapping, str(tmp_path / "fresh"))
    ep._process_sample(STRUCTURAL, second, 1, grids, mapping, str(tmp_path / "after"))
    ep._process_sample(STRUCTURAL, first, 0, grids, mapping, str(tmp_path / "after"))

    fresh, after = _written(tmp_path / "fresh"), _written(tmp_path / "after")
    assert len(fresh) == 1 and len(after) == 2
    (name, data), = fresh.items()
    assert after[name] == data
    assert len(ep._SOURCE_TAPES) == 1
