"""LB=0 is ENDF's only absolute matrix: through GNDS it must come back as LB=0."""
import numpy as np
import pytest

from kika.endf.classes.mf33.mf33 import MF33MT, NCSubSubsection, NISubSubsectionRecord, Subsection
from kika.endf.model_adapter import decodeMF33MT, encodeMF33MT

GRID = [1e-5, 1.0e6, 2.0e7]


def _diagonal(lb, values):
    return NISubSubsectionRecord(lb=lb, lt=0, ls=0, nt=6, np=3, ne=3,
                                 e_table_k=list(GRID), f_table_k=[*values, 0.0])


def _section(records, sums=()):
    sub = Subsection(xmf1=0.0, xlfs1=0.0, mat1=0, mt1=2, nc=len(sums), ni=len(records),
                     nc_records=list(sums), ni_records=records)
    return MF33MT(number=2, _za=26057.0, _awr=56.4, _mat=2634, _mf=33, _nl=1, _subsections=[sub])


@pytest.mark.parametrize("records", [
    [_diagonal(0, (4.0, 1.0))],
    [_diagonal(0, (4.0, 1.0)), _diagonal(1, (0.01, 0.02))],
])
def test_an_absolute_block_is_written_absolute(records):
    sections, _ = decodeMF33MT(_section(records))
    written, _ = encodeMF33MT(sections, 2)
    kept = {r.lb: list(r.f_table_k)[:2] for r in written.subsections[0].ni_records}
    assert kept[0] == [4.0, 1.0]
    assert 5 not in kept


def test_an_absolute_block_stays_absolute_when_gnds_states_it_symmetric():
    sections, _ = decodeMF33MT(_section([_diagonal(0, (4.0, 1.0)), _diagonal(1, (0.01, 0.02))]))
    for component in sections[0].form.components:
        component.arrayStorage = "symmetric"
    written, _ = encodeMF33MT(sections, 2)
    absolute, = [r for r in written.subsections[0].ni_records if r.lb == 0]
    assert list(absolute.f_table_k)[:2] == [4.0, 1.0]


def test_absolute_off_diagonal_terms_are_declared_and_not_written_as_relative():
    sections, _ = decodeMF33MT(_section([_diagonal(0, (4.0, 1.0)), _diagonal(1, (0.01, 0.02))]))
    form = next(c for c in sections[0].form.components if not c.isRelative)
    form.matrix = np.array([[4.0, 1.0], [1.0, 1.0]])
    form.arrayStorage = "symmetric"
    written, report = encodeMF33MT(sections, 2)
    assert [r.lb for r in written.subsections[0].ni_records] == [1]
    assert any("absolute covariance with off-diagonal" in m for m in report.losses)


def test_a_sum_naming_no_mt_is_declared_and_the_rest_is_read():
    """JEFF-4.0 Fe-57 MF33/MT2 names MT 1.02 for 102."""
    def nc(e1, e2, target):
        return NCSubSubsection(lty=0, e1=e1, e2=e2, nci=2, ci=[1.0, -1.0], xmti=[1.0, target])

    sections, report = decodeMF33MT(_section(
        [_diagonal(1, (0.01, 0.02))], [nc(100.0, 14248.0, 1.02), nc(14248.0, 2e7, 3.0)]))
    assert any("names MT 1.02" in m for m in report.losses)
    sums = [c for c in sections[0].form.components if hasattr(c, "summands")]
    assert [s.ENDF_MFMT for s in sums[0].summands] == ["33,1", "33,3"] and len(sums) == 1


def test_a_component_over_a_single_energy_is_left_out_and_said(tmp_path):
    """JEFF-4.0 Ni-59 MT17 gives an LB=8 of one energy, which holds no interval."""
    import numpy as np
    import xml.etree.ElementTree as ET
    from kika.gnds.encode import _covarianceSection
    from kika.nuclear_data.model import (ConversionReport, CovarianceMatrix, CovarianceSection,
                                         DataLink, Mixed, ShortRangeSelfScalingVariance)

    grid, one = np.array([1.0, 2.0]), np.array([1.0])
    full = CovarianceMatrix(matrix=np.array([[0.1]]), rowGrid=grid, columnGrid=grid,
                            isRelative=True, label="a")
    empty = ShortRangeSelfScalingVariance(
        matrix=CovarianceMatrix(matrix=np.empty((0, 0)), rowGrid=one, columnGrid=one,
                                isRelative=False), label="b")
    link = DataLink(href="/reactionSuite/reactions/reaction[@label='MT17']/crossSection",
                    ENDF_MFMT="33/17")
    for form, sections in ((Mixed(components=[full, empty], label="eval"), 1), (empty, 0)):
        root, report = ET.Element("root"), ConversionReport()
        _covarianceSection(root, CovarianceSection(label="s", rowData=link, form=form), report)
        assert len(root.findall("covarianceSection")) == sections
        assert not root.findall(".//shortRangeSelfScalingVariance")
        assert any("interval" in loss for loss in report.losses)
