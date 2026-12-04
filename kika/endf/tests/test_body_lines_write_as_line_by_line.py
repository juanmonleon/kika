"""A LIST body written in one batch reads as the record-by-record writer wrote it."""
import random

import pytest

from kika._records import (ENDF_FORMAT_BLANK, ENDF_FORMAT_FLOAT, ENDF_FORMAT_INT, ENDF_FORMAT_PRESERVE,
                           format_endf_data_line, format_endf_data_lines)
from kika.endf.utils import PAD_BLANK, PAD_ZERO, format_data_values


def one_record_at_a_time(values, mat, mf, mt, line_num, formats=None):
    lines = []
    for k in range(0, len(values), 6):
        lines.append(format_endf_data_line(values[k:k + 6], mat, mf, mt, line_num,
                                           formats=None if formats is None else list(formats[k:k + 6])))
        line_num += 1
    return lines


def values_of_every_kind(rng, n):
    out = []
    for _ in range(n):
        kind = rng.randrange(6)
        out.append([None, 0.0, -0.0, rng.randrange(-999, 999), 10 ** rng.uniform(-300, 300),
                    rng.uniform(-1e10, 1e10)][kind])
    return out


@pytest.mark.parametrize("seed", range(6))
def test_records_of_six_values_write_as_one_record_at_a_time(seed):
    rng = random.Random(seed)
    n = 6 * rng.randrange(1, 40)
    values = values_of_every_kind(rng, n)
    for v in range(n):
        if values[v] is None and seed % 2:
            values[v] = 1.5
    formats = None if seed % 2 else [rng.choice((ENDF_FORMAT_FLOAT, ENDF_FORMAT_INT, ENDF_FORMAT_BLANK,
                                                 ENDF_FORMAT_PRESERVE)) for _ in range(n - 2)]
    if formats is not None:
        values = [round(v) if f == ENDF_FORMAT_INT and v is not None else v
                  for v, f in zip(values, formats + [None, None])]
    start = rng.choice((1, 0, 99990))
    assert format_endf_data_lines(values, 125, 33, 2, start, formats) == \
        one_record_at_a_time(values, 125, 33, 2, start, formats)


def format_data_values_record_by_record(values, mat, mf, mt, start_line, formats=None, pad=PAD_BLANK):
    tail_value = 0.0 if pad == PAD_ZERO else None
    tail_format = ENDF_FORMAT_FLOAT if pad == PAD_ZERO else ENDF_FORMAT_BLANK
    lines, line_num = [], start_line
    for i in range(0, len(values), 6):
        chunk = values[i:i + 6]
        fmts = formats[i:i + 6] if formats is not None else [ENDF_FORMAT_FLOAT] * len(chunk)
        while len(fmts) < len(chunk):
            fmts.append(ENDF_FORMAT_FLOAT)
        while len(chunk) < 6:
            chunk.append(tail_value)
            fmts.append(tail_format)
        lines.append(format_endf_data_line(chunk, mat, mf, mt, line_num, formats=fmts))
        line_num += 1
    return lines, line_num


@pytest.mark.parametrize("pad", [PAD_BLANK, PAD_ZERO])
@pytest.mark.parametrize("seed", range(4))
def test_a_list_body_writes_as_record_by_record(seed, pad):
    rng = random.Random(100 + seed)
    for n in (0, 1, 5, 6, 7, 13, rng.randrange(20, 200)):
        values = [v if v is not None else 2.5 for v in values_of_every_kind(rng, n)]
        cases = [None, [ENDF_FORMAT_FLOAT] * n,
                 [rng.choice((ENDF_FORMAT_FLOAT, ENDF_FORMAT_INT, ENDF_FORMAT_BLANK)) for _ in range(n // 2)],
                 [ENDF_FORMAT_INT] * (n + 3)]
        for formats in cases:
            vals = values if formats is None else [round(v) if k < len(formats) and formats[k] == ENDF_FORMAT_INT
                                                   else v for k, v in enumerate(values)]
            assert format_data_values(list(vals), 9228, 6, 18, 7, None if formats is None else list(formats), pad) \
                == format_data_values_record_by_record(list(vals), 9228, 6, 18, 7,
                                                       None if formats is None else list(formats), pad)
