"""Per-sample Monte Carlo responses for Fast TMC, aligned by sample and paired with their sigmas.

``read_tmc_table`` turns one or two delimited files (values, and optionally their 1-sigma
uncertainties) into a :class:`TMCTable` that ``fastTMC`` can take column by column. It
reports everything it had to decide or drop instead of guessing silently.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

SigmaUnit = Literal["relative", "percent", "absolute"]
TableSource = Union[str, os.PathLike, pd.DataFrame, io.StringIO]

_INDEX_NAMES = re.compile(
    r"^(sample\s*[_-]?\s*id|sample|samples|run|run\s*[_-]?\s*id|index|idx|id|#|iteration|case|sim|realization)$",
    re.IGNORECASE,
)
_SIGMA_TOKEN = r"(?:unc|uncertainty|sigma|sig|err|error|std|stdev|stddev|rsd|rel[_-]?err|rel[_-]?unc)"
_SIGMA_SUFFIX = re.compile(rf"^(?P<base>.+?)[_\s.-]+{_SIGMA_TOKEN}$", re.IGNORECASE)
_SIGMA_PREFIX = re.compile(rf"^{_SIGMA_TOKEN}[_\s.-]+(?P<base>.+)$", re.IGNORECASE)
_TALLY_NUMBER = re.compile(r"^T?(\d{1,7})(?:[_\s]|$)", re.IGNORECASE)
_NAME_COORD = re.compile(r"^([A-Za-z]{1,6})([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|tot)$")
_RANGE_COLUMN = re.compile(r"^(?P<family>.+?)_(?P<edge>low|high)(?P<unit>_[A-Za-z]+)?$")
_TOTAL_COLUMN = re.compile(r"^(?P<family>.+?)_total$")

TOTAL = "total"


@dataclass(frozen=True)
class TMCColumn:
    """One response: its value column, its sigma column, the tally it belongs to and its bin coordinates.

    ``coords`` maps an axis name to the bin's centre (or upper edge when only edges are known);
    a bin that integrates the whole axis has the value ``"total"``.
    """

    name: str
    sigma: Optional[str]
    tally: str
    coords: Dict[str, Union[float, str]] = field(default_factory=dict)


@dataclass
class TMCReport:
    """What ``read_tmc_table`` found and decided."""

    n_samples: int
    index: Optional[str]
    sigma_unit: SigmaUnit
    samples_only_in_values: List[str] = field(default_factory=list)
    samples_only_in_sigmas: List[str] = field(default_factory=list)
    unpaired_values: List[str] = field(default_factory=list)
    unused_sigmas: List[str] = field(default_factory=list)
    non_numeric: List[str] = field(default_factory=list)
    empty_cells: Dict[str, int] = field(default_factory=dict)
    bins_missing: List[str] = field(default_factory=list)
    sigma_median: Optional[float] = None

    def warnings(self) -> List[str]:
        """One sentence per finding that changes the result or needs the user's attention."""
        out: List[str] = []
        if self.samples_only_in_values:
            out.append(
                f"{_count(self.samples_only_in_values, 'sample has', 'samples have')} values but no uncertainties "
                f"and {_verb(self.samples_only_in_values, 'is', 'are')} left out ({_preview(self.samples_only_in_values)})."
            )
        if self.samples_only_in_sigmas:
            out.append(
                f"{_count(self.samples_only_in_sigmas, 'sample has', 'samples have')} uncertainties but no values "
                f"and {_verb(self.samples_only_in_sigmas, 'is', 'are')} left out ({_preview(self.samples_only_in_sigmas)})."
            )
        if self.unpaired_values:
            out.append(
                f"{_count(self.unpaired_values, 'value column has', 'value columns have')} no uncertainty column; "
                f"{_verb(self.unpaired_values, 'it is', 'they are')} analysed without a statistical component ({_preview(self.unpaired_values)})."
            )
        if self.unused_sigmas:
            out.append(
                f"{_count(self.unused_sigmas, 'uncertainty column matches', 'uncertainty columns match')} no value column "
                f"({_preview(self.unused_sigmas)})."
            )
        if self.non_numeric:
            out.append(f"{_count(self.non_numeric, 'non-numeric column is', 'non-numeric columns are')} ignored ({_preview(self.non_numeric)}).")
        if self.empty_cells:
            worst = sorted(self.empty_cells.items(), key=lambda kv: -kv[1])
            out.append(
                f"{_count(self.empty_cells, 'column has', 'columns have')} empty or non-numeric cells; those samples are left "
                f"out of that column only (most: {worst[0][0]}, {worst[0][1]} of {self.n_samples})."
            )
        if self.bins_missing:
            out.append(f"{_count(self.bins_missing, 'column is', 'columns are')} not in the bins table ({_preview(self.bins_missing)}).")
        if self.sigma_median is not None and self.sigma_median > 1.0:
            out.append(
                f"The median relative uncertainty is {self.sigma_median:.3g}, above 1: "
                "the uncertainties are probably in percent or absolute units."
            )
        return out


@dataclass
class TMCTable:
    """Aligned per-sample values and relative sigmas, one column per response.

    ``values`` and ``sigmas`` share index (the sample id) and columns (the value column names);
    ``sigmas`` holds relative 1-sigma fractions, NaN for a response without a sigma column, and
    is None when no response has one.
    """

    values: pd.DataFrame
    sigmas: Optional[pd.DataFrame]
    columns: List[TMCColumn]
    report: TMCReport
    _by_name: Dict[str, TMCColumn] = field(init=False, repr=False)

    def __post_init__(self):
        self._by_name = {column.name: column for column in self.columns}

    def series(self, name: str, n_samples: Optional[int] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """``(y, sigma)`` of one response over its usable samples (the first ``n_samples`` of them)."""
        y = self.values[name].to_numpy(dtype=float)
        sigma = None
        column = self._by_name[name]
        if self.sigmas is not None and column.sigma is not None:
            sigma = self.sigmas[name].to_numpy(dtype=float)
        keep = np.isfinite(y) if sigma is None else np.isfinite(y) & np.isfinite(sigma)
        if n_samples is not None:
            keep &= np.arange(y.size) < n_samples
        return y[keep], (None if sigma is None else sigma[keep])

    def tallies(self) -> Dict[str, List[TMCColumn]]:
        """Responses grouped by tally, in file order."""
        groups: Dict[str, List[TMCColumn]] = {}
        for column in self.columns:
            groups.setdefault(column.tally, []).append(column)
        return groups

    def axes(self, tally: str) -> Dict[str, List[Union[float, str]]]:
        """The bin axes along which a tally's responses differ, each with its sorted distinct values."""
        return self._axes_of(self.tallies()[tally])

    def axes_by_tally(self) -> Dict[str, Dict[str, List[Union[float, str]]]]:
        """``axes`` of every tally, grouping the responses once."""
        return {tally: self._axes_of(members) for tally, members in self.tallies().items()}

    @staticmethod
    def _axes_of(members: List[TMCColumn]) -> Dict[str, List[Union[float, str]]]:
        names = {axis for column in members for axis in column.coords}
        out: Dict[str, List[Union[float, str]]] = {}
        for axis in sorted(names):
            distinct = {column.coords.get(axis, TOTAL) for column in members}
            if len(distinct) > 1:
                numbers = sorted(v for v in distinct if not isinstance(v, str))
                labels = sorted(v for v in distinct if isinstance(v, str))
                out[axis] = [*numbers, *labels]
        return out


def read_tmc_table(
    values: TableSource,
    sigmas: Optional[TableSource] = None,
    *,
    index: Optional[str] = "auto",
    sigma_unit: SigmaUnit = "relative",
    pairs: Union[Mapping[str, str], Literal["auto"], None] = "auto",
    bins: Optional[TableSource] = None,
) -> TMCTable:
    """Read per-sample Fast TMC responses and pair every value with its 1-sigma uncertainty.

    Parameters
    ----------
    values
        Table of responses, one row per sample: a path, a DataFrame or a text buffer. ``,``,
        ``;`` (decimal commas) and tab delimiters are recognised.
    sigmas
        Table of the matching uncertainties with the same column names. Without it, the
        uncertainties are columns of ``values`` named by ``pairs``.
    index
        Column holding the sample id, used to align the two tables. ``"auto"`` takes the first
        column named like one (``SampleID``, ``run``, ``index``…) or, failing that, a first
        column of distinct integers. None aligns by row position, which requires both tables
        to have the same number of rows.
    sigma_unit
        ``"relative"`` (fractions, MCNP's convention), ``"percent"`` or ``"absolute"`` (same
        units as the value). Converted to relative fractions.
    pairs
        Value column -> uncertainty column, added to the pairs the names give. With ``sigmas``
        columns of the same name pair; in a single table ``x`` pairs with ``x_unc``,
        ``x_sigma``, ``x_err``, ``x_std``, ``unc_x``… when ``x`` exists. None: no uncertainties.
    bins
        Optional table describing each response, with a ``column`` column naming it, an
        optional ``tally`` column and one column per bin coordinate (``r``, ``theta_deg``,
        ``energy_low``/``energy_high``, ``energy_total``…). Without it the tally is the
        leading number of the column name and the coordinates come from name tokens such as
        ``r236.25``, ``th-37.5``, ``e0.1`` or ``etot``.
    """
    values_df = _read(values)
    sigmas_df = _read(sigmas) if sigmas is not None else None

    index_name = _resolve_index(values_df, index)
    if index_name is not None:
        values_df = _set_index(values_df, index_name, "values")
        if sigmas_df is not None:
            if index_name not in sigmas_df.columns:
                raise ValueError(f"The uncertainties table has no '{index_name}' column to align samples on.")
            sigmas_df = _set_index(sigmas_df, index_name, "uncertainties")
    elif sigmas_df is not None and len(sigmas_df) != len(values_df):
        raise ValueError(
            f"The values table has {len(values_df)} rows and the uncertainties table {len(sigmas_df)}; "
            "without a sample index they cannot be aligned."
        )

    values_num, non_numeric = _numeric(values_df)
    only_values: List[str] = []
    only_sigmas: List[str] = []
    unused: List[str] = []

    if sigmas_df is not None:
        sigmas_num, sigma_non_numeric = _numeric(sigmas_df)
        non_numeric += [c for c in sigma_non_numeric if c not in non_numeric]
        if index_name is not None:
            only_values = [str(i) for i in values_num.index.difference(sigmas_num.index)]
            only_sigmas = [str(i) for i in sigmas_num.index.difference(values_num.index)]
            common = values_num.index.intersection(sigmas_num.index, sort=False)
            values_num = values_num.loc[common]
            sigmas_num = sigmas_num.loc[common]
        else:
            sigmas_num.index = values_num.index
        value_names = list(values_num.columns)
        pair_map = {name: name for name in value_names if name in sigmas_num.columns}
        if isinstance(pairs, Mapping):
            missing = [v for v in pairs if v not in values_num.columns]
            missing += [s for s in pairs.values() if s not in sigmas_num.columns]
            if missing:
                raise ValueError(f"Columns named in pairs are not numeric columns of the tables: {_preview(missing)}")
            pair_map.update(pairs)
        used = set(pair_map.values())
        unused = [c for c in sigmas_num.columns if c not in values_num.columns and c not in used]
        sigma_source = sigmas_num
    else:
        pair_map = {} if pairs is None else dict(suggest_pairs(values_num.columns))
        if isinstance(pairs, Mapping):
            claimed = set(pairs.values())
            pair_map = {v: s for v, s in pair_map.items() if v not in claimed and s not in claimed}
            pair_map.update(pairs)
        missing = [c for c in [*pair_map, *pair_map.values()] if c not in values_num.columns]
        if missing:
            raise ValueError(f"Columns named in pairs are not numeric columns of the table: {_preview(missing)}")
        sigma_source = values_num
        value_names = [c for c in values_num.columns if c not in set(pair_map.values())]

    unpaired = [name for name in value_names if name not in pair_map]
    values_out = values_num[value_names]

    sigmas_out = None
    sigma_median = None
    if pair_map:
        paired_sigmas = np.full(values_out.shape, np.nan)
        kept = [name for name in value_names if name in pair_map]
        targets = pd.Index(value_names).get_indexer(kept)
        paired_sigmas[:, targets] = sigma_source[[pair_map[name] for name in kept]].to_numpy(dtype=float)
        sigmas_out = pd.DataFrame(paired_sigmas, index=values_out.index, columns=value_names)
        sigmas_out = _to_relative(sigmas_out, values_out, sigma_unit)
        paired = sigmas_out[kept].to_numpy(dtype=float)
        if np.isfinite(paired).any():
            sigma_median = float(np.nanmedian(paired))

    bad = ~np.isfinite(values_out.to_numpy(dtype=float))
    if sigmas_out is not None:
        has_sigma = np.array([name in pair_map for name in value_names])
        bad |= ~np.isfinite(sigmas_out.to_numpy(dtype=float)) & has_sigma
    empty_cells = {name: int(n) for name, n in zip(value_names, bad.sum(axis=0)) if n}

    bins_df = _read(bins) if bins is not None else None
    columns, bins_missing = _describe(value_names, pair_map, bins_df)

    report = TMCReport(
        n_samples=len(values_out),
        index=index_name,
        sigma_unit=sigma_unit,
        samples_only_in_values=only_values,
        samples_only_in_sigmas=only_sigmas,
        unpaired_values=unpaired if (pair_map or sigmas_df is not None) else [],
        unused_sigmas=unused,
        non_numeric=[c for c in non_numeric if c != index_name],
        empty_cells=empty_cells,
        bins_missing=bins_missing,
        sigma_median=sigma_median,
    )
    return TMCTable(values=values_out, sigmas=sigmas_out, columns=columns, report=report)


def suggest_pairs(columns: Sequence[str]) -> List[Tuple[str, str]]:
    """``(value, uncertainty)`` pairs among the columns of one table, by name.

    A column pairs with another only when stripping an uncertainty word from its name
    (``_unc``, ``_sigma``, ``_err``, ``_std``, ``unc_``…) gives that other column's exact name,
    so a value called ``Flux_Uncollided`` or ``sigma_total`` is never taken for an uncertainty.
    """
    names = [str(c) for c in columns]
    present = set(names)
    taken: set = set()
    out: List[Tuple[str, str]] = []
    for name in names:
        match = _SIGMA_SUFFIX.match(name) or _SIGMA_PREFIX.match(name)
        if match is None:
            continue
        base = match.group("base")
        if base in present and base != name and base not in taken and name not in taken:
            out.append((base, name))
            taken.update((base, name))
    return out


def _read(source: TableSource) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    from kika._text import read_text, sniff_csv

    text = source.getvalue() if isinstance(source, io.StringIO) else read_text(source)
    sniffed = sniff_csv(text)
    if sniffed is None:
        raise ValueError("Not a delimited table (',', ';' or tab with one header row).")
    delimiter, comments = sniffed
    return pd.read_csv(
        io.StringIO(text), sep=delimiter, skiprows=comments, decimal="," if delimiter == ";" else ".",
    ).rename(columns=lambda c: str(c).strip())


def _resolve_index(df: pd.DataFrame, index: Optional[str]) -> Optional[str]:
    if index is None:
        return None
    if index != "auto":
        if index not in df.columns:
            raise ValueError(f"No column '{index}' in the values table.")
        return index
    for name in df.columns:
        if _INDEX_NAMES.match(str(name).strip()):
            return name
    first = df.columns[0]
    column = pd.to_numeric(df[first], errors="coerce")
    if column.notna().all() and (column == column.round()).all() and column.is_unique:
        return first
    return None


def _set_index(df: pd.DataFrame, name: str, what: str) -> pd.DataFrame:
    ids = df[name].astype(str).str.strip()
    duplicated = ids[ids.duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f"The {what} table repeats sample ids in '{name}': {_preview(duplicated)}.")
    return df.drop(columns=[name]).set_index(pd.Index(ids, name=name))


def _numeric(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    # Columns already read as numbers, usually all of them, need no conversion one by one.
    text = [c for c, dtype in df.dtypes.items() if not pd.api.types.is_numeric_dtype(dtype)]
    converted = df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in text}) if text else df
    filled = converted.notna().any()
    non_numeric = [c for c in text if not filled[c] and df[c].notna().any()]
    return converted[[c for c in df.columns if filled[c]]].astype(float), non_numeric


def _to_relative(sigmas: pd.DataFrame, values: pd.DataFrame, unit: SigmaUnit) -> pd.DataFrame:
    if unit == "relative":
        return sigmas
    if unit == "percent":
        return sigmas / 100.0
    if unit == "absolute":
        with np.errstate(divide="ignore", invalid="ignore"):
            return sigmas / values.abs().replace(0.0, np.nan)
    raise ValueError(f"Unknown sigma unit '{unit}': use 'relative', 'percent' or 'absolute'.")


def _describe(
    names: List[str], pair_map: Mapping[str, str], bins: Optional[pd.DataFrame],
) -> Tuple[List[TMCColumn], List[str]]:
    rows: Dict[str, Dict] = {}
    if bins is not None:
        if "column" not in bins.columns:
            raise ValueError("The bins table needs a 'column' column naming each response.")
        for record in bins.to_dict("records"):
            rows[str(record["column"]).strip()] = record
    missing = [n for n in names if bins is not None and n not in rows]
    out = []
    for name in names:
        record = rows.get(name)
        if record is not None:
            tally = record.get("tally")
            tally = _tally_of(name) if tally is None or (isinstance(tally, float) and np.isnan(tally)) else str(tally)
            coords = _coords_from_bins(record)
        else:
            tally = _tally_of(name)
            coords = _coords_from_name(name)
        out.append(TMCColumn(name=name, sigma=pair_map.get(name), tally=tally, coords=coords))
    return out, missing


def _tally_of(name: str) -> str:
    match = _TALLY_NUMBER.match(name)
    return match.group(1) if match else name


def _coords_from_name(name: str) -> Dict[str, Union[float, str]]:
    coords: Dict[str, Union[float, str]] = {}
    tokens = name.split("_")
    for token in tokens[1:] if _TALLY_NUMBER.match(name) else tokens:
        match = _NAME_COORD.match(token)
        if match:
            axis, value = match.groups()
            coords[axis] = TOTAL if value == "tot" else float(value)
    return coords


def _coords_from_bins(record: Mapping) -> Dict[str, Union[float, str]]:
    skip = {"column", "tally"}
    families: Dict[str, Dict[str, object]] = {}
    plain: Dict[str, object] = {}
    totals: Dict[str, bool] = {}
    for key, value in record.items():
        if key in skip:
            continue
        ranged = _RANGE_COLUMN.match(key)
        total = _TOTAL_COLUMN.match(key)
        if ranged:
            family = ranged.group("family") + (ranged.group("unit") or "")
            families.setdefault(family, {})[ranged.group("edge")] = value
        elif total and isinstance(value, (bool, np.bool_)):
            totals[total.group("family")] = bool(value)
        else:
            plain[key] = value
    coords: Dict[str, Union[float, str]] = {}
    for key, value in plain.items():
        coords[key] = _coordinate(value)
    for family, edges in families.items():
        if family in coords:
            continue
        high = _coordinate(edges.get("high"))
        coords[family] = high if high is not None else _coordinate(edges.get("low"))
    for family, is_total in totals.items():
        if is_total:
            coords[family] = TOTAL
    return {k: v for k, v in coords.items() if v is not None}


def _coordinate(value) -> Union[float, str, None]:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return None if np.isnan(value) else float(value)
    text = str(value).strip()
    return text or None


def _count(items, singular: str, plural: str) -> str:
    return f"{len(items)} {singular if len(items) == 1 else plural}"


def _verb(items, singular: str, plural: str) -> str:
    return singular if len(items) == 1 else plural


def _preview(items: Sequence, n: int = 3) -> str:
    shown = ", ".join(str(i) for i in list(items)[:n])
    return shown + (f" and {len(items) - n} more" if len(items) > n else "")
