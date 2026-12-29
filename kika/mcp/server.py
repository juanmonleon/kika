"""The MCP server: the names, descriptions and schemas an assistant sees over :mod:`kika.mcp.tools`.

The descriptions are written for the assistant, which chooses a tool and fills its arguments
from them alone.
"""
from __future__ import annotations

import functools
import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from . import tools
from .workspace import Workspace

__all__ = ["build_server"]

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
kika reads evaluated nuclear data (ENDF-6, ACE, GNDS) and EXFOR measurements on this computer.
Files are read, never changed.

- Energies are always in eV, in and out. Reactions are ENDF MT numbers: 1 total, 2 elastic,
  4 inelastic, 16 (n,2n), 18 fission, 102 capture.
- Start with list_evaluations to find files and describe_file to see what one holds. Do not guess
  paths or MT numbers.
- Every curve says its `state`. `reconstructed` is at 0 K, computed from the resonance parameters;
  `heated` is Doppler broadened; `background` is not the cross section in the resonance range.
  Pass on the `notes` of a result to the user when they bear on the answer.
- Through resonances, compare libraries with group averages (group_edges), not at single energies.
- The first question about a file with resonances reconstructs its cross sections. That takes
  seconds for most nuclides and minutes for heavy ones; it is kept for later questions.
- Quote numbers from the results, with their unit and their source, never from memory.
"""


class CurveInput(BaseModel):
    """A reaction of a file, or an EXFOR dataset. Give `file` and `mt`, or `exfor`."""

    model_config = ConfigDict(extra="forbid")

    file: Annotated[str | None, Field(description="Path of an ENDF, ACE or GNDS file, as list_evaluations gives it")] = None
    mt: Annotated[int | None, Field(description="ENDF MT number of the reaction. Required with file")] = None
    exfor: Annotated[str | None, Field(description="EXFOR dataset number, as search_exfor gives it")] = None
    label: Annotated[str | None, Field(description="Legend text. By default the library, nuclide and reaction")] = None

    def to_curve(self) -> tools.Curve:
        return tools.Curve(**self.model_dump())


Quantity = Annotated[
    Literal["cross_section", "relative_uncertainty", "legendre_coefficient", "angular_distribution",
            "differential_cross_section"],
    Field(description="cross_section in b; relative_uncertainty in %, from the file's covariances (of the "
                      "cross section, of nu-bar for MT 452/455/456, or of a Legendre coefficient if order is "
                      "given); legendre_coefficient a_L(E); angular_distribution f(mu); "
                      "differential_cross_section in b/sr")]
Energy = Annotated[float | None, Field(description="Incident energy in eV. Required by the two angular quantities")]
Order = Annotated[int | None, Field(ge=0, description="Legendre order L (default 1 for legendre_coefficient)")]
Reconstruct = Annotated[bool, Field(description="Compute the cross section from the resonance parameters when "
                                                "the file has them. false gives MF3 as written, which in the "
                                                "resonance range is only a background")]


def build_server(folders, exfor_db: str | Path | None = None) -> MCPServer:
    """The server, ready for ``run("stdio")``.

    Parameters
    ----------
    folders : iterable of str or Path
        The folders whose files may be read.
    exfor_db : str or Path, optional
        The X4Pro SQLite database; None takes ``KIKA_X4PRO_DB_PATH``.

    Returns
    -------
    mcp.server.mcpserver.MCPServer

    Raises
    ------
    ValueError, NotADirectoryError
        As :class:`~kika.mcp.Workspace`.
    """
    from kika import __version__

    ws = Workspace(folders, exfor_db)
    server = MCPServer("kika", title="KIKA nuclear data", version=__version__, instructions=INSTRUCTIONS,
                       website_url="https://kika-app.com", log_level="WARNING")
    # Tool calls run in worker threads. Matplotlib's pyplot and the parsed files are shared, so
    # one call works at a time.
    lock = threading.Lock()

    def tool(title: str) -> Callable:
        def register(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def call(*args, **kwargs):
                with lock:
                    try:
                        return fn(*args, **kwargs)
                    except Exception as error:
                        # The assistant needs the reason to correct its call. The files are the
                        # user's own and the server is local, so nothing in it has to be hidden.
                        logger.info("%s failed", fn.__name__, exc_info=True)
                        raise ToolError(_message(error)) from error
            server.tool(title=title, structured_output=False,
                        annotations=ToolAnnotations(title=title, read_only_hint=True, destructive_hint=False,
                                                    idempotent_hint=True, open_world_hint=False))(call)
            return fn
        return register

    @tool("List evaluations")
    def list_evaluations(
        folder: Annotated[str | None, Field(description="A folder to look in, with its subfolders. By default every folder served")] = None,
        nuclide: Annotated[str | None, Field(description="Only this nuclide: Fe56, Fe-56, Am242m1 or 26056")] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Files to list at most")] = 50,
    ) -> str:
        """List the ENDF and ACE files available, with nuclide, format and temperature.

        Reads only file headers, so it is fast on whole libraries. GNDS files are not listed but
        can be opened by path with the other tools."""
        return _json(tools.list_evaluations(ws, folder, nuclide, limit))

    @tool("Describe a file")
    def describe_file(
        file: Annotated[str, Field(description="Path of the file")],
    ) -> str:
        """Say what a nuclear data file is and which reactions it holds.

        For ENDF, the reactions are listed by file: MF3 cross sections, MF4 angular
        distributions, MF33 cross-section covariances, MF34 angular covariances."""
        return _json(tools.describe_file(ws, file))

    @tool("Get or compare values")
    def get_values(
        curves: Annotated[list[CurveInput], Field(min_length=1, max_length=tools.MAX_CURVES,
                                                  description="The curves; the first is the reference of the differences")],
        quantity: Quantity = "cross_section",
        points: Annotated[list[float] | None, Field(max_length=tools.MAX_VALUES, description="Energies in eV, or cosines for the angular quantities")] = None,
        group_edges: Annotated[list[float] | None, Field(max_length=tools.MAX_VALUES, description="Group boundaries in eV, increasing: gives the average cross section in each group. Use it to compare through resonances")] = None,
        energy: Energy = None,
        order: Order = None,
        reconstruct: Reconstruct = True,
    ) -> str:
        """Get numbers of one curve, or compare several on the same energies.

        With several curves, each one after the first has its percent difference from the first.
        Give points or group_edges; relative_uncertainty alone may omit both, and then returns
        the file's own energy groups. EXFOR datasets are not interpolated: use get_exfor."""
        return _json(tools.get_values(ws, [c.to_curve() for c in curves], quantity, points, group_edges,
                                      energy, order, reconstruct))

    @tool("Plot curves")
    def plot(
        curves: Annotated[list[CurveInput], Field(min_length=1, max_length=tools.MAX_CURVES,
                                                  description="Files and EXFOR datasets to draw together")],
        quantity: Quantity = "cross_section",
        energy: Energy = None,
        order: Order = None,
        reconstruct: Reconstruct = True,
        uncertainty: Annotated[bool, Field(description="Draw the one-sigma band from the file's covariances (cross_section and legendre_coefficient of ENDF files). EXFOR points always have their error bars")] = False,
        difference: Annotated[bool, Field(description="Add a panel with the relative difference from the first curve")] = False,
        x_range: Annotated[list[float] | None, Field(min_length=2, max_length=2, description="Limits of the x axis: eV, or cosine")] = None,
        y_range: Annotated[list[float] | None, Field(min_length=2, max_length=2, description="Limits of the y axis")] = None,
        log_x: Annotated[bool | None, Field(description="Logarithmic x axis. Default: yes for energies")] = None,
        log_y: Annotated[bool | None, Field(description="Logarithmic y axis. Default: yes for cross_section")] = None,
        title: Annotated[str | None, Field(description="Title of the figure")] = None,
    ) -> list:
        """Draw curves from evaluations and EXFOR measurements in one figure, returned as a PNG.

        All the curves are of the same quantity. EXFOR datasets can be drawn as cross_section or
        as differential_cross_section, if that is what they measured."""
        png, summary = tools.plot(ws, [c.to_curve() for c in curves], quantity, energy, order, reconstruct,
                                  uncertainty, difference, x_range, y_range, log_x, log_y, title)
        return [Image(data=png, format="png"), _json(summary)]

    @tool("Search EXFOR")
    def search_exfor(
        target: Annotated[str, Field(description="Fe-56, Fe56 or 26056; Fe-0 for natural iron; Fe for every iron target")],
        mt: Annotated[int | None, Field(description="Only this ENDF MT number")] = None,
        quantity: Annotated[str | None, Field(description="EXFOR quantity code: SIG cross section, DA angular distribution, TRN transmission, RI resonance integral...")] = None,
        projectile: Annotated[str, Field(description="Incident particle in EXFOR's code: n, p, d, a, g...")] = "n",
        author: Annotated[str | None, Field(description="Part of the first author's name")] = None,
        year_min: Annotated[int | None, Field(description="Published in this year or later")] = None,
        year_max: Annotated[int | None, Field(description="Published in this year or earlier")] = None,
        energy_min: Annotated[float | None, Field(description="Measured above this energy, in eV")] = None,
        energy_max: Annotated[float | None, Field(description="Measured below this energy, in eV")] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Datasets to list at most")] = 30,
    ) -> str:
        """Find measurements in the local EXFOR database, one row per dataset."""
        return _json(tools.search_exfor(ws, target, mt, quantity, projectile, author, year_min, year_max,
                                        energy_min, energy_max, limit))

    @tool("Get an EXFOR dataset")
    def get_exfor(
        dataset: Annotated[str, Field(description="Dataset number, as search_exfor gives it")],
        max_rows: Annotated[int, Field(ge=1, le=tools.MAX_VALUES, description="Points to return at most")] = 200,
    ) -> str:
        """Get the measured points of an EXFOR dataset, with their errors and units."""
        return _json(tools.get_exfor(ws, dataset, max_rows))

    @tool("Check an evaluation")
    def check_evaluation(
        file: Annotated[str, Field(description="Path of an ENDF or GNDS file")],
        what: Annotated[Literal["all", "data", "covariances"], Field(description="Which checks to run")] = "all",
        level: Annotated[Literal["note", "warn", "defect"], Field(description="Lowest level of the findings listed; every level is counted")] = "warn",
    ) -> str:
        """Check an evaluation against the ENDF-6 format, mathematics and physics.

        A defect means that using the section gives a wrong result; a warn is probably a fault; a
        note is worth knowing and not a fault."""
        return _json(tools.check_evaluation(ws, file, what, level))

    return server


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _message(error: Exception) -> str:
    """The text of an error, without the quotes ``str(KeyError)`` adds."""
    text = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
    return text or type(error).__name__
