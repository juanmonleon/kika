"""The folders a server may read, the files parsed from them, and the EXFOR database."""
from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

__all__ = ["Workspace", "PathNotAllowed"]

#: Parsed files kept in memory. A full evaluation takes seconds to read, and an assistant
#: asks several questions about the same few files.
_KEPT_FILES = 6


class PathNotAllowed(ValueError):
    """The path is outside every folder the server was given."""


class Workspace:
    """What one server can reach: some folders, and optionally an EXFOR database.

    Parameters
    ----------
    folders : iterable of str or Path
        The folders whose files may be read, subfolders included.
    exfor_db : str or Path, optional
        The X4Pro SQLite database. None takes kika's configuration or the
        ``KIKA_X4PRO_DB_PATH`` environment variable; without either, the EXFOR tools say so.

    Raises
    ------
    ValueError
        If no folder is given.
    NotADirectoryError
        If one of them is not an existing folder.
    """

    def __init__(self, folders: Iterable[str | Path], exfor_db: str | Path | None = None):
        self.folders: list[Path] = []
        for folder in folders:
            path = Path(folder).expanduser().resolve()
            if not path.is_dir():
                raise NotADirectoryError(f"not a folder: {folder}")
            if path not in self.folders:
                self.folders.append(path)
        if not self.folders:
            raise ValueError("give at least one folder of nuclear data files to serve")
        self._exfor_path = None if exfor_db is None else Path(exfor_db).expanduser()
        self._exfor = None
        self._parsed: OrderedDict[tuple, Any] = OrderedDict()

    def resolve(self, path: str | Path) -> Path:
        """The real path of *path*, which must exist inside one of the folders.

        A relative path is looked up in each folder in turn. Links are followed before the
        test, so a link that leaves the folders is refused.

        Raises
        ------
        PathNotAllowed
            If the path is outside every folder.
        FileNotFoundError
            If it is inside one and does not exist, or a relative path is in none of them.
        """
        given = Path(path).expanduser()
        candidates = [given] if given.is_absolute() else [folder / given for folder in self.folders]
        allowed = [p for p in (c.resolve() for c in candidates)
                   if any(p.is_relative_to(folder) for folder in self.folders)]
        if not allowed:
            raise PathNotAllowed(f"{path} is outside the folders this server may read: "
                                 f"{', '.join(map(str, self.folders))}")
        for candidate in allowed:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"no such file: {path}")

    def parsed(self, path: str | Path) -> Any:
        """The file at *path*, read by kika, from memory when it has not changed since."""
        from kika.plotting.quantities import _open

        real = self.resolve(path)
        stat = os.stat(real)
        key = (real, stat.st_mtime_ns, stat.st_size)
        if key in self._parsed:
            self._parsed.move_to_end(key)
            return self._parsed[key]
        source = self._parsed[key] = _open(real)
        while len(self._parsed) > _KEPT_FILES:
            self._parsed.popitem(last=False)
        return source

    def exfor(self):
        """The EXFOR database, with its catalogue kept between calls.

        Raises
        ------
        FileNotFoundError
            If no database was given, or it does not exist.
        """
        from kika.exfor import X4ProDatabase

        if self._exfor is None:
            db = X4ProDatabase(None if self._exfor_path is None else str(self._exfor_path))
            if db.db_path is None:
                raise FileNotFoundError(
                    "this server has no EXFOR database. Start it with --exfor PATH, the X4Pro "
                    "SQLite file, or set KIKA_X4PRO_DB_PATH.")
            if not Path(db.db_path).is_file():
                raise FileNotFoundError(f"no EXFOR database at {db.db_path}")
            self._exfor = db
        # A sqlite3 connection belongs to the thread that opened it, and each tool call may
        # run in another one. The catalogue is not a connection, and stays.
        self._exfor.close()
        return self._exfor
