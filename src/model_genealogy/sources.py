"""Acceso por rangos de bytes a ficheros de un repo del Hub o de un directorio local."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi, get_token, hf_hub_url


class Source:
    """Interfaz mínima: listar ficheros y leer un rango de bytes."""

    ident: str
    bytes_read: int = 0

    def files(self) -> dict[str, int]:
        raise NotImplementedError

    def read(self, filename: str, start: int, length: int) -> bytes:
        raise NotImplementedError


class LocalSource(Source):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.ident = f"local:{self.root.name}"
        self.revision = "local"
        self.created_at = None
        self.bytes_read = 0

    def files(self) -> dict[str, int]:
        return {p.name: p.stat().st_size for p in sorted(self.root.iterdir()) if p.is_file()}

    def read(self, filename: str, start: int, length: int) -> bytes:
        with open(self.root / filename, "rb") as fh:
            fh.seek(start)
            data = fh.read(length)
        self.bytes_read += len(data)
        return data


class HubSource(Source):
    """Lee rangos por HTTP (cabecera Range) sin descargar el fichero completo."""

    def __init__(self, repo: str, revision: str | None = None):
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        self.repo = repo
        self.revision = info.sha
        self.created_at = str(info.created_at) if info.created_at else None
        self.ident = repo
        self._files = {s.rfilename: s.size for s in info.siblings}
        self._lfs = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
        headers = {"user-agent": "model-genealogy"}
        if token := get_token():
            headers["authorization"] = f"Bearer {token}"
        self._client = httpx.Client(follow_redirects=True, timeout=60, headers=headers)
        self._lock = threading.Lock()
        self.bytes_read = 0

    def files(self) -> dict[str, int]:
        return dict(self._files)

    def lfs_sha256(self, filename: str) -> str | None:
        return self._lfs.get(filename)

    def read(self, filename: str, start: int, length: int) -> bytes:
        url = hf_hub_url(self.repo, filename, revision=self.revision)
        rng = {"Range": f"bytes={start}-{start + length - 1}"}
        last: Exception | None = None
        for attempt in range(5):
            try:
                r = self._client.get(url, headers=rng)
                if r.status_code == 206 and len(r.content) == min(length, self._files[filename] - start):
                    with self._lock:
                        self.bytes_read += len(r.content)
                    return r.content
                last = RuntimeError(f"HTTP {r.status_code} ({len(r.content)} bytes) en {filename}")
            except httpx.HTTPError as exc:  # red inestable: reintentar
                last = exc
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"No se pudo leer {self.repo}/{filename}: {last}")
