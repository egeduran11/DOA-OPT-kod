"""Machine-readable dataset manifest (data/metadata/manifest.json).

Every entry records source, publisher, retrieval date, observation period, coverage, licence,
SHA-256, transformation history, limitations, record count, missing fields and a data class:
observed | externally_estimated | derived | projected | assumed | missing.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from .paths import MANIFEST, ROOT

CLASSES = {'observed', 'externally_estimated', 'derived', 'projected', 'assumed', 'missing'}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding='utf-8'))
    return {'description': 'DOA-OPT V2 dataset manifest', 'datasets': {}}


def register(key, *, name, data_class, files=(), url=None, publisher=None, observation_period=None,
             coverage='Antalya province (TR-07)', licence=None, transformations=(), limitations=(),
             record_count=None, missing_fields=(), status='available', notes=None, retrieved=None):
    if data_class not in CLASSES:
        raise ValueError(f'unknown data class {data_class}')
    m = load()
    fl = []
    for f in files:
        p = Path(f)
        if p.exists():
            fl.append(dict(path=str(p.resolve().relative_to(ROOT)), sha256=sha256(p), bytes=p.stat().st_size))
        else:
            fl.append(dict(path=str(p), sha256=None, bytes=None, note='file not present'))
    m['datasets'][key] = dict(
        name=name, data_class=data_class, status=status, url=url, publisher=publisher,
        retrieved=retrieved or dt.date.today().isoformat(), observation_period=observation_period,
        coverage=coverage, licence=licence, files=fl, transformations=list(transformations),
        limitations=list(limitations), record_count=record_count, missing_fields=list(missing_fields), notes=notes)
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    return m['datasets'][key]


def rehash(key, transformation=None):
    """Recompute SHA-256/size of a registered dataset's files after a later processing step rewrote them
    (e.g. a layer appended to a GeoPackage). Without this the manifest checksum silently goes stale."""
    m = load()
    d = m['datasets'][key]
    for f in d['files']:
        p = ROOT / f['path']
        if p.exists():
            f['sha256'], f['bytes'] = sha256(p), p.stat().st_size
    if transformation and transformation not in d['transformations']:
        d['transformations'].append(transformation)
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    return d
