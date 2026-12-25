"""Rebuild the sync manifest, checksums and archive (F01 rule + F02 additions)."""
import hashlib, json, zipfile
from pathlib import Path
ROOT = Path('.')
old = json.load(open('research/finalization/F01_AUDIT/SYNC_MANIFEST.json'))
paths = set(f['source'].split('DOA-OPT/', 1)[1] for f in old['files'])
for d in ['scripts/collab', 'research/finalization', 'tests_final']:
    paths |= {str(p) for p in Path(d).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
paths |= {'research/collaboration/RESEARCH_LOG.md', 'research/collaboration/CONSOLIDATED_E01_E05.md'}
paths = sorted(p for p in paths if Path(p).exists() and not p.endswith(('SYNC_MANIFEST.json', 'CHECKSUMS.sha256')))
cat = lambda p: 'result' if p.startswith('results/') else ('code' if p.endswith('.py') or p.startswith('tests_final') else 'documentation')
files = []
for p in paths:
    b = Path(p).read_bytes()
    files.append({'source': f'cloud:/home/claude/DOA-OPT/{p}', 'destination': f'~/Projects/DOA-OPT/{p}', 'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b), 'category': cat(p)})
man = {k: old[k] for k in old if k != 'files'}
man.update(created='2026-12-06 (rebuilt after F02)', n_files=len(files), total_bytes=sum(f['bytes'] for f in files), files=files)
out = Path('research/finalization/F01_AUDIT')
(out / 'SYNC_MANIFEST.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
(out / 'CHECKSUMS.sha256').write_text('# SHA-256 of every file in DOA_OPT_F02_SYNC.zip (paths relative to repo root)\n' + ''.join(f"{f['sha256']}  {f['destination'][len('~/Projects/DOA-OPT/'):]}\n" for f in files))
with zipfile.ZipFile('/home/claude/DOA_OPT_F02_SYNC.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in paths + [str(out / 'SYNC_MANIFEST.json'), str(out / 'CHECKSUMS.sha256')]:
        z.write(p, p)
print(len(files), man['total_bytes'])
