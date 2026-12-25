"""Filesystem layout and coordinate reference systems for V2."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data'
RAW = DATA / 'raw'
PROCESSED = DATA / 'processed'
CACHE = DATA / 'cache'
EXTERNAL = DATA / 'external'
METADATA = DATA / 'metadata'
MANIFEST = METADATA / 'manifest.json'
RESULTS = ROOT / 'results' / 'v2'

# WGS84 for storage/visualisation; UTM zone 36N for metric distances and areas.
# Antalya spans ~29.2-32.6 E; zone 36N central meridian is 33 E. Point scale factor at 29.2 E is
# ~1.0006 (0.06 % length distortion) - documented in research/V2_DATA_INVENTORY.md.
CRS_GEO = 'EPSG:4326'
CRS_M = 'EPSG:32636'

ANTALYA_BBOX = (29.15, 35.95, 32.75, 37.65)   # lon_min, lat_min, lon_max, lat_max (search window only)
PROVINCE_OSM_ID = 223132
DISTRICT_OSM_IDS = [1443174, 1726977, 1726981, 1726993, 1726997, 1726998, 1727032, 1727186, 1727262,
                    1727263, 1727264, 1727265, 1727292, 1727384, 1727454, 1727470, 1727534, 1727535, 1727536]

for p in (RAW, PROCESSED, CACHE, EXTERNAL, METADATA):
    p.mkdir(parents=True, exist_ok=True)
