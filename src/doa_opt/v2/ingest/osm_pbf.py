"""Extract Antalya walk network, POIs and land use from a Geofabrik Turkey PBF (one streaming pass).

Bulk OSM data is taken from the Geofabrik extract instead of hammering the public Overpass API,
in line with OSM API usage policies. Output goes to data/raw/osm/derived/ (still unclipped; clipping
to the province polygon happens in processing).
"""
from __future__ import annotations

import json
import time

import osmium
import pandas as pd
from shapely import wkb as swkb

from ..paths import ANTALYA_BBOX, RAW

# ---- walkability filter (similar in spirit to OSMnx 'walk', documented in V2_DATA_INVENTORY) ----
WALK_EXCLUDE_HIGHWAY = {'motorway', 'motorway_link', 'construction', 'proposed', 'raceway', 'bus_guideway',
                        'abandoned', 'platform', 'planned', 'razed', 'escape', 'bridleway', 'corridor', 'elevator',
                        'busway', 'via_ferrata'}
NO_VALUES = {'no', 'private'}

POI_RULES = [
    # (key, values, category)
    ('shop', {'supermarket'}, 'supermarket'),
    ('shop', {'convenience', 'general', 'kiosk'}, 'grocery'),
    ('shop', {'greengrocer', 'butcher', 'deli', 'beverages'}, 'food_shop'),
    ('shop', {'mall', 'department_store'}, 'shopping_centre'),
    ('amenity', {'marketplace'}, 'marketplace'),
    ('amenity', {'bus_station'}, 'bus_station'),
    ('highway', {'bus_stop'}, 'pt_stop'),
    ('public_transport', {'platform', 'stop_position', 'station'}, 'pt_stop'),
    ('railway', {'tram_stop', 'station', 'halt'}, 'rail_tram_stop'),
    ('aeroway', {'terminal'}, 'transit_hub'),
    ('amenity', {'ferry_terminal'}, 'transit_hub'),
    ('tourism', {'hotel', 'motel', 'hostel', 'guest_house', 'apartment', 'chalet', 'camp_site'}, 'accommodation'),
    ('leisure', {'resort'}, 'accommodation'),
    ('amenity', {'townhall', 'university', 'college', 'hospital', 'library', 'community_centre', 'courthouse'}, 'public_facility'),
    ('amenity', {'fuel'}, 'fuel_station'),
]


def classify(tags):
    cats = []
    for k, vals, cat in POI_RULES:
        v = tags.get(k)
        if v in vals:
            cats.append(cat)
    # existing return infrastructure as mapped in OSM (secondary source; never treated as official)
    vend = tags.get('vending', '')
    if tags.get('amenity') == 'vending_machine' and any(x in vend for x in ('bottle_return', 'bottle_deposit', 'recycling')):
        cats.append('osm_return_machine')
    if tags.get('amenity') == 'recycling' and any(tags.get(f'recycling:{m}') == 'yes' for m in ('cans', 'plastic_bottles', 'glass_bottles', 'pet')) \
            and any(w in json.dumps(tags, ensure_ascii=False).lower() for w in ('depozito', 'deposit', 'doa', 'iade')):
        cats.append('osm_return_machine')
    return cats


def in_bbox(lon, lat, b=ANTALYA_BBOX):
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


KEEP_TAGS = ('name', 'brand', 'operator', 'shop', 'amenity', 'tourism', 'leisure', 'highway', 'public_transport',
             'railway', 'rooms', 'beds', 'stars', 'opening_hours', 'addr:street', 'addr:housenumber', 'addr:city',
             'addr:district', 'vending', 'recycling_type', 'wheelchair', 'building', 'landuse', 'aeroway')


def extract(pbf, out_dir=None):
    out_dir = out_dir or (RAW / 'osm' / 'derived')
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    walk, pois, landuse = [], [], []
    fab = osmium.geom.WKBFactory()
    fp = (osmium.FileProcessor(str(pbf))
          .with_locations()
          .with_areas()
          .with_filter(osmium.filter.EmptyTagFilter()))
    n = 0
    for o in fp:
        n += 1
        if o.is_node():
            loc = o.location
            if not loc.valid() or not in_bbox(loc.lon, loc.lat):
                continue
            tags = dict(o.tags)
            cats = classify(tags)
            if cats:
                pois.append(dict(osm_type='node', osm_id=o.id, lon=loc.lon, lat=loc.lat, categories=';'.join(cats),
                                 tags=json.dumps({k: tags[k] for k in KEEP_TAGS if k in tags}, ensure_ascii=False)))
        elif o.is_way():
            hw = o.tags.get('highway')
            if hw is None or hw in WALK_EXCLUDE_HIGHWAY:
                continue
            nodes = o.nodes
            if len(nodes) < 2:
                continue
            try:
                l0 = nodes[0].location
                l1 = nodes[len(nodes) // 2].location
            except Exception:
                continue
            if not (in_bbox(l0.lon, l0.lat) or in_bbox(l1.lon, l1.lat)):
                continue
            foot = o.tags.get('foot')
            access = o.tags.get('access')
            if foot in NO_VALUES or (access in NO_VALUES and foot not in ('yes', 'designated', 'permissive')):
                continue
            if o.tags.get('area') == 'yes' and hw != 'pedestrian':
                continue
            ids, lons, lats = [], [], []
            ok = True
            for nd in nodes:
                if not nd.location.valid():
                    ok = False
                    break
                ids.append(nd.ref)
                lons.append(nd.location.lon)
                lats.append(nd.location.lat)
            if ok:
                walk.append(dict(way_id=o.id, highway=hw, foot=foot, access=access, sidewalk=o.tags.get('sidewalk'),
                                 node_ids=ids, lons=lons, lats=lats))
        elif o.is_area():
            tags = dict(o.tags)
            lu = tags.get('landuse')
            cats = classify(tags)
            if lu not in ('residential', 'commercial', 'retail') and not cats:
                continue
            try:
                g = swkb.loads(fab.create_multipolygon(o), hex=True)
            except Exception:
                continue
            c = g.centroid
            if not in_bbox(c.x, c.y):
                continue
            src_type = 'way' if o.from_way() else 'relation'
            if lu in ('residential', 'commercial', 'retail'):
                landuse.append(dict(osm_type=src_type, osm_id=o.orig_id(), landuse=lu, wkb=g.wkb))
            if cats:
                pp = g.representative_point()
                pois.append(dict(osm_type=src_type, osm_id=o.orig_id(), lon=pp.x, lat=pp.y, categories=';'.join(cats),
                                 tags=json.dumps({k: tags[k] for k in KEEP_TAGS if k in tags}, ensure_ascii=False)))
    pd.DataFrame(walk).to_parquet(out_dir / 'antalya_walk_ways.parquet')
    pd.DataFrame(pois).to_parquet(out_dir / 'antalya_pois_raw.parquet')
    pd.DataFrame(landuse).to_parquet(out_dir / 'antalya_landuse_raw.parquet')
    return dict(objects_scanned=n, walk_ways=len(walk), pois=len(pois), landuse=len(landuse), seconds=round(time.time() - t0, 1))
