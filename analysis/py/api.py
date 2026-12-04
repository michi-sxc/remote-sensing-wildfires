"""For reproducibility, every data request is managed through this API caller.
For my own paper, I used offline data, but for ease of access the codebase was rewritten so it can be re-compiled easier.
The pipeline was modified so most data entry points point to this script (and also make it more modular). 
This doesn't read the rasters (still in each respective module), it only gets the raw bytes, JSON etc...
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "Remote-Sensing"}
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
MTBS = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_MTBS_01/MapServer/63/query"
FACTS = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_TimberHarvest_01/MapServer/8/query"
ROADS = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_RoadBasic_01/MapServer/0/query"
GBIF = "https://api.gbif.org/v1"
OPENTREE = "https://api.opentreeoflife.org/v3"


def fetch(url, data=None, tries=6, timeout=300, headers=None):
    """GET or POST a URL (has the same backoff as the previous script)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers or UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def json_get(url, params=None, tries=6, timeout=300):
    if params:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    return json.loads(fetch(url, tries=tries, timeout=timeout))


def catalog():
    """Planetary Computer STAC catalog is opened here so the other modules don't have to open it."""
    import pystac_client
    return pystac_client.Client.open(STAC)


def sign(href):
    """Small helper to sign a PC assset URL before rasterio."""
    import planetary_computer
    return planetary_computer.sign(href)


def landsat_items(cat, bbox, year):
    plat = ["landsat-5", "landsat-7"] if year <= 2012 else ["landsat-8", "landsat-9"]
    for k in range(5):
        try:
            its = list(cat.search(collections=["landsat-c2-l2"], bbox=bbox, datetime=f"{year}-06-01/{year}-09-30",
                                  query={"platform": {"in": plat}, "eo:cloud_cover": {"lt": 40}}, limit=200).items())
            break
        except Exception:
            if k == 4:
                raise
            time.sleep(20 * (k + 1))
    its.sort(key=lambda i: i.properties["eo:cloud_cover"])
    return its[:8]


def mtbs_features(where, fields="fire_id,fire_name,year,ig_date,acres,dnbr_offst,high_threshold,latitude,longitude",
                  batch=10, offset=0.0005):
    """Gives MTBS features that match ArcGIS "where" clause as pages object ids."""
    ids = json_get(MTBS, {"where": where, "returnIdsOnly": "true", "f": "json"}).get("objectIds", []) # JSON helper done with DeepSeek
    feats = []
    for k in range(0, len(ids), batch):
        q = {"objectIds": ",".join(map(str, ids[k:k + batch])), "outFields": fields,
             "outSR": 4326, "f": "geojson", "maxAllowableOffset": offset}
        feats += json.loads(fetch(MTBS, urllib.parse.urlencode(q).encode())).get("features", [])
    return feats


def gbif_search(params, tries=1):
    return json_get(GBIF + "/occurrence/search", params=params, tries=tries)


def gbif_match(name):
    q = {"name": name, "class": "Aves", "strict": "true"}
    r = json_get(GBIF + "/species/match", params=q, tries=1, timeout=30)
    return r.get("acceptedUsageKey") or r.get("usageKey"), r.get("matchType"), r.get("status"), r.get("species")


def opentree(path, body, timeout=300):
    """POST to Open Tree, errors from tree api come as json."""
    req = urllib.request.Request(OPENTREE + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"_error": e.code, "_body": e.read().decode()[:2000]}
