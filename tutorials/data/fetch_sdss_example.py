"""Fetch the public data of tutorial 06: one SDSS star-forming galaxy.

    python tutorials/data/fetch_sdss_example.py [--filters]

Writes, next to this file, sdss_example/:
    spec-0394-51913-0541.fits   the SDSS DR17 spectrum (plate 394, MJD 51913, fibre 541), from the
                                SDSS Science Archive Server
    phot.csv                    its SDSS ugriz cModel magnitudes and Galactic extinctions, from the
                                SDSS SkyServer, in the form markhor's photometry table takes
    source.json                 where each file came from and when

With --filters it also (re)writes filters/sdss_{u,g,r,i,z}.txt, the SDSS total responses from the SVO
Filter Profile Service. Those files are part of the repository; the option documents how they were
made. Nothing but the Python standard library is needed.
"""
import argparse
import csv
import datetime
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "sdss_example"
PLATE, MJD, FIBER = 394, 51913, 541
SPEC_URL = ("https://data.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/{p:04d}/"
            "spec-{p:04d}-{m}-{f:04d}.fits").format(p=PLATE, m=MJD, f=FIBER)
SKY_URL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
SVO_URL = "http://svo2.cab.inta-csic.es/theory/fps/getdata.php"
BANDS = "ugriz"
# SDSS magnitudes -> AB (the u and z zero points are off by these amounts; g, r, i are AB)
AB_OFFSET = {"u": -0.04, "g": 0.0, "r": 0.0, "i": 0.0, "z": 0.02}
AGENT = {"User-Agent": "python-urllib"}


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout).read()


def fetch_spectrum():
    path = OUT / "spec-{:04d}-{}-{:04d}.fits".format(PLATE, MJD, FIBER)
    path.write_bytes(get(SPEC_URL))
    return path


def fetch_photometry():
    cols = ", ".join("p.cModelMag_{b}, p.cModelMagErr_{b}, p.extinction_{b}".format(b=b) for b in BANDS)
    query = ("SELECT s.ra, s.dec, s.z, s.zErr, {} FROM SpecObj AS s JOIN PhotoObj AS p ON s.bestObjID = p.objID "
             "WHERE s.plate = {} AND s.mjd = {} AND s.fiberID = {}").format(cols, PLATE, MJD, FIBER)
    text = get(SKY_URL + "?" + urllib.parse.urlencode({"cmd": query, "format": "csv"})).decode()
    rows = list(csv.DictReader(io.StringIO("\n".join(l for l in text.splitlines() if not l.startswith("#")))))
    if len(rows) != 1:
        raise SystemExit("expected one object, got {}:\n{}".format(len(rows), text[:500]))
    r = rows[0]
    lines = ["# SDSS DR17 cModel magnitudes of plate {} MJD {} fibre {} (ra {}, dec {}, z {})".format(
                 PLATE, MJD, FIBER, r["ra"], r["dec"], r["z"]),
             "# mag_ab = SDSS magnitude + the AB offset (u -0.04, z +0.02); a_lambda = SDSS `extinction`",
             "band,mag_ab,mag_ab_err,a_lambda"]
    for b in BANDS:
        lines.append("{},{:.4f},{:.4f},{:.4f}".format(b, float(r["cModelMag_" + b]) + AB_OFFSET[b],
                                                      float(r["cModelMagErr_" + b]), float(r["extinction_" + b])))
    (OUT / "phot.csv").write_text("\n".join(lines) + "\n")
    return {"ra": float(r["ra"]), "dec": float(r["dec"]), "z": float(r["z"]), "z_err": float(r["zErr"]), "query": query}


def fetch_filters(today):
    filters = HERE.parent.parent / "filters"
    for b in BANDS:
        svo_id = "SLOAN/SDSS." + b
        text = get(SVO_URL + "?" + urllib.parse.urlencode({"format": "ascii", "id": svo_id})).decode()
        rows = [l.split() for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
        body = "\n".join("{:.6f} {:.6f}".format(float(w), float(t)) for w, t in rows)
        head = ("# {} full transmission (the survey's standard response) from the SVO Filter Profile Service "
                "(svo2.cab.inta-csic.es), fetched {}\n# wavelength [A]  throughput\n").format(svo_id, today)
        (filters / "sdss_{}.txt".format(b)).write_text(head + body + "\n")
        print("wrote filters/sdss_{}.txt ({} rows)".format(b, len(rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--filters", action="store_true", help="also rewrite filters/sdss_*.txt from the SVO")
    args = ap.parse_args()
    today = datetime.date.today().isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = fetch_spectrum()
    info = fetch_photometry()
    info.update({"plate": PLATE, "mjd": MJD, "fiber": FIBER, "spectrum_url": SPEC_URL, "photometry_url": SKY_URL,
                 "fetched": today})
    (OUT / "source.json").write_text(json.dumps(info, indent=2) + "\n")
    print("wrote {} ({} kB), phot.csv, source.json".format(spec.name, spec.stat().st_size // 1024))
    if args.filters:
        fetch_filters(today)


if __name__ == "__main__":
    main()
