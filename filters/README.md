# Filter curves

Two-column text files: wavelength in Angstrom and throughput. A target names one per band, as
`markhor:filters/<file>` or as a path to your own file. markhor reads them and never rewrites them.

All curves here are total system responses for photon-counting detectors: telescope, instrument,
filter and detector, and for ground-based bands the atmosphere. Each file's `#` header gives its
source and how it was built.

| File | System / band | Source | Pivot (Å) |
|---|---|---|---|
| `decam_g.txt`, `decam_r.txt`, `decam_i.txt`, `decam_z.txt` | DECam g, r, i, z | SVO Filter Profile Service, `CTIO/DECam.<band>` | 4808.5, 6417.6, 7814.6, 9168.9 |
| `sdss_u.txt`, `sdss_g.txt`, `sdss_r.txt`, `sdss_i.txt`, `sdss_z.txt` | SDSS u, g, r, i, z | SVO Filter Profile Service, `SLOAN/SDSS.<band>` | 3556.5, 4702.5, 6175.6, 7490.0, 8946.7 |
| `acs_wfc_f814w.txt` | HST f814w | stsynphot (STScI TRDS) | 8045.5 |
| `fourstar_h_new.txt` | FourStar H | FourStar filter × Al³ × atmosphere | 16186.0 |
| `hsc_g.txt` | HSC g | HSC SSP total response rev3 (airmass 1.2) | 4793.1 |
| `hsc_i.txt` | HSC i | HSC SSP total response rev3 (airmass 1.2) | 7662.7 |
| `hsc_i2.txt` | HSC i2 | HSC SSP total response rev3 (airmass 1.2) | 7733.1 |
| `hsc_r.txt` | HSC r | HSC SSP total response rev3 (airmass 1.2) | 6207.5 |
| `hsc_r2.txt` | HSC r2 | HSC SSP total response rev3 (airmass 1.2) | 6212.6 |
| `hsc_y.txt` | HSC y | HSC SSP total response rev3 (airmass 1.2) | 9780.0 |
| `hsc_z.txt` | HSC z | HSC SSP total response rev3 (airmass 1.2) | 8905.4 |
| `imacs_sloan_g.txt` | IMACS g | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 4803.5 |
| `imacs_sloan_i.txt` | IMACS i | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 7672.7 |
| `imacs_sloan_r.txt` | IMACS r | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 6233.4 |
| `imacs_sloan_z.txt` | IMACS z | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 9142.8 |
| `ldss3_sloan_g.txt` | LDSS3 g | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 4805.5 |
| `ldss3_sloan_i.txt` | LDSS3 i | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 7643.9 |
| `ldss3_sloan_r.txt` | LDSS3 r | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 6216.8 |
| `ldss3_sloan_z.txt` | LDSS3 z | LCO filter scan × Al³ × CCD QE × atmosphere (X=1.2) | 9193.7 |
| `megacam_mp9301_u.txt` | MegaCam u | CADC MegaPipe `.fil` total (incl. 1.25 airmass) | 3799.4 |
| `megacam_mp9401_g.txt` | MegaCam g | CADC MegaPipe `.fil` total (incl. 1.25 airmass) | 4846.4 |
| `megacam_mp9601_r.txt` | MegaCam r | CADC MegaPipe `.fil` total (incl. 1.25 airmass) | 6245.3 |
| `megacam_mp9701_i.txt` | MegaCam i | CADC MegaPipe `.fil` total (incl. 1.25 airmass) | 7639.3 |
| `megacam_mp9801_z.txt` | MegaCam z | CADC MegaPipe `.fil` total (incl. 1.25 airmass) | 8815.0 |
| `vista_h.txt` | VISTA H | SVO `Paranal/VISTA.*` total | 16432.8 |
| `vista_j.txt` | VISTA J | SVO `Paranal/VISTA.*` total | 12525.2 |
| `vista_ks.txt` | VISTA Ks | SVO `Paranal/VISTA.*` total | 21521.7 |
| `vista_y.txt` | VISTA Y | SVO `Paranal/VISTA.*` total | 10210.7 |
| `vista_z.txt` | VISTA Z | SVO `Paranal/VISTA.*` total | 8793.6 |
| `wfc3ir_f140w.txt` | HST f140w | stsynphot (STScI TRDS) | 13922.9 |
| `wfc3ir_f160w.txt` | HST f160w | stsynphot (STScI TRDS) | 15369.2 |

To add a band, save its curve in the same two-column form anywhere and give the path as the band's
`filter_curve`. Use a total response that includes the detector, and the atmosphere for ground-based
data, so that synthetic photometry matches how the band was calibrated.
