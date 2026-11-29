# Example target files

Templates for the three kinds of target. Copy one, point it at your files, and check it with
`markhor show <file>`. Every option and its default is in `markhor/defaults.yaml`; the formats
are in `docs/inputs.md`.

| File | Data |
|---|---|
| `images_and_cube.yaml` | broadband images, a segmentation map, an IFU cube |
| `table_and_spectrum.yaml` | a photometry table and a 1-D spectrum |
| `photometry_only.yaml` | a photometry table, no spectrum |

`markhor demo --out demo` writes working versions of the first two together with the data.
