# Data used — source and sample set

## Source (third party)

All images are photographs of Tamil palm-leaf manuscripts from the
**British Library, Endangered Archives Programme (EAP)**:

- **https://eap.bl.uk** — project home and online viewer
- Images were fetched through the British Library's **IIIF Image API**; each
  manuscript's IIIF manifest link is listed in `manuscripts.csv`.

The full image set is about **14.5 GB**, far above the 50 MB limit, so it is not
included. This folder gives the source links and a small sample set instead.
The complete dataset can be rebuilt from the source with the project code
(`code/New Dataset/v3_select.py`, then `v3_collect.py`).

## What is in this folder (≈ 29 MB)

| File / folder | What it is |
|---|---|
| `manuscripts.csv` | All **345 manuscripts** used (115 Tantra, 115 astrology, 115 literature): manuscript id, BL shelfmark, class, catalogue title, pages and tiles used, whether it is in the held-out test split, and links to its **IIIF manifest**, **EAP viewer** page and **BL catalogue** record. |
| `sample_images/<class>/` | 9 sample pages (3 per class) from held-out manuscripts. Each page is given twice: `_photo.jpg` is the original EAP photograph; `_leaf.jpg` is the leaf our detector cropped from it. |
| `sample_tiles_EAP1260501_page195/` | The 17 square tiles cut from one leaf (the hero page in the report and slides) — exactly what the model reads. |
| `test_split_features.npz` | The frozen DINOv2 feature vectors (1,536 numbers per page) for all **857 pages of the 68 held-out test manuscripts**, with class labels and manuscript ids. |
| `run_sample.py` | Runs the saved model (`../model/palm_dinov2_svc.pkl`) on those features and reproduces the reported test result. |

## Reproduce the test result

```bash
cd data
python run_sample.py
```

Expected output: **accuracy 0.765 (52/68), macro-F1 0.762**, and the confusion
matrix in the report — `[[20,0,2],[7,14,2],[3,2,18]]` (rows = true Tantra,
astrology, literature). Requires `numpy` and `scikit-learn` 1.9.

## Dataset summary

| | |
|---|---|
| Manuscripts | 345 (115 per class) |
| Page crops | 4,288 |
| Tiles (model inputs) | 73,121 |
| Labels | from subject keywords in the EAP catalogue titles |
| Splits | always by manuscript — no manuscript in two splits |

## Licence

The photographs belong to the British Library / EAP and its partner archives.
The sample images are included **only for assessment of this course project**;
they are not redistributed elsewhere and are not part of the public code
repository.
