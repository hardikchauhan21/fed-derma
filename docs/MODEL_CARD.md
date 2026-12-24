# Model card

**Use:** research on federated learning. **Not for:** diagnosis, triage or advice to patients.

**Model:** frozen DINOv2-base features (1,536 numbers per photo) and a classifier with one hidden layer of 256. 8 diagnoses.

**Data:** Fed-ISIC2019, 23,247 dermoscopy photos from six collections. Split by lesion: 16,272 training, 2,325 validation, 4,650 test. CC BY-NC.

**Results (clean split, 5 seeds, SCAFFOLD + adjusted):** balanced accuracy 52.8% ± 1.4, accuracy 58.8% ± 0.7, melanoma recall 53% ± 8, melanoma AUC 0.83 ± 0.02. By hospital, balanced accuracy over the classes present: Barcelona 48%, Vienna MoleMax 74%, Vienna modern 54%, Queensland 49%, New York 49%, Vienna slides 60%.

**Known problems**
- It misses about half of melanomas.
- Results on a hospital outside training are lower.
- Skin tone is not recorded in this data, and the ISIC archive is known to contain mostly light skin. Fairness was not measured.
- 2,084 of the 25,331 ISIC 2019 images have no lesion ID. None of them is used here. There is no patient ID, so two lesions of one person can be on both sides of the split.
