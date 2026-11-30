# VisDrone Object Detection Using YOLO26n

**CMPE 401 — Instructor-Defined Project**  
**Prepared by:** Fortune Olawale  
**Collaborator:** Trevor Wu

## 1. Project Overview

This project investigates object detection in aerial images using the lightweight **YOLO26n** model and the **VisDrone2019-DET** dataset. The goal is to prepare drone imagery for training, establish a baseline, adjust training settings, and compare performance on an independent test-dev split.

The work is organized in one Google Colab notebook, `401_yolo.ipynb`. It uses the Ultralytics framework rather than implementing a detection architecture from scratch.

## 2. Dataset and Model

VisDrone contains crowded urban scenes with pedestrians, vehicles, and other objects viewed from above. These images make detection challenging, especially for small or overlapping objects.

The notebook uses ten classes: **pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor**.

| Split | Images | How it was obtained |
| --- | ---: | --- |
| Training | 5,824 | 90% of the official VisDrone training images |
| Validation | 647 | Remaining 10% of the official training images |
| Test | 1,610 | Official VisDrone test-dev split |

A fixed random seed of 42 is used for the training/validation split. The official separate validation split is not used in this notebook; validation is created from the training images instead. The `test-challenge` archive is located during setup but is not used for evaluation.

## 3. Notebook Walkthrough — Cell by Cell

The notebook has **10 executable cells**, intended to be run in order.

### Cell 1 — Setup and dataset locations

Installs `ultralytics`, mounts Google Drive, checks the available GPU, and searches Drive for the VisDrone ZIP archives. This confirms that the dataset files and compute environment are ready.

### Cell 2 — Extracting the dataset

Extracts the `train` and `test-dev` archives into the Colab runtime. It identifies the corresponding image and annotation folders and confirms their file counts.

### Cell 3 — Conversion to YOLO format

Creates a reproducible 90/10 training/validation split, converts VisDrone bounding boxes into normalized YOLO labels, and writes `data.yaml` with the dataset paths and ten class names. Image symlinks avoid unnecessarily duplicating the source files.

### Cell 4 — Checking the annotations

Draws ground-truth bounding boxes and class labels on three randomly selected training images. This is a visual check that the converted annotations align with the objects.

![Three VisDrone images with ground-truth bounding boxes and class labels](assets/ground_truth.png)

### Cell 5 — Training the baseline

Loads pretrained `yolo26n.pt` weights and trains the baseline for up to **40 epochs**, using **640-pixel images**, a **batch size of 16**, and **seed 42**. Training metrics and plots are recorded in the baseline run folder.

### Cell 6 — Baseline training curves

Reads the baseline `results.csv` and plots training/validation losses alongside precision, recall, mAP@50, and mAP@50–95. The highest baseline validation mAP@50–95 occurs at **epoch 40**, with a value of about **0.194**.

![Baseline YOLO26n loss and evaluation metric curves](assets/baseline_curves.png)

### Cell 7 — Training the improved configuration

Trains a second YOLO26n model with **70 epochs** and **700-pixel training images**, while keeping batch size 16 and seed 42. Checkpoint saving is disabled for this run, and the cell removes any `.pt` files present in its weights directory.

### Cell 8 — Quantitative test comparison

Evaluates both trained models on the **1,610-image test-dev split** at the same **640-pixel evaluation size**. It exports overall and per-class CSV tables, then plots test metrics, per-class mAP@50–95, and validation mAP across epochs.

![Baseline and improved test metrics, per-class scores, and validation mAP history](assets/model_comparison.png)

### Cell 9 — Visual detection comparison

Runs both models on three test images using a confidence threshold of **0.25**. Side-by-side predictions provide a qualitative view of detected objects, confidence scores, and missed or additional detections.

![Side-by-side baseline and improved YOLO detections on three test images](assets/detection_comparison.png)

### Cell 10 — Packaging the results

Copies the dataset configuration and comparison tables into the project folder, then downloads a ZIP containing **CSV metrics, PNG/JPG figures, and the YAML configuration**. Model weight files are deliberately excluded from the exported ZIP.

## 4. Baseline vs. Improved Model

### Training configuration

| Setting | Baseline | Improved |
| --- | --- | --- |
| Model | YOLO26n (`yolo26n.pt`) | YOLO26n (`yolo26n.pt`) |
| Maximum epochs | 40 | 70 |
| Training image size | 640 | 700 |
| Batch size | 16 | 16 |
| Random seed | 42 | 42 |
| Early-stopping patience | 15 | 15 |
| Test evaluation image size | 640 | 640 |

The improvement experiment changes **training duration and input resolution** together. It does not change the YOLO26n network architecture.

### Results on VisDrone test-dev

| Metric | Baseline | Improved | Difference |
| --- | ---: | ---: | ---: |
| Precision | 0.3763 | 0.3834 | +0.0071 |
| Recall | 0.2856 | 0.2906 | +0.0050 |
| mAP@50 | 0.2513 | 0.2590 | +0.0077 |
| mAP@50–95 | 0.1378 | 0.1418 | +0.0040 |

The improved configuration performs **slightly better on all four test-dev metrics**. Validation mAP@50–95 also rises to roughly 0.22 during the longer run, compared with 0.194 for the baseline. However, the final test improvement is much smaller than the validation improvement.

Performance varies by class. **Cars** achieve the strongest per-class mAP@50–95, while **bicycles** and **people** remain difficult. The improved model increases per-class mAP@50–95 for eight of the ten categories, with small decreases for buses and awning-tricycles.

## 5. Discussion and Limitations

Increasing the training image size and number of epochs was associated with a small improvement on the held-out test-dev data. However, because both settings changed simultaneously, the experiment does not isolate which change caused the gain.

Other limitations include a single training run per configuration, the difficulty of detecting small and densely packed objects, and no evaluation on the official test-challenge set. Checkpoints are not included in the exported results, so reproducing predictions in a new session requires training again or separately retaining model weights.

A useful next step would be to test **image size and epoch count independently**, then repeat selected runs with additional random seeds.

## 6. Running the Notebook

1. Open `401_yolo.ipynb` in **Google Colab** and enable a GPU runtime.
2. Place the VisDrone2019-DET **train** and **test-dev** ZIP archives somewhere in Google Drive. The notebook searches Drive for those filenames.
3. Run Cells **1–10** in order. The processed dataset is created under `/content/visdrone_yolo/`.
4. Find the results in `MyDrive/VisDrone_Project/`, including `figures/` and `runs/`. The final cell also downloads `VisDrone_Results.zip`.

The notebook requires an active Colab GPU runtime, the dataset archives, and sufficient space in the runtime and Google Drive. Training may take a significant amount of time depending on available hardware.

## 7. Repository Contents

```text
README.md
401_yolo.ipynb
assets/
  ground_truth.png
  baseline_curves.png
  model_comparison.png
  detection_comparison.png
```

Training produces additional CSV files, validation plots, and `data.yaml`; these are packaged by Cell 10 rather than being required for the README to display.

## 8. References

- [Official VisDrone dataset repository](https://github.com/VisDrone/VisDrone-Dataset)
- [VisDrone detection dataset documentation — Ultralytics](https://docs.ultralytics.com/datasets/detect/visdrone/)
- [YOLO26 model documentation — Ultralytics](https://docs.ultralytics.com/models/yolo26/)
