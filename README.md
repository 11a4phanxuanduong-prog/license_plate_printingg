# 🚗 Automatic Parking Management System with Vietnamese License Plate Recognition

**Course project** · HUTECH University, Faculty of Information Technology
**Student:** Phan Xuân Dương · **Supervisor:** MSc. Nguyễn Quang Phúc

📄 [Full report (Vietnamese, PDF)](B%C3%A1o%20c%C3%A1o/B%C3%A1o%20C%C3%A1o.pdf)

---

## 📌 Table of Contents
- [Overview](#-overview)
- [System Pipeline](#-system-pipeline)
- [Data & Preprocessing](#-data--preprocessing)
- [Power BI Dashboard](#-power-bi-dashboard)
- [Results](#-results)
- [Web Application](#-web-application)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)

---

## 📖 Overview
An end-to-end system that **automates vehicle check-in and check-out for small parking lots**. A camera image of a vehicle is turned into a license-plate string, which then drives the business logic: logging entries and exits, computing parking time and fees, and reporting revenue.

- **Detection:** Ultralytics **YOLOv8n** finds the plate region.
- **Recognition:** **PaddleOCR (PP-OCRv4, SVTR_LCNet)**, fine-tuned for Vietnamese plates, reads the characters.
- **Application:** a **Streamlit** web app backed by **SQLite**.

## 🏗 System Pipeline
```mermaid
flowchart LR
    A[Vehicle image] --> B[YOLOv8n plate detection]
    B --> C[Crop bounding box]
    C --> D[Resize + padding to 48×320]
    D --> E[PaddleOCR recognition]
    E --> F[Plate string]
    F --> G[Check-in / check-out logic · SQLite · Streamlit]
```
<img src="B%C3%A1o%20c%C3%A1o/images/system_pipeline.png" width="800" alt="System pipeline" />

## 🗂 Data & Preprocessing
| | Detection (YOLO) | Recognition (OCR) |
|---|---|---|
| Size | **4,577 images** (4,578 plates) | **12,515 plate crops** |
| Split | 80 / 10 / 10 (3,632 / 472 / 473) | train / val (1,253) / test (1,252) |
| Source | Vietnamese vehicle images | Vietnamese License Plate OCR (11,096) + crops from the YOLO set |

**Handling class imbalance in OCR:**
- Normalized labels (removed dashes and spaces, upper-case).
- Added samples for rare characters (R, S, U, V, X, Y, Z).
- Re-balanced the training set with augmentation (rotation, brightness/contrast, light noise).
- Aspect-ratio-preserving **resize + padding** to a fixed 48×320 input.

## 📈 Power BI Dashboard
<img src="powerbi/dashboard.png" width="900" alt="Power BI dashboard: YOLOv8n validation mAP and box loss by epoch, OCR character frequency and per-character test errors" />

Built in Power BI Desktop from the training log (`ket_qua/model_yolo_dctrain/results.csv`), the test metrics in the report and the OCR character statistics, extracted to [`powerbi/data/`](powerbi/data/).

- **Detector:** on the held-out test set, precision 0.956, recall 0.861 and mAP@50-95 0.769. Validation mAP@50 stays between 0.978 and 0.994 for all 100 epochs, so the validation split is easier than the test split.
- **Box loss:** training loss falls from 0.69 to 0.375 over 100 epochs; validation loss reaches its lowest value (0.425) at epoch 92 and ends at 0.427, so the last epochs add little.
- **OCR:** 85.6% of test plates are read exactly; 1 − normalized edit distance is 0.952.
- **Character imbalance drives the error analysis:** across train, validation and test a digit appears 7,404 times on average, a letter only 538. The report's table of the most frequent test errors is led by digits (3: 39, 8: 38, 0: 35); by rate, rare letters are worst (N 18.18%, X 12.29%, M 11.00%).

<details>
<summary><b>Open the dashboard in Power BI Desktop</b></summary>

The dashboard is a **Power BI Project** ([`powerbi/LicensePlateOCR.pbip`](powerbi/)): the semantic model (TMDL) and the report (PBIR) are plain-text files, so every change shows up as a normal Git diff. It reads only the small CSV extracts in [`powerbi/data/`](powerbi/data/).

1. Install Power BI Desktop and turn on the Power BI Project (PBIP), TMDL and PBIR options under *File → Options and settings → Options → Preview features* (newer versions may already have them on).
2. Open `powerbi/LicensePlateOCR.pbip`.
3. *Home → Transform data → Edit parameters* → set **DataFolder** to the full path of this repo's `powerbi\data\` folder (keep the trailing `\`), then click **Refresh**.
</details>

## 📊 Results

### YOLOv8n — plate detection (test set: 473 images / 553 plates)
Trained for 100 epochs on a Colab GPU (batch 16, image size 640).

| Precision | Recall | mAP@50 | mAP@50-95 | Inference |
|---|---|---|---|---|
| **0.956** | 0.861 | 0.861 | 0.769 | **~44 ms / image** (real-time) |

<img src="B%C3%A1o%20c%C3%A1o/images/yolo_detect_examples.jpg" width="700" alt="YOLO detection examples" />

### PaddleOCR — character recognition
Fine-tuned for 50 epochs (batch 64, lr 5e-4, CTC + NRTR loss). Training accuracy went from 0.00 to **0.945**.

| Split | Samples | Accuracy (exact plate) | Normalized edit distance |
|---|---|---|---|
| Validation | 1,253 | **0.856** | 0.960 |
| Test | 1,252 | **0.856** | 0.952 |

<img src="B%C3%A1o%20c%C3%A1o/images/ocr_prediction_examples.png" width="700" alt="OCR predictions" />

**Error analysis:** frequent digits make the most errors in absolute count (3: 39, 8: 38, 0: 35, 5: 31 on the test set). Rare letters have the highest *relative* error rate (N 18.18%, X 12.29%, M 11.00% in the report), which points to more targeted data for rare characters.

## 🖥 Web Application
| Feature | Description |
|---|---|
| Admin login | Secure login screen |
| Vehicle check-in | Upload or capture an image; plate is auto-recognized and vehicle type suggested |
| Vehicle check-out | Matches the plate, computes parking duration and fee |
| Daily summary | Total vehicles, visits and revenue, with CSV export |
| Pricing config | First-block hours and unit prices for motorbikes and cars |

<img src="B%C3%A1o%20c%C3%A1o/images/gui_vehicle_in.png" width="700" alt="Check-in screen" />
<img src="B%C3%A1o%20c%C3%A1o/images/gui_vehicle_out.png" width="700" alt="Check-out screen" />

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black) ![PaddleOCR](https://img.shields.io/badge/PaddleOCR-0062B0?style=for-the-badge) ![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white) ![SQLite](https://img.shields.io/badge/sqlite-%2307405e.svg?style=for-the-badge&logo=sqlite&logoColor=white) ![Google Colab](https://img.shields.io/badge/Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white) ![Power BI](https://img.shields.io/badge/power_bi-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

## 📁 Repository Structure
```text
codes/
├── train_YOLOv8n_v2.ipynb                      # YOLOv8n training (Colab)
├── traning_ocr_(cần_bằng_dữ_liệu_).ipynb       # PaddleOCR fine-tuning with re-balanced data
├── 06_rebalance_train_v3_target_error_chars.py # Targeted augmentation for rare / error-prone characters
├── split_ocr_dataset_80_10_10_by_chars.py      # Character-stratified train/val/test split
├── count_chars_train_val_test.py, thong_ke_data_class_yolo.py  # Dataset statistics
└── demo.py                                     # Streamlit parking-management app
ket_qua/
├── model_yolo_dctrain/   # YOLO training curves, confusion matrix, results.csv
├── model_ocr_dctrain/    # PaddleOCR inference graph + Vietnamese plate dictionary (weights not included)
└── biểu_đồ_tk_ký_tự_sai/ # Per-character OCR error analysis
Báo cáo/                  # LaTeX report, figures and PDF
```

## 🚀 Getting Started
Requirements: Python ≥ 3.9. A GPU is recommended for training; a CPU is enough to run the Streamlit inference app.
```bash
git clone https://github.com/11a4phanxuanduong-prog/license_plate_printingg.git
cd license_plate_printingg
pip install ultralytics paddleocr paddlepaddle opencv-python streamlit pandas
# Set BASE_DIR / model paths at the top of codes/demo.py, then:
streamlit run codes/demo.py      # open http://localhost:8501
```
> Trained weights (YOLO `best.pt` / `last.pt`, PaddleOCR `inference.pdiparams`) are not stored in the repo. Train them with the two notebooks in `codes/`, then point the model paths in `codes/demo.py` to the outputs.
