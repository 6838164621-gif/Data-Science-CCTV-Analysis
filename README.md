# CCTV traffic density

## Run locally

Use Python 3.14. Open PowerShell in this folder and run:

```sh
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt -o yolo26m.pt
python -m streamlit run app.py
```

## Process every cleaned image with SAHI

The original dashboard processes one camera angle at a time. It checkpoints completed frames in SQLite, so interrupted angle runs can be resumed, but it does not provide an all-camera batch command.

The new `run_all.py` workflow processes every cleaned image for every camera with SAHI. It uses slice size 320 and 25% overlap by default, saves checkpointed results to SQLite, and writes a combined CSV.

From this folder, run:

```powershell
python run_all.py `
  --weights .\yolo26m.pt `
  --device cuda:0
```

For CPU-only execution, use `--device cpu`. The defaults are:

```text
cleaned images: ..\cctv_cleaner\automatic_results\cleaned_dataset\images
LabelMe JSONs: ..\Data\Labelme workflow\drafts
database: traffic_density.sqlite3
CSV: traffic_density_all.csv
SAHI slice size: 320
SAHI overlap: 0.25
```

You can override paths with `--images`, `--labels`, `--database`, and `--output`.

## Bangkok Traffic Intelligence dashboard

After the batch CSV exists, start the redesigned insights website with:

```powershell
python -m streamlit run app.py
```

The dashboard is organized into eight pages: Project Overview, Camera Explorer, Traffic Patterns, Pedestrian Analysis, Segmentation & Zones, External Context, External Factors, and Sources & Methodology. It reads the saved files in `webscraped csvs` instead of re-running the collection jobs on every refresh. External pages include weather, modeled PM2.5, nearby facilities, OSM road context, BMA flood-risk records, TRAMS incidents, calendars, schools and recorded events where the local exports contain usable rows. The PM2.5 regression is displayed with its sample size, correlation and holdout R², but is explicitly labeled exploratory and non-causal.

The **Segmentation & Zones** page displays the existing manual LabelMe polygons beside any saved SegFormer prediction-mask PNG already present in `segformer_no_sidewalk_training`, `segformer_labelme_training` or `segformer_test_results`. Opening this page does not run SegFormer or generate new masks. The **Pedestrian Analysis** page summarizes the saved pedestrian-area density, compares pedestrians with vehicles, and provides a frame-level zone inspector.

The current source inventory contains 8 available source groups and one unavailable catalog row. The dashboard reports this actual inventory rather than claiming a provider count that is not supported by the files. Missing or empty external exports produce an explanatory empty state instead of fabricated values.

If the sidebar already finds the local YOLO26m checkpoint downloaded during testing, you can skip the download. If you have another local copy of the same weights, enter its path in the sidebar. The model is [Ultralytics YOLO26m](https://docs.ultralytics.com/models/yolo26/).

1. Set **Cleaned image folder** to `~/Desktop/Cleaned_CCTV/cctv_cleaner/automatic_results/cleaned_dataset/images` or `~/Desktop/Cleaned_CCTV/cleaned_cctv_images`. Both local copies contain 60,737 images in 100 camera folders. For a new installation, extract the ZIP and point the app at the extracted folder. The app accepts either camera folders directly under the selected folder or an intermediate folder such as `cctv_images`.
2. Set **LabelMe drafts folder** to your `Data/Labelme workflow/drafts` directory. Match each camera ID to one JSON file, such as `135.json`. Use LabelMe polygon labels `road`, `crosswalk`, `highway`, and `sidewalk` as applicable. Currently 17 camera angles have sidewalk polygons. Camera 1028 is one of them. The dashboard lists missing, invalid, or duplicate camera annotations and withholds density for those cameras until the issue is fixed.
3. Optionally set **Camera metadata CSV** to your `cctv_info.csv` for location names. The catalog uses the actual folders and images on disk.
4. Choose a **Camera angle** by camera ID or location, then set the start and end dates and times. Select **Process this camera angle**. The first run processes all cleaned frames from that angle to establish its vehicle and sidewalk pedestrian maxima. Leave the browser tab open during inference. If interrupted, select the same angle and run it again with the same detection settings, paths, and SQLite database to reuse saved counts.
5. The hourly bar charts show road, highway, and sidewalk densities for the selected dates and times. Each bar averages the frame densities within one local calendar hour. Highest and lowest hours in the selected period are highlighted separately in each chart, including ties. When all hours have the same value, they use the same color. The highway chart appears for camera angles with a LabelMe highway polygon. The table and frame inspector show frames in the selected period. Changing the dates or times uses the existing results immediately. For a teammate handoff, download the full-angle CSV so it contains every frame for that camera. Use the selected-period CSV for a filtered export. If the laptop has an NVIDIA GPU and a CUDA-enabled PyTorch installation, select `cuda:0` under **Detection settings → Device**. CSV values are percentages on a 0–100 scale.

## How counting works

The detector uses the YOLO26m pipeline from `app 3.py`, including multi-pass inference, rider pairing, motorcycle recovery, and duplicate merging. The car group includes buses and trucks. COCO bicycle boxes are used only to suppress cyclist false positives. A rider with no recognized bicycle can still trigger the original rider-inference heuristic. Disable **Infer motorcycles from rider evidence** if that heuristic produces false positives in your sample.

The polygon mask and bottom-edge fallback come from `app_uvh26.py`. Later polygons in the JSON take precedence where shapes overlap. A vehicle belongs to one region. Region membership uses its bottom-center point, using the motorcycle box before it is expanded to display the rider. The bottom-edge fallback samples nearby labeled pixels under the original rule. Use polygons drawn for the same view and crop as the cleaned images.

The detector reuses YOLO26m person detections to count pedestrians whose feet fall inside the sidewalk polygons. People paired with detected or recovered motorcycles and recognized cyclists are excluded. If a camera has no explicit sidewalk polygon, its manually labeled background is used as the pedestrian area, so every camera can receive a sidewalk pedestrian density chart. The chart is labeled as sidewalk density for consistent output, but it represents the background fallback for those cameras.

For each camera, the app scans all cleaned frames and stores separate maxima for road + crosswalk vehicles, highway vehicles, and sidewalk pedestrians. Cars, buses, and trucks contribute 1.0 to vehicle density; motorcycles contribute 0.5. Each density is 100 times the matching weighted per-image count divided by that maximum, or 0% if the maximum is zero. The CSV includes the denominators and the vehicle breakdown by region. Dashboard filters act on rows after density is calculated. A damaged frame prevents its camera from publishing results until the scan can complete.

The local database stores per-frame counts, detections, and camera maxima. **Refresh inventory** checks for added, changed, or removed files. **Process this camera angle** refreshes automatically. The app reuses compatible checkpoints from this version and recomputes maxima for the selected angle from its current inventory. Runs made before sidewalk tracking need to be processed again because the old checkpoints lack pedestrian detections.

The batch workflow now also stores `road_pedestrian_count`, `crosswalk_pedestrian_count`, `highway_pedestrian_count`, and `background_pedestrian_count` for each frame. These fields are not added to an old CSV automatically. After updating the code, rerun `python run_all.py --weights .\yolo26m.pt --device cuda:0` (or `--device cpu`) to refresh the compatible checkpointed results and publish the new columns. The dashboard will show an explanatory message until those columns exist.

## Validate a small sample

Copy a few cleaned images into a separate folder while keeping their camera folders. Point the app at that sample and the corresponding camera JSONs, then run an angle and inspect the overlays and CSV. The sample has its own baseline because the app keys baselines by image root. For production, switch back to the full cleaned-image path and process the angle you want to analyze.
