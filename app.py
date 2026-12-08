"""Streamlit entrypoint for the Bangkok CCTV traffic-density and insights dashboard.

The hosted entrypoint delegates the read-only results view to ``dashboard.py``.
"""
import csv
from math import cos, radians
import os
from datetime import datetime, time, timedelta
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import time_ns

import altair as alt
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from dataset import (
    annotations, cache, count_dataset, discover, file_digest, fingerprint,
    frame_details, report, timestamp,
)
from regions import load_labelme_regions, read_annotation, region_overlay

APP = Path(__file__).resolve().parent
PROJECT_ROOT = APP.parent
ORIGINAL_IMAGES = Path("cctv_cleaner/automatic_results/cleaned_dataset/images")
DESKTOP = Path.home() / "Desktop" / "Cleaned_CCTV"
DEFAULT_IMAGES = next((p for p in (PROJECT_ROOT / ORIGINAL_IMAGES, DESKTOP / ORIGINAL_IMAGES,
                                    DESKTOP / "cleaned_cctv_images") if p.is_dir()),
                      PROJECT_ROOT / ORIGINAL_IMAGES)
PROJECT_LABELS = PROJECT_ROOT / "Data" / "Labelme workflow" / "drafts"
DEFAULT_LABELS = next((p for p in (PROJECT_LABELS, Path.home() / "Downloads/Labelme workflow/drafts")
                       if p.is_dir()), PROJECT_LABELS)
DEFAULT_INFO = next((p for p in (PROJECT_ROOT / "Data/cctv_info.csv",
                                 Path.home() / "Downloads/cctv_info.csv") if p.is_file()),
                    PROJECT_ROOT / "Data/cctv_info.csv")
BUNDLED_TEST_WEIGHTS = APP.parent.parent / "work/yolo26m.pt"
COLORS = {"car": "#67e8a0", "motorcycle": "#ffb66b", "person": "#70f5ff"}


@st.cache_data(show_spinner=False)
def inventory(images, labels, scan):
    cameras = discover(images)
    return cameras, *annotations(labels, cameras)


@st.cache_data(show_spinner=False)
def checksum(path, file_signature):
    return file_digest(path)


def camera_names(info):
    if not info.is_file():
        return {}
    try:
        with info.open(encoding="utf-8-sig", newline="") as stream:
            return {row["camera_id"].strip(): row.get("location_en") or row.get("location", "")
                    for row in csv.DictReader(stream)}
    except (OSError, UnicodeError, KeyError, csv.Error) as error:
        st.warning(f"Camera names could not be loaded. {error}")
        return {}


def show_frame(db, root, row, labels, settings):
    path = root / row["image"]
    with Image.open(path) as original:
        image = original.convert("RGB")
    annotation = labels[row["camera_id"]]
    detections = frame_details(db, root, row["camera_id"], row["image"], annotation, settings)
    if st.checkbox("Show LabelMe regions", value=True):
        image = region_overlay(image, load_labelme_regions(annotation[0], annotation[2], image.size))
        image = region_overlay(image, load_labelme_regions(
            annotation[0], annotation[2], image.size, sidewalk=True,
        ))
        st.caption("Blue = road · Pink = crosswalk · Orange = highway · Green = sidewalk")
    draw = ImageDraw.Draw(image)
    for item in detections:
        color = COLORS[item["name"]]
        draw.rectangle(item["box"], outline=color, width=2)
        x1, _, x2, y2 = item["region_box"]
        x = int((x1 + x2) / 2)
        draw.ellipse((x - 3, y2 - 3, x + 3, y2 + 3), fill=color)
    st.image(image, width="stretch")
    columns = st.columns(3)
    columns[0].metric("Road + crosswalk", f'{row["road_density_pct"]:.1f}%',
                      help="Share of the camera’s maximum road and crosswalk count combined.")
    columns[0].caption(f'{row["road_count"]} vehicles · maximum {row["road_max"]}')
    columns[1].metric("Highway", f'{row["highway_density_pct"]:.1f}%')
    columns[1].caption(f'{row["highway_count"]} vehicles · maximum {row["highway_max"]}')
    if pd.notna(row["sidewalk_pedestrian_count"]):
        columns[2].metric("Sidewalk pedestrians", f'{row["sidewalk_pedestrian_density_pct"]:.1f}%')
        columns[2].caption(
            f'{int(row["sidewalk_pedestrian_count"])} people · maximum {int(row["sidewalk_pedestrian_max"])}'
        )
    else:
        columns[2].metric("Sidewalk pedestrians", "Unavailable")
    st.dataframe([{"Region": r.title(), "Cars, buses and trucks": row[f"{r}_car"],
                   "Motorcycles": row[f"{r}_motorcycle"]}
                  for r in ("road", "crosswalk", "highway", "background")], hide_index=True)
    if detections:
        with st.expander("Vehicle and pedestrian detections"):
            st.dataframe([
                {"Class": d["name"], "Region": d["region"], "Confidence (%)": round(100 * d["conf"], 1),
                 "Riders": d["riders"], "Source": d["source"],
                 "Box (x1, y1, x2, y2)": ", ".join(str(round(n, 1)) for n in d["box"])}
                for d in detections
            ], hide_index=True)


def period_controls(camera, paths):
    dates = [captured[:10] for path in paths if (captured := timestamp(path))]
    if not dates:
        st.caption("Time filtering requires capture timestamps in the image filenames.")
        return None
    first = datetime.fromisoformat(min(dates)).date()
    last = datetime.fromisoformat(max(dates)).date()
    key = f"{camera}_{first}_{last}"
    start_col, end_col = st.columns(2)
    start_date = start_col.date_input("Start date", first, min_value=first, max_value=last,
                                      key=f"start_date_{key}")
    start_time = start_col.time_input("Start time", time.min, step=60, key=f"start_time_{key}")
    end_date = end_col.date_input("End date", last, min_value=first, max_value=last,
                                  key=f"end_date_{key}")
    end_time = end_col.time_input("End time", time(23, 59), step=60, key=f"end_time_{key}",
                                  help="Includes every frame captured during this minute.")
    start, end = datetime.combine(start_date, start_time), datetime.combine(end_date, end_time)
    if start > end:
        st.warning("Choose an end date and time at or after the start.")
        return None
    return start, end + timedelta(minutes=1)


def hourly_density(table, column):
    data = table[["captured_at", column]].dropna()
    hours = pd.to_datetime(data.captured_at, errors="coerce").dt.floor("h")
    result = data.groupby(hours)[column].agg(density="mean", frames="size").reset_index()
    result = result.rename(columns={"captured_at": "hour"})
    minimum, maximum = result.density.min(), result.density.max()
    result["level"] = "Other hours"
    if minimum < maximum:
        result.loc[result.density.eq(maximum), "level"] = "Highest"
        result.loc[result.density.eq(minimum), "level"] = "Lowest"
    return result


def hourly_chart(table, column, title):
    hourly = hourly_density(table, column)
    if hourly.empty:
        return
    hourly["end"] = hourly.hour + pd.Timedelta(hours=1)
    hourly["hour_label"] = hourly.hour.dt.strftime("%d %b %Y, %H:%M")
    for field in ("hour", "end"):
        # Encode the camera's local clock on a UTC scale to preserve its labels in the browser.
        hourly[field] = hourly[field].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    x = alt.X("hour:T", title="Capture hour (local time)", scale=alt.Scale(type="utc", nice=False))
    chart = alt.Chart(alt.Data(values=hourly.to_dict("records"))).encode(
        x=x, x2="end:T",
        color=alt.Color("level:N", title=None, scale=alt.Scale(
            domain=["Highest", "Lowest", "Other hours"], range=["#b84432", "#147b70", "#6586b4"])),
        tooltip=[alt.Tooltip("hour_label:N", title="Hour starting"),
                 alt.Tooltip("density:Q", title="Mean density (%)", format=".2f"),
                 alt.Tooltip("frames:Q", title="Frames"), alt.Tooltip("level:N", title="Rank")],
    )
    y = alt.Y("density:Q", title="Mean density (%)", scale=alt.Scale(domain=[0, 100]))
    bars = chart.mark_bar(clip=True).encode(y=y, y2=alt.Y2Datum(0))
    # A colored baseline tick keeps true 0% hours visible.
    zeros = chart.transform_filter(alt.datum.density == 0).mark_rule(strokeWidth=3).encode(y=y)
    st.altair_chart(alt.layer(bars, zeros).properties(title=title, height=240).interactive(bind_y=False),
                    width="stretch")
    st.caption(f"Highest hourly density {hourly.density.max():.2f}% · "
               f"Lowest hourly density {hourly.density.min():.2f}%")


def dashboard(rows, camera, period, labels, settings, db, root):
    table = pd.DataFrame(rows).sort_values(["captured_at", "image"])
    st.download_button("Download full angle CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       f"traffic_density_{camera}.csv", "text/csv")
    if period is None and table.captured_at.ne("").any():
        return
    filtered = table
    if period:
        start, end = (point.isoformat(sep=" ") for point in period)
        filtered = table[table.captured_at.ge(start) & table.captured_at.lt(end)]
    if filtered.empty:
        st.info("No cleaned frames were captured in this period.")
        return
    st.subheader("Density in the selected period")
    st.caption("Each bar averages the selected frames within one hour. Percentages use the "
               f"baseline counts from all {len(table):,} cleaned frames for camera {camera}.")
    hourly_chart(filtered, "road_density_pct", "Road + crosswalk vehicles")
    annotation = read_annotation(labels[camera][0])
    if any(str(shape.get("label", "")).strip().lower() == "highway"
           and len(shape.get("points", [])) >= 3 for shape in annotation["shapes"]):
        hourly_chart(filtered, "highway_density_pct", "Highway vehicles")
    st.subheader("Sidewalk pedestrian density")
    if filtered["sidewalk_pedestrian_max"].notna().any():
        hourly_chart(filtered, "sidewalk_pedestrian_density_pct", "Sidewalk pedestrians")
    else:
        st.info("This camera angle needs a LabelMe sidewalk polygon to show pedestrian density.")
    st.subheader("Frames in the selected period")
    st.dataframe(filtered, hide_index=True, column_config={
        "road_density_pct": st.column_config.NumberColumn("Road density (%)", format="%.2f"),
        "highway_density_pct": st.column_config.NumberColumn("Highway density (%)", format="%.2f"),
        "sidewalk_pedestrian_density_pct": st.column_config.NumberColumn("Sidewalk density (%)", format="%.2f"),
    })
    st.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8-sig"),
                       f"traffic_density_{camera}_period.csv", "text/csv")
    path = st.selectbox("Inspect frame", filtered.image)
    row = filtered.loc[filtered.image == path].iloc[0]
    try:
        show_frame(db, root, row, labels, settings)
    except (OSError, ValueError) as error:
        st.error(f"Could not open the saved frame. Refresh the inventory. {error}")


def run_scan(db, root, camera, paths, annotation, settings, weights):
    total = len(paths)
    bar = st.progress(0.0, text=f"Checking {total:,} cleaned frames for camera {camera}")
    done = 0
    detect_image = None

    def progress():
        nonlocal done
        done += 1
        if done % max(1, total // 300) == 0 or done == total:
            bar.progress(done / total, text=f"{done:,} / {total:,} frames checked")

    def predict(image):
        nonlocal detect_image
        if detect_image is None:
            from ultralytics import YOLO
            from detector import detect

            model = YOLO(str(weights))
            if settings["device"] != "auto":
                model.to(settings["device"])
            detect_image = partial(detect, model, **settings["detection"])
        return detect_image(image)

    errors = count_dataset(db, root, {camera: paths}, {camera: annotation}, settings, predict, progress)
    if errors:
        st.warning("This angle has frames or annotations that need attention.")
        st.dataframe([{"Path": path, "Issue": error} for path, error in errors[camera]],
                     hide_index=True)


def main():
    st.set_page_config(page_title="CCTV traffic density", layout="wide")
    st.title("CCTV traffic density")
    st.caption("Vehicle and sidewalk pedestrian densities use separate maximum counts across all cleaned frames for the selected angle.")
    with st.sidebar:
        st.header("Data")
        root = Path(st.text_input("Cleaned image folder", os.getenv("CCTV_IMAGES", str(DEFAULT_IMAGES)))).expanduser().resolve()
        label_root = Path(st.text_input("LabelMe drafts folder", os.getenv("CCTV_LABELME", str(DEFAULT_LABELS)))).expanduser().resolve()
        info = Path(st.text_input("Camera metadata CSV (optional)", str(DEFAULT_INFO))).expanduser()
        cache_path = Path(st.text_input("Results database", str(APP / "traffic_density.sqlite3"))).expanduser()
        default_weight = APP / "yolo26m.pt"
        if not default_weight.is_file() and BUNDLED_TEST_WEIGHTS.is_file():
            default_weight = BUNDLED_TEST_WEIGHTS
        weights = Path(st.text_input("YOLO26m weights", os.getenv("CCTV_WEIGHTS", str(default_weight)))).expanduser().resolve()
        with st.expander("Detection settings"):
            settings = {"detection": {
                "imgsz": st.select_slider("Inference size", [640, 960, 1280, 1536, 1920], 1280),
                "use_tiling": st.checkbox("Tiled inference", True),
                "night_mode": st.checkbox("Low-light enhancement", True),
                "pad_edges": st.checkbox("Edge padding", True),
                "infer_bikes": st.checkbox("Infer motorcycles from rider evidence", True),
                "car_bar": st.slider("Car confidence", 0.05, 0.9, 0.22),
                "large_car_bar": st.slider("Close-up car confidence", 0.05, 0.6, 0.12),
                "moto_bar": st.slider("Motorcycle confidence", 0.05, 0.9, 0.15),
                "rider_bar": st.slider("Rider confidence", 0.05, 0.9, 0.20),
            }, "device": st.selectbox("Device", ["auto", "cpu", "mps", "cuda:0"])}
        refresh = st.button("Refresh inventory")
    if not root.is_dir():
        st.error("Choose an existing cleaned image folder. Extract the ZIP first if needed.")
        return
    if refresh or "inventory_version" not in st.session_state:
        st.session_state.inventory_version = time_ns()

    try:
        cameras, labels, problems = inventory(root, label_root, st.session_state.inventory_version)
        if not cameras:
            st.warning("No cleaned images were found in this folder.")
            return
        names = camera_names(info)
        st.write(f"{sum(map(len, cameras.values())):,} cleaned images · {len(cameras)} cameras · "
                 f"{len(labels)} cameras with LabelMe regions")
        if problems:
            with st.expander(f"{len(problems)} cameras need LabelMe annotations", expanded=not labels):
                st.caption("Place one JSON per camera under the drafts folder. The filename must match the camera ID.")
                st.dataframe([{"Camera": cid, "Location": names.get(cid, ""), "Images": len(cameras[cid]),
                               "Issue": issue} for cid, issue in problems.items()], hide_index=True)
        if not labels:
            return
        camera = st.selectbox("Camera angle", list(labels), format_func=lambda cid:
                              f"{cid} · {names[cid]}" if names.get(cid) else cid)
        paths = cameras[camera]
        st.caption(f"{len(paths):,} cleaned frames for this angle. The time range filters the frame results.")
        period = period_controls(camera, paths)
        run = st.button("Process this camera angle", type="primary")
        if run:
            st.session_state.inventory_version = time_ns()
            cameras, labels, _ = inventory(root, label_root, st.session_state.inventory_version)
            if camera not in labels:
                st.warning("This camera's images or annotation changed. Refresh the inventory.")
                return
            paths = cameras[camera]
        if not weights.is_file():
            st.warning("Select a local yolo26m.pt file. See the setup instructions for downloading the weights.")
            return
        settings["weights"] = checksum(weights, fingerprint(weights))
        settings["pipeline"] = {name: file_digest(APP / name)
                                for name in ("detector.py", "regions.py", "dataset.py")}
        settings["libraries"] = {}
        for package in ("ultralytics", "torch", "torchvision", "opencv-python", "pillow", "numpy"):
            try:
                settings["libraries"][package] = version(package)
            except PackageNotFoundError:
                settings["libraries"][package] = "unavailable"
        with cache(cache_path) as db:
            if run:
                try:
                    run_scan(db, root, camera, paths, labels[camera], settings, weights)
                except Exception as error:
                    st.error(f"Processing stopped. Saved frames will be reused when you retry. {error}")
                    st.stop()
                # Confirm the current inventory after a potentially long run.
                st.session_state.inventory_version = time_ns()
                cameras, labels, _ = inventory(root, label_root, st.session_state.inventory_version)
                if camera not in labels:
                    st.warning("This camera's images or annotation changed. Refresh the inventory.")
                    return
            rows = report(db, root, {camera: cameras[camera]}, labels, settings)
            if rows:
                dashboard(rows, camera, period, labels, settings, db, root)
            else:
                st.info("Process this angle to calculate its maxima and density results.")
    except (OSError, ValueError) as error:
        st.error(str(error))


@st.cache_data(show_spinner=False)
def load_results_csv(path):
    table = pd.read_csv(path)
    table["camera_id"] = table["camera_id"].astype(str)
    table["captured_at"] = pd.to_datetime(table["captured_at"], errors="coerce")
    return table


@st.cache_data(show_spinner=False)
def load_camera_metadata(path):
    if not Path(path).is_file():
        return pd.DataFrame(columns=["camera_id", "location_en", "latitude", "longitude"])
    metadata = pd.read_csv(path, encoding="utf-8-sig")
    metadata["camera_id"] = metadata["camera_id"].astype(str)
    metadata["latitude"] = pd.to_numeric(metadata.get("latitude"), errors="coerce")
    metadata["longitude"] = pd.to_numeric(metadata.get("longitude"), errors="coerce")
    metadata["location_en"] = metadata.get("location_en", metadata["camera_id"]).fillna(metadata["camera_id"])
    return metadata


def enrich_results(table, metadata):
    table = table.copy()
    numeric = [
        "road_count", "highway_count", "road_max", "highway_max",
        "road_density_pct", "highway_density_pct",
        "road_car", "crosswalk_car", "highway_car",
        "road_motorcycle", "crosswalk_motorcycle", "highway_motorcycle",
    ]
    for column in numeric:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0)
    table["traffic_count"] = table["road_count"] + table["highway_count"]
    denominator = table["road_max"] + table["highway_max"]
    table["traffic_density_pct"] = (100 * table["traffic_count"] / denominator.where(denominator > 0)).fillna(0)
    car_cols = [column for column in ("road_car", "crosswalk_car", "highway_car") if column in table]
    motorcycle_cols = [column for column in ("road_motorcycle", "crosswalk_motorcycle", "highway_motorcycle") if column in table]
    table["car_volume"] = table[car_cols].sum(axis=1) if car_cols else 0
    # Stored motorcycle counts are weighted at 0.5; convert back to raw detections for ratios.
    table["motorcycle_volume"] = table[motorcycle_cols].sum(axis=1).div(0.5) if motorcycle_cols else 0
    table["weekday"] = table["captured_at"].dt.day_name()
    table["day_type"] = table["captured_at"].dt.dayofweek.map(lambda day: "Weekday" if day < 5 else "Weekend")
    table["hour"] = table["captured_at"].dt.hour
    table = table.merge(
        metadata[["camera_id", "location_en", "latitude", "longitude"]].drop_duplicates("camera_id"),
        on="camera_id", how="left",
    )
    table["location"] = table["location_en"].fillna("Camera " + table["camera_id"])
    return table


def camera_summary(table):
    summary = table.groupby(["camera_id", "location", "latitude", "longitude"], dropna=False).agg(
        average_density=("traffic_density_pct", "mean"),
        average_cars=("car_volume", "mean"),
        average_motorcycles=("motorcycle_volume", "mean"),
        weekday_density=("traffic_density_pct", lambda values: values[table.loc[values.index, "day_type"].eq("Weekday")].mean()),
        weekend_density=("traffic_density_pct", lambda values: values[table.loc[values.index, "day_type"].eq("Weekend")].mean()),
        frames=("traffic_density_pct", "size"),
    ).reset_index()
    summary["motorcycle_car_ratio"] = summary["average_motorcycles"] / summary["average_cars"].replace(0, pd.NA)
    summary["motorcycle_car_ratio"] = pd.to_numeric(summary["motorcycle_car_ratio"], errors="coerce")
    summary["weekday_weekend_gap"] = summary["weekday_density"] - summary["weekend_density"]
    return summary


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_pm25(coords, start_date, end_date):
    """Fetch hourly PM2.5 from Open-Meteo's CAMS-backed air-quality API."""
    records = []
    coords = list(coords)
    for start in range(0, len(coords), 20):
        batch = coords[start:start + 20]
        params = {
            "latitude": ",".join(str(item[1]) for item in batch),
            "longitude": ",".join(str(item[2]) for item in batch),
            "hourly": "pm2_5",
            "start_date": start_date,
            "end_date": end_date,
            "timezone": "Asia/Bangkok",
        }
        response = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=45)
        response.raise_for_status()
        payload = response.json()
        payloads = payload if isinstance(payload, list) else [payload]
        for item, data in zip(batch, payloads):
            hourly = data.get("hourly", {})
            for captured_at, pm25 in zip(hourly.get("time", []), hourly.get("pm2_5", [])):
                records.append({"camera_id": item[0], "captured_at": pd.to_datetime(captured_at), "pm25": pm25})
    return pd.DataFrame(records)


def regression_result(table):
    joined = table[["camera_id", "captured_at", "traffic_density_pct", "pm25"]].dropna()
    if len(joined) < 30 or joined["traffic_density_pct"].nunique() < 5 or joined["pm25"].nunique() < 3:
        return None
    features = joined[["traffic_density_pct"]]
    target = joined["pm25"]
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.25, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    prediction = model.predict(x_test)
    correlation = joined["traffic_density_pct"].corr(joined["pm25"])
    r2 = r2_score(y_test, prediction)
    reliable = not pd.isna(correlation) and abs(correlation) >= 0.30 and r2 >= 0.10
    line = pd.DataFrame({
        "traffic_density_pct": [joined["traffic_density_pct"].min(), joined["traffic_density_pct"].max()],
    })
    line["pm25_predicted"] = model.predict(line[["traffic_density_pct"]])
    return {"data": joined, "line": line, "correlation": correlation, "r2": r2, "slope": model.coef_[0], "reliable": reliable}


@st.cache_data(ttl=604800, show_spinner=False)
def fetch_osm_roads(coords):
    """Retrieve drivable OSM road geometries around the camera network."""
    if not coords:
        return pd.DataFrame(columns=["path", "highway", "name"])
    latitudes = [item[1] for item in coords]
    longitudes = [item[2] for item in coords]
    south = min(latitudes) - 0.015
    north = max(latitudes) + 0.015
    west = min(longitudes) - 0.015
    east = max(longitudes) + 0.015
    query = f"""
    [out:json][timeout:45];
    way[highway~\"motorway|trunk|primary|secondary|tertiary|unclassified|residential\"]
      ({south},{west},{north},{east});
    out geom;
    """
    response = None
    errors = []
    for endpoint in (
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    ):
        try:
            candidate = requests.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": "CCTV-Traffic-Insights/1.0"},
                timeout=75,
            )
            candidate.raise_for_status()
            response = candidate
            break
        except requests.RequestException as error:
            errors.append(str(error))
    if response is None:
        raise requests.RequestException("OpenStreetMap road data unavailable: " + " | ".join(errors))
    rows = []
    for element in response.json().get("elements", []):
        geometry = element.get("geometry", [])
        if len(geometry) < 2:
            continue
        rows.append({
            "path": [[point["lon"], point["lat"]] for point in geometry],
            "highway": element.get("tags", {}).get("highway", "road"),
            "name": element.get("tags", {}).get("name", "Unnamed road"),
        })
    return pd.DataFrame(rows)


def assign_roads_to_cameras(roads, locations):
    """Attach each nearby OSM road segment to its closest camera metric."""
    if roads.empty or locations.empty:
        return pd.DataFrame(columns=["path", "highway", "name", "camera_id", "location", "map_metric", "traffic_level", "color"])
    camera_rows = list(locations[[
        "camera_id", "location", "latitude", "longitude", "map_metric", "traffic_level", "color",
    ]].itertuples(index=False))
    lon_scale = 111_320 * cos(radians(float(locations["latitude"].mean())))
    selected = []
    for road in roads.itertuples(index=False):
        if len(road.path) < 2:
            continue
        closest = None
        closest_distance = float("inf")
        for camera in camera_rows:
            distance = min(
                (((lat - camera.latitude) * 111_320) ** 2
                 + ((lon - camera.longitude) * lon_scale) ** 2) ** 0.5
                for lon, lat in road.path
            )
            if distance < closest_distance:
                closest = camera
                closest_distance = distance
        # Camera coordinates can be slightly off the mapped carriageway.
        if closest is not None and closest_distance <= 250:
            selected.append({
                "path": road.path,
                "highway": road.highway,
                "name": road.name,
                "camera_id": closest.camera_id,
                "location": closest.location,
                "map_metric": closest.map_metric,
                "traffic_level": closest.traffic_level,
                "color": closest.color,
            })
    return pd.DataFrame(selected)


def traffic_map(summary, metric="average_density", metric_title="Average density", show_points=False):
    summary = summary.copy()
    for coordinate in ("latitude", "longitude"):
        if coordinate not in summary.columns:
            summary[coordinate] = pd.NA
    locations = summary.dropna(subset=["latitude", "longitude"]).copy()
    if locations.empty:
        st.info("Camera coordinates are unavailable, so the map cannot be displayed.")
        return
    locations["map_metric"] = pd.to_numeric(locations[metric], errors="coerce").fillna(0)
    locations["radius"] = (locations["map_metric"].clip(lower=0) + 5) * 12
    locations["traffic_level"] = pd.cut(
        locations["map_metric"].rank(pct=True, method="average"),
        bins=[0, 0.20, 0.40, 0.60, 0.80, 1.0],
        labels=["Least", "Less", "Medium", "High", "Highest"],
        include_lowest=True,
    ).astype(str)
    level_colors = {
        "Least": [0, 85, 45, 125],
        "Less": [45, 155, 70, 125],
        "Medium": [245, 205, 35, 135],
        "High": [235, 95, 20, 145],
        "Highest": [255, 0, 0, 160],
    }
    locations["color"] = locations["traffic_level"].map(level_colors)
    coords = tuple(
        (row.camera_id, float(row.latitude), float(row.longitude))
        for row in locations.itertuples()
    )
    try:
        roads = fetch_osm_roads(coords)
    except requests.RequestException:
        roads = pd.DataFrame(columns=["path", "highway", "name"])
    layers = []
    if not roads.empty:
        layers.append(pdk.Layer(
            "PathLayer", data=roads, get_path="path",
            get_color=[105, 105, 105, 125], width_scale=2, width_min_pixels=1,
            pickable=False,
        ))
        road_segments = assign_roads_to_cameras(roads, locations)
        if not road_segments.empty:
            layers.append(pdk.Layer(
                "PathLayer", data=road_segments, get_path="path", get_color="color",
                get_width=8, width_units="pixels", width_min_pixels=3, width_max_pixels=14,
                min_zoom=11.0, pickable=True,
            ))
    if show_points:
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=locations,
            get_position="[longitude, latitude]", get_radius=350,
            get_fill_color="color", get_line_color=[255, 255, 255, 220],
            line_width_min_pixels=2, max_zoom=11.2, pickable=True,
        ))
    view = pdk.ViewState(latitude=locations.latitude.mean(), longitude=locations.longitude.mean(), zoom=10.5)
    st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=view, layers=layers, tooltip={
        "html": f"<b>{{camera_id}}</b><br/>{{location}}<br/>{metric_title}: {{{metric}}}<br/>Level: {{traffic_level}}",
    }), width="stretch")
    if roads.empty:
        st.caption("OpenStreetMap road geometry was unavailable, so camera points are shown without colored road segments.")
    else:
        st.caption("Zoom out for camera points; zoom in for colored road segments. Road geometry © OpenStreetMap contributors.")
    legend = " &nbsp; ".join(
        f"<span style='color:rgb({color[0]},{color[1]},{color[2]});font-weight:700'>● {label}</span>"
        for label, color in level_colors.items()
    )
    st.markdown(f"**{metric_title} scale:** {legend}", unsafe_allow_html=True)


def display_only():
    """Insight-first, read-only dashboard for results created by run_all.py."""
    st.set_page_config(page_title="Bangkok CCTV traffic insights", page_icon="🚦", layout="wide")
    st.title("Bangkok traffic & environmental insights")
    st.caption("Processed CCTV evidence first; external PM2.5 context is shown separately and does not prove causation.")
    with st.sidebar:
        filter_tab, pedestrian_tab, sources_tab = st.tabs(["Filters", "Pedestrians", "Sources"])
        with filter_tab:
            st.header("Dashboard filters")
            csv_path = Path(st.text_input("Results CSV", str(APP / "traffic_density_all.csv"))).expanduser().resolve()
            info_path = Path(st.text_input("Camera metadata CSV", str(APP.parent / "Data" / "cctv_info.csv"))).expanduser().resolve()
            images_root = Path(st.text_input("Cleaned image folder", str(DEFAULT_IMAGES))).expanduser().resolve()
            load_pm25 = st.checkbox("Show external PM2.5 context", value=True)
        with pedestrian_tab:
            pedestrian_view = st.radio(
                "Pedestrian view",
                ["Pedestrian density", "Peak pedestrian hours", "Pedestrians vs traffic"],
            )
            st.caption("Use this tab to focus on pedestrian-area counts, peak times, and possible road-area anomalies.")
            st.markdown("**Inspection priority**")
            st.markdown("1. Confirm the sidewalk/background region is correctly labeled.\n2. Compare pedestrian density by hour and day type.\n3. Inspect pedestrians in road-related regions.\n4. Check unusual camera outliers against the image overlay.")
        with sources_tab:
            st.markdown("**Data sources**")
            st.markdown("CCTV results: cleaned image batch and LabelMe regions.\n\nPM2.5: [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), using CAMS model data.")
    if not csv_path.is_file():
        st.warning(f"Results CSV not found: {csv_path}")
        st.info("Run run_all.py first, then refresh this page.")
        return
    raw = load_results_csv(str(csv_path))
    if raw.empty:
        st.info("The results file is empty.")
        return
    metadata = load_camera_metadata(str(info_path))
    table = enrich_results(raw, metadata)
    min_date, max_date = table["captured_at"].dt.date.min(), table["captured_at"].dt.date.max()
    with st.sidebar:
        selected_dates = st.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)
        camera_options = sorted(table["camera_id"].unique(), key=lambda value: int(value) if value.isdigit() else value)
        selected_cameras = st.multiselect("Cameras", camera_options, default=[])
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = end_date = selected_dates if not isinstance(selected_dates, tuple) else selected_dates[0]
    filtered = table[table["captured_at"].dt.date.between(start_date, end_date)].copy()
    if selected_cameras:
        filtered = filtered[filtered["camera_id"].isin(selected_cameras)]
    if filtered.empty:
        st.warning("No processed frames match the selected filters.")
        return
    summary = camera_summary(filtered)
    all_summary = camera_summary(table)
    highest = all_summary.loc[all_summary["average_density"].idxmax()]
    lowest = all_summary.loc[all_summary["average_density"].idxmin()]
    ratio_data = all_summary.dropna(subset=["motorcycle_car_ratio"])
    highest_ratio = ratio_data.loc[ratio_data["motorcycle_car_ratio"].idxmax()] if not ratio_data.empty else None
    lowest_ratio = ratio_data.loc[ratio_data["motorcycle_car_ratio"].idxmin()] if not ratio_data.empty else None

    cards = st.columns(4)
    cards[0].metric("CCTV cameras", f"{all_summary.camera_id.nunique():,}")
    cards[1].metric("Highest average density", f"{highest.average_density:.1f}%", highest.location)
    cards[2].metric("Lowest average density", f"{lowest.average_density:.1f}%", lowest.location)
    cards[3].metric("Highest motorcycle-to-car ratio", f"{highest_ratio.motorcycle_car_ratio:.2f}" if highest_ratio is not None else "Unavailable", highest_ratio.location if highest_ratio is not None else "")
    if lowest_ratio is not None:
        st.caption(f"Lowest motorcycle-to-car ratio: {lowest_ratio.motorcycle_car_ratio:.2f} at {lowest_ratio.location}.")
    st.divider()

    overview, environment, patterns, pedestrians, explorer = st.tabs(["Overview", "Traffic vs PM2.5", "Weekly patterns", "Pedestrians", "Camera explorer"])
    with overview:
        left, right = st.columns([1.25, 1])
        with left:
            st.subheader("Where traffic is concentrated")
            traffic_map(all_summary, metric="average_density", metric_title="Average density (%)", show_points=True)
            st.caption("The heatmap spreads each camera’s density value spatially to make road corridors easier to see. Each color category contains roughly 20% of cameras: ‘Least’ is the lowest fifth, not a single camera.")
        with right:
            st.subheader("Highest and lowest density locations")
            ranking = all_summary.sort_values("average_density", ascending=False).copy()
            ranking["label"] = ranking["camera_id"] + " · " + ranking["location"]
            chart = alt.Chart(ranking.head(10)).mark_bar().encode(
                x=alt.X("average_density:Q", title="Average density (%)"),
                y=alt.Y("label:N", sort="-x", title=None),
                color=alt.condition(alt.datum.average_density >= ranking.average_density.quantile(.75), alt.value("#b84432"), alt.value("#6586b4")),
                tooltip=["camera_id", "location", alt.Tooltip("average_density:Q", format=".1f")],
            ).properties(height=330)
            st.altair_chart(chart, width="stretch")
        st.subheader("Car-heavy vs motorcycle-heavy locations")
        comparison = all_summary.sort_values("motorcycle_car_ratio", ascending=False).head(12).copy()
        comparison["label"] = comparison["camera_id"] + " · " + comparison["location"]
        st.altair_chart(alt.Chart(comparison).transform_fold(
            ["average_cars", "average_motorcycles"], as_=["vehicle_type", "average_volume"]
        ).mark_bar().encode(
            y=alt.Y("label:N", sort="-x", title=None), x=alt.X("average_volume:Q", title="Average detections per frame"),
            color=alt.Color("vehicle_type:N", title="Vehicle group"),
            tooltip=[
                alt.Tooltip("camera_id:N", title="Camera"),
                alt.Tooltip("location:N", title="Location"),
                alt.Tooltip("vehicle_type:N", title="Vehicle group"),
                alt.Tooltip("average_volume:Q", title="Average volume", format=".2f"),
            ],
        ).properties(height=360), width="stretch")

    with environment:
        if not load_pm25:
            st.info("PM2.5 context is disabled in the sidebar.")
        else:
            coords = tuple((row.camera_id, row.latitude, row.longitude) for row in metadata.dropna(subset=["latitude", "longitude"]).itertuples() if row.camera_id in table.camera_id.unique())
            if not coords:
                st.warning("No camera coordinates are available for the PM2.5 join.")
            else:
                try:
                    with st.spinner("Loading hourly PM2.5 context…"):
                        pm25 = fetch_pm25(coords, min_date.isoformat(), max_date.isoformat())
                    traffic_hourly = filtered.assign(pm_hour=filtered["captured_at"].dt.floor("h"))
                    pm_hourly = pm25.assign(pm_hour=pm25["captured_at"].dt.floor("h"))[["camera_id", "pm_hour", "pm25"]]
                    env = traffic_hourly.merge(pm_hourly, on=["camera_id", "pm_hour"], how="left")
                    regression = regression_result(env)
                    st.subheader("Traffic and PM2.5")
                    if regression is None:
                        st.info("There was not enough overlapping traffic and PM2.5 data to fit a regression.")
                    else:
                        st.caption(f"Holdout R² = {regression['r2']:.2f} · Pearson correlation = {regression['correlation']:.2f}")
                        points = alt.Chart(regression["data"]).mark_circle(opacity=.35, size=38).encode(
                            x=alt.X("traffic_density_pct:Q", title="Average vehicle density (%)"),
                            y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
                            color=alt.Color("day_type:N", title="Day type") if "day_type" in regression["data"] else alt.value("#6586b4"),
                            tooltip=["camera_id", alt.Tooltip("traffic_density_pct:Q", format=".1f"), alt.Tooltip("pm25:Q", format=".1f")],
                        )
                        line = alt.Chart(regression["line"]).mark_line(color="#b84432", strokeWidth=3).encode(x="traffic_density_pct:Q", y="pm25_predicted:Q")
                        st.altair_chart((points + line).properties(height=360), width="stretch")
                        if regression["reliable"]:
                            st.info("This is an association between CCTV density and modelled PM2.5, not proof that traffic caused the pollution. Weather and regional pollution transport can affect both.")
                        else:
                            st.warning("The fitted relationship is weak on the holdout data, so this graph should be read as showing little or no useful traffic–PM2.5 relationship—not as evidence that traffic caused the pollution.")
                    st.caption("PM2.5 source: Open-Meteo Air Quality API, using CAMS model data. [Documentation](https://open-meteo.com/en/docs/air-quality-api) · [CAMS](https://atmosphere.copernicus.eu/) ")
                except requests.RequestException as error:
                    st.warning(f"PM2.5 data could not be loaded: {error}")

    with patterns:
        st.subheader("Weekday and weekend traffic")
        peak = filtered.groupby(["day_type", "hour"], as_index=False)["traffic_density_pct"].mean()
        st.altair_chart(alt.Chart(peak).mark_line(point=True).encode(
            x=alt.X("hour:Q", title="Hour of day", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("traffic_density_pct:Q", title="Mean density (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("day_type:N", title=None),
            tooltip=["day_type", "hour", alt.Tooltip("traffic_density_pct:Q", format=".1f")],
        ).properties(height=330), width="stretch")
        peak_rows = peak.loc[peak.groupby("day_type")["traffic_density_pct"].idxmax()]
        st.dataframe(peak_rows.rename(columns={"day_type": "Day type", "hour": "Peak hour", "traffic_density_pct": "Mean density (%)"}), hide_index=True, width="stretch")

        profile = filtered.pivot_table(index="camera_id", columns=["day_type", "hour"], values="traffic_density_pct", aggfunc="mean")
        if len(profile) >= 3:
            expected = pd.MultiIndex.from_product([["Weekday", "Weekend"], range(24)])
            profile = profile.reindex(columns=expected).fillna(profile.mean()).fillna(0)
            model = KMeans(n_clusters=min(3, len(profile)), n_init=10, random_state=42)
            camera_cluster = pd.DataFrame({
                "camera_id": profile.index.astype(str),
                "cluster": model.fit_predict(profile),
            }).merge(
                all_summary[["camera_id", "location", "average_density", "weekday_weekend_gap"]],
                on="camera_id", how="left",
            )
            differences = {cluster: model.cluster_centers_[cluster][:24].mean() - model.cluster_centers_[cluster][24:].mean() for cluster in range(model.n_clusters)}
            ordered = sorted(differences, key=differences.get)
            names = {ordered[0]: "Weekend hotspots", ordered[-1]: "Weekday work zones"}
            for cluster in range(model.n_clusters):
                names.setdefault(cluster, "Balanced pattern")
            camera_cluster["behavior"] = camera_cluster["cluster"].map(names)
            st.subheader("Camera behavior clusters")
            st.dataframe(camera_cluster.sort_values(["behavior", "average_density"], ascending=[True, False]), hide_index=True, width="stretch")
            heat = filtered.groupby(["weekday", "hour"], as_index=False)["traffic_density_pct"].mean()
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            st.subheader("Weekly traffic heatmap")
            st.altair_chart(alt.Chart(heat).mark_rect().encode(
                x=alt.X("hour:O", title="Hour"), y=alt.Y("weekday:N", sort=order, title=None),
                color=alt.Color("traffic_density_pct:Q", title="Density (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["weekday", "hour", alt.Tooltip("traffic_density_pct:Q", format=".1f")],
            ).properties(height=300), width="stretch")
        else:
            st.info("At least three cameras are needed for traffic-behavior clustering.")

    with pedestrians:
        st.subheader("Pedestrian insights")
        pedestrian_data = filtered.dropna(subset=["sidewalk_pedestrian_density_pct"]).copy()
        if pedestrian_data.empty:
            st.info("No pedestrian results are available for the selected filters. Rerun the batch workflow after enabling the background fallback.")
        else:
            ped_hourly = pedestrian_data.groupby(["day_type", "hour"], as_index=False)["sidewalk_pedestrian_density_pct"].mean()
            ped_camera = pedestrian_data.groupby(["camera_id", "location", "latitude", "longitude"], as_index=False).agg(
                average_pedestrian_density=("sidewalk_pedestrian_density_pct", "mean"),
                average_pedestrians=("sidewalk_pedestrian_count", "mean"),
                frames=("sidewalk_pedestrian_count", "size"),
            ).sort_values("average_pedestrian_density", ascending=False)
            ped_peak = ped_hourly.loc[ped_hourly.groupby("day_type")["sidewalk_pedestrian_density_pct"].idxmax()]
            ped_cards = st.columns(3)
            ped_cards[0].metric("Average pedestrian density", f"{pedestrian_data.sidewalk_pedestrian_density_pct.mean():.1f}%")
            ped_cards[1].metric("Busiest pedestrian hour", f"{int(ped_hourly.loc[ped_hourly.sidewalk_pedestrian_density_pct.idxmax(), 'hour']):02d}:00")
            ped_cards[2].metric("Highest pedestrian camera", str(ped_camera.iloc[0].camera_id), ped_camera.iloc[0].location)
            st.subheader("Where pedestrians are concentrated")
            traffic_map(
                ped_camera,
                metric="average_pedestrian_density",
                metric_title="Average pedestrian density (%)",
                show_points=True,
            )
            if pedestrian_view == "Pedestrian density":
                st.altair_chart(alt.Chart(ped_hourly).mark_line(point=True).encode(
                    x=alt.X("hour:Q", title="Hour of day", scale=alt.Scale(domain=[0, 23])),
                    y=alt.Y("sidewalk_pedestrian_density_pct:Q", title="Pedestrian density (%)", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("day_type:N", title=None),
                    tooltip=["day_type", "hour", alt.Tooltip("sidewalk_pedestrian_density_pct:Q", format=".1f")],
                ).properties(height=330), width="stretch")
            elif pedestrian_view == "Peak pedestrian hours":
                st.dataframe(ped_peak.rename(columns={"day_type": "Day type", "hour": "Peak hour", "sidewalk_pedestrian_density_pct": "Peak density (%)"}), hide_index=True, width="stretch")
                st.altair_chart(alt.Chart(ped_camera.head(15)).mark_bar().encode(
                    y=alt.Y("camera_id:N", sort="-x", title="Camera"),
                    x=alt.X("average_pedestrian_density:Q", title="Average pedestrian density (%)"),
                    tooltip=["camera_id", "location", alt.Tooltip("average_pedestrian_density:Q", format=".1f")],
                ).properties(height=360), width="stretch")
            else:
                st.altair_chart(alt.Chart(pedestrian_data).mark_circle(opacity=.35).encode(
                    x=alt.X("traffic_density_pct:Q", title="Vehicle density (%)"),
                    y=alt.Y("sidewalk_pedestrian_density_pct:Q", title="Pedestrian density (%)"),
                    color=alt.Color("day_type:N", title=None),
                    tooltip=["camera_id", "location", alt.Tooltip("traffic_density_pct:Q", format=".1f"), alt.Tooltip("sidewalk_pedestrian_density_pct:Q", format=".1f")],
                ).properties(height=360), width="stretch")
            st.caption("Pedestrian density uses the explicit sidewalk polygon when available; otherwise it uses the labeled background region. Road-area pedestrians should be inspected as possible anomalies, not automatically treated as confirmed jaywalking from ten-minute snapshots.")

    with explorer:
        st.subheader("Inspect a camera")
        camera_options = sorted(filtered["camera_id"].unique(), key=lambda value: int(value) if value.isdigit() else value)
        camera = st.selectbox("Camera angle", camera_options)
        selected = filtered[filtered["camera_id"] == camera].sort_values("captured_at")
        st.write(f"**{len(selected):,} processed frames** · {selected.iloc[0]['location']}")
        st.download_button("Download camera CSV", selected.to_csv(index=False).encode("utf-8-sig"), f"traffic_density_{camera}.csv", "text/csv")
        hourly_chart(selected, "road_density_pct", "Road and crosswalk density")
        image_name = st.selectbox("Inspect processed image", selected["image"].tolist())
        image_path = images_root / image_name
        if image_path.is_file():
            st.image(Image.open(image_path).convert("RGB"), caption=image_name, width="stretch")
        else:
            st.warning(f"Image not found: {image_path}")
    st.caption("CCTV counts are derived from the cleaned image set and saved batch results. PM2.5 is external modelled context and should be interpreted as correlation, not causation.")


if __name__ == "__main__":
    from dashboard import render_app

    render_app()
