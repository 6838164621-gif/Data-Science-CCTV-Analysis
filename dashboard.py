"""Insight-first Streamlit dashboard for the Bangkok CCTV study.

This module reads the processed CCTV results and the external CSV exports already
present in the project. It deliberately does not fabricate missing observations
or re-run the web collection jobs during a page refresh.
"""
import json
from math import cos, radians
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import requests
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


APP = Path(__file__).resolve().parent
PROJECT_ROOT = APP if (APP / "Data").is_dir() else APP.parent
RESULTS_PATH = APP / "traffic_density_all.csv"
INFO_PATH = PROJECT_ROOT / "Data" / "cctv_info.csv"
EXTERNAL_PATH = PROJECT_ROOT / "webscraped csvs"
IMAGE_ROOT = PROJECT_ROOT / "cctv_cleaner" / "automatic_results" / "cleaned_dataset" / "images"
LABEL_ROOT = PROJECT_ROOT / "Data" / "Labelme workflow" / "drafts"
PREDICTION_ROOTS = (
    PROJECT_ROOT / "segformer_no_sidewalk_training",
    PROJECT_ROOT / "segformer_labelme_training",
    PROJECT_ROOT / "segformer_test_results",
)

NAVY = "#18324B"
TEAL = "#177E89"
TEAL_LIGHT = "#E4F3F1"
INK = "#25364A"
MUTED = "#66768A"
RED = "#C84D55"
AMBER = "#D58A35"
BLUE = "#3568D4"
GREEN = "#3B8C73"
PAGE_BG = "#F5F7FA"
CARD_BG = "#FFFFFF"
BORDER = "#DDE5EE"
CHART_GREEN_RED_SCALE = [
    [0, "#2F7C5D"],
    [.25, "#64A97B"],
    [.5, "#DCAA3B"],
    [.75, "#DA6A45"],
    [1, "#BF3542"],
]
CHART_SERIES = [BLUE, NAVY, AMBER, RED, GREEN]
LEVEL_COLORS = {
    "Least": [47, 124, 93, 235],
    "Less": [100, 169, 123, 235],
    "Medium": [220, 170, 59, 235],
    "High": [218, 106, 69, 240],
    "Highest": [191, 53, 66, 245],
}
ZONE_COLORS = {
    "road": (55, 126, 184),
    "highway": (224, 142, 36),
    "sidewalk": (38, 166, 117),
    "crosswalk": (190, 72, 150),
    "background": (115, 115, 115),
}
ZONE_LABELS = ["road", "highway", "sidewalk", "crosswalk"]


def metric_range(table, metric):
    values = pd.to_numeric(table.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
    if values.empty:
        return 0.0, 1.0
    minimum, maximum = float(values.min()), float(values.max())
    if np.isclose(minimum, maximum):
        padding = max(abs(minimum) * .01, 1.0)
        return minimum - padding, maximum + padding
    return minimum, maximum


def gradient_color(value, minimum, maximum, alpha=235):
    if pd.isna(value):
        value = minimum
    position = np.clip((float(value) - minimum) / (maximum - minimum), 0.0, 1.0)
    for index in range(len(CHART_GREEN_RED_SCALE) - 1):
        left_stop, left_hex = CHART_GREEN_RED_SCALE[index]
        right_stop, right_hex = CHART_GREEN_RED_SCALE[index + 1]
        if position <= right_stop:
            fraction = (position - left_stop) / (right_stop - left_stop)
            left_rgb = tuple(int(left_hex[offset:offset + 2], 16) for offset in (1, 3, 5))
            right_rgb = tuple(int(right_hex[offset:offset + 2], 16) for offset in (1, 3, 5))
            return [
                round(left_rgb[channel] + fraction * (right_rgb[channel] - left_rgb[channel]))
                for channel in range(3)
            ] + [alpha]
    final_hex = CHART_GREEN_RED_SCALE[-1][1]
    return [int(final_hex[offset:offset + 2], 16) for offset in (1, 3, 5)] + [alpha]


def distribution_description(values):
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 3:
        return "not enough observations to describe the shape"
    skewness = float(clean.skew())
    if skewness > .5:
        shape = "right-skewed"
    elif skewness < -.5:
        shape = "left-skewed"
    else:
        shape = "roughly balanced"
    return f"{shape} (skewness {skewness:.2f})"


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError):
        return pd.DataFrame()


def local_datetime(values):
    parsed = pd.to_datetime(values, errors="coerce")
    try:
        if parsed.dt.tz is not None:
            return parsed.dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    except (AttributeError, TypeError, ValueError):
        pass
    return parsed


def add_time_parts(table, column):
    table = table.copy()
    if column not in table:
        table["local_time"] = pd.NaT
    else:
        table["local_time"] = local_datetime(table[column])
    table["date"] = table["local_time"].dt.date
    table["hour"] = table["local_time"].dt.hour
    table["day_type"] = table["local_time"].dt.dayofweek.map(
        lambda value: "Weekend" if pd.notna(value) and value >= 5 else "Weekday"
    )
    table["weekday"] = table["local_time"].dt.day_name()
    return table


def number_columns(table, columns):
    table = table.copy()
    for column in columns:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


@st.cache_data(show_spinner=False)
def load_context(results_path, info_path, external_path):
    traffic = read_csv(results_path)
    info = read_csv(info_path)
    if traffic.empty:
        return {"traffic": traffic, "info": info}

    traffic["camera_id"] = traffic["camera_id"].astype(str)
    traffic = add_time_parts(traffic, "captured_at")
    info["camera_id"] = info.get("camera_id", pd.Series(dtype=str)).astype(str)
    info["latitude"] = pd.to_numeric(info.get("latitude"), errors="coerce")
    info["longitude"] = pd.to_numeric(info.get("longitude"), errors="coerce")
    if "location_en" not in info:
        info["location_en"] = info.get("location", info["camera_id"])
    info["location_en"] = info["location_en"].fillna(info["camera_id"])
    metadata = info[["camera_id", "location_en", "latitude", "longitude"]].drop_duplicates("camera_id")
    traffic = traffic.merge(metadata, on="camera_id", how="left")
    traffic["location"] = traffic["location_en"].fillna("Camera " + traffic["camera_id"])

    count_columns = [
        "road_count", "highway_count", "road_max", "highway_max",
        "road_car", "crosswalk_car", "highway_car",
        "road_motorcycle", "crosswalk_motorcycle", "highway_motorcycle",
        "sidewalk_pedestrian_count", "sidewalk_pedestrian_max",
        "road_pedestrian_count", "crosswalk_pedestrian_count",
        "highway_pedestrian_count", "background_pedestrian_count",
        "road_density_pct", "highway_density_pct", "sidewalk_pedestrian_density_pct",
    ]
    traffic = number_columns(traffic, count_columns)
    for column in count_columns:
        if column not in traffic:
            traffic[column] = np.nan if "density" in column or "max" in column or "pedestrian" in column else 0.0
    traffic["traffic_count"] = traffic["road_count"].fillna(0) + traffic["highway_count"].fillna(0)
    denominator = traffic["road_max"].fillna(0) + traffic["highway_max"].fillna(0)
    traffic["traffic_density_pct"] = (
        100 * traffic["traffic_count"] / denominator.where(denominator > 0)
    ).fillna(0)
    car_columns = ["road_car", "crosswalk_car", "highway_car"]
    motorcycle_columns = ["road_motorcycle", "crosswalk_motorcycle", "highway_motorcycle"]
    traffic["car_volume"] = traffic[car_columns].fillna(0).sum(axis=1)
    # The batch workflow stores motorcycles with a 0.5 density weight. This
    # restores raw motorcycle detections for the motorcycle:car comparison.
    traffic["motorcycle_volume"] = traffic[motorcycle_columns].fillna(0).sum(axis=1).div(0.5)

    external_path = Path(external_path)
    files = {path.stem: read_csv(path) for path in external_path.glob("*.csv")} if external_path.is_dir() else {}
    for key, table in files.items():
        if "camera_id" in table:
            table["camera_id"] = table["camera_id"].astype(str)
        files[key] = table
    if "air_quality_modeled_hourly" in files:
        files["air_quality_modeled_hourly"] = add_time_parts(files["air_quality_modeled_hourly"], "observation_timestamp")
        files["air_quality_modeled_hourly"] = number_columns(files["air_quality_modeled_hourly"], ["pm25_ugm3"])
    if "image_weather" in files:
        files["image_weather"] = add_time_parts(files["image_weather"], "capture_timestamp")
        files["image_weather"] = number_columns(files["image_weather"], [
            "rain_mm", "precipitation_mm", "humidity_percent", "temperature_c",
            "cloud_cover_percent", "wind_speed_kmh",
        ])
    if "weather_hourly" in files:
        files["weather_hourly"] = add_time_parts(files["weather_hourly"], "timestamp")
    if "traffic_incidents" in files:
        files["traffic_incidents"] = add_time_parts(files["traffic_incidents"], "timestamp")
        files["traffic_incidents"] = number_columns(files["traffic_incidents"], [
            "latitude", "longitude", "distance_to_camera_m", "fatalities", "total_injuries",
        ])
    if "flood_risk" in files:
        files["flood_risk"] = number_columns(files["flood_risk"], [
            "latitude", "longitude", "distance_to_camera_m", "nearest_camera_id",
        ])
    if "nearby_places" in files:
        files["nearby_places"] = number_columns(files["nearby_places"], ["latitude", "longitude", "distance_m"])
    if "historical_events" in files:
        files["historical_events"]["start_date"] = pd.to_datetime(files["historical_events"]["start_date"], errors="coerce")
        files["historical_events"]["end_date"] = pd.to_datetime(files["historical_events"]["end_date"], errors="coerce")
    if "school_calendar" in files:
        files["school_calendar"]["start_date"] = pd.to_datetime(files["school_calendar"]["start_date"], errors="coerce")
        files["school_calendar"]["end_date"] = pd.to_datetime(files["school_calendar"]["end_date"], errors="coerce")
    if "calendar" in files:
        files["calendar"]["date"] = pd.to_datetime(files["calendar"]["date"], errors="coerce")
    sources = files.get("data_sources_quality", pd.DataFrame())
    return {"traffic": traffic, "info": info, "files": files, "sources": sources}


def camera_summary(table):
    if table.empty:
        return pd.DataFrame()

    def mean_if(day_type):
        return lambda values: values[table.loc[values.index, "day_type"].eq(day_type)].mean()

    result = table.groupby(["camera_id", "location", "latitude", "longitude"], dropna=False).agg(
        average_density=("traffic_density_pct", "mean"),
        average_cars=("car_volume", "mean"),
        average_motorcycles=("motorcycle_volume", "mean"),
        weekday_density=("traffic_density_pct", mean_if("Weekday")),
        weekend_density=("traffic_density_pct", mean_if("Weekend")),
        frames=("traffic_density_pct", "size"),
    ).reset_index()
    result["weekday_weekend_gap"] = result["weekday_density"] - result["weekend_density"]
    result["motorcycle_car_ratio"] = result["average_motorcycles"].div(result["average_cars"].where(result["average_cars"] > 0))
    return result


def sorted_camera_ids(values):
    return sorted(values, key=lambda value: int(value) if str(value).isdigit() else str(value))


@st.cache_data(show_spinner=False)
def load_labelme_annotation(camera_id):
    """Load the saved manual polygons for one camera angle."""
    path = LABEL_ROOT / f"{camera_id}.json"
    if not path.is_file():
        matches = sorted(LABEL_ROOT.rglob(f"{camera_id}.json"))
        path = matches[0] if matches else path
    if not path.is_file():
        return {}, None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), path
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}, path


def manual_zone_overlay(image, annotation, selected_labels, opacity):
    """Render the existing LabelMe polygons over a selected CCTV frame."""
    if image is None or not annotation:
        return image
    image = image.convert("RGB")
    source_width = float(annotation.get("imageWidth") or image.width)
    source_height = float(annotation.get("imageHeight") or image.height)
    scale_x, scale_y = image.width / source_width, image.height / source_height
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    for shape in annotation.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        points = shape.get("points") or []
        if label not in selected_labels or len(points) < 3:
            continue
        scaled = [(int(x * scale_x), int(y * scale_y)) for x, y in points]
        color = ZONE_COLORS.get(label, (90, 90, 90))
        fill = (*color, int(max(0.05, min(float(opacity), 0.9)) * 255))
        draw.polygon(scaled, fill=fill, outline=(*color, 255), width=3)
        x_values, y_values = zip(*scaled)
        draw.text((min(x_values) + 4, min(y_values) + 4), label, fill=(*color, 255))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def existing_segformer_mask(camera_id):
    """Find a saved SegFormer visualization; never run inference here."""
    for root in PREDICTION_ROOTS:
        if not root.is_dir():
            continue
        for pattern in (f"camera_{camera_id}_prediction_mask.png", f"{camera_id}_prediction_mask.png"):
            matches = sorted(root.rglob(pattern))
            if matches:
                return matches[0]
    return None


def pedestrian_camera_summary(table):
    if table.empty:
        return pd.DataFrame()
    table = table.copy()
    for column in ["sidewalk_pedestrian_density_pct", "sidewalk_pedestrian_count"]:
        if column not in table:
            table[column] = np.nan
    result = table.groupby(["camera_id", "location", "latitude", "longitude"], dropna=False).agg(
        average_pedestrian_density=("sidewalk_pedestrian_density_pct", "mean"),
        average_pedestrians=("sidewalk_pedestrian_count", "mean"),
        frames=("sidewalk_pedestrian_count", "size"),
    ).reset_index()
    return result


def hourly_pedestrians(table):
    if table.empty:
        return pd.DataFrame()
    columns = ["sidewalk_pedestrian_density_pct", "sidewalk_pedestrian_count", "traffic_density_pct"]
    table = table.copy()
    for column in columns:
        if column not in table:
            table[column] = np.nan
    return table.groupby(["date", "hour", "day_type"], as_index=False).agg(
        pedestrian_density_pct=("sidewalk_pedestrian_density_pct", "mean"),
        pedestrian_count=("sidewalk_pedestrian_count", "mean"),
        traffic_density_pct=("traffic_density_pct", "mean"),
        frames=("sidewalk_pedestrian_count", "size"),
    )


def apply_filters(table, date_range, hour_range, cameras):
    if table.empty:
        return table
    start_date, end_date = date_range
    selected = table[table["date"].between(start_date, end_date)].copy()
    selected = selected[selected["hour"].between(hour_range[0], hour_range[1])]
    if cameras:
        selected = selected[selected["camera_id"].isin(cameras)]
    return selected


def level_columns(table, metric, scale_table=None):
    table = table.copy()
    scale_minimum, scale_maximum = metric_range(scale_table if scale_table is not None else table, metric)
    table["metric_value"] = pd.to_numeric(table[metric], errors="coerce").fillna(scale_minimum)
    normalized = ((table["metric_value"] - scale_minimum) / (scale_maximum - scale_minimum)).clip(0, 1)
    table["traffic_level"] = pd.cut(
        normalized,
        bins=[0, .2, .4, .6, .8, 1],
        labels=["Least", "Less", "Medium", "High", "Highest"],
        include_lowest=True,
    ).astype(str)
    table["color"] = table["metric_value"].map(
        lambda value: gradient_color(value, scale_minimum, scale_maximum)
    )
    return table


@st.cache_data(ttl=604800, show_spinner=False)
def fetch_osm_roads(coords):
    if not coords:
        return pd.DataFrame(columns=["path", "highway", "name"])
    latitudes = [item[1] for item in coords]
    longitudes = [item[2] for item in coords]
    south, north = min(latitudes) - .015, max(latitudes) + .015
    west, east = min(longitudes) - .015, max(longitudes) + .015
    query = f"""
    [out:json][timeout:30];
    way[highway~\"motorway|trunk|primary|secondary|tertiary|unclassified|residential\"]
      ({south},{west},{north},{east});
    out geom;
    """
    try:
        response = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            headers={"User-Agent": "Bangkok-CCTV-Traffic-Intelligence/1.0"},
            timeout=35,
        )
        response.raise_for_status()
    except requests.RequestException:
        return pd.DataFrame(columns=["path", "highway", "name"])
    rows = []
    for element in response.json().get("elements", []):
        geometry = element.get("geometry", [])
        if len(geometry) >= 2:
            tags = element.get("tags", {})
            rows.append({
                "path": [[point["lon"], point["lat"]] for point in geometry],
                "highway": tags.get("highway", "road"),
                "name": tags.get("name", "Unnamed road"),
            })
    return pd.DataFrame(rows)


def assign_roads_to_cameras(roads, locations):
    if roads.empty or locations.empty:
        return pd.DataFrame()
    cameras = list(locations[[
        "camera_id", "location", "latitude", "longitude", "metric_value", "traffic_level", "color",
    ]].itertuples(index=False))
    lon_scale = 111320 * cos(radians(float(locations["latitude"].mean())))
    selected = []
    for road in roads.itertuples(index=False):
        best, distance = None, float("inf")
        for camera in cameras:
            distance_to_camera = min(
                (((lat - camera.latitude) * 111320) ** 2 + ((lon - camera.longitude) * lon_scale) ** 2) ** .5
                for lon, lat in road.path
            )
            if distance_to_camera < distance:
                best, distance = camera, distance_to_camera
        if best is not None and distance <= 250:
            selected.append({
                "path": road.path, "highway": road.highway, "name": road.name,
                "camera_id": best.camera_id, "location": best.location,
                "metric_value": best.metric_value, "traffic_level": best.traffic_level,
                "color": best.color,
            })
    return pd.DataFrame(selected)


def render_camera_map(summary, metric, metric_title, height=450):
    if summary.empty:
        st.info("No camera coordinates match the current filters.")
        return
    locations = summary.dropna(subset=["latitude", "longitude"]).copy()
    if locations.empty:
        st.info("Camera coordinates are unavailable for this selection.")
        return
    locations = level_columns(locations, metric, scale_table=summary)
    coords = tuple((row.camera_id, float(row.latitude), float(row.longitude)) for row in locations.itertuples())
    roads = fetch_osm_roads(coords)
    layers = []
    if not roads.empty:
        layers.append(pdk.Layer(
            "PathLayer", data=roads, get_path="path", get_color=[115, 125, 135, 120],
            width_min_pixels=1, pickable=False,
        ))
        road_segments = assign_roads_to_cameras(roads, locations)
        if not road_segments.empty:
            layers.append(pdk.Layer(
                "PathLayer", data=road_segments, get_path="path", get_color="color",
                get_width=8, width_units="pixels", width_min_pixels=3, width_max_pixels=14,
                min_zoom=11.0, pickable=True,
            ))
    layers.append(pdk.Layer(
        "ScatterplotLayer", data=locations,
        get_position="[longitude, latitude]", get_radius=350,
        get_fill_color="color", get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=2, max_zoom=11.2, pickable=True,
    ))
    view = pdk.ViewState(
        latitude=float(locations["latitude"].mean()),
        longitude=float(locations["longitude"].mean()), zoom=10.5,
    )
    st.pydeck_chart(pdk.Deck(
        map_style=None, initial_view_state=view, layers=layers,
        tooltip={"html": f"<b>{{camera_id}}</b><br/>{{location}}<br/>{metric_title}: {{{metric}}}<br/>Level: {{traffic_level}}"},
    ), height=height, width="stretch")
    if roads.empty:
        st.caption("OpenStreetMap road geometry was unavailable; camera points remain available.")
    else:
        st.caption("Zoom out for camera points and zoom in for colored road segments. Road geometry © OpenStreetMap contributors.")
def render_simple_map(camera, places=None, incidents=None, flood=None, height=420):
    layers = []
    center = pd.DataFrame([camera])
    layers.append(pdk.Layer(
        "ScatterplotLayer", data=center, get_position="[longitude, latitude]",
        get_radius=260, get_fill_color=[15, 118, 110, 240], get_line_color=[255, 255, 255, 255],
        line_width_min_pixels=2, pickable=True,
    ))
    if places is not None and not places.empty:
        places = places.dropna(subset=["latitude", "longitude"]).copy()
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=places, get_position="[longitude, latitude]",
            get_radius=75, get_fill_color=[212, 154, 42, 210], pickable=True,
        ))
    if incidents is not None and not incidents.empty:
        incidents = incidents.dropna(subset=["latitude", "longitude"]).copy()
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=incidents, get_position="[longitude, latitude]",
            get_radius=130, get_fill_color=[194, 65, 58, 220], pickable=True,
        ))
    if flood is not None and not flood.empty:
        flood = flood.dropna(subset=["latitude", "longitude"]).copy()
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=flood, get_position="[longitude, latitude]",
            get_radius=110, get_fill_color=[70, 105, 165, 170], pickable=True,
        ))
    view = pdk.ViewState(latitude=float(camera["latitude"]), longitude=float(camera["longitude"]), zoom=13)
    st.pydeck_chart(pdk.Deck(
        map_style=None, initial_view_state=view, layers=layers,
        tooltip={"html": "<b>{place_name}</b><br/>{place_category}<br/>Distance: {distance_m} m"},
    ), height=height, width="stretch")


def finish_chart(fig, height=350):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12, r=12, t=88, b=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", color=INK),
        legend=dict(
            orientation="h", y=1.16, yanchor="bottom", x=0, xanchor="left",
            font=dict(color=INK),
            title=dict(font=dict(color=INK)),
        ),
    )
    fig.update_xaxes(color=INK, tickfont=dict(color=INK), title_font=dict(color=INK), gridcolor="#D9E2EC")
    fig.update_yaxes(color=INK, tickfont=dict(color=INK), title_font=dict(color=INK), gridcolor="#D9E2EC")
    fig.update_coloraxes(colorbar=dict(
        tickfont=dict(color=INK),
        title_font=dict(color=INK),
    ))
    return fig


def hourly_traffic(table):
    return table.groupby(["date", "hour", "day_type"], as_index=False).agg(
        traffic_density_pct=("traffic_density_pct", "mean"),
        car_volume=("car_volume", "mean"), motorcycle_volume=("motorcycle_volume", "mean"),
        frames=("traffic_density_pct", "size"),
    )


def hourly_weather(context, table):
    weather = context["files"].get("image_weather", pd.DataFrame())
    if weather.empty:
        return pd.DataFrame()
    weather = weather[weather["camera_id"].isin(table["camera_id"].unique())].copy()
    weather = weather.groupby(["camera_id", "date", "hour"], as_index=False).agg(
        rain_mm=("rain_mm", "mean"), precipitation_mm=("precipitation_mm", "mean"),
        humidity_percent=("humidity_percent", "mean"), temperature_c=("temperature_c", "mean"),
        cloud_cover_percent=("cloud_cover_percent", "mean"), wind_speed_kmh=("wind_speed_kmh", "mean"),
    )
    traffic = table.groupby(["camera_id", "date", "hour"], as_index=False).agg(
        traffic_density_pct=("traffic_density_pct", "mean"), car_volume=("car_volume", "mean"),
    )
    return traffic.merge(weather, on=["camera_id", "date", "hour"], how="inner")


def hourly_pm(context, table):
    pm = context["files"].get("air_quality_modeled_hourly", pd.DataFrame())
    if pm.empty:
        return pd.DataFrame()
    pm = pm[pm["camera_id"].isin(table["camera_id"].unique())]
    pm = pm.groupby(["camera_id", "date", "hour"], as_index=False)["pm25_ugm3"].mean()
    traffic = table.groupby(["camera_id", "date", "hour"], as_index=False).agg(
        traffic_density_pct=("traffic_density_pct", "mean"), car_volume=("car_volume", "mean"),
    )
    return traffic.merge(pm, on=["camera_id", "date", "hour"], how="inner")


def regression_summary(table, x, y):
    data = table[[x, y]].dropna()
    if len(data) < 10 or data[x].nunique() < 2:
        return None
    train, test = train_test_split(data, test_size=.25, random_state=42)
    model = LinearRegression().fit(train[[x]], train[y])
    predicted = model.predict(test[[x]])
    correlation = data[x].corr(data[y])
    line_x = np.linspace(float(data[x].min()), float(data[x].max()), 50)
    line = pd.DataFrame({x: line_x, y: model.predict(line_x.reshape(-1, 1))})
    return {
        "data": data, "line": line, "r2": r2_score(test[y], predicted),
        "correlation": correlation, "slope": float(model.coef_[0]), "n": len(data),
    }


def camera_event_distances(camera, events):
    if events.empty or "venue_latitude" not in events:
        return pd.DataFrame()
    events = events.dropna(subset=["venue_latitude", "venue_longitude"]).copy()
    lat1, lon1 = radians(float(camera["latitude"])), radians(float(camera["longitude"]))
    lat2 = np.radians(events["venue_latitude"].astype(float))
    lon2 = np.radians(events["venue_longitude"].astype(float))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    events["distance_m"] = 6371000 * 2 * np.arcsin(np.sqrt(a))
    return events.sort_values("distance_m")


def inject_style():
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {PAGE_BG}; color: {INK}; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{ background: {CARD_BG}; border-right: 1px solid {BORDER}; }}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding: .8rem .7rem .65rem; }}
        [data-testid="stSidebar"] * {{ color: {INK} !important; }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: {INK} !important; }}
        [data-testid="stSidebar"] [data-testid="stButton"] > button {{
            width: 100%; min-height: 2rem; justify-content: flex-start; text-align: left;
            border: 1px solid transparent; border-radius: 10px; background: transparent;
            color: {INK} !important; padding: .3rem .65rem; font-weight: 500;
        }}
        [data-testid="stSidebar"] [data-testid="stButton"] > button:hover {{ background: #EEF3FF; border-color: #D7E2FF; color: {BLUE} !important; }}
        [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {{ background: #E7EEFF; border-color: #C9D8FF; color: {BLUE} !important; font-weight: 700; }}
        [data-testid="stSidebar"] [data-testid="baseButton-primary"] {{ background: #E7EEFF !important; border-color: #C9D8FF !important; color: {BLUE} !important; font-weight: 700 !important; }}
        [data-testid="stSidebar"] [data-testid="baseButton-primary"] * {{ color: {BLUE} !important; -webkit-text-fill-color: {BLUE} !important; }}
        [data-testid="stSidebar"] .st-key-sidebar-overview {{ background: #F0F2F5; border: 1px solid #E1E6EC; border-radius: 12px; padding: .3rem .45rem .5rem; margin: .1rem 0 .45rem; }}
        [data-testid="stSidebar"] [data-testid="stExpander"] {{ background: #FAFBFD; border: 1px solid {BORDER}; border-radius: 10px; }}
        [data-testid="stSidebar"] [data-testid="stExpander"] summary {{ color: {NAVY} !important; font-weight: 700; }}
        [data-testid="stAppViewContainer"] {{ color: {INK}; }}
        [data-testid="stAppViewContainer"] [data-testid="stMetric"] {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 14px; padding: 15px 16px; min-height: 105px; box-shadow: 0 2px 8px rgba(24, 50, 75, .035); }}
        [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
        [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"] *,
        [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"] p {{ color: {MUTED} !important; -webkit-text-fill-color: {MUTED} !important; font-size: .76rem !important; text-transform: uppercase; letter-spacing: .045em; }}
        [data-testid="stAppViewContainer"] [data-testid="stMetricValue"],
        [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] *,
        [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] div,
        [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] p {{ color: {NAVY} !important; -webkit-text-fill-color: {NAVY} !important; font-size: 1.42rem !important; line-height: 1.18 !important; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere !important; }}
        [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"],
        [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"] * {{ color: {TEAL} !important; -webkit-text-fill-color: {TEAL} !important; font-size: .78rem !important; }}
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
        [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {{ color: {INK} !important; }}
        [data-testid="stAppViewContainer"] [data-testid="stDataFrame"],
        [data-testid="stAppViewContainer"] [data-testid="stTable"] {{ color: {INK} !important; }}
        [data-testid="stAppViewContainer"] [data-testid="stDataFrame"] [role="gridcell"],
        [data-testid="stAppViewContainer"] [data-testid="stDataFrame"] [role="columnheader"] {{ color: {INK} !important; background: white !important; }}
        [data-testid="stAppViewContainer"] label {{ color: {INK} !important; }}
        [data-testid="stAppViewContainer"] [class*="caption"],
        [data-testid="stAppViewContainer"] [class*="Caption"] {{ color: {INK} !important; }}
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h1 *,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h2 *,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h3 * {{ color: {NAVY} !important; -webkit-text-fill-color: {NAVY} !important; letter-spacing: -0.02em; }}
        .intel-kicker {{ color: {BLUE}; font-size: .72rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .25rem; }}
        .intel-subtitle {{ color: {MUTED}; font-size: 1rem; margin-top: -12px; margin-bottom: 1.1rem; }}
        .insight-box {{ background: {TEAL_LIGHT}; border-left: 4px solid {TEAL}; padding: 14px 18px; border-radius: 10px; margin: 12px 0 18px; color: {INK}; }}
        .chart-summary {{ background: #EEF3FF; border: 1px solid #C9D8FF; border-left: 5px solid {BLUE}; padding: 12px 16px; border-radius: 10px; margin: 10px 0 20px; color: {INK}; font-size: .94rem; line-height: 1.45; }}
        .chart-summary b {{ color: {NAVY}; }}
        .source-note {{ color: {MUTED}; font-size: .82rem; }}
        .sidebar-brand {{ color: {NAVY}; font-size: 1rem; font-weight: 800; letter-spacing: .02em; line-height: 1.2; margin: .15rem 0 .55rem; }}
        .sidebar-section {{ color: {MUTED}; font-size: .68rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin: .72rem 0 .12rem; }}
        .map-legend {{ display: flex; flex-wrap: nowrap; align-items: center; gap: .85rem; margin: .25rem 0 .5rem; color: {INK}; font-size: .8rem; white-space: nowrap; }}
        .map-legend-item {{ display: inline-flex; align-items: center; gap: .28rem; }}
        .map-legend-item i {{ display: inline-block; width: .62rem; height: .62rem; border-radius: 50%; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_controls(context):
    traffic = context["traffic"]
    min_date, max_date = traffic["date"].min(), traffic["date"].max()
    camera_options = sorted_camera_ids(traffic["camera_id"].dropna().unique())
    with st.sidebar:
        st.markdown("<div class='sidebar-brand'>BANGKOK TRAFFIC<br/>INTELLIGENCE</div>", unsafe_allow_html=True)
        page = st.session_state.get("dashboard_page", "Project Overview")
        sections = [
            ("OVERVIEW", ["Project Overview", "Traffic Patterns"]),
            ("CAMERAS", ["Camera Explorer", "Segmentation & Zones"]),
            ("PEDESTRIANS", ["Pedestrian Analysis"]),
            ("EXTERNAL RESOURCES", ["External Context", "External Factors"]),
            ("REFERENCE", ["Sources & Methodology"]),
        ]
        for section, options in sections:
            if section == "OVERVIEW":
                with st.container(key="sidebar-overview"):
                    st.markdown(f"<div class='sidebar-section'>{section}</div>", unsafe_allow_html=True)
                    for option in options:
                        if st.button(option, key=f"nav_{option}", type="primary" if page == option else "secondary", width="stretch"):
                            st.session_state["dashboard_page"] = option
                            st.rerun()
            else:
                st.markdown(f"<div class='sidebar-section'>{section}</div>", unsafe_allow_html=True)
                for option in options:
                    if st.button(option, key=f"nav_{option}", type="primary" if page == option else "secondary", width="stretch"):
                        st.session_state["dashboard_page"] = option
                        st.rerun()
        st.markdown("<div class='sidebar-section'>FILTERS</div>", unsafe_allow_html=True)
        with st.expander("Study period", expanded=True):
            dates = st.date_input("Dates", (min_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(dates, tuple) and len(dates) == 2:
            date_range = dates
        elif isinstance(dates, list) and len(dates) == 2:
            date_range = (dates[0], dates[1])
        else:
            date_range = (dates, dates)
        with st.expander("Capture time", expanded=False):
            hours = st.slider("Hours", 0, 23, (0, 23))
        with st.expander("Camera selection", expanded=False):
            selected_cameras = st.multiselect("Camera IDs", camera_options, help="Leave empty to include all camera angles.")
        st.caption("These filters apply across the dashboard. Density is normalized per camera; it is not road throughput.")
    return page, date_range, hours, selected_cameras


def page_header(kicker, title, subtitle):
    st.markdown(f"<div class='intel-kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<div class='intel-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def render_overall_traffic_pattern(filtered):
    st.subheader("Overall traffic pattern")
    daily = filtered.groupby("date", as_index=False).agg(
        density=("traffic_density_pct", "mean"),
        frames=("traffic_density_pct", "size"),
    )
    if daily.empty:
        st.info("No daily traffic rows match the current filters.")
        return
    daily["day_type"] = np.where(pd.to_datetime(daily["date"]).dt.dayofweek >= 5, "Weekend", "Weekday")
    daily["date_label"] = pd.to_datetime(daily["date"]).map(lambda value: f"{value:%b} {value.day}")
    fig = px.bar(
        daily, x="date_label", y="density", color="day_type",
        category_orders={"date_label": daily["date_label"].tolist(), "day_type": ["Weekday", "Weekend"]},
        color_discrete_map={"Weekday": BLUE, "Weekend": AMBER},
        hover_data={"frames": ":,", "density": ":.1f", "day_type": True, "date_label": False},
        labels={"density": "Mean normalized density (%)", "date_label": "Date", "day_type": "Day type"},
    )
    fig.update_traces(marker_line_color="white", marker_line_width=1.4, opacity=.92)
    fig.update_layout(bargap=.32, hovermode="x unified")
    fig = finish_chart(fig, 320)
    fig.update_layout(
        margin=dict(l=60, r=20, t=102, b=48),
        legend=dict(
            orientation="h", y=1.16, x=0, yanchor="bottom",
            bgcolor="rgba(255,255,255,.78)", bordercolor=BORDER, borderwidth=1,
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    highest = daily.loc[daily["density"].idxmax()]
    lowest = daily.loc[daily["density"].idxmin()]
    highest_date = pd.Timestamp(highest["date"])
    lowest_date = pd.Timestamp(lowest["date"])
    st.markdown(
        f"<div class='chart-summary'><b>Summary:</b> The selected period is highest on {highest_date:%b} {highest_date.day} "
        f"at <b>{highest.density:.1f}%</b> and lowest on {lowest_date:%b} {lowest_date.day} at "
        f"<b>{lowest.density:.1f}%</b>. Weekend bars are amber and weekday bars are blue.</div>",
        unsafe_allow_html=True,
    )


def render_overview(context, filtered, full):
    page_header("PROJECT OVERVIEW", "Bangkok Traffic Intelligence", "Understanding urban mobility through computer vision and contextual data")
    summary = camera_summary(filtered)
    sources = context["sources"]
    available_sources = int(sources["status"].eq("available").sum()) if not sources.empty and "status" in sources else 0
    highest = summary.loc[summary["average_density"].idxmax()] if not summary.empty else None
    lowest = summary.loc[summary["average_density"].idxmin()] if not summary.empty else None
    ratio = summary.dropna(subset=["motorcycle_car_ratio"])
    ratio_high = ratio.loc[ratio["motorcycle_car_ratio"].idxmax()] if not ratio.empty else None
    overview_minimum, overview_maximum = metric_range(summary, "average_density")
    period_start = pd.Timestamp(filtered.date.min())
    period_end = pd.Timestamp(filtered.date.max())
    period_label = f"{period_start:%d %b} – {period_end:%d %b %Y}"
    cards = st.columns(4)
    cards[0].metric("CCTV camera angles", f"{filtered.camera_id.nunique():,}", f"of {full.camera_id.nunique():,} total", delta_color="off")
    cards[1].metric("Analyzed CCTV frames", f"{len(filtered):,}", f"of {len(full):,} total", delta_color="off")
    cards[2].metric("Study period", period_label)
    cards[3].metric("Context sources", f"{available_sources} / {len(sources)}", "available sources")
    if highest is not None:
        st.markdown(
            f"<div class='insight-box'><b>What stands out:</b> camera <b>{highest.camera_id}</b> ({highest.location}) has the highest mean normalized vehicle density at <b>{highest.average_density:.1f}%</b>. "
            f"The lowest is camera <b>{lowest.camera_id}</b> at <b>{lowest.average_density:.1f}%</b>. "
            + (f"The highest motorcycle-to-car ratio is <b>{ratio_high.motorcycle_car_ratio:.2f}:1</b> at camera <b>{ratio_high.camera_id}</b>." if ratio_high is not None else "Motorcycle-to-car ratios are unavailable.")
            + "</div>", unsafe_allow_html=True,
        )
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Where camera-measured density is concentrated")
        render_camera_map(summary, "average_density", "Average CCTV vehicle density (%)")
    with right:
        st.subheader("Camera density ranking")
        sort_direction = st.selectbox("Sort camera density", ["Descending", "Ascending"], key="overview_density_sort")
        ranking = summary.sort_values("average_density", ascending=sort_direction == "Ascending").head(10).copy()
        ranking["camera_label"] = ranking["camera_id"] + " · " + ranking["location"].str.slice(0, 28)
        camera_order = ranking["camera_label"].astype(str).tolist()
        fig = px.bar(
            ranking, x="average_density", y="camera_label", orientation="h",
            color="average_density", range_color=[overview_minimum, overview_maximum],
            color_continuous_scale=CHART_GREEN_RED_SCALE,
            category_orders={"camera_label": camera_order},
            labels={"average_density": "Mean density (%)", "camera_label": "Camera angle"},
            hover_data={"location": True, "average_density": ":.1f"},
        )
        fig.update_yaxes(categoryorder="array", categoryarray=camera_order, autorange="reversed")
        fig.update_traces(marker_line_color="white", marker_line_width=1.0, opacity=.92, width=.58)
        fig = finish_chart(fig, max(390, len(ranking) * 28))
        fig.update_layout(margin=dict(l=88, r=24, t=88, b=44), bargap=.28)
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("The map and charts summarize detections in sampled CCTV images. They do not establish road throughput or congestion without calibrated flow data.")


def render_camera_explorer(context, filtered, full):
    page_header("CAMERA EXPLORER", "Inspect one CCTV angle", "Combine the image evidence with nearby environmental and geographic context")
    camera_ids = sorted_camera_ids(filtered["camera_id"].unique())
    if not camera_ids:
        st.info("No cameras match the current filters.")
        return
    camera_id = st.selectbox("Camera angle", camera_ids, format_func=lambda value: f"Camera {value}")
    selected = filtered[filtered["camera_id"].eq(camera_id)].sort_values("local_time")
    summary = camera_summary(selected)
    if summary.empty:
        st.info("No processed rows are available for this camera in the selected period.")
        return
    row = summary.iloc[0]
    weather = hourly_weather(context, selected)
    pm = hourly_pm(context, selected)
    hourly_density = selected.groupby(["date", "hour"], as_index=False)["traffic_density_pct"].mean()
    metrics = st.columns(4)
    metrics[0].metric("Mean normalized density", f"{row.average_density:.1f}%")
    metrics[1].metric("Cars per frame", f"{row.average_cars:.2f}")
    metrics[2].metric("Motorcycles per frame", f"{row.average_motorcycles:.2f}")
    metrics[3].metric("Frames in selection", f"{int(row.frames):,}")
    if not hourly_density.empty:
        highest_time = hourly_density.loc[hourly_density["traffic_density_pct"].idxmax()]
        lowest_time = hourly_density.loc[hourly_density["traffic_density_pct"].idxmin()]
        time_cards = st.columns(2)
        time_cards[0].metric(
            "Most congested time*",
            f"{pd.Timestamp(highest_time['date']):%d %b} · {int(highest_time['hour']):02d}:00",
            f"{highest_time['traffic_density_pct']:.1f}% normalized density",
        )
        time_cards[1].metric(
            "Least congested time*",
            f"{pd.Timestamp(lowest_time['date']):%d %b} · {int(lowest_time['hour']):02d}:00",
            f"{lowest_time['traffic_density_pct']:.1f}% normalized density",
        )
        st.caption("*These are the highest and lowest mean density periods for the selected camera and filters; they are not calibrated congestion or travel-time measurements.")
    st.markdown(f"**{row.location}** · {row.latitude:.5f}, {row.longitude:.5f}")
    left, right = st.columns([1.05, 1.2])
    with left:
        st.subheader("Camera location")
        render_camera_map(summary, "average_density", "Average density (%)", height=390)
    with right:
        st.subheader("CCTV frame preview")
        image_names = selected["image"].dropna().tolist()
        if image_names:
            image_name = st.selectbox("Frame", image_names, format_func=lambda value: Path(value).name)
            image_path = IMAGE_ROOT / image_name
            if image_path.is_file():
                st.image(Image.open(image_path).convert("RGB"), caption=Path(image_name).name, use_container_width=True)
            else:
                st.warning(f"Image not found in the cleaned image folder: {image_path}")
        else:
            st.info("No image filename is available for this selection.")
    st.subheader("Camera time series")
    hourly = hourly_density.copy()
    hourly["hour_label"] = hourly["date"].astype(str) + " " + hourly["hour"].astype(str).str.zfill(2) + ":00"
    fig = px.bar(
        hourly, x="hour_label", y="traffic_density_pct",
        labels={"hour_label": "Local hour", "traffic_density_pct": "Normalized density (%)"},
        hover_data={"traffic_density_pct": ":.1f"},
    )
    fig.update_traces(marker_color=BLUE, marker_line_color="white", marker_line_width=0.8, opacity=.9)
    fig = finish_chart(fig, 330)
    fig.update_layout(bargap=.16)
    fig.update_xaxes(tickangle=-45)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    ext = context["files"].get("camera_external_features", pd.DataFrame())
    ext_row = ext[ext["camera_id"].eq(camera_id)] if not ext.empty and "camera_id" in ext else pd.DataFrame()
    if not ext_row.empty:
        ext_row = ext_row.iloc[0]
        st.subheader("Nearby context")
        a, b, c, d = st.columns(4)
        a.metric("Schools within 500 m", _format_value(ext_row.get("schools_within_500m")))
        b.metric("Bus stops within 500 m", _format_value(ext_row.get("bus_stops_within_500m")))
        c.metric("Traffic signals within 300 m", _format_value(ext_row.get("traffic_signals_within_300m")))
        d.metric("Flood-risk locations within 500 m", _format_value(ext_row.get("flood_risk_locations_within_500m")))
        st.caption("Facility and road values are static or proximity-based OSM/BMA context; they are not verified descriptions of every visible scene.")
    detail_left, detail_right = st.columns(2)
    with detail_left:
        st.subheader("Weather and air quality")
        weather_widgets = st.columns(3)
        weather_widgets[0].metric("Mean temperature", f"{weather.temperature_c.mean():.1f} °C" if not weather.empty else "Unavailable")
        weather_widgets[1].metric("Rainfall total", f"{weather.rain_mm.sum():.1f} mm" if not weather.empty else "Unavailable")
        weather_widgets[2].metric("Mean modeled PM2.5", f"{pm.pm25_ugm3.mean():.1f} µg/m³" if not pm.empty else "Unavailable")
        if weather.empty and pm.empty:
            st.info("No matched local weather or modeled PM2.5 rows are available.")
    with detail_right:
        incidents = context["files"].get("traffic_incidents", pd.DataFrame())
        if not incidents.empty:
            incidents = incidents[(incidents.get("nearest_camera_id") == float(camera_id)) & (incidents["distance_to_camera_m"] <= 1000)]
        st.subheader("Nearby recorded incidents")
        if incidents is not None and not incidents.empty:
            st.dataframe(incidents[["date", "time", "road_name", "distance_to_camera_m", "total_injuries"]], hide_index=True, use_container_width=True)
        else:
            st.caption("No incident record is within 1 km by the saved proximity match. Missing records do not prove that no incident occurred.")


def render_traffic_patterns(context, filtered):
    page_header("TRAFFIC PATTERNS", "When and where density changes", "Compare normalized image-based vehicle density across time, camera angles and vehicle groups")
    summary = camera_summary(filtered)
    if summary.empty:
        st.info("No traffic rows match the current filters.")
        return
    peak = filtered.groupby(["day_type", "hour"], as_index=False)["traffic_density_pct"].mean()
    left, right = st.columns([1.2, 1])
    with left:
        fig = px.line(peak, x="hour", y="traffic_density_pct", color="day_type", markers=True, labels={"traffic_density_pct": "Mean normalized density (%)", "hour": "Hour of day", "day_type": "Day type"}, color_discrete_map={"Weekday": NAVY, "Weekend": AMBER})
        st.plotly_chart(finish_chart(fig, 360), use_container_width=True, config={"displayModeBar": False})
    with right:
        peak_rows = peak.loc[peak.groupby("day_type")["traffic_density_pct"].idxmax()].copy()
        peak_rows["hour"] = peak_rows["hour"].map(lambda value: f"{int(value):02d}:00")
        st.dataframe(peak_rows.rename(columns={"day_type": "Day type", "hour": "Peak hour", "traffic_density_pct": "Mean density (%)"}), hide_index=True, use_container_width=True)
        st.caption("Peak periods describe the highest mean density in this selected sample, not measured queue length or travel delay.")
    render_overall_traffic_pattern(filtered)
    st.subheader("Weekly density heatmap")
    weekly = filtered.groupby(["weekday", "hour"], as_index=False).agg(
        traffic_density_pct=("traffic_density_pct", "mean"),
        frames=("traffic_density_pct", "size"),
        cameras=("camera_id", "nunique"),
    )
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    hour_order = list(range(6, 22))
    complete_hours = pd.MultiIndex.from_product([order, hour_order], names=["weekday", "hour"])
    weekly = weekly.set_index(["weekday", "hour"]).reindex(complete_hours).reset_index()
    weekly["hour_label"] = weekly["hour"].map(lambda value: f"{int(value):02d}:00")
    weekly["frames"] = weekly["frames"].fillna(0).astype(int)
    weekly["cameras"] = weekly["cameras"].fillna(0).astype(int)
    traffic_heatmap_minimum, traffic_heatmap_maximum = metric_range(weekly, "traffic_density_pct")
    fig = px.density_heatmap(
        weekly, x="hour_label", y="weekday", z="traffic_density_pct",
        category_orders={"weekday": order, "hour_label": [f"{hour:02d}:00" for hour in hour_order]},
        range_color=[traffic_heatmap_minimum, traffic_heatmap_maximum], color_continuous_scale=CHART_GREEN_RED_SCALE,
        labels={"traffic_density_pct": "Density (%)", "hour_label": "Hour", "weekday": "Day"},
        hover_data={"frames": ":,", "cameras": ":,", "traffic_density_pct": ":.1f"},
    )
    fig.update_layout(width=1040)
    fig.update_xaxes(tickangle=-45)
    heatmap_column = st.columns([.2, 4.4, .2])[1]
    with heatmap_column:
        st.plotly_chart(finish_chart(fig, 600), use_container_width=True, config={"displayModeBar": False})
    st.subheader("Camera behavior clusters")
    profile = filtered.pivot_table(index="camera_id", columns=["day_type", "hour"], values="traffic_density_pct", aggfunc="mean")
    if len(profile) >= 3:
        expected = pd.MultiIndex.from_product([["Weekday", "Weekend"], range(24)])
        profile = profile.reindex(columns=expected).fillna(profile.mean()).fillna(0)
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=min(3, len(profile)), n_init=10, random_state=42)
        clustered = pd.DataFrame({"camera_id": profile.index.astype(str), "cluster": model.fit_predict(profile)})
        clustered = clustered.merge(summary[["camera_id", "location", "average_density", "weekday_weekend_gap"]], on="camera_id", how="left")
        gaps = {cluster: model.cluster_centers_[cluster][:24].mean() - model.cluster_centers_[cluster][24:].mean() for cluster in range(model.n_clusters)}
        ordered = sorted(gaps, key=gaps.get)
        names = {ordered[0]: "Weekend hotspot pattern", ordered[-1]: "Weekday work-zone pattern"}
        clustered["behavior"] = clustered["cluster"].map(lambda value: names.get(value, "Balanced pattern"))
        st.dataframe(clustered.sort_values(["behavior", "average_density"], ascending=[True, False]), hide_index=True, use_container_width=True)
        st.caption("Clusters summarize similar weekday/weekend hourly profiles. They are descriptive groupings, not labels of land use or purpose.")
    else:
        st.info("At least three cameras are needed for behavior clustering.")
    st.subheader("Average density by camera angle")
    sort_direction = st.selectbox("Sort average density", ["Descending", "Ascending"], key="vehicle_comparison_sort")
    summary_ranked = summary.sort_values("average_density", ascending=sort_direction == "Ascending")
    visible = summary_ranked.copy()
    camera_order = visible["camera_id"].astype(str).tolist()
    density_minimum, density_maximum = metric_range(summary, "average_density")
    fig = px.bar(
        visible, x="camera_id", y="average_density", color="average_density",
        category_orders={"camera_id": camera_order},
        labels={"average_density": "Average normalized density (%)", "camera_id": "Camera angle"},
        range_color=[density_minimum, density_maximum], color_continuous_scale=CHART_GREEN_RED_SCALE,
        hover_data={"location": True, "average_density": ":.1f", "frames": ":,"},
    )
    fig.update_xaxes(categoryorder="array", categoryarray=camera_order, tickangle=-60, tickfont=dict(size=9), showgrid=False)
    fig.update_traces(marker_line_color="white", marker_line_width=.6, opacity=.92, width=.72)
    fig = finish_chart(fig, 520)
    fig.update_layout(margin=dict(l=62, r=24, t=88, b=112), bargap=.08)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    highest_vehicle = visible.loc[visible["average_density"].idxmax()]
    lowest_vehicle = visible.loc[visible["average_density"].idxmin()]
    st.markdown("#### Vehicle-density highlights")
    highlight_left, highlight_right = st.columns(2)
    with highlight_left:
        st.metric("Highest average density", f"Camera {highest_vehicle.camera_id}", f"{highest_vehicle.average_density:.1f}%", delta_color="off")
        st.caption(str(highest_vehicle.location))
    with highlight_right:
        st.metric("Lowest average density", f"Camera {lowest_vehicle.camera_id}", f"{lowest_vehicle.average_density:.1f}%", delta_color="off")
        st.caption(str(lowest_vehicle.location))
    st.markdown(
        f"<div class='chart-summary'><b>Summary:</b> Across all {len(visible)} selected camera angles, camera "
        f"<b>{highest_vehicle.camera_id}</b> has the highest average density at <b>{highest_vehicle.average_density:.1f}%</b>, "
        f"while camera <b>{lowest_vehicle.camera_id}</b> has the lowest at <b>{lowest_vehicle.average_density:.1f}%</b>. "
        f"The sorted distribution is <b>{distribution_description(visible['average_density'])}</b>. "
        "Averages use the selected date and capture-hour filters.</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Motorcycle-to-car ratio by camera angle")
    ratio_sort_direction = st.selectbox("Sort motorcycle : car ratio", ["Descending", "Ascending"], key="motorcycle_ratio_sort")
    ratio_minimum, ratio_maximum = metric_range(summary, "motorcycle_car_ratio")
    ratio_ranked = summary.dropna(subset=["motorcycle_car_ratio"]).copy()
    ratio_ranked = ratio_ranked.sort_values("motorcycle_car_ratio", ascending=ratio_sort_direction == "Ascending")
    if ratio_ranked.empty:
        st.info("No motorcycle-to-car ratios are available for the selected filters.")
        return
    ratio_order = ratio_ranked["camera_id"].astype(str).tolist()
    ratio_fig = px.bar(
        ratio_ranked, x="camera_id", y="motorcycle_car_ratio", color="motorcycle_car_ratio",
        category_orders={"camera_id": ratio_order},
        labels={"motorcycle_car_ratio": "Motorcycles per car", "camera_id": "Camera angle"},
        range_color=[ratio_minimum, ratio_maximum], color_continuous_scale=CHART_GREEN_RED_SCALE,
        hover_data={
            "location": True, "motorcycle_car_ratio": ":.2f",
            "average_density": ":.1f", "average_cars": ":.2f", "average_motorcycles": ":.2f",
        },
    )
    ratio_fig.update_xaxes(categoryorder="array", categoryarray=ratio_order, tickangle=-60, tickfont=dict(size=9), showgrid=False)
    ratio_fig.update_traces(marker_line_color="white", marker_line_width=.6, opacity=.92, width=.72)
    ratio_fig = finish_chart(ratio_fig, 520)
    ratio_fig.update_layout(
        margin=dict(l=62, r=24, t=88, b=112), bargap=.08,
        coloraxis_colorbar=dict(title="Motorcycles : cars"),
    )
    st.plotly_chart(ratio_fig, use_container_width=True, config={"displayModeBar": False})
    ratio_high = ratio_ranked.loc[ratio_ranked["motorcycle_car_ratio"].idxmax()]
    ratio_low = ratio_ranked.loc[ratio_ranked["motorcycle_car_ratio"].idxmin()]
    st.markdown(
        f"<div class='chart-summary'><b>Summary:</b> Across all {len(ratio_ranked)} selected camera angles, camera "
        f"<b>{ratio_high.camera_id}</b> has the highest motorcycle-to-car ratio at "
        f"<b>{ratio_high.motorcycle_car_ratio:.2f}:1</b>, while camera <b>{ratio_low.camera_id}</b> has the lowest at "
        f"<b>{ratio_low.motorcycle_car_ratio:.2f}:1</b>. The ratio uses the selected rows and is sorted "
        f"{ratio_sort_direction.lower()}. The sorted distribution is <b>{distribution_description(ratio_ranked['motorcycle_car_ratio'])}</b>.</div>",
        unsafe_allow_html=True,
    )


def render_segmentation_zones(context, full):
    page_header(
        "SEGMENTATION & ZONES",
        "Inspect the saved camera regions",
        "Compare manual LabelMe polygons with SegFormer masks that already exist on disk",
    )
    annotation_ids = sorted_camera_ids({path.stem for path in LABEL_ROOT.rglob("*.json") if path.stem.isdigit()}) if LABEL_ROOT.is_dir() else []
    if not annotation_ids:
        st.info(f"No camera JSON files were found in {LABEL_ROOT}.")
        return
    camera_id = st.selectbox("Camera angle", annotation_ids, format_func=lambda value: f"Camera {value}", key="segmentation_camera")
    selected = full[full["camera_id"].eq(camera_id)].sort_values("local_time")
    image_names = selected["image"].dropna().tolist() if not selected.empty else []
    image_names = [name for name in image_names if (IMAGE_ROOT / name).is_file()]
    if not image_names:
        st.warning(f"No cleaned frame for camera {camera_id} was found under {IMAGE_ROOT}.")
        return
    image_name = st.selectbox("CCTV frame", image_names, format_func=lambda value: Path(value).name, key="segmentation_frame")
    image_path = IMAGE_ROOT / image_name
    try:
        source = Image.open(image_path).convert("RGB")
    except OSError as error:
        st.error(f"Could not open the selected frame: {error}")
        return
    annotation, annotation_path = load_labelme_annotation(camera_id)
    available_labels = sorted({str(shape.get("label", "")).lower() for shape in annotation.get("shapes", []) if shape.get("label")})
    selected_labels = st.multiselect(
        "Manual zone classes to display",
        [label for label in ZONE_LABELS if label in available_labels] or ZONE_LABELS,
        default=[label for label in ZONE_LABELS if label in available_labels],
        key="segmentation_labels",
    )
    opacity = st.slider("Manual overlay opacity", 0.10, 0.80, 0.35, 0.05, key="segmentation_opacity")
    manual = manual_zone_overlay(source, annotation, selected_labels, opacity)
    prediction_path = existing_segformer_mask(camera_id)
    left, right = st.columns(2)
    with left:
        st.subheader("Manual LabelMe zones")
        st.image(manual, caption=f"Manual polygons · {Path(image_name).name}", use_container_width=True)
        if annotation_path:
            st.caption(f"Source annotation: {annotation_path}")
    with right:
        st.subheader("Saved SegFormer mask")
        if prediction_path:
            st.image(Image.open(prediction_path), caption=f"Existing mask · {prediction_path.parent.name}", use_container_width=True)
            st.caption("This is a saved training-output visualization. This page does not run SegFormer or create a new mask.")
        else:
            st.info("No saved SegFormer prediction mask was found for this camera angle.")
            st.caption("Train or export a mask separately, then place its existing prediction-mask PNG in one of the project SegFormer output folders.")
    shape_counts = pd.Series(available_labels).value_counts().rename_axis("label").reset_index(name="polygons") if available_labels else pd.DataFrame()
    meta_left, meta_right = st.columns([1, 2])
    with meta_left:
        st.metric("Manual polygons", len(annotation.get("shapes", [])))
    with meta_right:
        if not shape_counts.empty:
            st.dataframe(shape_counts, hide_index=True, use_container_width=True)
    if camera_id == "915":
        st.info("Camera 915 is a special case: its sidewalk label includes additional park/residential space, so interpret pedestrian-area totals in that camera with care.")
    st.caption("Manual polygons are the regions used by the traffic batch. The SegFormer image is shown for review only and is not substituted into the current analysis.")


def render_pedestrian_analysis(context, filtered, full):
    page_header(
        "PEDESTRIAN ANALYSIS",
        "Where pedestrian activity appears",
        "Review miscellaneous pedestrian activity and time patterns alongside vehicle density",
    )
    pedestrian = pedestrian_camera_summary(filtered)
    if pedestrian.empty:
        st.info("No pedestrian rows match the current filters.")
        return
    hourly = hourly_pedestrians(filtered)
    tabs = st.tabs(["Overview", "Time patterns", "Pedestrians vs vehicles", "Zone inspector"])
    with tabs[0]:
        cards = st.columns(4)
        mean_density = pedestrian["average_pedestrian_density"].mean()
        busiest = pedestrian.loc[pedestrian["average_pedestrian_density"].idxmax()]
        cards[0].metric("Camera angles", f"{pedestrian.camera_id.nunique():,}")
        cards[1].metric("Mean pedestrian density", f"{mean_density:.1f}%" if pd.notna(mean_density) else "Unavailable")
        cards[2].metric("Busiest camera", f"{busiest.camera_id}", f"{busiest.average_pedestrian_density:.1f}% normalized density" if pd.notna(busiest.average_pedestrian_density) else None)
        cards[3].metric("Frames in selection", f"{len(filtered):,}")
        left, right = st.columns([1.3, 1])
        with left:
            st.subheader("Pedestrian density by camera")
            render_camera_map(pedestrian, "average_pedestrian_density", "Average pedestrian density (%)")
        with right:
            st.subheader("Pedestrian density ranking")
            sort_direction = st.selectbox("Sort pedestrian density", ["Descending", "Ascending"], key="pedestrian_density_sort")
            ranking = pedestrian.sort_values("average_pedestrian_density", ascending=sort_direction == "Ascending").head(12).copy()
            camera_order = ranking["camera_id"].astype(str).tolist()
            pedestrian_minimum, pedestrian_maximum = metric_range(pedestrian, "average_pedestrian_density")
            fig = px.bar(
                ranking,
                x="average_pedestrian_density", y="camera_id", orientation="h",
                category_orders={"camera_id": camera_order},
                labels={"average_pedestrian_density": "Mean pedestrian density (%)", "camera_id": "Camera angle"},
                color="average_pedestrian_density", range_color=[pedestrian_minimum, pedestrian_maximum],
                color_continuous_scale=CHART_GREEN_RED_SCALE,
                hover_data={"location": True, "average_pedestrian_density": ":.1f", "frames": ":,"},
            )
            fig.update_yaxes(categoryorder="array", categoryarray=camera_order, autorange="reversed")
            fig.update_traces(marker_line_color="white", marker_line_width=1.0, opacity=.92, width=.58)
            fig = finish_chart(fig, max(390, len(ranking) * 28))
            fig.update_layout(margin=dict(l=88, r=24, t=88, b=44), bargap=.28)
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        if not hourly.empty and hourly["pedestrian_density_pct"].notna().any():
            trend = hourly.dropna(subset=["pedestrian_density_pct"])
            fig = px.bar(
                trend, x="hour", y="pedestrian_density_pct", color="day_type", barmode="group",
                category_orders={"hour": list(range(24)), "day_type": ["Weekday", "Weekend"]},
                labels={"pedestrian_density_pct": "Mean pedestrian density (%)", "hour": "Hour of day", "day_type": "Day type"},
                color_discrete_map={"Weekday": NAVY, "Weekend": AMBER},
            )
            st.plotly_chart(finish_chart(fig, 300), use_container_width=True, config={"displayModeBar": False})
        st.caption("Pedestrian detections are treated as miscellaneous activity in the final analysis. The values are not interpreted as reliable road, sidewalk, crosswalk or highway classifications.")
    with tabs[1]:
        st.subheader("Pedestrian time patterns")
        if hourly.empty or not hourly["pedestrian_density_pct"].notna().any():
            st.info("Pedestrian density values are not available for the selected rows.")
        else:
            trend = hourly.dropna(subset=["pedestrian_density_pct"])
            fig = px.bar(
                trend, x="hour", y="pedestrian_density_pct", color="day_type", barmode="group",
                category_orders={"hour": list(range(24)), "day_type": ["Weekday", "Weekend"]},
                labels={"pedestrian_density_pct": "Mean normalized pedestrian density (%)", "hour": "Hour of day", "day_type": "Day type"},
                color_discrete_map={"Weekday": NAVY, "Weekend": AMBER},
            )
            st.plotly_chart(finish_chart(fig, 360), use_container_width=True, config={"displayModeBar": False})
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            hour_order = list(range(6, 22))
            weekly = filtered.groupby(["weekday", "hour"], as_index=False).agg(
                sidewalk_pedestrian_density_pct=("sidewalk_pedestrian_density_pct", "mean"),
                frames=("sidewalk_pedestrian_density_pct", "size"),
            )
            complete_hours = pd.MultiIndex.from_product([order, hour_order], names=["weekday", "hour"])
            weekly = weekly.set_index(["weekday", "hour"]).reindex(complete_hours).reset_index()
            weekly["hour_label"] = weekly["hour"].map(lambda value: f"{int(value):02d}:00")
            weekly["frames"] = weekly["frames"].fillna(0).astype(int)
            pedestrian_heatmap_minimum, pedestrian_heatmap_maximum = metric_range(weekly, "sidewalk_pedestrian_density_pct")
            if weekly["sidewalk_pedestrian_density_pct"].notna().any():
                fig = px.density_heatmap(
                    weekly, x="hour_label", y="weekday", z="sidewalk_pedestrian_density_pct",
                    category_orders={"weekday": order, "hour_label": [f"{hour:02d}:00" for hour in hour_order]},
                    range_color=[pedestrian_heatmap_minimum, pedestrian_heatmap_maximum], color_continuous_scale=CHART_GREEN_RED_SCALE,
                    labels={"sidewalk_pedestrian_density_pct": "Pedestrian density (%)", "hour_label": "Hour", "weekday": "Day"},
                    hover_data={"frames": ":,", "sidewalk_pedestrian_density_pct": ":.1f"},
                )
                fig.update_layout(width=1040)
                fig.update_xaxes(tickangle=-45)
                heatmap_column = st.columns([.2, 4.4, .2])[1]
                with heatmap_column:
                    st.plotly_chart(finish_chart(fig, 600), use_container_width=True, config={"displayModeBar": False})
            peak = trend.loc[trend.groupby("day_type")["pedestrian_density_pct"].idxmax()].copy()
            peak["hour"] = peak["hour"].map(lambda value: f"{int(value):02d}:00")
            st.dataframe(peak.rename(columns={"day_type": "Day type", "hour": "Peak hour", "pedestrian_density_pct": "Mean density (%)"})[["Day type", "Peak hour", "Mean density (%)"]], hide_index=True, use_container_width=True)
    with tabs[2]:
        st.subheader("Pedestrian activity compared with vehicles")
        comparison = hourly.dropna(subset=["pedestrian_density_pct", "traffic_density_pct"]).copy()
        if comparison.empty:
            st.info("There are not enough overlapping pedestrian and vehicle density rows for comparison.")
        else:
            correlation = comparison["pedestrian_density_pct"].corr(comparison["traffic_density_pct"])
            a, b = st.columns(2)
            a.metric("Matched time periods", f"{len(comparison):,}")
            b.metric("Correlation", f"{correlation:.2f}" if pd.notna(correlation) else "Unavailable")
            fig = px.scatter(
                comparison, x="traffic_density_pct", y="pedestrian_density_pct", color="day_type",
                hover_data=["date", "hour"], labels={"traffic_density_pct": "Vehicle density (%)", "pedestrian_density_pct": "Pedestrian density (%)", "day_type": "Day type"},
                color_discrete_map={"Weekday": NAVY, "Weekend": AMBER},
            )
            st.plotly_chart(finish_chart(fig, 380), use_container_width=True, config={"displayModeBar": False})
            st.caption("A correlation here describes co-movement in this sampled dataset; it does not show that vehicles caused pedestrian activity or the reverse.")
    with tabs[3]:
        st.subheader("Inspect one camera zone and frame")
        camera_ids = sorted_camera_ids(filtered["camera_id"].unique())
        camera_id = st.selectbox("Camera angle", camera_ids, format_func=lambda value: f"Camera {value}", key="pedestrian_inspector_camera")
        selected = filtered[filtered["camera_id"].eq(camera_id)].sort_values("local_time")
        frame_names = [name for name in selected["image"].dropna().tolist() if (IMAGE_ROOT / name).is_file()]
        if not frame_names:
            st.info("No source frame is available for this camera in the cleaned image folder.")
        else:
            frame_name = st.selectbox("Frame", frame_names, format_func=lambda value: Path(value).name, key="pedestrian_inspector_frame")
            source = Image.open(IMAGE_ROOT / frame_name).convert("RGB")
            annotation, annotation_path = load_labelme_annotation(camera_id)
            overlay = manual_zone_overlay(source, annotation, ZONE_LABELS, .30)
            left, right = st.columns(2)
            with left:
                st.image(source, caption=Path(frame_name).name, use_container_width=True)
            with right:
                st.image(overlay, caption="Saved manual regions", use_container_width=True)
            st.caption(f"Annotation: {annotation_path if annotation_path else 'not found'}. Saved polygons are shown for visual reference; pedestrian detections are treated as miscellaneous activity in the final analysis.")


def _format_value(value):
    return "Unavailable" if pd.isna(value) else f"{value:.0f}"


def render_external_context(context, filtered):
    page_header("EXTERNAL FACTORS & TRAFFIC PATTERNS", "Add context to the CCTV signal", "Explore weather, air quality, geography, risk, incidents and recorded events without treating them as automatic explanations")
    files = context["files"]
    sources = context["sources"]
    available = int(sources["status"].eq("available").sum()) if not sources.empty and "status" in sources else 0
    cards = st.columns(4)
    cards[0].metric("Available source groups", available)
    cards[1].metric("External CSV files", len(files))
    cards[2].metric("Cameras with context", int(files.get("camera_external_features", pd.DataFrame()).get("camera_id", pd.Series(dtype=str)).nunique()))
    cards[3].metric("Study dates covered", f"{filtered.date.min()} → {filtered.date.max()}")
    category = st.selectbox("Choose a context category", ["Weather conditions", "Modeled air quality", "Nearby facilities", "Road infrastructure", "Flood susceptibility", "Traffic incidents", "Calendar, schools and events"])
    if category == "Weather conditions":
        weather = hourly_weather(context, filtered)
        st.subheader("Weather matched to CCTV capture hours")
        if weather.empty:
            st.info("No matched weather rows are available.")
            return
        metric = st.selectbox("Weather variable", ["temperature_c", "rain_mm", "humidity_percent", "cloud_cover_percent", "wind_speed_kmh"], format_func=lambda value: {"temperature_c": "Temperature (°C)", "rain_mm": "Rainfall (mm)", "humidity_percent": "Relative humidity (%)", "cloud_cover_percent": "Cloud cover (%)", "wind_speed_kmh": "Wind speed (km/h)"}[value])
        trend = weather.groupby(["date", "hour"], as_index=False)[metric].mean()
        trend["time"] = pd.to_datetime(trend["date"].astype(str) + " " + trend["hour"].astype(str) + ":00")
        fig = px.bar(
            trend, x="time", y=metric,
            labels={metric: metric.replace("_", " ").title(), "time": "Local time"},
            hover_data={metric: ":.2f"},
        )
        fig.update_traces(marker_color=BLUE, marker_line_color="white", marker_line_width=0.8, opacity=.9)
        fig = finish_chart(fig, 340)
        fig.update_layout(bargap=.16)
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        comparison = weather.assign(rain_group=np.where(weather["rain_mm"] > 0, "Rain present", "No rain")).groupby("rain_group", as_index=False).agg(mean_density=("traffic_density_pct", "mean"), frames=("traffic_density_pct", "size"))
        st.subheader("Density by rainfall condition")
        fig = px.bar(
            comparison, x="rain_group", y="mean_density", color="rain_group",
            category_orders={"rain_group": ["No rain", "Rain present"]},
            hover_data={"frames": ":,", "mean_density": ":.1f"},
            labels={"rain_group": "Hourly rainfall condition", "mean_density": "Mean normalized density (%)"},
            color_discrete_map={"Rain present": AMBER, "No rain": BLUE},
        )
        fig.update_traces(marker_line_color="white", marker_line_width=1.5, opacity=.92, width=.48)
        fig = finish_chart(fig, 340)
        fig.update_layout(
            margin=dict(l=70, r=24, t=104, b=58), bargap=.56,
            legend=dict(
                orientation="h", y=1.16, x=0, yanchor="bottom",
                bgcolor="rgba(255,255,255,.78)", bordercolor=BORDER, borderwidth=1,
            ),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Weather comes from the saved Open-Meteo historical weather export matched to the nearest camera grid and hour; it is not a station measurement at each camera.")
    elif category == "Modeled air quality":
        pm = hourly_pm(context, filtered)
        if pm.empty:
            st.info("No modeled PM2.5 rows are available.")
            return
        pm_trend = pm.groupby(["date", "hour"], as_index=False)["pm25_ugm3"].mean()
        pm_trend["time"] = pd.to_datetime(pm_trend["date"].astype(str) + " " + pm_trend["hour"].astype(str) + ":00")
        fig = px.line(pm_trend, x="time", y="pm25_ugm3", markers=True, labels={"pm25_ugm3": "Modeled PM2.5 (µg/m³)", "time": "Local time"})
        fig.update_traces(line_color=BLUE, marker_color=BLUE)
        st.plotly_chart(finish_chart(fig, 330), use_container_width=True, config={"displayModeBar": False})
        camera_pm = pm.groupby("camera_id", as_index=False)["pm25_ugm3"].mean().merge(camera_summary(filtered)[["camera_id", "location", "latitude", "longitude"]], on="camera_id", how="left")
        camera_pm = camera_pm.rename(columns={"pm25_ugm3": "average_pm25"})
        render_camera_map(camera_pm.rename(columns={"average_pm25": "metric_for_map"}), "metric_for_map", "Average modeled PM2.5 (µg/m³)")
        st.caption("This is modeled PM2.5 from the saved Open-Meteo/CAMS export, not a direct monitoring-station reading. Spatial variation is shown as contextual evidence.")
    elif category == "Nearby facilities":
        places = files.get("nearby_places", pd.DataFrame())
        if places.empty:
            st.info("No nearby-place data is available.")
            return
        camera_ids = sorted_camera_ids(filtered.camera_id.unique())
        camera_id = st.selectbox("Camera", camera_ids, key="facility_camera")
        radius = st.slider("Proximity radius (m)", 100, 2000, 500, step=100, key="facility_radius")
        categories = sorted(places["place_category"].dropna().unique())
        selected_categories = st.multiselect("Facility categories", categories, default=categories, key="facility_categories")
        selected_places = places[(places.camera_id == camera_id) & (places.distance_m <= radius) & places.place_category.isin(selected_categories)].copy()
        info = context["info"].set_index("camera_id").loc[camera_id]
        st.write(f"**{len(selected_places):,} facilities** within {radius:,} m of camera {camera_id}.")
        left, right = st.columns([1.2, 1])
        with left:
            render_simple_map({"latitude": info.latitude, "longitude": info.longitude}, places=selected_places)
        with right:
            if selected_places.empty:
                st.info("No facilities match this category and radius.")
            else:
                breakdown = selected_places.groupby("place_category", as_index=False).size().rename(columns={"size": "facilities"})
                fig = px.bar(breakdown.sort_values("facilities"), x="facilities", y="place_category", orientation="h", labels={"place_category": "Category", "facilities": "Count"}, color_discrete_sequence=[BLUE])
                st.plotly_chart(finish_chart(fig, 350), use_container_width=True, config={"displayModeBar": False})
                st.dataframe(selected_places[["place_name", "place_category", "distance_m"]].head(20), hide_index=True, use_container_width=True)
        st.caption("Facility counts apply the selected camera, radius and category filters. Many OSM place names are missing in the source export.")
    elif category == "Road infrastructure":
        road = files.get("camera_external_features", pd.DataFrame())
        if road.empty:
            st.info("No camera road-context data is available.")
            return
        road = road.merge(camera_summary(filtered)[["camera_id", "average_density", "location"]], on="camera_id", how="left")
        st.subheader("Mapped road characteristics")
        st.caption("These are nearest OSM features and proximity counts; they are not a manual verification of every CCTV frame.")
        left, right = st.columns(2)
        with left:
            counts = road["osm_highway_class"].fillna("Unclassified").value_counts().reset_index()
            counts.columns = ["road_class", "cameras"]
            fig = px.bar(counts, x="cameras", y="road_class", orientation="h", labels={"road_class": "Nearest OSM class", "cameras": "Cameras"}, color_discrete_sequence=[BLUE])
            st.plotly_chart(finish_chart(fig, 330), use_container_width=True, config={"displayModeBar": False})
        with right:
            comparison = road.dropna(subset=["average_density"]).copy()
            comparison["road_class"] = comparison["osm_highway_class"].fillna("Unclassified")
            fig = px.box(comparison, x="road_class", y="average_density", points="all", labels={"road_class": "Nearest OSM class", "average_density": "Mean normalized density (%)"})
            fig.update_traces(marker_color=BLUE, line_color=BLUE)
            st.plotly_chart(finish_chart(fig, 330), use_container_width=True, config={"displayModeBar": False})
    elif category == "Flood susceptibility":
        flood = files.get("flood_risk", pd.DataFrame())
        if flood.empty:
            st.info("No flood-risk data is available.")
            return
        matched = flood.dropna(subset=["nearest_camera_id"]).query("distance_to_camera_m <= 500")
        cards = st.columns(3)
        cards[0].metric("Risk locations", f"{len(flood):,}")
        cards[1].metric("Within 500 m of a camera", f"{len(matched):,}")
        cards[2].metric("Cameras represented", f"{matched.nearest_camera_id.nunique():,}")
        camera_summary_flood = camera_summary(filtered)
        render_camera_map(camera_summary_flood, "average_density", "Average density (%)")
        st.dataframe(matched[["risk_location_name", "district", "nearest_camera_id", "distance_to_camera_m", "status_detail"]].head(30), hide_index=True, use_container_width=True)
        st.caption("These are recorded flood-risk locations from BMA open data, not confirmed flooding during the CCTV study period.")
    elif category == "Traffic incidents":
        incidents = files.get("traffic_incidents", pd.DataFrame())
        if incidents.empty:
            st.info("No traffic-incident data is available.")
            return
        incidents = incidents.dropna(subset=["latitude", "longitude"])
        cards = st.columns(3)
        cards[0].metric("Incident records with coordinates", f"{len(incidents):,}")
        cards[1].metric("Nearest-camera matches", f"{incidents.nearest_camera_id.notna().sum():,}")
        cards[2].metric("Total reported injuries", f"{incidents.total_injuries.fillna(0).sum():.0f}")
        st.subheader("Recorded incidents during the study period")
        render_simple_map({"latitude": 13.7563, "longitude": 100.5018}, incidents=incidents)
        st.dataframe(incidents[["date", "time", "road_name", "incident_type", "nearest_camera_id", "distance_to_camera_m", "total_injuries"]].sort_values("date"), hide_index=True, use_container_width=True)
        st.caption("TRAMS records are geographically matched by proximity only. Missing incident records do not prove that no incident occurred at a camera.")
    else:
        st.subheader("Recorded calendar and event context")
        events = files.get("historical_events", pd.DataFrame())
        sports = files.get("sports_events", pd.DataFrame())
        promotions = files.get("mall_promotions", pd.DataFrame())
        if not events.empty:
            timeline = events[["event_name", "start_date", "end_date", "event_category", "venue_name"]].copy()
            timeline["end_date"] = timeline["end_date"].fillna(timeline["start_date"])
            fig = px.timeline(timeline, x_start="start_date", x_end="end_date", y="event_name", color="event_category", color_discrete_sequence=CHART_SERIES, hover_data=["venue_name"])
            st.plotly_chart(finish_chart(fig, max(320, 44 * len(timeline))), use_container_width=True, config={"displayModeBar": False})
        cal = files.get("calendar", pd.DataFrame())
        schools = files.get("school_calendar", pd.DataFrame())
        a, b, c = st.columns(3)
        a.metric("Financial holidays marked", int(cal.get("is_public_holiday", pd.Series(dtype=bool)).fillna(False).sum()) if not cal.empty else 0)
        b.metric("School calendar rows", len(schools))
        c.metric("Recorded historical events", len(events))
        if not schools.empty:
            st.dataframe(schools[["school_name", "event_type", "event_name", "start_date", "end_date"]], hide_index=True, use_container_width=True)
        st.caption("Events and school calendars are supplementary records. The saved camera-context files contain no verified event-to-CCTV matches for the current study period.")


def render_external_factors(context, filtered):
    page_header("EXTERNAL FACTORS ANALYSIS", "Various relationships with density", "Use matched observations to explore associations; correlation is not evidence of causation")
    factor = st.selectbox("Factor to compare with CCTV density", ["Rainfall", "Temperature", "Humidity", "Cloud cover", "Modeled PM2.5", "Schools within 500 m", "Traffic signals within 300 m", "Flood-risk locations within 500 m", "Nearest OSM road class"])
    if factor in {"Rainfall", "Temperature", "Humidity", "Cloud cover"}:
        data = hourly_weather(context, filtered)
        mapping = {"Rainfall": ("rain_mm", "Hourly rainfall (mm)"), "Temperature": ("temperature_c", "Temperature (°C)"), "Humidity": ("humidity_percent", "Relative humidity (%)"), "Cloud cover": ("cloud_cover_percent", "Cloud cover (%)")}
        column, label = mapping[factor]
    elif factor == "Modeled PM2.5":
        data = hourly_pm(context, filtered)
        column, label = "pm25_ugm3", "Modeled PM2.5 (µg/m³)"
    else:
        data = camera_summary(filtered)
        features = context["files"].get("camera_external_features", pd.DataFrame())
        if features.empty:
            st.info("Camera external features are unavailable.")
            return
        data = data.merge(features, on="camera_id", how="left")
        if factor == "Schools within 500 m":
            column, label = "schools_within_500m", "Schools within 500 m"
        elif factor == "Traffic signals within 300 m":
            column, label = "traffic_signals_within_300m", "Traffic signals within 300 m"
        elif factor == "Flood-risk locations within 500 m":
            column, label = "flood_risk_locations_within_500m", "Flood-risk locations within 500 m"
        else:
            column, label = "osm_highway_class", "Nearest OSM road class"
    if data.empty or column not in data:
        st.info("There is not enough matched data for this factor.")
        return
    if factor == "Nearest OSM road class":
        data = data.dropna(subset=[column, "average_density"])
        if data.empty:
            st.info("No road classifications can be compared with the selected cameras.")
            return
        st.metric("Camera sample", f"{len(data):,}")
        fig = px.box(data, x=column, y="average_density", points="all", labels={column: label, "average_density": "Mean normalized density (%)"})
        fig.update_traces(marker_color=BLUE, line_color=BLUE)
        st.plotly_chart(finish_chart(fig, 380), use_container_width=True, config={"displayModeBar": False})
        st.caption("OSM road classes are nearest-feature context and may be footways, steps or other mapped features; interpret this comparison cautiously.")
        return
    data = data.dropna(subset=[column, "traffic_density_pct" if "traffic_density_pct" in data else "average_density"])
    density_column = "traffic_density_pct" if "traffic_density_pct" in data else "average_density"
    if data.empty:
        st.info("There are no overlapping non-missing observations for this factor.")
        return
    regression = regression_summary(data, column, density_column)
    if regression is None:
        st.info("At least ten matched observations and variation in both variables are needed.")
        return
    cards = st.columns(3)
    cards[0].metric("Matched observations", f"{regression['n']:,}")
    cards[1].metric("Pearson correlation", f"{regression['correlation']:.2f}")
    cards[2].metric("Holdout R²", f"{regression['r2']:.2f}")
    fig = px.scatter(regression["data"], x=column, y=density_column, opacity=.55, color_discrete_sequence=[BLUE], labels={column: label, density_column: "Normalized density (%)"})
    fig.add_trace(go.Scatter(x=regression["line"][column], y=regression["line"][density_column], mode="lines", name="Linear fit", line=dict(color=RED, width=3)))
    st.plotly_chart(finish_chart(fig, 390), use_container_width=True, config={"displayModeBar": False})
    st.warning("This is an association in the matched sample, not proof that the external factor caused the traffic pattern. Camera design, time of day, weather and missing data can confound the comparison.")


def render_sources_methodology(context):
    page_header("SOURCES & METHODOLOGY", "Sources", "A transparent record of processing, coverage and limitations")
    traffic = context["traffic"]
    files = context["files"]
    sources = context["sources"]
    cards = st.columns(4)
    cards[0].metric("Processed CCTV rows", f"{len(traffic):,}")
    cards[1].metric("Camera angles", f"{traffic.camera_id.nunique():,}")
    cards[2].metric("External CSV files", f"{len(files):,}")
    cards[3].metric("Available source groups", int(sources.status.eq("available").sum()) if not sources.empty and "status" in sources else 0)
    st.subheader("Processing pipeline")
    steps = [
        ("01", "CCTV collection", "Image timestamps were parsed from the camera filenames and linked to the camera catalog."),
        ("02", "Cleaning", "The cleaned image batch and manifest are used for analysis; corrupted or removed frames are not silently recreated."),
        ("03", "Computer vision", "The saved traffic CSV contains YOLO-derived vehicle detections and LabelMe region assignments produced by the batch workflow."),
        ("04", "Feature engineering", "Vehicle density is normalized by each camera's saved maximum. Motorcycles carry the workflow's 0.5 density weight."),
        ("05", "External matching", "Weather and modeled PM2.5 are joined by camera and local hour; facilities, roads, flood-risk points and incidents use spatial proximity fields saved in the exports."),
        ("06", "Analysis", "Charts compare matched records and report sample sizes, correlations and limitations. They do not claim causation or measured traffic flow."),
    ]
    for number, title, description in steps:
        st.markdown(f"**{number} · {title}**  \n{description}")
    st.subheader("Source inventory")
    if sources.empty:
        st.info("The source inventory CSV is not available.")
    else:
        display = sources.copy()
        display["coverage"] = display["coverage_start"].fillna("—").astype(str) + " → " + display["coverage_end"].fillna("—").astype(str)
        columns = ["source", "status", "processed_file", "record_count", "coverage", "source_url", "quality_detail"]
        st.dataframe(display[[column for column in columns if column in display]], hide_index=True, use_container_width=True, column_config={"source_url": st.column_config.LinkColumn("Source URL")})
    with st.expander("Collection-method note"):
        st.write("Repository inspection found Requests-based code in traffic_density/app.py for Open-Meteo and Overpass API calls. No BeautifulSoup, Selenium or Playwright collection scripts were present in the project directory, so the exact collection method for the pre-generated webscraped CSVs is unconfirmed. The dashboard therefore reports the provenance stored in each CSV rather than inventing a scraper method.")
    with st.expander("Important limitations"):
        st.markdown("""
        - The study covers 25–31 August 2026 and is based on sampled CCTV images, not continuous vehicle trajectories.
        - Normalized density is useful for comparing a camera with its own saved maximum, but it is not a calibrated count of vehicles per hour.
        - Modeled PM2.5 is not a direct sensor measurement, and external factors are observational context.
        - OSM, BMA flood-risk and incident matches are proximity-based and may not describe what is visible in the camera frame.
        - Several context exports have limited or empty coverage; the dashboard shows empty-state messages instead of filling missing values.
        - The available source inventory contains 8 available source groups plus one unavailable catalog row; it does not support claiming 14 active providers from the current files.
        """)
    st.download_button("Download source inventory", sources.to_csv(index=False).encode("utf-8-sig") if not sources.empty else b"", "data_sources_quality.csv", "text/csv", disabled=sources.empty)


def render_app():
    st.set_page_config(page_title="Bangkok Traffic Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
    inject_style()
    context = load_context(str(RESULTS_PATH), str(INFO_PATH), str(EXTERNAL_PATH))
    traffic = context["traffic"]
    if traffic.empty:
        st.error(f"Processed results were not found at {RESULTS_PATH}")
        return
    page, date_range, hours, cameras = sidebar_controls(context)
    filtered = apply_filters(traffic, date_range, hours, cameras)
    if filtered.empty:
        st.warning("No processed CCTV rows match the current filters. Widen the date, hour or camera selection.")
        return
    if page == "Project Overview":
        render_overview(context, filtered, traffic)
    elif page == "Camera Explorer":
        render_camera_explorer(context, filtered, traffic)
    elif page == "Traffic Patterns":
        render_traffic_patterns(context, filtered)
    elif page == "Pedestrian Analysis":
        render_pedestrian_analysis(context, filtered, traffic)
    elif page == "Segmentation & Zones":
        render_segmentation_zones(context, traffic)
    elif page == "External Context":
        render_external_context(context, filtered)
    elif page == "External Factors":
        render_external_factors(context, filtered)
    else:
        render_sources_methodology(context)
    st.divider()
    st.caption("Bangkok Traffic Intelligence · Computer-vision results and saved external context · Interpret relationships as exploratory, not causal.")

