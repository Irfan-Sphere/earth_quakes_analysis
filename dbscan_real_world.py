from pathlib import Path
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from sklearn.cluster import DBSCAN

# USGS public API returning earthquakes from the past 7 days
API_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson"

# Earth's mean radius in kilometers (needed for haversine distance)
EARTH_RADIUS_KM = 6371.0

# Folder containing this script (used for saving output charts)
OUTPUT_DIR = Path(__file__).resolve().parent
RAW_PLOT_PATH = OUTPUT_DIR / "raw_earthquakes_map.png"
CLUSTER_PLOT_PATH = OUTPUT_DIR / "dbscan_earthquake_clusters.png"


def fetch_earthquake_data(url):
    # Send GET request to fetch live GeoJSON data
    response = requests.get(url, timeout=15)
    # Raise an error if the API call failed
    response.raise_for_status()
    # Parse JSON response into a Python dictionary
    data = response.json()

    rows = []
    # Loop through each earthquake feature record
    for feature in data.get("features", []):
        props = feature.get("properties", {})
        coords = feature.get("geometry", {}).get("coordinates", [])

        # Skip records with missing coordinates
        if len(coords) < 3:
            continue

        # Collect useful earthquake fields
        rows.append({
            "place": props.get("place", "Unknown"),
            "magnitude": props.get("mag"),
            "longitude": coords[0],
            "latitude": coords[1],
            "depth_km": coords[2],
        })

    # Convert list of dictionaries into a DataFrame
    df = pd.DataFrame(rows)
    # Remove rows with missing numeric values
    df = df.dropna(subset=["latitude", "longitude", "magnitude"]).reset_index(drop=True)
    return df


def plot_raw_data(df, output_path=RAW_PLOT_PATH):
    # Create figure for raw API data before clustering
    plt.figure(figsize=(12, 6))

    # Plot every fetched earthquake colored by magnitude
    scatter = plt.scatter(
        df["longitude"],
        df["latitude"],
        c=df["magnitude"],
        cmap="viridis",
        s=14,
        alpha=0.75,
    )

    # Set global map limits and labels
    plt.xlim(-180, 180)
    plt.ylim(-90, 90)
    plt.title(f"Raw Earthquake Data From USGS API ({len(df)} Events)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.colorbar(scatter, label="Magnitude")

    # Save raw data chart to disk
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Raw data plot saved to: {output_path}\n")


def apply_dbscan(df, eps_km=500, min_samples=10):
    # Convert lat/lon from degrees to radians for haversine metric
    coords_rad = np.radians(df[["latitude", "longitude"]].values)
    # Convert neighborhood radius from km to radians
    eps_rad = eps_km / EARTH_RADIUS_KM

    # Create DBSCAN model using geographic distance
    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine")
    # Fit model and assign cluster labels (-1 means noise)
    df["cluster"] = model.fit_predict(coords_rad)
    # Mark exact core points used to expand DBSCAN clusters
    df["is_core"] = False
    df.loc[model.core_sample_indices_, "is_core"] = True
    return df


def make_haversine_circles(lats_deg, lons_deg, radius_km, num_points=48):
    # Compute angular radius on Earth in radians
    delta = radius_km / EARTH_RADIUS_KM
    # Create bearing angles around a full circle
    bearings = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    lat1 = np.radians(lats_deg)[:, None]
    lon1 = np.radians(lons_deg)[:, None]
    sin_lat1, cos_lat1 = np.sin(lat1), np.cos(lat1)
    sin_d, cos_d = np.sin(delta), np.cos(delta)

    # Calculate great-circle boundary latitudes
    lat2 = np.arcsin(sin_lat1 * cos_d + cos_lat1 * sin_d * np.cos(bearings))
    # Calculate great-circle boundary longitudes
    lon2 = lon1 + np.arctan2(
        np.sin(bearings) * sin_d * cos_lat1,
        cos_d - sin_lat1 * np.sin(lat2),
    )

    lats_out = np.degrees(lat2)
    lons_out = np.degrees(lon2)

    polygons = []
    # Build polygon list and handle ±180° wraparound cleanly
    for lat_ring, lon_ring, center_lon in zip(lats_out, lons_out, lons_deg):
        unwrapped = center_lon + ((lon_ring - center_lon + 180) % 360 - 180)
        polygons.append(np.column_stack((unwrapped, lat_ring)))
        # Add wrapped copy when a circle crosses the eastern edge
        if unwrapped.max() > 180:
            polygons.append(np.column_stack((unwrapped - 360, lat_ring)))
        # Add wrapped copy when a circle crosses the western edge
        if unwrapped.min() < -180:
            polygons.append(np.column_stack((unwrapped + 360, lat_ring)))
    return polygons


def summarize_clusters(df):
    # Get unique labels excluding noise (-1)
    cluster_ids = sorted(label for label in df["cluster"].unique() if label != -1)
    # Count noise points and core points
    noise_count = int((df["cluster"] == -1).sum())
    core_count = int(df["is_core"].sum())

    print(f"Total earthquakes analyzed : {len(df)}")
    print(f"Clusters found             : {len(cluster_ids)}")
    print(f"Core points                : {core_count}")
    print(f"Noise points (label = -1)  : {noise_count}\n")

    # Stop early if all points were classified as noise
    if not cluster_ids:
        print("No clusters found with the current parameters.")
        return pd.DataFrame()

    summary_rows = []
    # Calculate summary statistics for each cluster
    for cid in cluster_ids:
        group = df[df["cluster"] == cid]
        summary_rows.append({
            "cluster": cid,
            "count": len(group),
            "avg_mag": round(group["magnitude"].mean(), 2),
            "avg_depth_km": round(group["depth_km"].mean(), 1),
            "center_lat": round(group["latitude"].mean(), 2),
            "center_lon": round(group["longitude"].mean(), 2),
            "sample_place": group["place"].iloc[0],
        })

    # Sort clusters by size (largest first)
    summary_df = pd.DataFrame(summary_rows).sort_values("count", ascending=False)
    print("Cluster summary (top 15):")
    print(summary_df.head(15).to_string(index=False))
    return summary_df


def plot_clusters(df, eps_km=500, output_path=CLUSTER_PLOT_PATH):
    fig, ax = plt.subplots(figsize=(12, 6))

    # Collect cluster IDs excluding noise (-1)
    cluster_ids = sorted(label for label in df["cluster"].unique() if label != -1)
    # Assign one distinct color per cluster
    cmap = plt.get_cmap("tab20" if len(cluster_ids) > 10 else "tab10")
    color_map = {cid: cmap(i) for i, cid in enumerate(cluster_ids)}

    # Draw exact eps-km haversine circle boundaries for each cluster's core points
    for cid in cluster_ids:
        core_group = df[(df["cluster"] == cid) & df["is_core"]]
        if core_group.empty:
            continue

        color = color_map[cid]
        # Blend cluster color with white for a clean solid fill
        soft_fill = tuple(0.18 * c + 0.82 for c in color[:3])
        polygons = make_haversine_circles(
            core_group["latitude"].values,
            core_group["longitude"].values,
            radius_km=eps_km,
        )

        # Outer stroke layer creates the exact merged circle boundary
        outer = PolyCollection(
            polygons, facecolors=color, edgecolors=color, linewidths=1.8, zorder=1
        )
        # Inner solid layer removes overlapping circle lines inside
        inner = PolyCollection(
            polygons, facecolors=soft_fill, edgecolors="none", zorder=2
        )
        ax.add_collection(outer)
        ax.add_collection(inner)

    # Separate noise points from clustered points
    noise = df[df["cluster"] == -1]
    ax.scatter(
        noise["longitude"],
        noise["latitude"],
        c="gray",
        s=10,
        alpha=0.5,
        zorder=3,
    )

    # Plot points for each cluster using its assigned color
    for cid in cluster_ids:
        group = df[df["cluster"] == cid]
        ax.scatter(
            group["longitude"],
            group["latitude"],
            color=color_map[cid],
            s=16,
            alpha=0.9,
            zorder=4,
        )

    # Build a clean legend showing clusters, boundary, and noise
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=color_map[cid],
               markersize=7, label=f"Cluster {cid} ({(df['cluster'] == cid).sum()})")
        for cid in cluster_ids
    ]
    handles.append(
        Line2D([0], [0], color="black", lw=1.5, label=f"DBSCAN ε boundary ({eps_km} km)")
    )
    handles.append(
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=6, alpha=0.6, label=f"Noise (-1): {(df['cluster'] == -1).sum()}")
    )

    # Set map bounds, title, labels, and legend
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_title(f"DBSCAN Clusters & Original {eps_km} km Circle Boundaries")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)

    # Save plot image to disk
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nCluster plot saved to: {output_path}")


def main():
    eps_km = 500
    min_samples = 10

    # Step 1: Fetch real-world earthquake data from the API
    df = fetch_earthquake_data(API_URL)
    # Step 2: Plot raw fetched data before applying DBSCAN
    plot_raw_data(df)
    # Step 3: Apply DBSCAN clustering (500 km radius, min 10 quakes)
    df = apply_dbscan(df, eps_km=eps_km, min_samples=min_samples)
    # Step 4: Print cluster counts and statistics
    summarize_clusters(df)
    # Step 5: Save cluster plot with original DBSCAN circle boundaries
    plot_clusters(df, eps_km=eps_km)
    # Step 6: Display both graph windows on screen
    plt.show()


# Run the script only when executed directly
if __name__ == "__main__":
    main()
