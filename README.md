# Global Earthquake Clustering with DBSCAN

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-DBSCAN-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Geospatial%20Math-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C)
![Data Source](https://img.shields.io/badge/API-USGS%20Live%20Feed-2E7D32)

An end-to-end Python project that fetches **live global earthquake data** from the public USGS API, applies **geographic DBSCAN clustering** (`haversine` distance), identifies **real-world country names** for every cluster, mathematically **verifies every noise point**, and renders publication-ready maps with DBSCAN's **exact `ε` circle boundaries**.

---

## Features

- **Live Real-World Data:** Pulls earthquakes from the past 7 days via the free, no-key USGS GeoJSON feed.
- **Before-Clustering Map:** Plots and saves raw fetched earthquakes colored by magnitude right after fetching.
- **True Geographic DBSCAN:** Uses `metric="haversine"` with spherical coordinates (`radians`), handling wraparound cleanly across the `±180°` antimeridian (e.g., Alaska & the Aleutian Islands stay in a single cluster).
- **Original `ε` Circle Boundaries:** Computes great-circle `500 km` neighborhood polygons around every DBSCAN core point and merges interior overlaps into crisp outer cluster boundaries.
- **Automatic Country Naming:** Reverse-geocodes each cluster's top regions via the BigDataCloud API (with USGS region fallback over open ocean) and uses circular mean longitude for accurate label placement.
- **Mathematical Noise Verification:** Recomputes the exact pairwise haversine distance matrix to verify that **zero** noise points qualify as core or border points, and **zero** border points sit outside their cluster's `ε` radius.
- **Interactive + Saved Charts:** Displays both Matplotlib windows on screen and saves high-DPI PNG copies in the project folder regardless of working directory.

---

## Visual Results

### 1. Raw Earthquake Data (Before DBSCAN)
All earthquakes fetched from the USGS API over the past 7 days, colored by magnitude:

![Raw Earthquake Data Map](raw_earthquakes_map.png)

### 2. DBSCAN Clusters & Original 500 km Circle Boundaries
Clustered earthquakes labeled by real-world country/region, showing the merged union of every core point's `500 km` haversine circle alongside isolated noise points (`-1`):

![DBSCAN Earthquake Clusters](dbscan_earthquake_clusters.png)

---

## Pipeline Overview

```mermaid
flowchart LR
    A["USGS Live GeoJSON API"] --> B["Clean DataFrame"]
    B --> C["Plot Raw Map<br/>raw_earthquakes_map.png"]
    B --> D["DBSCAN Clustering<br/>haversine, ε = 500 km"]
    D --> E["Reverse Geocode<br/>Country Names"]
    D --> F["Verify Noise & Border<br/>Pairwise Haversine Check"]
    E --> G["Plot Clusters & ε Circles<br/>dbscan_earthquake_clusters.png"]
    F --> H["Interactive Windows<br/>plt.show()"]
    G --> H
```

---

## Project Structure

```text
earthquakes_dbscan/
├── dbscan_real_world.py           # Main script (fetch, plot, cluster, label, verify)
├── raw_earthquakes_map.png        # Raw API earthquake map (generated output)
├── dbscan_earthquake_clusters.png # Final clustered map with ε boundaries (generated output)
├── .gitignore                     # Python, venv, editor, and OS ignore rules
└── README.md                      # Project documentation
```

---

## Getting Started

### Prerequisites
Install the required Python packages:

```bash
pip install requests numpy pandas matplotlib scikit-learn
```

### Run the Project
From inside `earthquakes_dbscan/`:

```bash
python dbscan_real_world.py
```

Or from the parent directory:

```bash
python earthquakes_dbscan/dbscan_real_world.py
```

Output images are saved inside `earthquakes_dbscan/` automatically using `Path(__file__).resolve().parent`, and both interactive graph windows open on screen. Close the graph windows to exit the script.

---

## Sample Output

> *Because the USGS feed is live, exact counts and cluster IDs change over time.*

### Cluster Summary
| Cluster | Country / Region | Events | Avg Mag | Avg Depth (km) | Center Lat | Center Lon |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | United States (CA) | 789 | 1.31 | 6.6 | 37.38 | -119.78 |
| `1` | United States (Alaska) | 741 | 1.95 | 33.9 | 58.52 | -156.63 |
| `2` | United States (Hawaii) | 73 | 1.98 | 24.4 | 19.29 | -155.46 |
| `3` | United States (Texas) | 73 | 1.63 | 6.9 | 31.57 | -100.57 |
| `4` | Puerto Rico, Dominican Republic | 29 | 2.59 | 27.3 | 18.19 | -66.83 |
| `5` | Argentina, Chile, Bolivia | 10 | 4.54 | 158.4 | -23.27 | -67.47 |

### Noise Verification Check
```text
Core + Border + Noise = 1697 + 18 + 134 = 1849
Max neighbors for noise    : 7 (must be < 10)
Closest noise to core      : 511.30 km (must be > 500 km)
Invalid noise points       : 0
Invalid border points      : 0
Noise check status         : PASS

5 noise points closest to any cluster core:
  dist= 511.3 km | neighbors= 7 | 6 km NW of Ridgely, Tennessee
  dist= 515.5 km | neighbors= 7 | 8 km ESE of Matthews, Missouri
  dist= 628.7 km | neighbors= 6 | 13 km S of Cuya, Chile
  dist= 741.1 km | neighbors= 1 | 203 km ESE of Ust’-Kamchatsk Staryy, Russia
  dist= 815.9 km | neighbors= 1 | 43 km S of Guisa, Cuba
```

---

## Configuration

Tune the clustering behavior in `main()` inside `dbscan_real_world.py`:

| Parameter | Default | Purpose |
| :--- | :---: | :--- |
| `API_URL` | `all_week.geojson` | USGS feed (swap with `all_day.geojson` or `all_month.geojson`) |
| `eps_km` | `500` | Neighborhood radius in kilometers (converted to radians for `haversine`) |
| `min_samples` | `10` | Minimum earthquakes within `eps_km` required to form a core point |
| `EARTH_RADIUS_KM` | `6371.0` | Earth's mean radius used to convert between km and radians |

---

## How DBSCAN Works Here

Unlike K-Means, DBSCAN does **not** require guessing the number of clusters in advance and naturally separates outliers:

- **Core Point:** Has at least `min_samples` (`10`) earthquakes within `eps_km` (`500 km`).
- **Border Point:** Has fewer than `10` neighbors itself, but lies inside a core point's `500 km` circle boundary.
- **Noise Point (`-1`):** Has fewer than `10` neighbors **and** is farther than `500 km` from every core point.

Because the Earth is a sphere, Euclidean distance distorts regions near the poles and breaks across `±180°` longitude. Using **haversine distance** computes true great-circle distance in kilometers across the globe.

---

## Data Sources

- **Earthquake Data:** [USGS Earthquake Hazards Program](https://earthquake.usgs.gov/earthquakes/feed/) (Past 7 Days GeoJSON Feed)
- **Reverse Geocoding:** [BigDataCloud Client Reverse Geocoding API](https://www.bigdatacloud.com/free-api/free-reverse-geocode-to-city-api)
