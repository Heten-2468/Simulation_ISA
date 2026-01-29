# Google Maps API Integration Guide for Autonomous Trucks

This document explains how to "Run the truck on 2D paths from Google Maps API" as requested.

## 1. The Architecture
You need to convert **Macroscopic Route Data** (Google Maps) into **Microscopic Control Waypoints** (The Truck).

```mermaid
flowchart TD
    A[Google Maps Directions API] -->|JSON| B[Mobile App / Backend]
    B -->|Decode Polyline| C[(Lat, Long) List]
    C -->|Coordinate Transform| D[(X, Y) Waypoints]
    D -->|Path Planning| E[ISA Truck Controller]
```

## 2. The API Endpoint
You will use the **Directions API** (part of Google Maps Platform).

**Request:**
```http
GET https://maps.googleapis.com/maps/api/directions/json?origin=New+York&destination=Jersey+City&key=YOUR_API_KEY
```

**Response (JSON):**
The API provides a massive JSON object. You only care about the `routes` -> `legs` -> `steps` -> `polyline`.

```json
{
  "routes": [
    {
      "legs": [
        {
          "steps": [
            {
              "html_instructions": "Head northwest on...",
              "distance": { "text": "0.1 mi", "value": 160 },
              "polyline": {
                "points": "a~l~Fjk~uOwHJy@P"
              },
              "start_location": { "lat": 40.75, "lng": -73.98 }
            }
          ]
        }
      ]
    }
  ]
}
```

## 3. How to Consume It (Python Code)
You need to call this API **ONCE** at the start of the trip to get the path. Then, you can call the **Traffic API** every 5-10 minutes to update the Speed Limit.

### Step 1: Decode the Polyline
The `points` string is an encoded compression of coordinates. Use a library to decode it.

```python
import googlemaps
import polyline # pip install polyline

gmaps = googlemaps.Client(key='YOUR_API_KEY')

# 1. Fetch Directions
directions = gmaps.directions("Times Square", "Chelsea Market")

# 2. Extract Polyline from first leg
encoded_poly = directions[0]['legs'][0]['steps'][0]['polyline']['points']

# 3. Decode to List of (Lat, Long)
path_coords = polyline.decode(encoded_poly)
# Result: [(40.75, -73.98), (40.751, -73.99), ...]
```

### Step 2: Convert to 2D Meters (Projecting)
Simulation runs in X/Y meters, not Lat/Long degrees. You must project the points.

```python
def latlon_to_xy(lat, lon, origin_lat, origin_lon):
    R = 6371000 # Earth Radius in meters
    x = R * np.cos(origin_lat) * np.radians(lon - origin_lon)
    y = R * np.radians(lat - origin_lat)
    return x, y
```

### Step 3: Run the Truck
Feed these X, Y points into the Simulation as the "Road Centerline".

```python
# Create Road from Points
for i in range(len(waypoints) - 1):
    start = waypoints[i]
    end = waypoints[i+1]
    net.add_lane("map", "map", StraightLane(start, end, width=4))
```

## 4. How Many Times?
*   **Directions API:** 1 call per trip (Start).
*   **Traffic/Warning Updates:** Polling every 1-5 minutes (to save money).
    *   If traffic turns RED, you update any `Limit` variables in your truck's logic.

## Summary
You are not "streaming" the road 60 times a second. You download the **Path** once, creating a local "Virtual Road" that matches the real world, and then your Truck drives on that virtual road.
