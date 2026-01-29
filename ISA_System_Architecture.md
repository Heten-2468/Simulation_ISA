# Intelligent Speed Adaptation (ISA) System Architecture
**Model:** Pure Cloud-Based "Sensorless" Governor

This document outlines the architecture for a retrofit ISA system that relies **strictly on online data** (APIs) and has no local environmental sensors (No Radar, No Lidar, No Camera).

## 1. System High-Level Data Flow

```mermaid
graph TD
    subgraph "Cloud Layer (Google Cloud)"
        Maps[Google Maps Directions API] -->|Road Geometry & Speed Limits| CloudController
        Traffic[Google Traffic API] -->|Congestion Levels| CloudController
        Weather[OpenWeather API] -->|Rain/Snow/Visibility| CloudController
    end

    subgraph "Vehicle (Edge)"
        Grid[GPS Location] -->|Lat/Long| CloudController[ISA Logic Unit]
        CloudController -->|Dynamic Max Speed Cap| Governor[Electronic Speed Governor]
        
        Driver[Human Driver] -->|Visual Perception| Brain[Driver Brain]
        Brain -->|Desired Throttle| Pedal[Accel Pedal]
        
        Pedal -->|Raw Input| ECU[Engine Control Unit]
        Governor -->|Limit Override| ECU
        
        ECU -->|Final Torque| Engine
    end

    style CloudController fill:#bfb,stroke:#333
    style Governor fill:#f9f,stroke:#333
    style Driver fill:#bbf,stroke:#333
```

---

## 2. Component Logic Breakdown

### A. The "Blind" ISA Manager (The Digital Supervisor)
*   **Constraint:** Zero local sensors. Cannot see cars ahead.
*   **Source of Truth:** Google Maps Platform + GNSS (GPS).
*   **Function:**
    1.  locate vehicle on digital map (`snapToRoads`).
    2.  Query static speed limit (e.g., 90 km/h).
    3.  Query dynamic modifiers (Traffic Jam = 30km/h, Heavy Rain = 70km/h).
    4.  **Output:** `Safe_Ceiling_Speed`.

### B. The Human Driver (The Sentinel)
*   **Role:** Obstacle Avoidance & Path Following.
*   **Function:** The driver sees the car ahead, the pothole, or the pedestrian. They modulate the pedal for safety.
*   **Interaction:** The driver *can* go slower than the limit, but the car *will not* let them go faster.

### C. The RL Agent (The Optimizer)
In this "Sensorless" architecture, the AI does **not drive**. It **optimizes the Governor**.
*   **Problem:** If the limit drops from 90 -> 50, strictly cutting fuel is jarring and unsafe.
*   **AI Task (PPO):** Learn the optimal *Deceleration Profile*.
*   **Input:** `Current_Speed`, `Distance_To_New_Zone`, `Future_Limit`.
*   **Output:** `Governor_Throttle_Cap` (Gradual reduction).
*   **Reward:** `Compliance` (Did we hit 50 at the line?) + `Comfort` (Low Jerk) + `Fuel Efficiency`.

---

## 3. Decision Hierarchy (Revised)

| Priority | Controller | Source of Data | Authority |
| :--- | :--- | :--- | :--- |
| **1 (Hardware)** | **Physics / Engine** | Mechanics | Max speed of engine |
| **2 (Compliance)**| **ISA Governor** | **Cloud API Only** | **Caps throttle input (Upper Bound)** |
| **3 (Intent)** | **Driver** | Eyes/Ears | Sets actual throttle (0 to Cap) |

---

## 4. Simulation Changes needed
To reflect this in the code:
1.  **Remove** LIDAR/Radar observations from the RL Agent.
2.  **State Space:** Reduced to `[Ego_Speed, Postion, Current_Limit, Next_Limit, Dist_To_Change]`.
3.  **Action Space:** Continuous `[Speed_Cap]` or `[Throttle_Scaling_Factor]`.
4.  **Collision Logic:** Handled entirely by the underlying IDM (Intelligent Driver Model) in `highway-env`, simulating a "Safe Human". The ISA only prevents speeding.
