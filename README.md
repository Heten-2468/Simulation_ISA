# Cloud-Governed ISA System (Sensorless)
**Intelligent Speed Adaptation for Heavy Commercial Vehicles**

[![Status](https://img.shields.io/badge/Status-Prototype-green.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)]()

This project simulates a **Retrofit ISA System** that enforces speed compliance using **purely online data** (Cloud APIs), effectively removing the need for expensive local sensors like Lidar, Radar, or Cameras.

---

## 🏗 System Architecture

The system operates on a **"Blind Governor"** principle:
1.  **Cloud Layer**: Aggregates Map Geometry, Traffic Density, and Weather via APIs.
2.  **Governor Unit (Edge)**: Receives a "Dynamic Speed Limit" from the cloud and caps the vehicle's throttle.
3.  **Human Driver**: Retains full responsibility for obstacle avoidance and immediate safety (braking for cars ahead).

The Governor prevents the driver from *speeding*, but the Driver prevents the car from *crashing*.

### Technical Diagram
```mermaid
graph LR
    Maps[Cloud APIs] -->|Limit Data| ISA[ISA Governor]
    ISA -->|Cap Throttle| ECU[Engine Control]
    Driver[Human] -->|Drive Signal| ECU
```

---

## 🛠 Tech Stack & Rationale

| Component | Technology | Why we chose it |
| :--- | :--- | :--- |
| **Simulation Core** | **Gymnasium / Highway-Env** | Industry-standard for autonomous driving research. Provides validated vehicle kinematics and traffic interaction models out-of-the-box. |
| **Control Logic** | **Python (NumPy/Pandas)** | Allows for rapid prototyping of the Governor logic and easy integration with Data Science libraries for analysis. |
| **Optimization** | **Stable-Baselines3 (PPO)** | (Optional) Used for training the Governor to maximize fuel efficiency by learning smooth deceleration profiles. |
| **Context** | **Cloud Simulation** | We built a custom latency-buffer system to realistically simulate network lag (1.5s+) inherent in API-based control. |

---

## 🚀 Key Features
*   **Sensorless Design**: Operates strictly on GPS Location + Cloud Data.
*   **Latency Robustness**: Handles network delays using a predictive buffer.
*   **Dynamic Compliance**: Adapts not just to static signs, but to Rain, Fog, and Traffic Congestion automatically.

---

## 🔮 Future Additions

1.  **V2X Integration**:
    *   Allow vehicles to share "Black Ice" locations directly, bypassing the cloud for instant local warnings.
2.  **Hardware-in-the-Loop (HIL)**:
    *   Deploy the `CloudGovernor` class onto a **Raspberry Pi**, connected via CAN Bus to a truck simulator (e.g., Euro Truck Sim 2) to validate real-time performance.
3.  **Live API Demo**:
    *   Connect the simulation to the **Real Google Maps API** to drive the truck on actul roads in real-time.

---

## 📦 Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run the Sensorless Demo
```bash
python isa_hybrid_demo.py
```
This will generate a visual GIF in `simulation_videos/isa_sensorless_demo.gif`, showing the truck automatically slowing down for hazard zones while the simulated human driver handles traffic.

### 3. Run the Comprehensive Simulation
```bash
python isa_heavy_simulation.py
```
Runs a batch of 4,000+ configurations to statistically validate the safety of the system.
