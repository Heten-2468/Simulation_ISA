"""
ISA PHYSICS MAP DEMO
Demonstrates:
1. Real World Map Logic (Curvature & Friction).
2. Physics-Based Speed Limits (V = sqrt(u * g * R)).
3. Reaction to "Bad Roads" (Low Friction).

Scenario: Truck approaches a Sharp Curve (R=50m) on a Wet Road (u=0.5).
Computation: Max Safe Speed = sqrt(0.5 * 9.81 * 50) = 15.6 m/s = 56 km/h.
Action: ISA System reduces Speed Limit to 55 km/h.
"""

import os
import sys
import numpy as np
import imageio
import gymnasium as gym
import highway_env
from highway_env.road.road import Road, RoadNetwork
from highway_env.road.lane import StraightLane, CircularLane, LineType
from stable_baselines3 import PPO

OUTPUT_DIR = "simulation_videos"
MODEL_PATH = "final_model.zip"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*60)
print("  ISA PHYSICS MAP DEMO")
print("="*60)

try:
    model = PPO.load(MODEL_PATH)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    sys.exit(1)

def create_complex_env():
    env = gym.make('highway-v0', render_mode='rgb_array')
    config = {
        'action': {
            'type': 'ContinuousAction',
            'longitudinal': True,
            'lateral': True
        },
        'simulation_frequency': 15,
        'duration': 40,
        'vehicles_count': 0, # Solo run for physics demo
        'observation': {
            'type': 'Kinematics',
            'normalize': True
        },
        'screen_width': 1200,
        'screen_height': 600,
        'centering_position': [0.5, 0.5],
        'scaling': 6,
    }
    env.unwrapped.config.update(config)
    env.reset()
    
    # BUILD CUSTOM ROAD NETWORK (The "Real World Map")
    net = RoadNetwork()
    
    # 1. Straight Approach (Good Road)
    # 0 to 200m
    net.add_lane("start", "curve_entry", 
                 StraightLane([0, 0], [200, 0], width=4, line_types=[LineType.CONTINUOUS, LineType.CONTINUOUS], speed_limit=30)) # 30 m/s ~ 108 km/h
                 
    # 2. Sharp Curve (Bad Road / Wet)
    # Radius 50m, 90 degree turn
    # Center at [200, 50]
    center = [200, 50]
    radius = 50
    net.add_lane("curve_entry", "curve_exit",
                 CircularLane(center, radius, np.deg2rad(270), np.deg2rad(360), width=4, clockwise=False, line_types=[LineType.CONTINUOUS, LineType.CONTINUOUS], speed_limit=30))
                 
    # 3. Straight Exit
    net.add_lane("curve_exit", "end",
                 StraightLane([250, 50], [400, 50], width=4, line_types=[LineType.CONTINUOUS, LineType.CONTINUOUS], speed_limit=30))

    road = Road(network=net, np_random=env.unwrapped.np_random, record_history=True)
    env.unwrapped.road = road
    env.unwrapped.vehicle.position = [10, 0]
    env.unwrapped.vehicle.speed = 25 # Start at 90 km/h
    
    return env

def calculate_physics_limit(radius, friction):
    # V_max = sqrt(u * g * R)
    g = 9.81
    v_ms = np.sqrt(friction * g * radius)
    return v_ms * 3.6 # km/h

def get_controller_action(env, obs, model):
    pos = env.vehicle.position
    speed_kmh = env.vehicle.speed * 3.6
    
    # == MAP DATA ORACLE ==
    # We "lookup" the road properties based on position
    
    # Zone 1: Approach (x < 180). Straight. Friction 0.8
    if pos[0] < 180:
        segment = "Highway (Straight)"
        radius = float('inf')
        friction = 0.8
        base_limit = 110
        
    # Zone 2: Approaching Curve (180 < x < 200). 
    # Warning Zone.
    elif pos[0] < 200:
        segment = "Approaching Sharp Curve"
        radius = 50 # Lookahead
        friction = 0.5 # Wet Signal
        base_limit = 110 # Legal limit is still 110, but physics says NO.
        
    # Zone 3: In Curve
    elif pos[0] >= 200 and pos[0] <= 250:
         segment = "IN CURVE"
         radius = 50
         friction = 0.5
         base_limit = 110
         
    else:
        segment = "Exit"
        radius = float('inf')
        friction = 0.8
        base_limit = 110

    # == PHYSICS ENGINE ==
    if radius < 1000:
        safe_speed = calculate_physics_limit(radius, friction)
        # Apply Safety Factor (90% of max limit)
        target_limit = min(base_limit, safe_speed * 0.9)
        reason = f"Curve R={radius}m + Wet Road"
    else:
        target_limit = base_limit
        reason = "Clear Road"
        
    # == CONTROL LOGIC ==
    # PID Steering (Follow Lane)
    try:
        lane_coords = env.vehicle.lane.local_coordinates(pos)
        lateral_error = lane_coords[1]
        heading_error = env.vehicle.heading_at(lane_coords[0]) - env.vehicle.heading
        # Wrap heading
        heading_error = (heading_error + np.pi) % (2*np.pi) - np.pi
        
        steer_k_lat = 0.5
        steer_k_phi = 2.0
        steering = ste_k_lat * lateral_error + steer_k_phi * heading_error
        steering = np.clip(steering, -0.5, 0.5)
        
        # Simple Pure Pursuit / PID steering fallback if above fails
        # Actually highway-env vehicle has a controller we can mimic
        # Just assume lane center (y=0 in local coords)
        # Using built-in steering control is hard from outside without access to controller class
        # Let's use a simplified proportional controller
        pass
    except:
        steering = 0.0

    # Speed Control (Cruise Control to Target)
    # P-Controller on Speed
    # Error = Target - Current
    current_speed_kmh = speed_kmh
    err = target_limit - current_speed_kmh
    throttle = np.clip(err * 0.1, -1.0, 1.0)
    
    return np.array([throttle, steering]), target_limit, segment, reason

# Steering Helper
def get_steering(env):
    # Robust lane following
    lane = env.vehicle.lane
    pos = env.vehicle.position
    
    # Target: Lane Center
    # Convert to local
    long, lat = lane.local_coordinates(pos)
    
    # Ideally lat should be 0
    k_p = 0.5
    steering_lat = -k_p * lat
    
    # Heading
    lane_heading = lane.heading_at(long)
    vehicle_heading = env.vehicle.heading
    heading_diff = lane_heading - vehicle_heading
    heading_diff = (heading_diff + np.pi) % (2*np.pi) - np.pi
    
    k_h = 2.0
    steering_head = k_h * heading_diff
    
    return np.clip(steering_lat + steering_head, -0.8, 0.8)

# Run Demo
env = create_complex_env()
obs, info = env.reset()

frames = []
logs = []

path = f"{OUTPUT_DIR}/Physics_Curve_Demo.mp4"
print(f"Generating Physics Demo: {path}")

for i in range(40 * 15):
    # 1. Compute Safe Action
    action_tuple = get_controller_action(env.unwrapped, obs, model)
    # Use robust steering helper instead of the weird placeholder in tuple
    steering = get_steering(env.unwrapped)
    
    # Hybrid Action
    acc = action_tuple[0][0] # Throttle from physics logic
    action = np.array([acc, steering])
    
    # Step
    obs, reward, done, trunc, info = env.step(action)
    
    # Render
    try:
        frame = env.render()
        frames.append(frame)
        
        # Collect Stats
        speed = env.vehicle.speed * 3.6
        limit = action_tuple[1]
        segment = action_tuple[2]
        
        if i % 15 == 0:
            print(f"T={i/15:.1f}s | Speed={speed:.1f} | Limit={limit:.1f} | Seg={segment}")
            
    except Exception as e:
        pass
        
    if done: 
        print("Reached End of Track.")
        break

env.close()

if len(frames) > 0:
    imageio.mimsave(path, frames, fps=15)
    print(f"✓ SAVED: {path}")
else:
    print("⚠ Failed.")
