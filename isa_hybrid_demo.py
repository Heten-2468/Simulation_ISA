"""
ISA VISUAL DEMO - SENSORLESS CLOUD GOVERNOR
===========================================
Demonstrates the Pure Cloud-Based Speed Governor architecture.
- No local sensors used for speed limit detection.
- Governor caps throttle based on API Map Data.
- Human Driver (simulated) handles collision avoidance.
"""

import sys
import os
import numpy as np
import imageio
import gymnasium as gym
import highway_env

# Import the Cloud Governor Logic
try:
    from isa_heavy_simulation import CloudGovernorAdvanced, SimulationConfig, WEATHER_CONDITIONS
except ImportError:
    print("❌ Error: isa_heavy_simulation.py not found.")
    sys.exit(1)

OUTPUT_DIR = "simulation_videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*60)
print("  ISA DEMO: SENSORLESS CLOUD ARCHITECTURE")
print("="*60)

def create_env(traffic=20):
    env = gym.make('highway-v0', render_mode='rgb_array')
    env.unwrapped.config.update({
        'action': {'type': 'ContinuousAction'},
        'simulation_frequency': 15,
        'duration': 40,
        'vehicles_count': traffic,
        'lanes_count': 3,
        'show_trajectories': True,
        'screen_width': 1200,
        'screen_height': 600,
        'centering_position': [0.3, 0.5],
        'scaling': 6,
    })
    env.reset()
    return env

def simulated_human_driver(env, current_speed, speed_limit):
    """
    Simulates a human driver who wants to go fast but avoids crashing.
    """
    ego = env.vehicle
    
    # 1. Driver Intent: Drive at Speed Limit + 10% (Speeding) or Match Traffic
    target_speed = speed_limit * 1.2 # Human wants to speed
    
    throttle = 1.0
    if current_speed > target_speed:
        throttle = 0.0
        
    # 2. Safety (Eyes): Avoid rearending
    lead_dist = 1000.0
    for v in env.road.vehicles:
        if v is ego: continue
        # Check lane match (approx)
        if abs(v.position[1] - ego.position[1]) < 2.0:
            if v.position[0] > ego.position[0]:
                dist = v.position[0] - ego.position[0]
                if dist < lead_dist: lead_dist = dist
    
    # Simple ACC logic (Human braking)
    if lead_dist < 40.0:
        throttle = -0.5
    if lead_dist < 20.0:
        throttle = -1.0
        
    return np.array([throttle, 0.0]) # Acceleration, Steering (Auto-steering)

def run_demo():
    # Setup Config using the Test Course
    sim_config = SimulationConfig(
        road_network="Test_Course_Simple",
        network_latency=1.5,
        governor_enabled=True,
        gps_error_meters=0.0 # Perfect GPS for demo
    )
    
    weather = WEATHER_CONDITIONS["clear"]
    
    # Initialize Governor (The Core Component)
    governor = CloudGovernorAdvanced(sim_config, weather)
    
    env = create_env(traffic=25)
    obs, info = env.reset()
    governor.reset()
    
    frames = []
    
    print("\nRunning Simulation...")
    print("  [Green Zone] Cloud Governor Active")
    print("  [Red Zone]   Human Driver Braking for Traffic")
    
    for _ in range(30 * 15): # 30 seconds
        
        # 1. Get State
        position = env.unwrapped.vehicle.position[0]
        speed = env.unwrapped.vehicle.speed
        sim_time = _ * (1.0 / 15.0) # Manual calculation (step * dt)
        
        # 2. Human Driver Action (wants to go fast, avoids crash)
        # Note: We pass raw map limit to driver, they might ignore it
        raw_limit = governor.get_speed_limit(position)
        driver_action = simulated_human_driver(env.unwrapped, speed, raw_limit)
        
        # 3. ISA Intervention (The Check)
        final_action, true_limit, delayed_limit, overridden = governor.process_action(
            driver_action, position, speed, sim_time
        )
        
        # 4. Step
        # Auto-steering helper (Highway-env handles steering if we pass 0 usually, 
        # but better to capture lane info. Here we cheat and let IDM handle steering 
        # via 'ContinuousAction' usually requires valid steering. 
        # Let's use simple lane keeping:
        steering = -1.0 * obs[0, 4] # Simple PID on Vy (Index 0=Ego, 4=Vy)
        final_action[1] = np.clip(steering, -0.5, 0.5)

        obs, reward, done, trunc, info = env.step(final_action)
        
        try:
            img = env.render()
            if img is not None:
                # Add text overlay (handled by gym usually, but we capture raw)
                frames.append(img)
        except:
            pass
            
        if done: break
        
    env.close()
    
    path = os.path.join(OUTPUT_DIR, "isa_sensorless_demo.gif") 
    print(f"\nSaving GIF to {path}...")
    imageio.mimsave(path, frames, fps=15)
    print("✓ Done!")

if __name__ == "__main__":
    run_demo()
