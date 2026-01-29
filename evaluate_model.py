"""
ISA RL Model Evaluation - Robust Version v3
Tests the trained model on speed limit compliance
Includes AUTO-REPAIR for nested zips
"""

import os
import sys
import glob
import shutil
import zipfile
import tempfile
import numpy as np

# Check for display
try:
    import pygame
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
except:
    pass

print("="*60)
print("  ISA RL MODEL EVALUATION & AUTO-REPAIR")
print("="*60)

# Install dependencies if needed
try:
    import gymnasium as gym
    import highway_env
    from stable_baselines3 import PPO
except ImportError:
    print("Installing dependencies...")
    os.system("pip install gymnasium highway-env stable-baselines3 shimmy moviepy --quiet")
    import gymnasium as gym
    import highway_env
    from stable_baselines3 import PPO

# ==========================================
# ROBUST MODEL FINDER & AUTO-ZIPPER
# ==========================================
def fix_nested_zip(zip_path):
    """Checks if zip is nested (folder inside zip) and fixes it."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            files = zf.namelist()
            
        if "policy.pth" in files:
            return zip_path # It is perfect
            
        # Check for nested policy
        nested = [f for f in files if f.endswith("policy.pth")]
        if not nested:
            return zip_path # Invalid anyway
            
        # It is nested
        print(f"[FIX] Detected nested zip: {nested[0]}")
        
        # Create temp dir
        temp_dir = "temp_model_fix"
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)
        
        # Extract all
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(temp_dir)
            
        # Find the real root (where policy.pth is)
        real_root = None
        for root, dirs, files in os.walk(temp_dir):
            if "policy.pth" in files:
                real_root = root
                break
                
        if real_root:
            print(f"[FIX] Re-zipping from root: {real_root}")
            new_zip = "final_model_fixed.zip"
            shutil.make_archive("final_model_fixed", 'zip', real_root)
            # Move back
            if os.path.exists(new_zip):
                shutil.move(new_zip, "final_model_repaired.zip")
                shutil.rmtree(temp_dir)
                return "final_model_repaired.zip"
                
        return zip_path
        
    except Exception as e:
        print(f"[WARN] Zip check failed: {e}")
        return zip_path

def find_and_prep_model():
    current_dir = os.getcwd()
    
    # 1. Find the best candidate zip
    candidate = None
    if os.path.exists("final_model.zip"): 
        candidate = "final_model.zip"
    else:
        # Check folders first (user might have unzipped)
        for item in os.listdir(current_dir):
            if os.path.isdir(item) and os.path.exists(os.path.join(item, "policy.pth")):
                print(f"Found model folder: '{item}'. Zipping...")
                shutil.make_archive("final_model_from_folder", 'zip', item)
                candidate = "final_model_from_folder.zip"
                break
        
        if not candidate:
            # Check zips
            zips = glob.glob("*.zip")
            for z in zips:
                if "final" in z or "model" in z or "training" in z:
                    candidate = z
                    break
    
    if candidate:
        print(f"Found candidate: {candidate}")
        # 2. Fix it if nested
        fixed_path = fix_nested_zip(candidate)
        
        # CRITICAL: If we fixed it or found a different file, ensure 'final_model.zip' is the good one
        # so that isa_rl_simulation.py finds it too.
        if fixed_path != "final_model.zip":
            try:
                if os.path.exists("final_model.zip"):
                    # Backup bad one just in case
                    shutil.move("final_model.zip", "final_model.zip.bak")
                shutil.copy(fixed_path, "final_model.zip")
                print("[AUTO-FIX] Updated 'final_model.zip' with the repaired version.")
                return "final_model.zip"
            except Exception as e:
                print(f"[WARN] Could not update final_model.zip: {e}")
                return fixed_path
                
        return fixed_path

MODEL_PATH = find_and_prep_model()

if MODEL_PATH is None:
    print("\n[ERROR] MODEL NOT FOUND!")
    print("Please place 'final_model.zip' in this directory.")
    sys.exit(1)

print(f"\n[LOAD] Loading model from: {MODEL_PATH}")

# Load model
try:
    model = PPO.load(MODEL_PATH)
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    # Last ditch attempt: is it just loose files?
    if os.path.exists("policy.pth"):
         print("Attempting to load from current directory...")
         path = os.getcwd()
         # Zip current dir? No, PPO can load from path sometimes? No, requires zip.
    sys.exit(1)

# Create test environment wrapper
class ISATestWrapper(gym.Wrapper):
    def __init__(self, env, speed_limit_kmh=90):
        super().__init__(env)
        self.speed_limit = speed_limit_kmh / 3.6  # m/s
        self.speed_limit_kmh = speed_limit_kmh
        self.speeds = []
        self.compliant_steps = 0
        self.total_steps = 0
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.speeds = []
        self.compliant_steps = 0
        self.total_steps = 0
        return obs, info
    
    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        try:
            speed = abs(float(obs[0, 3])) * 40.0
        except:
            speed = 0.0
        self.speeds.append(speed)
        self.total_steps += 1
        if speed <= self.speed_limit * 1.05:
            self.compliant_steps += 1
        return obs, reward, term, trunc, info
    
    def get_stats(self):
        if self.total_steps == 0: return {}
        return {
            'avg_speed_kmh': np.mean(self.speeds) * 3.6 if self.speeds else 0,
            'max_speed_kmh': np.max(self.speeds) * 3.6 if self.speeds else 0,
            'compliance_rate': self.compliant_steps / self.total_steps
        }

def create_test_env(speed_limit_kmh=90):
    env = gym.make('highway-v0', render_mode='rgb_array')
    env.unwrapped.config.update({
        'action': {'type': 'ContinuousAction'},
        'simulation_frequency': 15,
        'duration': 60,
        'vehicles_count': 20,
        'observation': {
            'type': 'Kinematics',
            'vehicles_count': 5,
            'features': ['presence', 'x', 'y', 'vx', 'vy'],
            'normalize': True
        }
    })
    env.reset()
    return ISATestWrapper(env, speed_limit_kmh=speed_limit_kmh)

# Run evaluation
print("\n" + "="*60)
print("  RUNNING COMPLIANCE CHECKS")
print("="*60)

SPEED_LIMITS = [80, 90, 100, 110]
all_results = []

for limit in SPEED_LIMITS:
    print(f"\n--- Testing at {limit} km/h speed limit ---")
    env = create_test_env(speed_limit_kmh=limit)
    episode_results = []
    
    for ep in range(3):  # Quick check 3 episodes
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
        
        stats = env.get_stats()
        episode_results.append(stats)
        print(f"  Ep {ep+1}: Compliance={stats['compliance_rate']*100:.1f}%, Avg={stats['avg_speed_kmh']:.1f} km/h")
    
    env.close()
    
    avg_comp = np.mean([r['compliance_rate'] for r in episode_results])
    all_results.append({'limit': limit, 'compliance': avg_comp})

print("\n" + "="*60)
print("  FINAL ASSESSMENT")
print("="*60)
overall = np.mean([r['compliance'] for r in all_results])
print(f"Overall Compliance: {overall*100:.1f}%")

if overall >= 0.98:
    print("\nGRADE: EXCELLENT (A+)")
    print("Status: The model is extremely safe.")
elif overall >= 0.90:
    print("\nGRADE: GOOD (A)")
else:
    print("\nGRADE: NEEDS IMPROVEMENT")
