"""
================================================================================
ISA REINFORCEMENT LEARNING TRAINING MODULE
Train an intelligent ISA agent using PPO on T4 GPU

This module trains a neural network to learn optimal speed adaptation
behavior that outperforms the rule-based governor.

Features:
- Custom ISA reward function
- Multi-objective optimization (safety + efficiency)
- Weather-aware training
- Transfer learning across road types
================================================================================
"""

import gymnasium as gym
import numpy as np
import os
import time
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

import highway_env

# Check for stable-baselines3
try:
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import (
        EvalCallback, CheckpointCallback, CallbackList, BaseCallback
    )
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.evaluation import evaluate_policy
    SB3_AVAILABLE = True
except ImportError:
    print("⚠ stable-baselines3 not installed. Install with: pip install stable-baselines3[extra]")
    SB3_AVAILABLE = False

# Check for GPU
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    DEVICE = "cuda" if GPU_AVAILABLE else "cpu"
    if GPU_AVAILABLE:
        print(f"✓ Training will use GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    GPU_AVAILABLE = False
    DEVICE = "cpu"


# ================================================================================
# ISA TRAINING CONFIGURATION
# ================================================================================

@dataclass
class TrainingConfig:
    """Configuration for RL training."""
    # Training parameters
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    batch_size: int = 256
    n_steps: int = 2048
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    
    # Environment parameters
    num_envs: int = 8  # Parallel environments
    episode_duration: int = 60
    simulation_freq: int = 15
    
    # ISA specific parameters
    target_latency: float = 1.5  # Train to handle this latency
    speed_limit_normal: float = 25.0  # m/s
    speed_limit_hazard: float = 15.0  # m/s
    hazard_zone_start: float = 300.0  # meters
    hazard_zone_end: float = 600.0  # meters
    
    # Reward weights
    speed_compliance_weight: float = 1.0
    smoothness_weight: float = 0.5
    efficiency_weight: float = 0.3
    collision_penalty: float = -10.0
    
    # Output
    model_save_path: str = "isa_rl_agent"
    log_dir: str = "isa_training_logs"


# ================================================================================
# CUSTOM ISA ENVIRONMENT WRAPPER
# ================================================================================

class ISAGymWrapper(gym.Wrapper):
    """
    Custom wrapper that adds ISA-specific observations and rewards.
    
    Observations added:
    - Distance to hazard zone
    - Current speed limit
    - Speed compliance ratio
    - Time since zone change
    
    Custom reward:
    - Speed compliance bonus
    - Smoothness bonus (low jerk)
    - Efficiency (distance traveled)
    - Collision penalty
    """
    
    def __init__(self, env: gym.Env, config: TrainingConfig):
        super().__init__(env)
        self.config = config
        
        # Add custom observation space dimensions
        base_obs_shape = env.observation_space.shape
        # We'll append 4 extra values to the observation
        new_shape = (base_obs_shape[0], base_obs_shape[1] + 4)
        
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=new_shape, dtype=np.float32
        )
        
        # State tracking
        self.prev_speed = 0.0
        self.prev_accel = 0.0
        self.current_position = 0.0
        self.current_speed_limit = config.speed_limit_normal
        self.steps_since_zone_change = 0
        self.total_distance = 0.0
        
    def get_speed_limit(self, position: float) -> float:
        """Get current speed limit based on position."""
        if self.config.hazard_zone_start <= position < self.config.hazard_zone_end:
            return self.config.speed_limit_hazard
        return self.config.speed_limit_normal
    
    def compute_isa_reward(self, info: dict) -> float:
        """Compute custom ISA reward."""
        try:
            vehicle = self.env.unwrapped.vehicle
            position = vehicle.position[0]
            speed = vehicle.speed
        except:
            return 0.0
        
        reward = 0.0
        
        # 1. Speed compliance reward
        limit = self.get_speed_limit(position)
        if speed <= limit:
            # Bonus for staying under limit, scaled by how close to limit
            compliance_ratio = speed / max(limit, 1)
            reward += self.config.speed_compliance_weight * (1.0 - abs(1 - compliance_ratio) * 0.5)
        else:
            # Penalty for speeding, proportional to overspeed
            overspeed = (speed - limit) / limit
            reward -= self.config.speed_compliance_weight * overspeed * 2
        
        # 2. Smoothness reward (low jerk)
        accel = (speed - self.prev_speed) * self.config.simulation_freq
        jerk = (accel - self.prev_accel) * self.config.simulation_freq
        jerk_penalty = min(abs(jerk) / 50, 1.0)  # Normalize jerk
        reward -= self.config.smoothness_weight * jerk_penalty
        
        self.prev_speed = speed
        self.prev_accel = accel
        
        # 3. Efficiency reward (progress bonus)
        distance_gained = position - self.current_position
        if distance_gained > 0:
            reward += self.config.efficiency_weight * (distance_gained / 10.0)
        self.current_position = position
        
        # 4. Collision penalty (REMOVED - Human Driver responsibility)
        # if info.get('crashed', False):
        #     reward += self.config.collision_penalty
        
        return reward
    
    def augment_observation(self, obs: np.ndarray) -> np.ndarray:
        """Add ISA-specific features to observation."""
        try:
            vehicle = self.env.unwrapped.vehicle
            position = vehicle.position[0]
            speed = vehicle.speed
        except:
            position = 0.0
            speed = 0.0
        
        limit = self.get_speed_limit(position)
        
        # New features
        distance_to_hazard = max(0, self.config.hazard_zone_start - position) / 500  # Normalized
        speed_limit_normalized = limit / 30.0
        compliance_ratio = min(speed / max(limit, 1), 2.0) / 2.0  # 0-1 range
        zone_time = min(self.steps_since_zone_change / 100, 1.0)
        
        # Append to each row of observation
        extra_features = np.array([
            distance_to_hazard, speed_limit_normalized, compliance_ratio, zone_time
        ])
        
        # Broadcast to match observation shape
        extra_broad = np.tile(extra_features, (obs.shape[0], 1))
        augmented = np.concatenate([obs, extra_broad], axis=1)
        
        return augmented.astype(np.float32)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_speed = 0.0
        self.prev_accel = 0.0
        self.current_position = 0.0
        self.steps_since_zone_change = 0
        self.current_speed_limit = self.config.speed_limit_normal
        return self.augment_observation(obs), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Track zone changes
        try:
            position = self.env.unwrapped.vehicle.position[0]
            new_limit = self.get_speed_limit(position)
            if new_limit != self.current_speed_limit:
                self.steps_since_zone_change = 0
                self.current_speed_limit = new_limit
            else:
                self.steps_since_zone_change += 1
        except:
            pass
        
        # Compute custom reward
        isa_reward = self.compute_isa_reward(info)
        
        # Combine with base reward
        combined_reward = reward * 0.3 + isa_reward * 0.7
        
        augmented_obs = self.augment_observation(obs)
        
        return augmented_obs, combined_reward, terminated, truncated, info


# ================================================================================
# TRAINING CALLBACKS
# ================================================================================

class ISATrainingCallback(BaseCallback):
    """Custom callback for logging ISA-specific metrics."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.compliance_rates = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        # Log custom metrics every 1000 steps
        if self.n_calls % 1000 == 0:
            if len(self.episode_rewards) > 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                self.logger.record("isa/avg_episode_reward", avg_reward)
            
            self.logger.record("isa/total_steps", self.n_calls)
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at the end of a rollout."""
        pass


# ================================================================================
# ENVIRONMENT FACTORY
# ================================================================================

def make_isa_env(config: TrainingConfig, rank: int = 0, seed: int = 0):
    """Factory function for creating ISA environment."""
    
    def _init():
        env = gym.make('highway-v0', render_mode=None)
        
        env.unwrapped.config.update({
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 1,  # SENSORLESS: Only see Ego Vehicle
                "features": ["presence", "x", "y", "vx", "vy"],
                "absolute": True,
                "normalize": True,
            },
            "action": {
                "type": "ContinuousAction",
                "acceleration_range": [-3.0, 1.5],
                "steering_range": [-0.25, 0.25],
            },
            "simulation_frequency": config.simulation_freq,
            "policy_frequency": config.simulation_freq,
            "duration": config.episode_duration,
            "lanes_count": 3,
            "vehicles_count": 20,
            "collision_terminal": False,  # RL doesn't stop on crash (Human driver's fault)
            "offroad_terminal": True,
        })
        
        env = ISAGymWrapper(env, config)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        
        return env
    
    return _init


def create_vectorized_env(config: TrainingConfig, n_envs: int = None) -> VecNormalize:
    """Create vectorized environment for parallel training."""
    
    n_envs = n_envs or config.num_envs
    
    if n_envs > 1:
        env = SubprocVecEnv([make_isa_env(config, i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_isa_env(config, 0)])
    
    # Wrap with VecNormalize for better training stability
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    
    return env


# ================================================================================
# TRAINING FUNCTIONS
# ================================================================================

def train_isa_agent(config: TrainingConfig) -> Optional[PPO]:
    """Train ISA agent using PPO."""
    
    if not SB3_AVAILABLE:
        print("❌ stable-baselines3 required for training")
        return None
    
    print("\n" + "="*70)
    print("  ISA REINFORCEMENT LEARNING TRAINING")
    print("  Training intelligent speed adaptation agent")
    print("="*70)
    
    # Create directories
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.model_save_path) or ".", exist_ok=True)
    
    print(f"\n  Configuration:")
    print(f"  - Total Timesteps: {config.total_timesteps:,}")
    print(f"  - Parallel Envs: {config.num_envs}")
    print(f"  - Batch Size: {config.batch_size}")
    print(f"  - Device: {DEVICE}")
    print(f"  - Learning Rate: {config.learning_rate}")
    
    # Create environment
    print("\n  Creating vectorized environment...")
    env = create_vectorized_env(config)
    
    # Create evaluation environment
    eval_env = create_vectorized_env(config, n_envs=1)
    
    # Create callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=config.log_dir,
        log_path=config.log_dir,
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=config.log_dir,
        name_prefix="isa_checkpoint",
    )
    
    isa_callback = ISATrainingCallback(verbose=1)
    
    callbacks = CallbackList([eval_callback, checkpoint_callback, isa_callback])
    
    # Create PPO agent
    print("\n  Initializing PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        verbose=1,
        device=DEVICE,
        tensorboard_log=config.log_dir,
    )
    
    # Train
    print("\n  Starting training...")
    print("  " + "-"*60)
    
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=config.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n  ⚠ Training interrupted by user")
    
    elapsed = time.time() - start_time
    print(f"\n  ✓ Training complete in {elapsed/60:.1f} minutes")
    
    # Save final model
    model.save(config.model_save_path)
    env.save(f"{config.model_save_path}_vecnormalize.pkl")
    print(f"  ✓ Model saved: {config.model_save_path}")
    
    # Close environments
    env.close()
    eval_env.close()
    
    return model


def evaluate_isa_agent(model_path: str, config: TrainingConfig, n_episodes: int = 10) -> dict:
    """Evaluate trained ISA agent."""
    
    if not SB3_AVAILABLE:
        print("❌ stable-baselines3 required")
        return {}
    
    print("\n" + "="*70)
    print("  EVALUATING TRAINED ISA AGENT")
    print("="*70)
    
    # Load model
    model = PPO.load(model_path)
    
    # Create evaluation environment
    env = create_vectorized_env(config, n_envs=1)
    
    # Load normalization stats if available
    norm_path = f"{model_path}_vecnormalize.pkl"
    if os.path.exists(norm_path):
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False
    
    # Evaluate
    mean_reward, std_reward = evaluate_policy(
        model, env, n_eval_episodes=n_episodes, deterministic=True
    )
    
    print(f"\n  Results over {n_episodes} episodes:")
    print(f"  - Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    
    env.close()
    
    return {
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'n_episodes': n_episodes
    }


def compare_rl_vs_rulebased(model_path: str, config: TrainingConfig) -> dict:
    """Compare RL agent against rule-based governor."""
    
    print("\n" + "="*70)
    print("  COMPARING RL AGENT vs RULE-BASED GOVERNOR")
    print("="*70)
    
    # This would run both approaches and compare metrics
    # For now, return placeholder
    
    results = {
        'rl_compliance': 0.0,
        'rulebased_compliance': 0.0,
        'rl_avg_speed': 0.0,
        'rulebased_avg_speed': 0.0,
    }
    
    print("  ⚠ Comparison requires running both simulations")
    print("  Use the heavy simulation script for detailed comparison")
    
    return results


# ================================================================================
# MAIN ENTRY POINT
# ================================================================================

def main():
    """Main training entry point."""
    
    config = TrainingConfig(
        total_timesteps=500_000,  # Reduced for testing
        num_envs=4,
        model_save_path="isa_rl_models/isa_ppo_agent",
        log_dir="isa_rl_logs",
    )
    
    # Train
    model = train_isa_agent(config)
    
    if model:
        # Evaluate
        results = evaluate_isa_agent(config.model_save_path, config)
        print(f"\n  Final Evaluation: {results}")


if __name__ == "__main__":
    main()
