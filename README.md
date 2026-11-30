# 🚀 Lunar Lander RL: Demonstrating & Fixing Reward Hacking with PPO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/lunar-lander-reward-shaping/blob/main/Rocket_landing.ipynb)

An end-to-end Reinforcement Learning project built with **Gymnasium (`LunarLander-v3`)** and **Stable-Baselines3 (PPO)** demonstrating how flawed reward shaping causes **reward hacking**—and how to engineer a progress-based reward function to fix it.

---

## 📊 Experimental Results (1,000,000 Timesteps Each)

| Experiment Stage | Reward Rule | Training Score (`ep_rew_mean`) | True Eval Score (10-Ep Mean) | Avg Flight Time | Observed Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Clueless Agent** | Random actions (untrained) | — | `-142.65` | ~96 frames | Spins out and crashes immediately |
| **2. Baseline PPO** | Default Gymnasium reward | `~250` | `252.39` | 365 frames | Lands safely between the flags |
| **3. Reward Hacked** | `+1.0` per frame upright & slow | `734.00` *(Illusion)* | `193.31` | 576 frames | **Exploits loophole:** hovers in mid-air to farm points |
| **4. Fixed Reward** | Progress delta (`5x`) + `-0.05`/frame fee | `257.00` | **`273.36 ± 16.62`** | **270 frames** | Fast, stable, fuel-efficient touchdown |

---

## 🎥 Simulation Recordings (Located in `/videos`)
* **`clueless_rocket-episode-0.mp4`:** Untrained random policy crashing (`-142.65`).
* **`good_landing-episode-0.mp4`:** Baseline PPO landing cleanly (`252.39`).
* **`hacked_hover-episode-0.mp4`:** Reward-hacked agent stalling in mid-air to farm points (`193.31` true score).
* **`fixed_landing-episode-0.mp4`:** Fixed progress + time-penalty agent landing in 270 frames (`273.36` mean score).

---

## 🧠 Custom Reward Shaping Wrapper

```python
class FixedRewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        curr_stability = np.hypot(obs[2], obs[3]) + abs(obs[4])
        
        # Reward frame-to-frame improvement instead of static hovering
        progress_bonus = (self.prev_stability - curr_stability) * 5.0
        self.prev_stability = curr_stability
        
        # Penalize lingering in mid-air
        reward += progress_bonus - 0.05
        return obs, reward, terminated, truncated, info