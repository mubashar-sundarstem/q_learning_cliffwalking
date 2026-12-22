import numpy as np
import gymnasium as gym
import base64
from IPython.display import HTML

# Create environment with video recording wrapper
env = gym.make("CliffWalking-v1" ,render_mode ="rgb_array")
env = gym.wrappers.RecordVideo(env , video_folder = "videos", episode_trigger =lambda x: True)

def  save_video_of_optimal_policy(env, Q):
    state , info = env.reset()
    done = False
    while not done:
        action = np.argmax(Q[state])
        next_state , reward, terminated, truncated, _ = env.step(action)
        state =  next_state
        done = terminated or truncated

    env.close()
    return "videos"  #this is the folderr containing video

def show_video(video_folder):
    import os

    from pathlib import Path
    # Get the latest video file
    video_path = sorted(Path(video_folder).glob("*.mp4"))[-1]
    mp4 = open(video_path, 'rb').read()
    data_url = "data:video/mp4;base64," + base64.b64encode(mp4).decode()
    return HTML(f"<video width=400 controls><source src='{data_url}' type='video/mp4'></video>")

# Capture video using the optimal policy from Q-table
video_folder = save_video_of_optimal_policy(env, Q_value)
show_video(video_folder)

