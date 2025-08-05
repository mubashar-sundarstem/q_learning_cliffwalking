# Q-Learning CliffWalking (Gymnasium)

This project implements **Q-learning** using OpenAI Gymnasium's **CliffWalking-v1** environment.

It includes:

- 🧠 `train_cliffwalking.py` — trains a Q-learning agent and saves the learned Q-table.
- 🎥 `visualize_cliffwalking.py` — visualizes the agent using the learned Q-table and generates a video of the optimal policy.

---

## 📌 How to Run

1. **Install dependencies**

    ```bash
    pip install gymnasium[all] numpy
    ```

    > Gym may need `ffmpeg` for video rendering. On Ubuntu/Debian:
    ```bash
    sudo apt install ffmpeg
    ```

2. **Train the agent**

    Run the training script:

    ```bash
    python train_cliffwalking.py
    ```

    This will train the agent and save `q_table.npy`.

3. **Visualize the agent**

    Run the visualization script:

    ```bash
    python visualize_cliffwalking.py
    ```

    This will generate a video in the `videos/` folder using the trained Q-table.

---

## 📂 Project Structure


