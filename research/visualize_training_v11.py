import pandas as pd
import matplotlib.pyplot as plt
import os
import json

def generate_dashboard():
    csv_path = "d:/ydj/AutoBTCTrading/data/tensorboard/V11_Aggressive.monitor.csv"
    output_image = "d:/ydj/AutoBTCTrading/data/v11_health_pulse.png"
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path, skiprows=1)
    
    # "Strength" = Reward scaled by survival (how much profit per step)
    df['strength'] = df['r'] / df['l']
    df['strength_smooth'] = df['strength'].rolling(window=20).mean()
    
    # "Stability" = Inverse of Rolling Std of survival length (higher = more stable)
    rolling_std = df['l'].rolling(window=20).std()
    df['stability'] = 1.0 / (rolling_std + 1.0)
    df['stability_smooth'] = df['stability'].rolling(window=20).mean()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    plt.style.use('dark_background')
    
    # Plot 1: Intelligence/Strength Pulse (Is it learning to profit?)
    ax1.plot(df.index, df['strength_smooth'], color='#00d4ff', linewidth=3)
    ax1.fill_between(df.index, df['strength_smooth'], color='#00d4ff', alpha=0.1)
    ax1.set_title("V11 STRENGTH PULSE (Profit Potential Per Step)", fontsize=12, color='#00d4ff', loc='left')
    ax1.set_ylabel("Alpha Capture Rate")
    ax1.grid(True, alpha=0.05)
    
    # Plot 2: Stability Pulse (Is it becoming less erratic?)
    ax2.plot(df.index, df['stability_smooth'], color='#ff007c', linewidth=3)
    ax2.fill_between(df.index, df['stability_smooth'], color='#ff007c', alpha=0.1)
    ax2.set_title("V11 STABILITY PULSE (Decision Robustness)", fontsize=12, color='#ff007c', loc='left')
    ax2.set_ylabel("Coherence Score")
    ax2.set_xlabel("Training Episodes")
    ax2.grid(True, alpha=0.05)
    
    plt.tight_layout()
    plt.savefig(output_image)
    print(f"✅ Pulse Dashboard generated at {output_image}")
    
    # Stats for summary
    latest_r = df['r'].iloc[-1]
    avg_l = df['l'].mean()
    total_steps = df['l'].sum()
    
    stats = {
        "latest_reward": float(latest_r),
        "avg_survival_steps": float(avg_l),
        "total_steps_seen": int(total_steps),
        "episodes_completed": len(df)
    }
    with open(csv_path.replace(".csv", ".stats.json"), "w") as f:
        json.dump(stats, f)

if __name__ == "__main__":
    generate_dashboard()
