import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (12, 4)

print("Setup complete")

# Sampling settings
fs = 50
duration = 20  # seconds
t = np.arange(0, duration, 1 / fs)

# Simple synthetic IMU signals
ax = 0.2 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.02, len(t))
ay = 0.1 * np.sin(2 * np.pi * 1.2 * t + np.pi / 4) + np.random.normal(0, 0.02, len(t))
az = 1.0 + 0.1 * np.cos(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.02, len(t))

gx = 40 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 1.0, len(t))
gy = 20 * np.sin(2 * np.pi * 1.2 * t + np.pi / 6) + np.random.normal(0, 1.0, len(t))
gz = 10 * np.cos(2 * np.pi * 1.2 * t) + np.random.normal(0, 1.0, len(t))

# Inject anomaly (simulate bad motion)
anomaly_start = int(8 * fs)
anomaly_end = int(10 * fs)

# Strong anomaly (clearly visible)
ax[anomaly_start:anomaly_end] += 1.0 * np.sin(20 * t[anomaly_start:anomaly_end])
ay[anomaly_start:anomaly_end] += np.random.normal(0, 1.0, anomaly_end - anomaly_start)
az[anomaly_start:anomaly_end] += np.random.normal(0, 1.0, anomaly_end - anomaly_start)

# Put into dataframe
df = pd.DataFrame({
    "time": t,
    "ax": ax,
    "ay": ay,
    "az": az,
    "gx": gx,
    "gy": gy,
    "gz": gz
})

print("\nFirst 5 rows:")
print(df.head())

# Plot accelerometer signals
plt.figure()
plt.plot(df["time"], df["ax"], label="ax")
plt.plot(df["time"], df["ay"], label="ay")
plt.plot(df["time"], df["az"], label="az")
plt.legend()
plt.title("Accelerometer Signals")
plt.xlabel("Time (s)")
plt.ylabel("Acceleration")
plt.tight_layout()
plt.axvspan(8, 10, color='red', alpha=0.2)


acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
# Simple threshold-based anomaly detection
threshold = 1.8
is_anomaly = acc_mag > threshold
# Find contiguous anomaly segments
anomaly_indices = np.where(is_anomaly)[0]

segments = []
if len(anomaly_indices) > 0:
    start_idx = anomaly_indices[0]
    prev_idx = anomaly_indices[0]

    max_gap = int(0.2 * fs)   # allow small gaps up to 0.2 s
    min_len = int(0.3 * fs)   # keep only segments at least 0.3 s long

    for idx in anomaly_indices[1:]:
        if idx - prev_idx <= max_gap:
            prev_idx = idx
        else:
            if prev_idx - start_idx + 1 >= min_len:
                segments.append((start_idx, prev_idx))
            start_idx = idx
            prev_idx = idx

    if prev_idx - start_idx + 1 >= min_len:
        segments.append((start_idx, prev_idx))
    
print("\nDetected anomaly segments:")
for start_idx, end_idx in segments:
    print(f"{t[start_idx]:.2f}s to {t[end_idx]:.2f}s")


# ADD THIS BLOCK RIGHT HERE ↓↓↓
print("\nSegment features:")
for start_idx, end_idx in segments:
    segment_acc = acc_mag[start_idx:end_idx + 1]
    duration_s = t[end_idx] - t[start_idx]
    peak_mag = np.max(segment_acc)
    mean_mag = np.mean(segment_acc)
    std_mag = np.std(segment_acc)

    print(
        f"Segment {t[start_idx]:.2f}s to {t[end_idx]:.2f}s | "
        f"duration={duration_s:.2f}s, "
        f"peak={peak_mag:.2f}, "
        f"mean={mean_mag:.2f}, "
        f"std={std_mag:.2f}"
    )

plt.figure()
plt.plot(t, acc_mag, label="acc_mag")
plt.axvspan(8, 10, color='red', alpha=0.2)
plt.title("Acceleration Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Magnitude")
plt.legend()
plt.tight_layout()


plt.figure()
plt.plot(t, acc_mag, label="acc_mag")
plt.axhline(threshold, color="orange", linestyle="--", label="threshold")

# Highlight detected anomaly points
plt.scatter(t[is_anomaly], acc_mag[is_anomaly], s=10, label="detected anomaly points")

first = True
for start_idx, end_idx in segments:
    if first:
        plt.axvspan(t[start_idx], t[end_idx], color="green", alpha=0.15, label="detected anomaly segment")
        first = False
    else:
        plt.axvspan(t[start_idx], t[end_idx], color="green", alpha=0.15)

plt.title("Acceleration Magnitude with Threshold Detection")
plt.xlabel("Time (s)")
plt.ylabel("Magnitude")
plt.legend()
plt.tight_layout()
plt.show()