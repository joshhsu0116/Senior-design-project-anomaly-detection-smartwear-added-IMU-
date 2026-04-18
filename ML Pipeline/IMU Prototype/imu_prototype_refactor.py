import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew

plt.rcParams["figure.figsize"] = (12, 4)


def generate_signals(fs=50, duration=20):
    t = np.arange(0, duration, 1 / fs)

    ax = 0.2 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.02, len(t))
    ay = 0.1 * np.sin(2 * np.pi * 1.2 * t + np.pi / 4) + np.random.normal(0, 0.02, len(t))
    az = 1.0 + 0.1 * np.cos(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.02, len(t))

    gx = 40 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 1.0, len(t))
    gy = 20 * np.sin(2 * np.pi * 1.2 * t + np.pi / 6) + np.random.normal(0, 1.0, len(t))
    gz = 10 * np.cos(2 * np.pi * 1.2 * t) + np.random.normal(0, 1.0, len(t))

    return t, ax, ay, az, gx, gy, gz


def inject_anomalies(t, ax, ay, az, fs):
    """
    Inject 2–4 anomalies per signal.
    Goal: make spike and drift overlap more in feature space.
    Returns list of (start_idx, end_idx, anomaly_type).
    """
    n_anomalies = np.random.randint(2, 5)  # 2, 3, or 4
    max_duration = 2.8
    timeline_start = 1.0
    timeline_end = len(t) / fs - 1.0
    slot_size = (timeline_end - timeline_start) / n_anomalies

    injected = []

    for i in range(n_anomalies):
        anomaly_type = np.random.choice(["spike", "drift"])
        duration = np.random.uniform(0.8, max_duration)

        slot_start = timeline_start + i * slot_size
        latest_start = slot_start + slot_size - duration - 0.1
        latest_start = max(slot_start, latest_start)
        start_time = np.random.uniform(slot_start, latest_start)

        start_idx = int(start_time * fs)
        end_idx = min(int((start_time + duration) * fs), len(ax) - 1)
        seg_len = end_idx - start_idx

        if seg_len < 5:
            continue

        local_t = np.linspace(0, 1, seg_len)

        if anomaly_type == "spike":
            # Less extreme than before, so spikes do not automatically dominate.
            base_shift = np.random.uniform(0.2, 0.8)
            noise_sigma = np.random.uniform(0.08, 0.30)

            # Envelope keeps spike localized but not perfectly abrupt.
            envelope = np.sin(np.pi * local_t) ** np.random.uniform(0.8, 1.5)

            ax[start_idx:end_idx] += (
                base_shift * envelope
                + np.random.normal(0, noise_sigma, seg_len)
            )

            ay[start_idx:end_idx] += np.random.normal(
                0, noise_sigma * np.random.uniform(0.8, 1.2), seg_len
            )

            az[start_idx:end_idx] += np.random.normal(
                0, noise_sigma * np.random.uniform(0.8, 1.2), seg_len
            )

            # Sometimes add a small baseline rise so some spikes resemble short drifts.
            if np.random.rand() < 0.45:
                ax[start_idx:end_idx] += np.linspace(
                    0, np.random.uniform(0.1, 0.4), seg_len
                )

        else:  # drift
            # Stronger and noisier than before, so drift can resemble mild spikes.
            drift_strength = np.random.uniform(0.5, 1.3)
            noise_sigma = np.random.uniform(0.08, 0.25)
            curve_power = np.random.uniform(0.8, 1.6)

            drift_curve = (local_t ** curve_power) * drift_strength

            # Add waviness + noise so drift is not perfectly smooth.
            waviness = np.random.uniform(0.03, 0.12) * np.sin(
                2 * np.pi * np.random.uniform(1.0, 3.0) * local_t
            )

            ax[start_idx:end_idx] += drift_curve + waviness + np.random.normal(
                0, noise_sigma, seg_len
            )

            ay[start_idx:end_idx] += np.random.normal(
                0, noise_sigma * np.random.uniform(0.8, 1.2), seg_len
            )

            az[start_idx:end_idx] += np.random.normal(
                0, noise_sigma * np.random.uniform(0.8, 1.2), seg_len
            )

            # Sometimes add a short noisy burst inside drift so some drifts resemble spikes.
            if np.random.rand() < 0.35:
                sub_len = max(4, int(seg_len * np.random.uniform(0.15, 0.35)))
                sub_start = np.random.randint(0, max(1, seg_len - sub_len))
                ax[start_idx + sub_start:start_idx + sub_start + sub_len] += np.random.normal(
                    0, np.random.uniform(0.12, 0.35), sub_len
                )

        injected.append((start_idx, end_idx, anomaly_type))

    return ax, ay, az, injected


def compute_acc_mag(ax, ay, az):
    return np.sqrt(ax**2 + ay**2 + az**2)


def detect_anomaly_segments(acc_mag, t, fs, threshold=1.3):
    window_size = int(0.5 * fs)

    rolling_std = np.array([
        np.std(acc_mag[max(0, i - window_size):i + 1])
        for i in range(len(acc_mag))
    ])

    is_anomaly = (acc_mag > threshold) | (rolling_std > 0.35)
    anomaly_indices = np.where(is_anomaly)[0]

    segments = []
    if len(anomaly_indices) > 0:
        start_idx = anomaly_indices[0]
        prev_idx = anomaly_indices[0]

        max_gap = int(0.1 * fs)
        min_len = int(0.3 * fs)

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

    return is_anomaly, segments, threshold


def extract_segment_features(acc_mag, t, segments):
    features = []

    for start_idx, end_idx in segments:
        segment_acc = acc_mag[start_idx:end_idx + 1]
        duration_s = t[end_idx] - t[start_idx]
        peak_mag = np.max(segment_acc)
        range_mag = peak_mag - np.min(segment_acc)
        mean_mag = np.mean(segment_acc)
        std_mag = np.std(segment_acc)
        skewness = skew(segment_acc)

        features.append({
            "start_time": t[start_idx],
            "end_time": t[end_idx],
            "duration_s": duration_s,
            "range_mag": range_mag,
            "peak_mag": peak_mag,
            "mean_mag": mean_mag,
            "std_mag": std_mag,
            "skewness": skewness,
        })

    return features


def label_segment_by_overlap(seg_start, seg_end, injected, min_overlap=0.3):
    seg_len = seg_end - seg_start + 1
    best_label = "normal"
    best_fraction = 0.0

    for inj_start, inj_end, inj_type in injected:
        overlap_start = max(seg_start, inj_start)
        overlap_end = min(seg_end, inj_end)
        overlap_samples = max(0, overlap_end - overlap_start + 1)
        fraction = overlap_samples / seg_len

        if fraction > best_fraction:
            best_fraction = fraction
            best_label = inj_type if fraction >= min_overlap else "normal"

    return best_label


def plot_results(df, t, acc_mag, is_anomaly, segments, threshold):
    plt.figure()
    plt.plot(df["time"], df["ax"], label="ax")
    plt.plot(df["time"], df["ay"], label="ay")
    plt.plot(df["time"], df["az"], label="az")
    plt.legend()
    plt.title("Accelerometer Signals")
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration")
    plt.tight_layout()

    plt.figure()
    plt.plot(t, acc_mag, label="acc_mag")
    plt.title("Acceleration Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.tight_layout()

    plt.figure()
    plt.plot(t, acc_mag, label="acc_mag")
    plt.axhline(threshold, color="orange", linestyle="--", label="threshold")
    plt.scatter(t[is_anomaly], acc_mag[is_anomaly], s=10, label="detected anomaly points")

    first = True
    for start_idx, end_idx in segments:
        plt.axvspan(
            t[start_idx], t[end_idx],
            color="green", alpha=0.15,
            label="detected segment" if first else "_nolegend_"
        )
        first = False

    plt.title("Acceleration Magnitude with Threshold Detection")
    plt.xlabel("Time (s)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    print("Setup complete")

    fs = 50
    duration = 20
    n_runs = 300

    all_features = []

    for _ in range(n_runs):
        t, ax, ay, az, gx, gy, gz = generate_signals(fs, duration)
        ax, ay, az, injected = inject_anomalies(t, ax, ay, az, fs)

        acc_mag = compute_acc_mag(ax, ay, az)
        is_anomaly, segments, threshold = detect_anomaly_segments(acc_mag, t, fs)

        features = extract_segment_features(acc_mag, t, segments)

        for f, (seg_start, seg_end) in zip(features, segments):
            row = f.copy()
            row["label"] = label_segment_by_overlap(seg_start, seg_end, injected)
            all_features.append(row)

    df_dataset = pd.DataFrame(all_features)
    print("Total dataset rows:", len(df_dataset))
    print("Label distribution:\n", df_dataset["label"].value_counts())
    df_dataset.to_csv(
        r"C:\Users\joshh\OneDrive\Desktop\Wearable-Health-Device-main\ML Pipeline\IMU Prototype\imu_segment_dataset.csv",
        index=False
    )

    # One final example for display
    t, ax, ay, az, gx, gy, gz = generate_signals(fs, duration)
    ax, ay, az, injected = inject_anomalies(t, ax, ay, az, fs)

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

    acc_mag = compute_acc_mag(ax, ay, az)
    is_anomaly, segments, threshold = detect_anomaly_segments(acc_mag, t, fs)

    print("\nInjected anomaly intervals:")
    for s, e, atype in injected:
        print(f"  {t[s]:.2f}s to {t[e]:.2f}s  [{atype}]")

    print("\nDetected segments and assigned labels:")
    features = extract_segment_features(acc_mag, t, segments)
    for f, (seg_start, seg_end) in zip(features, segments):
        label = label_segment_by_overlap(seg_start, seg_end, injected)
        print(
            f"  {f['start_time']:.2f}s to {f['end_time']:.2f}s | "
            f"duration={f['duration_s']:.2f}s, "
            f"range={f['range_mag']:.2f}, "
            f"peak={f['peak_mag']:.2f}, "
            f"skewness={f['skewness']:.2f}, "
            f"label={label}"
        )

    plot_results(df, t, acc_mag, is_anomaly, segments, threshold)


if __name__ == "__main__":
    main()