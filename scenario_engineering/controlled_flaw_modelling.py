# Controlled Flaw Modelling Implementation inspired by STEB https://arxiv.org/abs/2505.21160
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA


### Morphological Flawed Scenario Engineering ###
def oversmoothing(data, landmarks, clinical_landmarks, window_size=4):
    """
    Simulates a generative model that fails to capture high-frequency variance
    by over-smoothing the synthetic functional data.

    `window_size` is in samples on raw 10 s x 100 Hz strips (1 sample = 10 ms).
    QRS is ~8-12 samples, so 4 pts round notches and 20 pts flatten ST/T.
    """    
    # Apply a moving average across the time dimension (axis=1)
    # The 'nearest' mode handles edge effects cleanly
    smoothed_data = uniform_filter1d(data, size=window_size, axis=1, mode='nearest')
    
    return smoothed_data, landmarks, clinical_landmarks

def gaussian_noise(real_data, landmarks, clinical_landmarks=None, noise_multiplier=0.05):
    """
    Adds Gaussian noise scaled to the active (non-padded) ECG amplitude.

    `noise_multiplier` is a multiple of that std: ~0.05 is subtle EMG-scale
    artifact; ~1.0 is poor-quality but QRS-visible noise. Isoelectric padding
    is excluded so zeros do not shrink the noise scale.
    """
    active = np.abs(real_data) > 1e-6
    data_std = np.std(real_data[active]) if np.any(active) else np.std(real_data)
    noise = np.random.normal(loc=0.0, scale=data_std * noise_multiplier, size=real_data.shape)

    synthetic_data = real_data + noise

    return synthetic_data, landmarks, clinical_landmarks

### Distributional Flawed Scenario Engineering ###
def _cluster_waveforms(real_data, n_clusters=10, n_components=30):
    """PCA + Ward partition of raw waveforms. Returns labels shaped ``(N,)``."""
    X = np.asarray(real_data, dtype=np.float64)
    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)
    elif X.ndim != 2:
        raise ValueError(f"real_data must be 2D or 3D, got shape {X.shape}")

    n_samples, n_features = X.shape
    if n_samples < n_clusters:
        raise ValueError(
            f"Only {n_samples} records available; cannot form {n_clusters} clusters."
        )

    std = X.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    z = (X - X.mean(axis=0)) / std
    n_comp = int(min(n_components, n_samples - 1, n_features))
    emb = PCA(n_components=n_comp, random_state=0).fit_transform(z) if n_comp >= 1 else z
    return fcluster(linkage(emb, method="ward"), t=n_clusters, criterion="maxclust")


def mode_collapse_number_of_modes(
    real_data,
    real_landmarks,
    real_clinical_landmarks,
    n_drop=1,
    n_clusters=10,
    n_components=30,
):
    """
    Mode dropping: remove entire waveform clusters from the synthetic set.

    Real data are partitioned into ``n_clusters`` Ward clusters (PCA embedding).
    The ``n_drop`` largest clusters are discarded and their mass is replaced by
    resampling from the remaining clusters, so every synthetic sample is still
    an uncorrupted real ECG while whole manifold regions are empty.
    """
    real_data = np.asarray(real_data)
    n_total = int(real_data.shape[0])
    n_drop = int(n_drop)
    n_clusters = int(n_clusters)

    if n_drop < 1:
        raise ValueError(f"n_drop must be >= 1, got {n_drop}")
    if n_drop >= n_clusters:
        raise ValueError(
            f"n_drop={n_drop} must leave at least one cluster (n_clusters={n_clusters})."
        )

    labels = _cluster_waveforms(
        real_data, n_clusters=n_clusters, n_components=n_components
    )
    # Stable progressive dropping: largest clusters first.
    cluster_ids = np.unique(labels)
    sizes = np.array([(labels == c).sum() for c in cluster_ids])
    drop_order = cluster_ids[np.argsort(-sizes)]
    dropped = set(drop_order[:n_drop].tolist())
    kept_mask = np.array([lab not in dropped for lab in labels], dtype=bool)
    kept_indices = np.where(kept_mask)[0]
    if kept_indices.size == 0:
        raise ValueError("All clusters were dropped; nothing left to resample from.")

    n_missing = n_total - int(kept_indices.size)
    if n_missing < 0:
        # Should not happen: kept is a subset of real.
        kept_indices = np.random.choice(kept_indices, size=n_total, replace=False)
        n_missing = 0

    if n_missing > 0:
        fill_indices = np.random.choice(kept_indices, size=n_missing, replace=True)
        selected = np.concatenate([kept_indices, fill_indices])
    else:
        selected = kept_indices

    shuffle_idx = np.random.permutation(selected.size)
    selected = selected[shuffle_idx]
    return (
        real_data[selected],
        real_landmarks[selected],
        real_clinical_landmarks[selected],
    )


def mode_collapse_spike_ratio(
    real_data,
    real_landmarks,
    real_clinical_landmarks,
    spike_ratio=0.20,
):
    """
    Density-spike mode collapse via duplication of a single real template.

    ``spike_ratio`` is the fraction of the output set copied from one randomly
    chosen template. The remainder is a random subset of the source that
    excludes that template.
    """
    real_data = np.asarray(real_data)
    n_total = int(real_data.shape[0])
    spike_ratio = float(spike_ratio)

    if not (0.0 < spike_ratio <= 1.0):
        raise ValueError(f"spike_ratio must be in (0, 1], got {spike_ratio}")

    spike_size = int(round(spike_ratio * n_total))
    if spike_size < 1:
        raise ValueError(
            f"spike_ratio={spike_ratio} yields empty spikes on n_total={n_total}."
        )
    if spike_size > n_total:
        raise ValueError(f"Collapsed mass {spike_size} exceeds n_total={n_total}.")
    remaining_samples = n_total - spike_size

    mode_index = int(np.random.choice(n_total, size=1, replace=False)[0])
    template = real_data[mode_index]
    template_landmarks = real_landmarks[mode_index]
    template_clinical_landmarks = real_clinical_landmarks[mode_index]

    collapsed_data = np.repeat(template[None, ...], spike_size, axis=0)
    collapsed_landmarks = np.repeat(template_landmarks[None, ...], spike_size, axis=0)
    collapsed_clinical_landmarks = np.repeat(
        template_clinical_landmarks[None, ...], spike_size, axis=0
    )

    available = np.setdiff1d(np.arange(n_total), np.array([mode_index]))
    if available.size < remaining_samples:
        raise ValueError(
            f"Not enough non-template records to fill remaining_samples={remaining_samples} "
            f"(available={available.size}, n_total={n_total})."
        )
    rest_indices = np.random.choice(available, size=remaining_samples, replace=False)

    synthetic_data = np.vstack((collapsed_data, real_data[rest_indices]))
    synthetic_landmarks = np.vstack((collapsed_landmarks, real_landmarks[rest_indices]))
    synthetic_clinical_landmarks = np.vstack(
        (collapsed_clinical_landmarks, real_clinical_landmarks[rest_indices])
    )

    shuffle_idx = np.random.permutation(n_total)
    return (
        synthetic_data[shuffle_idx],
        synthetic_landmarks[shuffle_idx],
        synthetic_clinical_landmarks[shuffle_idx],
    )

def baseline_drift(data, landmarks, clinical_landmarks, duration_sec=10.0, drift_freq=0.2, amplitude_fraction=0.5):
    """
    Simulates a low-frequency wandering baseline.
    
    `drift_freq` is the frequency of the drift in Hz (typically 0.1 to 0.5).
    `amplitude_fraction` scales the drift relative to the signal's standard deviation.
    Landmarks are returned unmodified.
    """
    n_samples, t_steps = data.shape
    t = np.linspace(0, duration_sec, t_steps)
    
    distorted_data = np.empty_like(data)
    
    for i in range(n_samples):
        sig_std = np.std(data[i])
        drift_amplitude = sig_std * amplitude_fraction
        
        # Randomize phase so not all records drift in the exact same direction
        phase = np.random.uniform(0, 2 * np.pi)
        
        drift = drift_amplitude * np.sin(2 * np.pi * drift_freq * t + phase)
        distorted_data[i] = data[i] + drift

    # Time domain is untouched, copy landmarks directly
    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)

    return distorted_data, distorted_landmarks, distorted_clinical_landmarks

def spurious_transient(data, landmarks, clinical_landmarks, amplitude_fraction=2.0, num_spikes=1):
    """
    Simulates spurious transients (hallucinated sharp spikes or notches).
    
    `amplitude_fraction` scales the height of the injected spike relative to the 
    signal's standard deviation.
    `num_spikes` determines how many transients to randomly inject per 10s record.
    """
    n_samples, t_steps = data.shape
    distorted_data = np.empty_like(data)
    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)

    for i in range(n_samples):
        sig_std = np.std(data[i])
        distorted_data[i] = data[i].copy()
        
        for _ in range(num_spikes):
            # Pick a random location (keep slightly away from the absolute edges)
            spike_center = np.random.randint(10, t_steps - 10)
            
            # Create a narrow spike (Gaussian with standard deviation of 1 to 3 samples, i.e., 10-30 ms)
            x = np.arange(t_steps)
            spike_width = np.random.uniform(1.0, 3.0) 
            spike_shape = np.exp(-0.5 * ((x - spike_center) / spike_width) ** 2)
            
            # Randomize polarity (it can be a spike pointing up or a notch pointing down)
            polarity = np.random.choice([-1, 1])
            
            # Inject the hallucination
            spike_amplitude = polarity * sig_std * amplitude_fraction
            distorted_data[i] += spike_amplitude * spike_shape
            
    return distorted_data, distorted_landmarks, distorted_clinical_landmarks

# Temporal Flawed Scenario Engineering ###
def _copy_landmark_table(landmarks):
    if isinstance(landmarks, np.ndarray) and landmarks.dtype != object:
        return landmarks.copy()
    return np.array([np.array(m, copy=True) for m in landmarks], dtype=object)

def _as_beat_triplets(marks):
    """Require per-record landmarks of shape (n_beats, 3) = [P, R, T]."""
    marks = np.asarray(marks)
    if marks.ndim != 2 or marks.shape[-1] != 3:
        raise ValueError(
            "Expected per-record landmarks of shape (n_beats, 3) with columns "
            f"[P-onset, R-peak, T-offset]; got shape {marks.shape}."
        )
    return marks

def _r_peak_indices(marks, t_steps):
    """R-peak sample indices, ignoring -1 padding from get_landmarks."""
    marks = _as_beat_triplets(marks).astype(float, copy=False)
    r_peaks = marks[marks[:, 1] >= 0, 1]
    if r_peaks.size == 0:
        return r_peaks
    return np.clip(np.sort(r_peaks), 0.0, float(t_steps - 1))

def _map_valid_indices(marks, mapper, t_steps):
    """Apply mapper to valid (>=0) landmark indices; keep -1 padding as-is.

    align_ecg drops unused beat slots with `R < 0`. Clipping or interpolating
    those -1 sentinels maps them to 0, which then becomes a fake last beat
    and yields an empty trim (`start_idx > end_idx`).
    Accepts (n_beats, 3) P/R/T tables and (n_beats, 5) P/Q/R/S/T tables.
    """
    original = np.asarray(marks)
    if original.ndim != 2:
        raise ValueError(
            "Expected per-record landmarks with shape (n_beats, n_points); "
            f"got shape {original.shape}."
        )
    values = original.astype(float, copy=False).reshape(-1)
    warped = original.copy().reshape(-1)
    valid = values >= 0
    if np.any(valid):
        mapped = np.clip(np.rint(mapper(values[valid])), 0, t_steps - 1)
        warped[valid] = mapped.astype(warped.dtype, copy=False)
    return warped.reshape(original.shape)

def _strictly_increasing(marks, min_step=1e-6):
    out = np.asarray(marks, dtype=float).copy()
    for j in range(1, len(out)):
        if out[j] <= out[j - 1]:
            out[j] = out[j - 1] + min_step
    return out

def _power_warp_indices(marks, alpha, t_steps):
    denom = max(t_steps - 1, 1)

    def _warp(values):
        u = np.clip(values / denom, 0.0, 1.0)
        return (u ** (1.0 / alpha)) * denom

    return _map_valid_indices(marks, _warp, t_steps)

def time_distortion(data, landmarks, clinical_landmarks, alpha=1.03):
    """
    Simulates global time distortion using a power-law warp on raw traces.

    `data` is [N, T] (10 s x 100 Hz => T=1000). Landmarks are sample indices
    into that vector. `alpha` should stay very near 1: even 1.08 shifts the
    midpoint by ~270 ms. The scale grid uses 0.94-1.06 (~110-200 ms).
    """
    n_samples, t_steps = data.shape
    grid = np.linspace(0.0, 1.0, t_steps)
    gamma_t = np.clip(grid ** alpha, 0.0, 1.0)

    distorted_data = np.empty_like(data)
    for i in range(n_samples):
        distorted_data[i] = np.interp(gamma_t, grid, data[i])

    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)
    for i in range(n_samples):
        distorted_landmarks[i] = _power_warp_indices(landmarks[i], alpha, t_steps)
        distorted_clinical_landmarks[i] = _power_warp_indices(clinical_landmarks[i], alpha, t_steps)

    return distorted_data, distorted_landmarks, distorted_clinical_landmarks

def phase_shift(data, landmarks, clinical_landmarks, shift_fraction=0.05):
    """
    Simulates a systematic phase shift of the internal beats on raw traces.

    `data` is [N, T]. Landmarks are sample indices. `shift_fraction` is a
    fraction of the local RR interval: 0.05 ≈ 40 ms and 0.15 ≈ 120 ms at 75 bpm.
    Endpoints 0 and T-1 stay fixed; P/R/T are mapped through the same warp.
    """
    n_samples, t_steps = data.shape
    grid = np.arange(t_steps, dtype=float)

    distorted_data = np.empty_like(data)
    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)

    for i in range(n_samples):
        marks = np.asarray(landmarks[i], dtype=float)
        r_peaks = _r_peak_indices(marks, t_steps)

        orig_marks = np.unique(np.concatenate(([0.0], r_peaks, [float(t_steps - 1)])))
        new_marks = orig_marks.copy()
        
        rr_intervals = np.diff(orig_marks)
        mean_rr = np.mean(rr_intervals) if len(rr_intervals) else 0.0
        base_shift = shift_fraction * mean_rr

        # Strictly enforce monotonicity
        for j in range(1, len(orig_marks) - 1):
            proposed_pos = orig_marks[j] + base_shift
            
            # Create a safe boundary (10% padding from adjacent peaks)
            left_margin = (orig_marks[j] - orig_marks[j-1]) * 0.1
            right_margin = (orig_marks[j+1] - orig_marks[j]) * 0.1
            
            min_allowed = new_marks[j-1] + left_margin
            max_allowed = orig_marks[j+1] - right_margin
            
            # Fallback in case peaks are extremely compressed
            if min_allowed >= max_allowed:
                new_marks[j] = (new_marks[j-1] + orig_marks[j+1]) / 2.0
            else:
                new_marks[j] = np.clip(proposed_pos, min_allowed, max_allowed)

        orig_marks = _strictly_increasing(orig_marks)
        new_marks = _strictly_increasing(new_marks)

        # Interpolation will now strictly preserve topology
        gamma = interp1d(new_marks, orig_marks, kind="linear", bounds_error=False, fill_value="extrapolate")
        inv_gamma = interp1d(orig_marks, new_marks, kind="linear", bounds_error=False, fill_value="extrapolate")

        query = np.clip(gamma(grid), 0.0, float(t_steps - 1))
        distorted_data[i] = np.interp(query, grid, data[i])
        distorted_landmarks[i] = _map_valid_indices(landmarks[i], inv_gamma, t_steps)
        distorted_clinical_landmarks[i] = _map_valid_indices(clinical_landmarks[i], inv_gamma, t_steps)

    return distorted_data, distorted_landmarks, distorted_clinical_landmarks

def phase_jitter(data, landmarks, clinical_landmarks, jitter_fraction=0.05):
    """
    Simulates random phase jitter (desynchronization) of internal beats.

    `data` is [N, T]. Landmarks are sample indices. `jitter_fraction` defines
    the standard deviation of the random shift as a fraction of the RR interval.
    Unlike phase_shift which shifts systematically, this randomizes each beat.
    """
    n_samples, t_steps = data.shape
    grid = np.arange(t_steps, dtype=float)

    distorted_data = np.empty_like(data)
    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)

    for i in range(n_samples):
        marks = np.asarray(landmarks[i], dtype=float)
        r_peaks = _r_peak_indices(marks, t_steps)

        orig_marks = np.unique(np.concatenate(([0.0], r_peaks, [float(t_steps - 1)])))
        new_marks = orig_marks.copy()
        rr_intervals = np.diff(orig_marks)
        mean_rr = np.mean(rr_intervals) if len(rr_intervals) else 0.0
        
        # Apply random jitter to each internal peak
        for j in range(1, len(orig_marks) - 1):
            # Draw random shift from normal distribution
            shift = np.random.normal(loc=0.0, scale=jitter_fraction * mean_rr)
            
            # Constrain shift to prevent peak overlap (maintain causality)
            max_forward = (orig_marks[j + 1] - orig_marks[j]) * 0.4
            max_backward = (orig_marks[j] - new_marks[j - 1]) * 0.4
            shift = np.clip(shift, -max_backward, max_forward)
            
            new_marks[j] += shift

        orig_marks = _strictly_increasing(orig_marks)
        new_marks = _strictly_increasing(new_marks)

        gamma = interp1d(new_marks, orig_marks, kind="linear", bounds_error=False, fill_value="extrapolate")
        inv_gamma = interp1d(orig_marks, new_marks, kind="linear", bounds_error=False, fill_value="extrapolate")

        query = np.clip(gamma(grid), 0.0, float(t_steps - 1))
        distorted_data[i] = np.interp(query, grid, data[i])
        distorted_landmarks[i] = _map_valid_indices(landmarks[i], inv_gamma, t_steps)
        distorted_clinical_landmarks[i] = _map_valid_indices(clinical_landmarks[i], inv_gamma, t_steps)

    return distorted_data, distorted_landmarks, distorted_clinical_landmarks

def loss_of_autocorrelation(data, landmarks, clinical_landmarks, shuffle_ratio=0.5):
    """
    Destroys long-term temporal correlation by shuffling a proportion of heartbeats.
    
    `shuffle_ratio`: Float (0.0 to 1.0). Determines what percentage of the internal 
                     segments are selected for random shuffling. 0.0 means no flaw, 
                     1.0 means complete randomization of the sequence.
    """
    n_samples, t_steps = data.shape
    distorted_data = np.zeros_like(data)
    distorted_landmarks = _copy_landmark_table(landmarks)
    distorted_clinical_landmarks = _copy_landmark_table(clinical_landmarks)

    for i in range(n_samples):
        marks = np.asarray(landmarks[i], dtype=float)
        r_peaks = _r_peak_indices(marks, t_steps).astype(int)
        
        # If not enough peaks to shuffle, return original
        if len(r_peaks) < 2 or shuffle_ratio <= 0.0:
            distorted_data[i] = data[i]
            continue
            
        # Define cut points at the midpoint of RR intervals
        cut_points = [0]
        for j in range(len(r_peaks) - 1):
            midpoint = (r_peaks[j] + r_peaks[j+1]) // 2
            cut_points.append(midpoint)
        cut_points.append(t_steps)
        
        # Extract all segments
        segments = [data[i, cut_points[j]:cut_points[j+1]] for j in range(len(cut_points) - 1)]
        num_segments = len(segments)
        
        # Determine how many segments to shuffle based on the ratio
        num_to_shuffle = int(np.round(num_segments * shuffle_ratio))
        
        if num_to_shuffle > 1:
            # Randomly pick the indices of the segments we want to shuffle
            indices_to_shuffle = np.random.choice(num_segments, num_to_shuffle, replace=False)
            
            # Extract those specific segments
            segments_to_shuffle = [segments[idx] for idx in indices_to_shuffle]
            
            # Shuffle them
            np.random.shuffle(segments_to_shuffle)
            
            # Put them back into the selected indices
            for idx, shuffled_segment in zip(indices_to_shuffle, segments_to_shuffle):
                segments[idx] = shuffled_segment
                
        # Reassemble the sequence
        reassembled = np.concatenate(segments)
        
        # Handle tiny length mismatches due to rounding or segment swapping
        if len(reassembled) > t_steps:
            distorted_data[i] = reassembled[:t_steps]
        elif len(reassembled) < t_steps:
            distorted_data[i, :len(reassembled)] = reassembled
            distorted_data[i, len(reassembled):] = reassembled[-1]
        else:
            distorted_data[i] = reassembled

    return distorted_data, distorted_landmarks, distorted_clinical_landmarks