import pickle
import json
from pathlib import Path
from skfda import FDataGrid
from transformation.fda.fpca import (
    fpca_with_param, 
    basis_smoothing_hyperparameter_tuning, 
    basis_smoothing_with_lambda, 
    to_fd,
    fpca_hyperparameter_tuning
)
from transformation.nonlinear.diffusion_map import DenseDiffusionMap
from transformation.nonlinear.umap import tune_umap
from metrics.fidelity import *

if __name__ == "__main__":
    results_path = Path("images/sssd_ecg_test")
    results_path.mkdir(parents=True, exist_ok=True)
    result = {}
    sr = 100

    ### Load SSSD-ECG Synthetic Data
    sssddcg_synthesis = np.load("data/sssd_ecg_synthetic_2026-11-16.npz")
    synthetic_ecg = sssddcg_synthesis["ecg_mV"]
    synthetic_label = sssddcg_synthesis["labels"]
    norm_indices = np.where(synthetic_label[:, 0] == 1)[0]
    synthetic_norm = synthetic_ecg[norm_indices][:, 1, :].squeeze()

    with open(f"synthesis_test/synthetic_clinical_features.pkl", "rb") as f:
        synthetic_clinical_features = pickle.load(f)
    with open(f"synthesis_test/synthetic_clinical_landmarks.pkl", "rb") as f:
        synthetic_clinical_landmarks = pickle.load(f)

    with open("data/validation/real_data.pkl", "rb") as f:
        real_data = pickle.load(f)
    with open("data/validation/clinical/real_clinical_features.pkl", "rb") as f:
        real_clinical_features = pickle.load(f)

    features = ["PR", "RR", "QRS", "QT", "R_amp", "QRS_area"]
    results = {}
    for i, feature in enumerate(features):
        real_feature = real_clinical_features[i]        
        real_fd = to_fd(real_feature, 0, 1, "time", feature)
        n_timepoints, n_channel, _ = real_fd.data_matrix.shape
        n_basis = int(n_timepoints / 2)
        domain_range = (0, 1)
        lambda_ = basis_smoothing_hyperparameter_tuning(real_fd, n_basis, domain_range)
        real_fd_smooth, _, _, _ = basis_smoothing_with_lambda(real_fd, lambda_, n_basis, domain_range)
        n_components = fpca_hyperparameter_tuning(real_fd_smooth)
        real_mean, real_components, real_scores, real_var_ratio, real_fpca_ = fpca_with_param(real_fd_smooth, n_components)
        real_fd_grid = real_fpca_.components_.grid_points[0]
        real_dmap = DenseDiffusionMap(n_evecs=30, k=20, metric='cosine').fit(real_scores)
        real_umap = tune_umap(real_scores)
        real_dmap_embedding = real_dmap.transform(real_scores)
        real_umap_embedding = real_umap.transform(real_scores)

        synthetic_feature = synthetic_clinical_features[i]
        synthetic_fd = to_fd(synthetic_feature, 0, 1, "time", feature)
        synthetic_data = synthetic_fd(real_fd_grid)
        synthetic_fd = FDataGrid(data_matrix=synthetic_data, grid_points=real_fd_grid)
        n_timepoints, n_channel, _ = synthetic_fd.data_matrix.shape
        n_basis = int(n_timepoints / 2)
        lambda_ = basis_smoothing_hyperparameter_tuning(synthetic_fd, n_basis, domain_range)
        synthetic_fd_smooth, _, _, _ = basis_smoothing_with_lambda(synthetic_fd, lambda_, n_basis, domain_range)
        synthetic_scores = real_fpca_.transform(synthetic_fd_smooth)
        synthetic_dmap_embedding = real_dmap.transform(synthetic_scores)
        synthetic_umap_embedding = real_umap.transform(synthetic_scores)

        fpca_wasserstein_score = wasserstein(real_scores, synthetic_scores)
        fpca_mahalanobis_score = centroid_mahalanobis_score(real_scores, synthetic_scores)

        dmap_js_divergence = grid_js_divergence(real_dmap_embedding, synthetic_dmap_embedding)
        dmap_mahalanobis_score = centroid_mahalanobis_score(real_dmap_embedding, synthetic_dmap_embedding)
        umap_js_divergence = grid_js_divergence(real_umap_embedding, synthetic_umap_embedding)
        umap_mahalanobis_score = centroid_mahalanobis_score(real_umap_embedding, synthetic_umap_embedding)

        results[feature] = {
            "fpca_wasserstein_score": fpca_wasserstein_score,
            "fpca_mahalanobis_score": fpca_mahalanobis_score,
            "dmap_js_divergence": dmap_js_divergence,
            "dmap_mahalanobis_score": dmap_mahalanobis_score,
            "umap_js_divergence": umap_js_divergence,
            "umap_mahalanobis_score": umap_mahalanobis_score,
        }
    
    with open(f"{results_path}/sssdecg_unichannel_clinical_fidelity.json", "w") as f:
        json.dump(results, f)