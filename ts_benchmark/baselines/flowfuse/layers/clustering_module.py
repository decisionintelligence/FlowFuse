import torch
from typing import Optional, Tuple


class ClusteringModule:
    def __init__(self, n_clusters: int = 8, max_iter: int = 300,
                 tol: float = 1e-4, n_init: int = 10,
                 random_state: Optional[int] = None,
                 device: torch.device = None,
                 init_method: str = 'random'):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.init_method = init_method
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.transition_matrix_ = None

    def _kmeans_plusplus_init(self, X: torch.Tensor, random_state: Optional[int] = None) -> torch.Tensor:
        n_samples = X.shape[0]
        device = X.device

        if random_state is not None:
            torch.manual_seed(random_state)

        centers = torch.zeros((self.n_clusters, X.shape[1]), device=device, dtype=X.dtype)
        first_idx = torch.randint(n_samples, (1,), device=device).item()
        centers[0] = X[first_idx]

        for i in range(1, self.n_clusters):
            distances_to_centers = torch.stack([
                torch.norm(X - centers[j], dim=1) for j in range(i)
            ])
            min_distances = torch.min(distances_to_centers, dim=0)[0]
            probabilities = min_distances ** 2
            probabilities = probabilities / probabilities.sum()
            cumsum = torch.cumsum(probabilities, dim=0)
            r = torch.rand(1, device=device)
            idx = torch.searchsorted(cumsum, r).item()
            centers[i] = X[min(idx, n_samples - 1)]

        return centers

    def _compute_distances(self, X: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        return torch.norm(X[:, None, :] - centers[None, :, :], dim=2)

    def _assign_clusters(self, X: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        distances = self._compute_distances(X, centers)
        return torch.argmin(distances, dim=1)

    def _update_centers(self, X: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        centers = torch.zeros((self.n_clusters, X.shape[1]), device=self.device, dtype=X.dtype)

        for i in range(self.n_clusters):
            mask = labels == i
            if mask.any():
                centers[i] = X[mask].mean(dim=0)
            else:
                centers[i] = X[torch.randint(X.shape[0], (1,), device=self.device)]

        return centers

    def _compute_transition_matrix(self, labels: torch.Tensor) -> torch.Tensor:
        transition_matrix = torch.zeros((self.n_clusters, self.n_clusters), device=self.device)

        for i in range(len(labels) - 1):
            from_cluster = labels[i].item()
            to_cluster = labels[i + 1].item()
            transition_matrix[from_cluster, to_cluster] += 1

        row_sums = transition_matrix.sum(dim=1, keepdim=True)
        row_sums[row_sums == 0] = 1
        transition_matrix = transition_matrix / row_sums

        return transition_matrix

    def _kmeans_single_run(self, X: torch.Tensor, init_centers: torch.Tensor) -> Tuple[
        torch.Tensor, torch.Tensor, float]:
        centers = init_centers.clone()

        for iteration in range(self.max_iter):
            old_centers = centers.clone()
            labels = self._assign_clusters(X, centers)
            centers = self._update_centers(X, labels)
            center_shift = torch.norm(centers - old_centers).item()

            if center_shift < self.tol:
                break

        inertia = sum(
            torch.sum((X[labels == i] - centers[i]) ** 2).item()
            for i in range(self.n_clusters) if (labels == i).any()
        )

        return centers, labels, inertia

    def fit(self, X: torch.Tensor) -> 'ClusteringModule':
        X = X.to(self.device)

        best_centers = None
        best_labels = None
        best_inertia = float('inf')

        for run_idx in range(self.n_init):
            run_seed = self.random_state + run_idx if self.random_state is not None else None

            if self.init_method == 'k-means++':
                init_centers = self._kmeans_plusplus_init(X, random_state=run_seed)
            else:
                if run_seed is not None:
                    torch.manual_seed(run_seed)
                indices = torch.randperm(X.shape[0], device=self.device)[:self.n_clusters]
                init_centers = X[indices].clone()

            centers, labels, inertia = self._kmeans_single_run(X, init_centers)

            if inertia < best_inertia:
                best_centers = centers
                best_labels = labels
                best_inertia = inertia

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.transition_matrix_ = self._compute_transition_matrix(best_labels)

        return self

    def compute_scores(self, X: torch.Tensor, score_type: str = 'distance') -> torch.Tensor:
        if self.cluster_centers_ is None:
            raise ValueError("Model must be fitted before computing scores")

        X = X.to(self.device)

        with torch.no_grad():
            distances = self._compute_distances(X, self.cluster_centers_)
            labels = torch.argmin(distances, dim=1)

            if score_type == 'distance':
                return distances[torch.arange(X.shape[0]), labels]
            elif score_type == 'transition':
                n_samples = len(labels)
                transition_scores = torch.zeros(n_samples, device=self.device)

                if self.transition_matrix_ is not None:
                    epsilon = 1e-10
                    transition_matrix_safe = self.transition_matrix_ + epsilon

                    for i in range(1, n_samples):
                        from_cluster = labels[i - 1].item()
                        to_cluster = labels[i].item()
                        transition_prob = transition_matrix_safe[from_cluster, to_cluster]
                        transition_scores[i] = -torch.log(transition_prob)

                return transition_scores
            else:
                raise ValueError(f"Unknown score type: {score_type}. Use 'distance' or 'transition'")