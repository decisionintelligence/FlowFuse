import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional, List
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

from ts_benchmark.baselines.self_impl.FlowFuse.layers.clustering_module import ClusteringModule
from ts_benchmark.baselines.self_impl.FlowFuse.layers.reconstruction_module import (
    TimeTransformerReconstructionModule, FrequencyTransformerReconstructionModule
)
from ts_benchmark.baselines.self_impl.FlowFuse.layers.coupling_flow import (
    CouplingFlowEnsemble, RankingBasedScoreFusion
)
from ts_benchmark.baselines.self_impl.FlowFuse.utils.tools import (
    create_optimizer_scheduler, train_epoch, normalize_scores,
    get_module_config, create_windows, create_multivariate_windows,
    reverse_windowing, reverse_windowing_multivariate, EarlyStopping
)

DEFAULT_FlowFuse_HYPER_PARAMS = {
    "k": 24,
    "window_size": 50,
    "stride": 1,
    "anomaly_ratio": [0.1, 0.5, 1.0, 2, 3, 5.0, 10.0, 15, 20, 25],
    "analyze_periods": True,
    "kmeans_n_init": 5,
    "kmeans_init_method": "k-means++",
    "d_ff": 512,
    "d_model": 48,
    "e_layers": 2,
    "dropout": 0.1,
    "activation": "elu",
    "n_heads": 8,
    "fft_mode": "fft",
    "num_flows": 5,
    "coupling_num_layers": 2,
    "coupling_hidden_dims": [12, 12],
    "use_adaptive_fusion": True,
    "train_uncertainty_percentile": 100.0,
    "test_uncertainty_percentile": 100.0,
    "variance_threshold": 1e-5,
    "coupling_scale_clip": 2.0,
    "coupling_transform_batch_size": 1024,
    "coupling_residual_weight": 0,
    "router_hidden_dims": [12, 6],
    "router_temperature": 1.0,
    "module_names": ['reconstruction', 'coupling', 'router'],
    "module_max_lr": [0.003, 0.001, 0.005],
    "module_epochs": [10, 30, 15],
    "module_batch_size": [64, 128, 128],
    "module_patience": [3, 5, 3],
    "module_pct_start": [0.3, 0.2, 0.4],
    "module_weight_decay": [1e-4, 1e-5, 1e-3],
    "module_gradient_clip": [1.0, 0.5, 2.0],
    "initial_lr_divider": 3,
    "final_div_factor": 1000,
    "anneal_strategy": "cos",
    "verbose": False
}


class FlowFuse:
    def __init__(self, **kwargs):
        self.config = type('Config', (), {**DEFAULT_FlowFuse_HYPER_PARAMS, **kwargs})()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.global_scaler = StandardScaler()
        self.criterion = nn.MSELoss()
        self.clustering_modules = {'time': {}, 'freq': {}}

    def detect_fit(self, train_data: pd.DataFrame, train_labels: Optional[pd.DataFrame] = None):
        self.n_features = train_data.shape[1]

        train_data_np = train_data.values
        train_data_scaled = self.global_scaler.fit_transform(train_data_np)
        train_data_tensor = torch.from_numpy(train_data_scaled).float().to(self.device)

        if self.config.analyze_periods:
            periods_info = self._analyze_periodicity(train_data_tensor)
            if periods_info and any(info['has_periodicity'] for info in periods_info.values()):
                max_period = max(info['dominant_period'] for info in periods_info.values()
                                 if info['has_periodicity'] and info['dominant_period'])
                self.seq_len = max_period
            else:
                self.seq_len = self.config.window_size
        else:
            self.seq_len = self.config.window_size

        clustering_data = {}
        for i in range(self.n_features):
            windows = create_windows(train_data_tensor[:, i], self.seq_len, self.config.stride, self.device)
            if windows.shape[0]:
                clustering_data[i] = {
                    'windows': windows,
                    'freq_features': torch.abs(torch.fft.rfft(windows, dim=1))
                }

        for var_idx, data in clustering_data.items():
            self._fit_clustering(var_idx, 'time', data['windows'])
            self._fit_clustering(var_idx, 'freq', data['freq_features'])

        all_windows = create_multivariate_windows(train_data_tensor, self.seq_len, self.config.stride, self.n_features,
                                                  self.device)
        if all_windows.shape[0]:
            self._train_reconstruction_modules(all_windows)

        mapped_scores = self._collect_variable_scores(train_data_tensor)
        block_scores = self._organize_block_scores(mapped_scores)

        if block_scores.shape[0]:
            labels_tensor = torch.from_numpy(train_labels.values).float().to(
                self.device).flatten() if train_labels is not None else None
            self.final_scores_train = self._train_score_fusion(block_scores, labels_tensor)
        else:
            self.final_scores_train = torch.zeros(1, device=self.device)

        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def detect_score(self, test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        test_data_np = test.values
        test_data_scaled = self.global_scaler.transform(test_data_np)
        test_data_tensor = torch.from_numpy(test_data_scaled).float().to(self.device)

        mapped_scores = self._collect_variable_scores(test_data_tensor)
        block_scores = self._organize_block_scores(mapped_scores)

        if self.score_fusion is None:
            raise ValueError("Model not trained. Call detect_fit first.")

        final_scores_tensor = self.score_fusion.transform_adaptive(
            block_scores) if self.config.use_adaptive_fusion else self.score_fusion.transform(block_scores)
        final_scores = final_scores_tensor.cpu().numpy()
        return final_scores, final_scores

    def detect_label(self, test: pd.DataFrame) -> Tuple[Dict[float, np.ndarray], np.ndarray]:
        test_scores_np, _ = self.detect_score(test)
        test_scores = torch.from_numpy(test_scores_np).float().to(self.device)

        combined_scores = torch.cat(
            [self.final_scores_train, test_scores]) if self.final_scores_train is not None else test_scores
        thresholds = torch.quantile(
            combined_scores,
            torch.tensor(1 - np.array(self.config.anomaly_ratio) / 100.0, device=self.device,
                         dtype=combined_scores.dtype)
        )

        preds = {
            ratio: (test_scores > threshold).int().cpu().numpy()
            for ratio, threshold in zip(self.config.anomaly_ratio, thresholds)
        }
        return preds, test_scores_np

    def _analyze_periodicity(self, X: torch.Tensor) -> Dict:
        X_np = X.detach().cpu().numpy()
        if len(X_np.shape) == 1:
            X_np = X_np.reshape(-1, 1)

        results = {}
        for i in range(X_np.shape[1]):
            signal = X_np[:, i]
            n_samples = len(signal)

            trend = np.linspace(signal[0], signal[-1], n_samples)
            detrended = signal - trend

            fft_values = fft(detrended)
            frequencies = fftfreq(n_samples, d=1.0)
            positive_freq_idx = frequencies >= 0
            frequencies = frequencies[positive_freq_idx]
            magnitude = np.abs(fft_values[positive_freq_idx])

            peaks, _ = find_peaks(magnitude, height=np.max(magnitude) * 0.1, distance=5)

            max_period = min(self.config.window_size * 2, n_samples // 2)
            periods = []
            for idx in peaks:
                if frequencies[idx] > 0:
                    period = int(round(1.0 / frequencies[idx]))
                    if 2 <= period <= max_period:
                        periods.append({
                            'period': period,
                            'strength': magnitude[idx]
                        })

            periods.sort(key=lambda x: x['strength'], reverse=True)
            dominant_period = periods[0]['period'] if periods else None

            results[f'var_{i}'] = {
                'dominant_period': dominant_period,
                'window_size': dominant_period,
                'has_periodicity': len(periods) > 0
            }

        return results

    def _fit_clustering(self, var_idx: int, module_type: str, data: torch.Tensor):
        module = ClusteringModule(
            n_clusters=self.config.k,
            max_iter=300,
            tol=1e-4,
            n_init=self.config.kmeans_n_init,
            random_state=42,
            device=self.device,
            init_method=self.config.kmeans_init_method
        )
        module.fit(data)
        self.clustering_modules[module_type][var_idx] = module

    def _train_reconstruction_modules(self, all_windows: torch.Tensor):
        transformer_params = {
            'd_model': self.config.d_model,
            'd_ff': self.config.d_ff,
            'e_layers': self.config.e_layers,
            'n_heads': self.config.n_heads,
            'dropout': self.config.dropout,
            'activation': self.config.activation
        }

        self.time_reconstruction_module = TimeTransformerReconstructionModule(
            seq_len=self.seq_len,
            n_features=self.n_features,
            device=self.device,
            **transformer_params
        )
        self._train_single_reconstruction_module(self.time_reconstruction_module, all_windows, 'time')

        self.frequency_reconstruction_module = FrequencyTransformerReconstructionModule(
            seq_len=self.seq_len,
            n_features=self.n_features,
            device=self.device,
            fft_mode=self.config.fft_mode,
            **transformer_params
        )
        self._train_single_reconstruction_module(self.frequency_reconstruction_module, all_windows, 'freq')

    def _train_single_reconstruction_module(self, module: nn.Module, windows: torch.Tensor, module_type: str):
        config = get_module_config(self.config, 'reconstruction')

        dataset = TensorDataset(windows)
        dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)

        module.train()
        optimizer, scheduler = create_optimizer_scheduler(module, config, dataloader)
        early_stopping = EarlyStopping(
            patience=config['patience'],
            verbose=config['verbose']
        )

        def loss_fn(mod, batch):
            x_batch = batch[0]
            if module_type == 'time':
                reconstructed = mod(x_batch)
                return self.criterion(reconstructed, x_batch)
            else:
                _, freq_repr = mod(x_batch)
                return mod.compute_frequency_loss(x_batch, freq_repr)

        for epoch in range(config['epochs']):
            avg_loss = train_epoch(module, dataloader, optimizer, scheduler, loss_fn, config['gradient_clip'])
            early_stopping(avg_loss, module)
            if early_stopping.early_stop:
                break

        module.load_state_dict(early_stopping.check_point)
        module.eval()

    def _collect_variable_scores(self, scaled_data_tensor: torch.Tensor) -> Dict[int, Dict[str, torch.Tensor]]:
        var_scores_dict = {}
        n_samples = scaled_data_tensor.shape[0]

        with torch.no_grad():
            for i in range(self.n_features):
                windows = create_windows(scaled_data_tensor[:, i], self.seq_len, self.config.stride, self.device)
                if not windows.shape[0]:
                    continue

                freq_features = torch.abs(torch.fft.rfft(windows, dim=1))
                var_scores = {}

                if i in self.clustering_modules['time']:
                    module = self.clustering_modules['time'][i]
                    scores = module.compute_scores(windows)
                    var_scores['time_cluster'] = reverse_windowing(
                        scores, n_samples, self.seq_len, self.config.stride, self.device
                    )

                if i in self.clustering_modules['freq']:
                    module = self.clustering_modules['freq'][i]
                    scores = module.compute_scores(freq_features)
                    var_scores['freq_cluster'] = reverse_windowing(
                        scores, n_samples, self.seq_len, self.config.stride, self.device
                    )

                var_scores_dict[i] = var_scores

            all_windows = create_multivariate_windows(scaled_data_tensor, self.seq_len, self.config.stride,
                                                      self.n_features, self.device)
            if all_windows.shape[0] and self.time_reconstruction_module is not None:
                time_scores = self.time_reconstruction_module.compute_scores(all_windows)
                freq_scores = self.frequency_reconstruction_module.compute_scores(all_windows)

                for i in range(self.n_features):
                    if i not in var_scores_dict:
                        var_scores_dict[i] = {}

                    var_scores_dict[i]['time_recon'] = reverse_windowing_multivariate(
                        time_scores[:, i], n_samples, self.seq_len, self.config.stride, self.device
                    )
                    var_scores_dict[i]['freq_recon'] = reverse_windowing_multivariate(
                        freq_scores[:, i], n_samples, self.seq_len, self.config.stride, self.device
                    )

        return var_scores_dict

    def _organize_block_scores(self, var_scores_dict: Dict[int, Dict[str, torch.Tensor]]) -> torch.Tensor:
        if not var_scores_dict:
            return torch.zeros((0, self.n_features * 4), device=self.device)

        n_samples = len(next(iter(next(iter(var_scores_dict.values())).values())))
        block_scores = torch.zeros((n_samples, self.n_features, 2, 2), device=self.device)

        score_types = ['time_cluster', 'time_recon', 'freq_cluster', 'freq_recon']

        for var_idx in range(self.n_features):
            if var_idx in var_scores_dict:
                var_scores = var_scores_dict[var_idx]

                for j, score_type in enumerate(score_types):
                    if score_type in var_scores:
                        row = j // 2
                        col = j % 2
                        block_scores[:, var_idx, row, col] = var_scores[score_type]

        block_scores_flat = block_scores.view(n_samples, -1)

        for i in range(block_scores_flat.shape[1]):
            col = block_scores_flat[:, i]
            if torch.var(col) >= self.config.variance_threshold:
                col_std = torch.std(col)
                if col_std > 0:
                    block_scores_flat[:, i] = (col - torch.mean(col)) / col_std
            else:
                block_scores_flat[:, i] = 0

        return block_scores_flat

    def _train_score_fusion(self, block_scores: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        config = get_module_config(self.config, 'coupling')

        ensemble = CouplingFlowEnsemble(
            n_vars=self.n_features,
            num_flows=self.config.num_flows,
            num_layers=self.config.coupling_num_layers,
            hidden_dims=self.config.coupling_hidden_dims,
            device=self.device,
            scale_clip=self.config.coupling_scale_clip,
            residual_weight=self.config.coupling_residual_weight
        )

        ensemble.train_flows_independently(block_scores, config, subset_ratio=0.8)
        ensemble.eval()

        self.score_fusion = RankingBasedScoreFusion(
            ensemble=ensemble,
            feature_dim=block_scores.shape[1],
            num_flows=self.config.num_flows,
            router_hidden_dims=self.config.router_hidden_dims,
            router_temperature=self.config.router_temperature,
            train_uncertainty_percentile=self.config.train_uncertainty_percentile,
            test_uncertainty_percentile=self.config.test_uncertainty_percentile,
            device=self.device,
            transform_batch_size=self.config.coupling_transform_batch_size
        )

        if self.config.use_adaptive_fusion and labels is not None:
            self._train_router_with_ranking_loss(block_scores, labels)

        return self.score_fusion.transform(block_scores)

    def _train_router_with_ranking_loss(self, features: torch.Tensor, labels: torch.Tensor):
        config = get_module_config(self.config, 'router')

        features = features.to(self.device)
        labels = labels.to(self.device)

        self.score_fusion.ensemble.eval()
        with torch.no_grad():
            flow_scores = self.score_fusion.ensemble.get_flow_scores(features)
            uncertainty = self.score_fusion.ensemble.compute_uncertainty_variance(features)

        threshold = torch.quantile(
            uncertainty,
            1.0 - self.score_fusion.train_uncertainty_percentile / 100.0
        )
        uncertain_mask = uncertainty >= threshold

        if not uncertain_mask.any():
            self.score_fusion.is_trained = False
            return

        uncertain_features = features[uncertain_mask]
        uncertain_labels = labels[uncertain_mask]
        uncertain_flow_scores = flow_scores[uncertain_mask]

        dataset = TensorDataset(uncertain_features, uncertain_labels, uncertain_flow_scores)
        dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)

        optimizer, scheduler = create_optimizer_scheduler(self.score_fusion.router, config, dataloader)
        early_stopping = EarlyStopping(
            patience=config['patience'],
            verbose=config['verbose']
        )

        def loss_fn(mod, batch):
            batch_features, batch_labels, batch_flow_scores = batch
            positive_mask = batch_labels == 1
            negative_mask = ~positive_mask

            if positive_mask.any() and negative_mask.any():
                routing_weights = mod(batch_features)
                routed_scores = (routing_weights * batch_flow_scores).sum(dim=1)

                pos_scores = routed_scores[positive_mask]
                neg_scores = routed_scores[negative_mask]

                pos_expanded = pos_scores.unsqueeze(1)
                neg_expanded = neg_scores.unsqueeze(0)

                return torch.log(1 + torch.exp(neg_expanded - pos_expanded)).mean()
            else:
                return torch.tensor(0.0, device=batch_features.device, requires_grad=True)

        self.score_fusion.router.train()
        for epoch in range(config['epochs']):
            avg_loss = train_epoch(
                self.score_fusion.router, dataloader, optimizer,
                scheduler, loss_fn, config['gradient_clip']
            )
            early_stopping(avg_loss, self.score_fusion.router)
            if early_stopping.early_stop:
                break

        if len(dataloader) > 0:
            self.score_fusion.router.load_state_dict(early_stopping.check_point)
        self.score_fusion.router.eval()
        self.score_fusion.is_trained = True
