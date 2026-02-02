import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class CouplingNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


class BlockCouplingLayer(nn.Module):
    def __init__(self, n_vars: int, hidden_dims: List[int],
                 condition_on_time: bool = True, scale_clip: float = 2.0,
                 residual_weight: float = 0.1):
        super().__init__()
        self.n_vars = n_vars
        self.condition_on_time = condition_on_time
        self.scale_clip = scale_clip
        input_dim = 2 * n_vars
        output_dim = 2 * n_vars * 2
        self.coupling_net = CouplingNetwork(input_dim, output_dim, hidden_dims)

    def forward(self, x):
        batch_size = x.shape[0]
        x_blocks = x.view(batch_size, self.n_vars, 2, 2)

        time_features = x_blocks[:, :, 0, :].reshape(batch_size, -1)
        freq_features = x_blocks[:, :, 1, :].reshape(batch_size, -1)

        if self.condition_on_time:
            fixed = time_features
            free = freq_features
        else:
            fixed = freq_features
            free = time_features

        params = self.coupling_net(fixed)
        log_scale, shift = params.chunk(2, dim=-1)
        log_scale = torch.clamp(log_scale, -self.scale_clip, self.scale_clip)
        scale = torch.exp(log_scale)
        transformed = free * scale + shift

        output = x.clone()
        output_blocks = output.view(batch_size, self.n_vars, 2, 2)
        if self.condition_on_time:
            output_blocks[:, :, 1, :] = transformed.view(batch_size, self.n_vars, 2)
        else:
            output_blocks[:, :, 0, :] = transformed.view(batch_size, self.n_vars, 2)

        return output, log_scale.sum(dim=-1)


class PermutationLayer(nn.Module):
    def __init__(self, n_vars: int):
        super().__init__()
        self.n_vars = n_vars

    def forward(self, x):
        batch_size = x.shape[0]
        return x.flip(dims=[-1]), torch.zeros(batch_size, device=x.device)


class CouplingFlow(nn.Module):
    def __init__(self, n_vars: int, num_layers: int,
                 hidden_dims: List[int], scale_clip: float = 2.0,
                 residual_weight: float = 0.1, seed: int = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        self.n_vars = n_vars
        self.total_dim = n_vars * 4
        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        for i in range(num_layers):
            condition_on_time = (i % 2 == 0)
            self.layers.append(
                BlockCouplingLayer(
                    n_vars=n_vars,
                    hidden_dims=hidden_dims,
                    condition_on_time=condition_on_time,
                    scale_clip=scale_clip,
                    residual_weight=residual_weight
                )
            )
            if i < num_layers - 1:
                self.layers.append(PermutationLayer(n_vars))

    def forward(self, x):
        log_det_sum = 0
        z = x
        for layer in self.layers:
            z, log_det = layer(z)
            log_det_sum = log_det_sum + log_det
        log_prob = -0.5 * (z ** 2).sum(dim=-1) - 0.5 * self.total_dim * np.log(2 * np.pi)
        log_prob = log_prob + log_det_sum
        score = -log_prob
        return score


class CouplingFlowEnsemble(nn.Module):
    def __init__(self, n_vars: int, num_flows: int,
                 num_layers: int, hidden_dims: List[int],
                 device: torch.device = None, scale_clip: float = 2.0,
                 residual_weight: float = 0.1):
        super().__init__()
        self.n_vars = n_vars
        self.total_dim = n_vars * 4
        self.num_flows = num_flows
        self.num_layers = num_layers
        self.device = device or torch.device('cuda')
        self.flows = nn.ModuleList([
            CouplingFlow(
                n_vars=n_vars,
                num_layers=num_layers,
                hidden_dims=hidden_dims,
                scale_clip=scale_clip,
                residual_weight=residual_weight,
                seed=42 + i
            ).to(self.device)
            for i in range(num_flows)
        ])

    def train_flows_independently(self, data: torch.Tensor, config: dict,
                                  criterion_fn=None, subset_ratio: float = 0.8):
        from torch.utils.data import TensorDataset, DataLoader
        from ts_benchmark.baselines.self_impl.MSFlow.utils.tools import (
            create_optimizer_scheduler, train_epoch, EarlyStopping
        )

        n_samples = len(data)
        subset_size = int(n_samples * subset_ratio)

        for flow_idx, flow in enumerate(self.flows):
            torch.manual_seed(42 + flow_idx * 100)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(42 + flow_idx * 100)

            indices = torch.randperm(n_samples)[:subset_size]
            flow_data = data[indices]

            dataset = TensorDataset(flow_data)
            dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)

            optimizer, scheduler = create_optimizer_scheduler(flow, config, dataloader)
            early_stopping = EarlyStopping(
                patience=config['patience'],
                verbose=config['verbose']
            )

            def loss_fn(mod, batch):
                x = batch[0]
                return mod(x).mean()

            for epoch in range(config['epochs']):
                avg_loss = train_epoch(flow, dataloader, optimizer, scheduler,
                                       loss_fn if criterion_fn is None else criterion_fn,
                                       config['gradient_clip'])
                early_stopping(avg_loss, flow)
                if early_stopping.early_stop:
                    break

            flow.load_state_dict(early_stopping.check_point)
            flow.eval()

    def forward(self, x):
        scores_list = [flow(x) for flow in self.flows]
        scores = torch.stack(scores_list, dim=0)
        return scores.mean(dim=0)

    def compute_uncertainty_variance(self, x):
        with torch.no_grad():
            scores = torch.stack([flow(x) for flow in self.flows], dim=0)
            percentile_ranks_list = []
            for i in range(scores.shape[0]):
                flow_scores = scores[i]
                sorted_scores, _ = torch.sort(flow_scores)
                searchsorted_indices = torch.searchsorted(sorted_scores, flow_scores)
                percentile_ranks = searchsorted_indices.float() / len(flow_scores)
                percentile_ranks_list.append(percentile_ranks)
            percentile_ranks = torch.stack(percentile_ranks_list, dim=0)
            uncertainty = percentile_ranks.var(dim=0)
        return uncertainty

    def get_flow_scores(self, x):
        with torch.no_grad():
            return torch.stack([flow(x) for flow in self.flows], dim=1)


class SoftFlowRouter(nn.Module):
    def __init__(self, input_dim: int, num_flows: int,
                 hidden_dims: List[int], temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_flows))
        self.network = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features):
        logits = self.network(features)
        routing_weights = F.softmax(logits / self.temperature, dim=-1)
        return routing_weights


class RankingBasedScoreFusion:
    def __init__(self, ensemble: CouplingFlowEnsemble,
                 feature_dim: int, num_flows: int,
                 router_hidden_dims: List[int],
                 router_temperature: float = 1.0,
                 train_uncertainty_percentile: float = 5.0,
                 test_uncertainty_percentile: float = 2.0,
                 device: torch.device = None,
                 transform_batch_size: int = 512):
        self.ensemble = ensemble
        self.device = device or torch.device('cuda')
        self.transform_batch_size = transform_batch_size
        self.train_uncertainty_percentile = train_uncertainty_percentile
        self.test_uncertainty_percentile = test_uncertainty_percentile
        self.router = SoftFlowRouter(
            input_dim=feature_dim,
            num_flows=num_flows,
            hidden_dims=router_hidden_dims,
            temperature=router_temperature
        ).to(self.device)
        self.is_trained = False

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        features = features.to(self.device)
        self.ensemble.eval()
        with torch.no_grad():
            scores = []
            for i in range(0, len(features), self.transform_batch_size):
                batch = features[i:i + self.transform_batch_size]
                scores.append(self.ensemble(batch))
            return torch.cat(scores)

    def transform_adaptive(self, features: torch.Tensor) -> torch.Tensor:
        if not self.is_trained:
            return self.transform(features)
        features = features.to(self.device)
        self.ensemble.eval()
        self.router.eval()
        with torch.no_grad():
            all_scores = []
            for i in range(0, len(features), self.transform_batch_size):
                batch_features = features[i:i + self.transform_batch_size]
                flow_scores = self.ensemble.get_flow_scores(batch_features)
                mean_scores = flow_scores.mean(dim=1)
                uncertainty = self.ensemble.compute_uncertainty_variance(batch_features)
                threshold = torch.quantile(uncertainty, 1.0 - self.test_uncertainty_percentile / 100.0) if len(
                    uncertainty) >= 10 else uncertainty.mean() + uncertainty.std()
                uncertain_mask = uncertainty >= threshold
                final_scores = mean_scores.clone()
                if uncertain_mask.any():
                    uncertain_features = batch_features[uncertain_mask]
                    routing_weights = self.router(uncertain_features)
                    routed_scores = (routing_weights * flow_scores[uncertain_mask]).sum(dim=1)
                    final_scores[uncertain_mask] = routed_scores
                all_scores.append(final_scores)
            return torch.cat(all_scores)