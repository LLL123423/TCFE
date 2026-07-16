import os
import math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from utils.utils import build_sim, build_knn_normalized_graph



class TDA(nn.Module):
    """Temperature-guided Dimension-wise Attention"""

    def __init__(self, embedding_dim, dropout=0.0, temp_min_ratio=0.5, temp_max_ratio=2.0):
        super(TDA, self).__init__()
        self.embedding_dim = embedding_dim

        scale = embedding_dim ** -0.5
        self.image_token = nn.Parameter(scale * torch.randn(1, embedding_dim))
        self.text_token = nn.Parameter(scale * torch.randn(1, embedding_dim))
        self.shared_token = nn.Parameter(scale * torch.randn(1, embedding_dim))

        self.fusion_gate = nn.Parameter(torch.zeros(1))

        base_temp = embedding_dim ** 0.5
        self.register_buffer(
            "temp_min", torch.log(torch.tensor(base_temp * temp_min_ratio))
        )
        self.register_buffer(
            "temp_max", torch.log(torch.tensor(base_temp * temp_max_ratio))
        )

        self.image_temp = nn.Parameter(torch.log(torch.tensor(embedding_dim ** 0.5)))
        self.text_temp = nn.Parameter(torch.log(torch.tensor(embedding_dim ** 0.5)))
        self.shared_temp = nn.Parameter(torch.log(torch.tensor(embedding_dim ** 0.5)))

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embedding_dim)

    def self_attention(self, query, key, value, temp_param):
        scores = query * key
        temperature = torch.exp(temp_param)
        scores = scores / temperature
        attn_weights = torch.sigmoid(scores)
        if self.training:
            attn_weights = self.dropout(attn_weights)
        output = attn_weights * value
        return output, attn_weights

    def get_clamped_temp(self, temp_param):
        return torch.clamp(temp_param, self.temp_min, self.temp_max)

    def forward(self, image_feats, text_feats):
        batch = image_feats.size(0)

        image_query = self.image_token.expand(batch, -1)
        text_query = self.text_token.expand(batch, -1)
        shared_query = self.shared_token.expand(batch, -1)

        clamped_image_temp = self.get_clamped_temp(self.image_temp)
        clamped_text_temp = self.get_clamped_temp(self.text_temp)
        clamped_shared_temp = self.get_clamped_temp(self.shared_temp)

        image_special, _ = self.self_attention(image_query, image_feats, image_feats, clamped_image_temp)
        text_special, _ = self.self_attention(text_query, text_feats, text_feats, clamped_text_temp)

        fusion_weight = torch.sigmoid(self.fusion_gate)
        combined_feats = fusion_weight * image_feats + (1 - fusion_weight) * text_feats
        shared_special, _ = self.self_attention(shared_query, combined_feats, combined_feats, clamped_shared_temp)

        return image_special, text_special, shared_special


class SDNet(nn.Module):
    """Reverse diffusion network """
    
    def __init__(self, in_dims, out_dims, emb_size, dropout=0.5):
        super(SDNet, self).__init__()
        self.time_emb_dim = emb_size
        self.emb_layer = nn.Linear(emb_size, emb_size)

        in_dims_temp = [in_dims[0] + emb_size] + in_dims[1:]
        self.in_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])
        ])
        
        self.out_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims[:-1], out_dims[1:])
        ])
        
        self.drop = nn.Dropout(dropout)
        self.init_weights()
    
    def init_weights(self):
        for layer in self.in_layers:
            nn.init.normal_(layer.weight, 0.0, np.sqrt(2.0 / (layer.in_features + layer.out_features)))
            nn.init.normal_(layer.bias, 0.0, 0.001)
        
        for layer in self.out_layers:
            nn.init.normal_(layer.weight, 0.0, np.sqrt(2.0 / (layer.in_features + layer.out_features)))
            nn.init.normal_(layer.bias, 0.0, 0.001)
        
        nn.init.normal_(self.emb_layer.weight, 0.0, np.sqrt(2.0 / (self.emb_layer.in_features + self.emb_layer.out_features)))
        nn.init.normal_(self.emb_layer.bias, 0.0, 0.001)
    
    def forward(self, x, timesteps):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        time_emb = time_emb.unsqueeze(1).repeat(1, x.shape[1], 1)
        x = self.drop(x)
        h = torch.cat([x, time_emb], dim=-1)
        
        for i, layer in enumerate(self.in_layers):
            h = layer(h)
            h = torch.tanh(h)
        
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)
        
        return h


class DiffusionProcess(nn.Module):
    """Diffusion process"""
    
    def __init__(self, noise_schedule, noise_scale, noise_min, noise_max, steps, device):
        super(DiffusionProcess, self).__init__()
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.device = device
        
        self.beta_nums = torch.tensor(self.betas_num(), dtype=torch.float64).to(self.device)
        self.diffusion_setting()
    
    def betas_num(self):
        st_bound = self.noise_scale[0] * self.noise_min
        e_bound = self.noise_scale[1] * self.noise_max
        if self.noise_schedule == "linear":
            return np.linspace(st_bound, e_bound, self.steps, dtype=np.float64)
        else:
            return betas_from_linear_variance(self.steps, np.linspace(st_bound, e_bound, self.steps, dtype=np.float64))
    
    def diffusion_setting(self):
        alphas = 1.0 - self.beta_nums
        self.alphas_cumprod = torch.cumprod(alphas, axis=0).to(self.device)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(self.device), self.alphas_cumprod[:-1]]).to(self.device)
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0]).to(self.device)]).to(self.device)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
            self.beta_nums * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            self.beta_nums * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )
    
    def caculate_losses(self, model, emb_s, reweight=False):
        batch_size = emb_s.size(0)
        device = emb_s.device
        
        ts, _ = self.sample_timesteps(batch_size, device, 'uniform')
        noise = torch.randn_like(emb_s)
        emb_t = self.forward_process(emb_s, ts, noise)
        terms = {}
        model_output = model(emb_t, ts)
        
        assert model_output.shape == emb_s.shape
        loss = mean_flat((emb_s - model_output) ** 2)
        
        if reweight:
            weight = self.SNR(ts - 1) - self.SNR(ts)
            weight = torch.where((ts == 0), 1.0, weight)
        else:
            weight = torch.tensor([1.0] * len(model_output)).to(device)
        
        terms["loss"] = weight * loss
        terms["pred_xstart"] = model_output
        return terms
    
    def p_sample(self, model, emb_s, steps, sampling_noise=False):
        assert steps <= self.steps, "Too much steps in inference."
        if steps == 0:
            return emb_s
        else:
            t = torch.tensor([steps - 1] * emb_s.shape[0]).to(emb_s.device)
            noise = torch.randn_like(emb_s).to(emb_s.device)
            emb_t = self.forward_process(emb_s, t, noise)
        
        indices = list(range(steps))[::-1]
        
        if self.noise_scale[0] == 0.:
            for i in indices:
                t = torch.tensor([i] * emb_t.shape[0]).to(emb_s.device)
                emb_t = model(emb_t, t)
            return emb_t
        
        for i in indices:
            t = torch.tensor([i] * emb_t.shape[0]).to(emb_s.device)
            out = self.p_mean_variance(model, emb_t, t)
            if sampling_noise:
                noise = torch.randn_like(emb_t)
                nonzero_mask = (
                    (t != 0).float().view(-1, *([1] * (len(emb_t.shape) - 1)))
                )
                emb_t = out["mean"] + nonzero_mask.unsqueeze(-1).unsqueeze(-1) * torch.exp(0.5 * out["log_variance"].unsqueeze(-1).unsqueeze(-1)) * noise
            else:
                emb_t = out["mean"]
        return emb_t
    
    def sample_timesteps(self, batch_size, device, method='uniform'):
        if method == 'uniform':
            t = torch.randint(0, self.steps, (batch_size,), device=device).long()
            pt = torch.ones_like(t).float()
            return t, pt
        else:
            raise ValueError
    
    def forward_process(self, emb_s, t, noise=None):
        if noise is None:
            noise = torch.randn_like(emb_s)
        assert noise.shape == emb_s.shape
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, emb_s.shape[:1]).unsqueeze(1).unsqueeze(2) * emb_s
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, emb_s.shape[:1]).unsqueeze(1).unsqueeze(2) * noise
        )
    
    def q_posterior_mean_variance(self, emb_s, emb_t, t):
        assert emb_s.shape == emb_t.shape
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, emb_t.shape[:1]).unsqueeze(1).unsqueeze(2) * emb_s
            + self._extract_into_tensor(self.posterior_mean_coef2, t, emb_t.shape[:1]).unsqueeze(1).unsqueeze(2) * emb_t
        )
        posterior_variance = self._extract_into_tensor(self.posterior_variance, t, emb_t.shape[:1])
        posterior_log_variance_clipped = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, emb_t.shape[:1]
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == emb_s.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped
    
    def p_mean_variance(self, model, x, t):
        B = x.shape[0]
        assert t.shape == (B,)
        model_output = model(x, t)
        
        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped
        
        model_variance = self._extract_into_tensor(model_variance, t, x.shape[:1])
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape[:1])
        pred_xstart = model_output
        
        model_mean, _, _ = self.q_posterior_mean_variance(emb_s=pred_xstart, emb_t=x, t=t)
        
        assert (
            model_mean.shape == model_output.shape == x.shape
        )
        
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }
    
    def SNR(self, t):
        self.alphas_cumprod = self.alphas_cumprod.to(t.device)
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])
    
    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        arr = arr.to(timesteps.device)
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)


class DiffusionDenoisingModule(nn.Module):
    """Diffusion denoising module """
    
    def __init__(self, embedding_dim, noise_schedule="linear", noise_scale=[1, 0.1], 
                 noise_min=0.0001, noise_max=0.02, steps=32, dropout=0.5):
        super(DiffusionDenoisingModule, self).__init__()
        self.embedding_dim = embedding_dim
        self.steps = steps
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.time_emb_dim = 16
        in_dims = [embedding_dim, embedding_dim]
        out_dims = [embedding_dim, embedding_dim]
        
        self.sdnet = SDNet(in_dims=in_dims, out_dims=out_dims, emb_size=self.time_emb_dim, dropout=dropout)
        
        self.diffusion_process = DiffusionProcess(
            noise_schedule=noise_schedule,
            noise_scale=noise_scale,
            noise_min=noise_min,
            noise_max=noise_max,
            steps=steps,
            device=self.device
        )
    
    def forward(self, features, training=False):
        features_batch = features.unsqueeze(0)
        
        if training:
            terms = self.diffusion_process.caculate_losses(self.sdnet, features_batch)
            loss = terms['loss'].mean()
            
            denoised_features_batch = self.diffusion_process.p_sample(
                self.sdnet, features_batch, steps=5, sampling_noise=False
            )
            denoised_features = denoised_features_batch.squeeze(0)
            
            return denoised_features, loss
        else:
            denoised_features_batch = self.diffusion_process.p_sample(
                self.sdnet, features_batch, steps=5, sampling_noise=False
            )
            denoised_features = denoised_features_batch.squeeze(0)
            return denoised_features, 0.0


def timestep_embedding(timesteps, dim, max_period=10000):
    """Timestep embedding"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def betas_from_linear_variance(steps, variance, max_beta=0.999):
    """Compute betas from linear variance"""
    alpha_bar = 1 - variance
    betas = []
    betas.append(1 - alpha_bar[0])
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


def mean_flat(tensor):
    """Mean over all dimensions except the first"""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


class TCFE(GeneralRecommender):
    def __init__(self, config, dataset):
        super(TCFE, self).__init__(config, dataset)
        self.sparse = True
        self.cl_loss = config['cl_loss']
        self.n_ui_layers = config['n_ui_layers']
        self.embedding_dim = config['embedding_size']

        self.knn_k = config['knn_k']
        self.n_layers = config['n_layers']
        self.reg_weight = config['reg_weight']
        self.dropout = config['dropout']
        
        dw = config['diffusion_denoise_weight']
        self.diffusion_denoise_weight = dw[0] if isinstance(dw, list) else dw
        self.diffusion_denoise_steps = config['diffusion_denoise_steps']
        diw = config['denoise_interp_weight']
        self.denoise_interp_weight = diw if not isinstance(diw, list) else 0.08

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        image_adj_file = os.path.join(dataset_path, 'image_adj_{}_{}.pt'.format(self.knn_k, self.sparse))
        text_adj_file = os.path.join(dataset_path, 'text_adj_{}_{}.pt'.format(self.knn_k, self.sparse))

        self.norm_adj = self.get_adj_mat()
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(self.device)

        self.current_epoch = 0

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file)
            else:
                image_adj = build_sim(self.image_embedding.weight.detach())
                image_adj = build_knn_normalized_graph(image_adj, topk=self.knn_k, is_sparse=self.sparse,
                                                       norm_type='sym')
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.cuda()

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file)
            else:
                text_adj = build_sim(self.text_embedding.weight.detach())
                text_adj = build_knn_normalized_graph(text_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type='sym')
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.cuda()

        if self.v_feat is not None:
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        if self.t_feat is not None:
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.query_common = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, 1, bias=False)
        )

        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        # === Diffusion-Behavior Optimizer ===
        self.image_denoiser = DiffusionDenoisingModule(
            embedding_dim=self.embedding_dim, steps=self.diffusion_denoise_steps
        )
        self.text_denoiser = DiffusionDenoisingModule(
            embedding_dim=self.embedding_dim, steps=self.diffusion_denoise_steps
        )

        # === Temperature-guided Dimension-wise Attention ===
        self.tda_after_gcn = TDA(
            self.embedding_dim,
            dropout=self.dropout,
            temp_min_ratio=config['temp_min_ratio'],
            temp_max_ratio=config['temp_max_ratio']
        )

    def pre_epoch_processing(self):
        pass

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def get_adj_mat(self):
        adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
        adj_mat = adj_mat.tolil()
        R = self.interaction_matrix.tolil()

        adj_mat[:self.n_users, self.n_users:] = R
        adj_mat[self.n_users:, :self.n_users] = R.T
        adj_mat = adj_mat.todok()

        def normalized_adj_single(adj):
            rowsum = np.array(adj.sum(1))

            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)

            norm_adj = d_mat_inv.dot(adj_mat)
            norm_adj = norm_adj.dot(d_mat_inv)
            # norm_adj = adj.dot(d_mat_inv)
            # print('generate single-normalized adjacency matrix.')
            return norm_adj.tocoo()

        # norm_adj_mat = normalized_adj_single(adj_mat + sp.eye(adj_mat.shape[0]))
        norm_adj_mat = normalized_adj_single(adj_mat)
        norm_adj_mat = norm_adj_mat.tolil()
        self.R = norm_adj_mat[:self.n_users, self.n_users:]
        # norm_adj_mat = normalized_adj_single(adj_mat + sp.eye(adj_mat.shape[0]))
        return norm_adj_mat.tocsr()

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    def forward(self, adj, train=False):
        if self.v_feat is not None:
            image_feats = self.image_trs(self.image_embedding.weight)
        if self.t_feat is not None:
            text_feats = self.text_trs(self.text_embedding.weight)

        # === Diffusion-Behavior Optimizer ===
        image_feats_denoised, image_denoise_loss = self.image_denoiser(image_feats, training=train)
        text_feats_denoised, text_denoise_loss = self.text_denoiser(text_feats, training=train)
        image_feats = (1 - self.denoise_interp_weight) * image_feats + self.denoise_interp_weight * image_feats_denoised
        text_feats = (1 - self.denoise_interp_weight) * text_feats + self.denoise_interp_weight * text_feats_denoised

        image_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_v(image_feats))
        text_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_t(text_feats))

        # === Multi-View Graph Propagation Module ===
        item_embeds = self.item_id_embedding.weight
        user_embeds = self.user_embedding.weight
        ego_embeddings = torch.cat([user_embeds, item_embeds], dim=0)
        all_embeddings = [ego_embeddings]
        for i in range(self.n_ui_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        content_embeds = all_embeddings

        if self.sparse:
            for i in range(self.n_layers):
                image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
        else:
            for i in range(self.n_layers):
                image_item_embeds = torch.mm(self.image_original_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)
        if self.sparse:
            for i in range(self.n_layers):
                text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
        else:
            for i in range(self.n_layers):
                text_item_embeds = torch.mm(self.text_original_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)

        # === Temperature-guided Dimension-wise Attention ===
        image_special, text_special, shared_special = self.tda_after_gcn(image_embeds, text_embeds)

        image_prefer = self.gate_image_prefer(content_embeds)
        text_prefer = self.gate_text_prefer(content_embeds)
        image_special = torch.multiply(image_prefer, image_special)
        text_special = torch.multiply(text_prefer, text_special)
        side_embeds = (image_special + text_special + shared_special) / 3

        all_embeds = content_embeds + side_embeds

        all_embeddings_users, all_embeddings_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)

        if train:
            return (all_embeddings_users, all_embeddings_items, side_embeds, content_embeds,
                    image_special, text_special, shared_special,
                    image_denoise_loss, text_denoise_loss)

        return all_embeddings_users, all_embeddings_items

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        regularizer = 1. / 2 * (users ** 2).sum() + 1. / 2 * (pos_items ** 2).sum() + 1. / 2 * (neg_items ** 2).sum()
        regularizer = regularizer / self.batch_size

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        emb_loss = self.reg_weight * regularizer
        reg_loss = 0.0
        return mf_loss, emb_loss, reg_loss

    def InfoNCE(self, view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = (view1 * view2).sum(dim=-1)
        pos_score = torch.exp(pos_score / temperature)
        ttl_score = torch.matmul(view1, view2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = -torch.log(pos_score / ttl_score)
        return torch.mean(cl_loss)

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        ua_embeddings, ia_embeddings, side_embeds, content_embeds, image_special, text_special, shared_special, image_denoise_loss, text_denoise_loss = self.forward(
            self.norm_adj, train=True)

        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings,
                                                                      neg_i_g_embeddings)

        side_embeds_users, side_embeds_items = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
        content_embeds_user, content_embeds_items = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)
        cl_loss = self.InfoNCE(side_embeds_items[pos_items], content_embeds_items[pos_items], 0.2) + self.InfoNCE(
            side_embeds_users[users], content_embeds_user[users], 0.2)

        diffusion_denoise_loss = image_denoise_loss + text_denoise_loss

        return batch_mf_loss + batch_emb_loss + batch_reg_loss + self.cl_loss * cl_loss + self.diffusion_denoise_weight * diffusion_denoise_loss

    def full_sort_predict(self, interaction):
        user = interaction[0]

        restore_user_e, restore_item_e = self.forward(self.norm_adj)
        u_embeddings = restore_user_e[user]

        # dot with all item embedding to accelerate
        scores = torch.matmul(u_embeddings, restore_item_e.transpose(0, 1))
        return scores

    def save_model(self, path):
        """Save model to path"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"Model saved to: {path}")

    def load_model(self, path):
        """Load model from path"""
        self.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from: {path}")
