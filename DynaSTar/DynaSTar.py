from collections import OrderedDict, defaultdict
import heapq
import pdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean

from .utils import clone_module, update_module, update_parameters, update_named_parameters
from lib.data_process import create_get_pretrain_chronological_task_batch


from typing import Tuple, Optional


class OutputHook:
    def __init__(self, model, layer_names, modulation=None, detach_output=False):
        self.model = model
        self.layer_names = layer_names
        self.gradients = OrderedDict()
        self.activations = OrderedDict()
        self.hooks = []
        for name in layer_names:
            layer = eval(f'model.{name}')
            
            if modulation is not None:
                hook_forward = layer.register_forward_hook(
                    lambda m, i, o, n=name, mg=modulation['gamma'][name], mb=modulation['beta'][name], d=detach_output: self._forward_hook(m, i, o, n, mg, mb, d)
                )
            else:
                hook_forward = layer.register_forward_hook(
                    lambda m, i, o, n=name, d=detach_output: self._forward_hook(m, i, o, n, None, None, d)
                )
            self.hooks.extend([hook_forward])
    
    def _forward_hook(self, module, input, output, name, modulation_gamma=None, modulation_beta=None, detach=False):
        if (modulation_gamma!=None) and (modulation_beta!=None):
            assert list(modulation_gamma.shape) == list(output.shape), f'modulation shape is {modulation_gamma.shape}, but feature shape is {output.shape}'
            assert list(modulation_beta.shape) == list(output.shape), f'modulation shape is {modulation_beta.shape}, but feature shape is {output.shape}'
            output = output + (modulation_gamma * output + modulation_beta)
        if detach is True:
            self.activations[name] = output.detach().clone()
        else:
            self.activations[name] = output
        if (modulation_gamma!=None) and (modulation_beta!=None):
            return output
    
    def _backward_hook(self, module, grad_input, grad_output, name):
        self.gradients[name] = grad_output[0].detach().clone()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        for hook in self.hooks:
            hook.remove()
        return False


class DynaSTar(nn.Module):
    def __init__(self, args, RECEIVED_PARAMS):
        super(DynaSTar, self).__init__()
        # self.num_node = args.num_nodes
        self.input_base_dim = args.input_base_dim
        self.input_extra_dim = args.input_extra_dim
        self.output_dim = args.output_dim
        self.his = args.his
        self.pred = args.pred
        self.create_get_pretrain_task_batch = create_get_pretrain_chronological_task_batch
        self.embed_dim = args.embed_dim
        self.condition_dim = args.condition_dim
        self.mode = args.mode
        self.model = args.model
        # self.load_pretrain_path = args.load_pretrain_path
        self.log_dir = args.log_dir
        self.args = args

        if self.mode == 'ori':
            dim_in = self.input_base_dim
        else:
            dim_in = self.input_base_dim  
        args.dim_in = dim_in
        dim_out = self.output_dim

        if self.model == 'AGCRN':
            from model.AGCRN.AGCRN import AGCRN
            from model.AGCRN.args import parse_args
            args_predictor = parse_args(args.dataset_test, RECEIVED_PARAMS)
            self.predictor = AGCRN(args_predictor, dim_in, dim_out, self.his, self.pred, args.A_dict, args.dataset_use, args.dataset_test, self.mode)
        
        elif self.model == 'STGCN':
            from model.STGCN.stgcn import STGCN
            from model.STGCN.args import parse_args
            args_predictor = parse_args(args.dataset_test, args, RECEIVED_PARAMS)
            self.predictor = STGCN(args_predictor, args_predictor.G_dict, args.dataset_use, [args.dataset_test], args_predictor.num_nodes, dim_in, dim_out, args.device, self.mode)
        elif self.model == 'STSGCN':
            from model.STSGCN.STSGCN import STSGCN
            from model.STSGCN.args import parse_args
            args_predictor = parse_args(args.dataset_test)
            self.predictor = STSGCN(args_predictor, args.num_nodes, args.his, dim_in, dim_out, args.A_dict, args.dataset_use, args.dataset_test, args.device, self.mode)
        elif self.model == 'ASTGCN':
            from model.ASTGCN.ASTGCN import ASTGCN
            from model.ASTGCN.args import parse_args
            args_predictor = parse_args(args.dataset_test, args)
            self.predictor = ASTGCN(args_predictor, args.A_dict[args.dataset_test], args_predictor.num_nodes, args_predictor.len_input, args_predictor.num_for_predict, dim_in, dim_out, args.device)
        elif self.model == 'GWN':
            from model.GWN.GWN import GWNET
            # from GWN.GWNori import gwnet
            from model.GWN.args import parse_args
            args_predictor = parse_args(args.dataset_test)
            self.predictor = GWNET(args_predictor, dim_in, dim_out, args.A_dict, args.dataset_use, args.dataset_test, self.mode)
        elif self.model == 'DMSTGCN':
            from model.DMSTGCN.DMSTGCN import DMSTGCN
            self.predictor = DMSTGCN(args.device, dim_in, args.A_dict, args.dataset_use, args.dataset_test, self.mode)
        elif self.model == 'TGCN':
            from model.TGCN.TGCN import TGCN
            from model.TGCN.args import parse_args
            args_predictor = parse_args(args.dataset_test)
            self.predictor = TGCN(args_predictor, args.A_dict, args.dataset_test, args.device, dim_in)
        elif self.model == 'STFGNN':
            from model.STFGNN.STFGNN import STFGNN
            from model.STFGNN.args import parse_args
            args_predictor = parse_args(args.dataset_test, args)
            self.predictor = STFGNN(args_predictor, dim_in)
        elif self.model == 'STGODE':
            from model.STGODE.STGODE import ODEGCN
            from model.STGODE.args import parse_args
            args_predictor = parse_args(args.dataset_test, args)
            self.predictor = ODEGCN(args.num_nodes, dim_in, args.his, args.pred, args_predictor.A_sp_wave_dict,
                                    args_predictor.A_se_wave_dict, dim_out, args.A_dict, args.dataset_use, args.dataset_test, self.mode, args.device)
        elif self.model == 'STWA':
            from model.ST_WA.ST_WA import STWA
            from model.ST_WA.args import parse_args
            args_predictor = parse_args(args.dataset_test, RECEIVED_PARAMS)
            self.predictor = STWA(args.device, args_predictor.num_nodes, dim_in, dim_out,
                                  args_predictor.channels, args_predictor.dynamic, self.his,
                                  self.pred, None, args_predictor.memory_size, args.A_dict, args.dataset_use, args.dataset_test, self.mode)
            self.hook_layer_names = [f'skip_layers[{i}]' for i in range(self.predictor.n_skip_layers)]  # [blnc] [bnc]
            self.grad_shaper = nn.ModuleDict()
            self.grad_norm = nn.ModuleDict()
            self.grad_projector = nn.ModuleDict()
            self.film_gamma = nn.ModuleDict()
            self.film_beta = nn.ModuleDict()
            self.film_shaper = nn.ModuleDict()
            class Permute(nn.Module):
                def __init__(self, *dims):
                    super().__init__()
                    self.dims = dims
                def forward(self, x):
                    return x.permute(*self.dims)
            #
            self.grad_shaper['skip_layers'] = nn.ModuleList()
            self.grad_norm['skip_layers'] = nn.ModuleList()
            self.grad_projector['skip_layers'] = nn.ModuleList()
            self.film_gamma['skip_layers'] = nn.ModuleList()
            self.film_beta['skip_layers'] = nn.ModuleList()
            self.film_shaper['skip_layers'] = nn.ModuleList()
            for i in range(self.predictor.n_skip_layers):
                self.grad_shaper.skip_layers.append(nn.Identity())
                self.grad_norm.skip_layers.append(nn.LayerNorm(self.predictor.dim_c_skip_layers[i],))
                self.grad_projector.skip_layers.append(nn.Linear(self.predictor.dim_c_skip_layers[i], self.embed_dim))
                self.film_gamma.skip_layers.append(nn.Linear(self.condition_dim, self.predictor.dim_c_skip_layers[i]))
                self.film_beta.skip_layers.append(nn.Linear(self.condition_dim, self.predictor.dim_c_skip_layers[i]))
                self.film_shaper.skip_layers.append(nn.Identity())
        elif self.model == 'MSDR':
            from model.MSDR.gmsdr_model import GMSDRModel
            from model.MSDR.args import parse_args
            args_predictor = parse_args(args.dataset_test)
            args_predictor.input_dim = dim_in
            args_predictor.A_dict = args.A_dict
            args_predictor.dataset_use = args.dataset_use
            args_predictor.dataset_test = args.dataset_test
            args_predictor.mode = args.mode
            self.predictor = GMSDRModel(args_predictor)

        elif self.model == 'PDFormer':
            from model.PDFormer.PDFformer import PDFormer
            from model.PDFormer.args import parse_args
            args_predictor = parse_args(args.dataset_test, args)
            self.predictor = PDFormer(args_predictor, args)

        elif self.model == 'STNet':
            from model.STNet.model import STNet
            # from model.STNet.args import parse_args
            # args_predictor = parse_args(args.dataset_test, args)
            logits_dim = 256
            self.predictor = STNet(1 if args.mode=='ori' else args.embed_dim+args.temp_dim_tid+args.temp_dim_tid, 3, logits_dim)

        if self.mode == 'eval':
            for param in self.predictor.parameters():
                param.requires_grad = False
            # STGCN #
            if self.model == 'STGCN':
                for param in self.predictor.st_conv1.ln_eval.parameters():
                    param.requires_grad = True
                for param in self.predictor.st_conv2.ln_eval.parameters():
                    param.requires_grad = True
                for param in self.predictor.output.ln_eval.parameters():
                    param.requires_grad = True
                for param in self.predictor.output.fc_pretrain.parameters():
                    param.requires_grad = True
            # GWN #
            elif self.model == 'GWN':
                for param in self.predictor.nodevec1_eval:
                    param.requires_grad = True
                for param in self.predictor.nodevec2_eval:
                    param.requires_grad = True
                for param in self.predictor.end_conv_2.parameters():
                    param.requires_grad = True
            # MTGNN #
            elif self.model == 'MTGNN':
                for param in self.predictor.gc_eval.parameters():
                    param.requires_grad = True
                for param in self.predictor.norm_eval.parameters():
                    param.requires_grad = True
            # PDFormer #
            elif self.model == 'PDFormer':
                for param in self.predictor.end_conv1.parameters():
                    param.requires_grad = True
                for param in self.predictor.end_conv2.parameters():
                    param.requires_grad = True
            elif self.model == 'AGCRN':
                for param in self.predictor.neb_eval:
                    param.requires_grad = True
            elif self.model == 'STWA':
                for param in self.predictor.get_node_parameters_eval():
                    param.requires_grad = True

            # STNet #
            elif self.model == 'STNet':
                for param in self.predictor.parameters():
                    param.requires_grad = True

        if (args.mode == 'pretrain' or args.mode == 'ori') and args.xavier:
            for p in self.predictor.parameters():
                if p.dim() > 1 and p.requires_grad:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.uniform_(p)
        
        
        
        self.node_feat_dim = len(self.hook_layer_names) * self.embed_dim
        
        self.temperature_contrastive = args.temperature_contrastive
        
        self.condition_projection = nn.Sequential(
            nn.Linear(self.node_feat_dim, self.node_feat_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.node_feat_dim // 4, self.condition_dim)
        )
        self.env_projection = nn.Sequential(
            nn.Linear(self.condition_dim, self.condition_dim // 2),
            nn.ReLU(),
            nn.Linear(self.condition_dim // 2, self.condition_dim // 4)
        )
        
        self.momentum = args.momentum
        self.temperature_gumbel = args.temperature_gumbel
        self.temperature_decay_rate = args.temperature_decay_rate
        self.threshold = args.threshold
        self.use_gumbel = args.use_gumbel
        self.memory_size = args.memory_num
        self.memory_dim = args.memory_dim
        self.temperature_gumbel_scheduler = TemperatureScheduler(tau0=self.temperature_gumbel, tau_min=0.001, decay_rate=self.temperature_decay_rate)
        self.memory = nn.Parameter(torch.randn(self.memory_size, self.memory_dim))
        
        self.query_proj = nn.Sequential(
            nn.Linear(self.node_feat_dim, self.node_feat_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.node_feat_dim // 4, self.memory_dim)
        )  
        self.key_proj = nn.Linear(self.memory_dim, self.memory_dim)    
        self.value_proj = nn.Linear(self.memory_dim, self.memory_dim)  
        
        self.phi = nn.Linear(self.memory_dim, self.memory_dim)  
        self.psi = nn.Linear(self.memory_dim, self.memory_dim)  

        
        if args.mode == 'pretrain':
            self.register_buffer('S_proto', None)
            
            self.register_buffer('initialized', torch.tensor(False))

        if args.mode == 'eval':
            self.register_buffer('S_proto', torch.zeros(args.A_dict[args.dataset_test].shape))
            
            self.register_buffer('initialized', torch.tensor(False))
        

    def reset_proto(self):
        self.S_proto = None
        self.initialized = torch.tensor(False)

    def forward(self, *data, batch_seen=None, nadj=None, lpls=None, useGNN=False, scaler_dict={}):
        if self.mode == 'ori':
            raise ValueError('"ori" mode is used for "Vanilla" framework only, but this is "VariStruct" framework!')
            return self.forward_ori(*data, batch_seen)  # data: data, data, args.dataset_test
        elif self.mode == 'pretrain':
            return self.forward_pretrain(*data, batch_seen, nadj, lpls, useGNN, scaler_dict)  # data: x_in, x_in, y_lbl, spt_st_id, x_in_qry, x_in_qry, qry_st_id, select_dataset
        elif self.mode == 'eval':
            
            return self.forward_eval(*data, batch_seen, nadj, lpls, useGNN)  # data: data, data, st_id_list, args.dataset_test
        

    def forward_pretrain(self, x_in, y_in, select_dataset, batch_seen=None, nadj=None, lpls=None, useGNN=False, scaler_dict={}):
        backbone = clone_module(self.predictor)

        with OutputHook(backbone, self.hook_layer_names) as hook:
            out = backbone(x_in[..., :self.input_base_dim], select_dataset) 
            node_features_list = hook.activations
            
        scale_embeddings = []
        for i, (grad_name_layer, grad_layer) in enumerate(node_features_list.items()):
            grad_layer = eval(f'self.grad_shaper.{grad_name_layer}(grad_layer)')

            grad_layer = eval(f'self.grad_norm.{grad_name_layer}(grad_layer)')
            grad_layer = eval(f'self.grad_projector.{grad_name_layer}(grad_layer)')

            scale_embeddings.append(grad_layer)
        fused_feat = torch.cat(scale_embeddings, dim=-1) 
        
        Q = self.query_proj(fused_feat.mean(0))  
        
        M = self.memory  
        K = self.key_proj(M)  
        V = self.value_proj(M)  
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.memory_dim) 
        attn_weights = F.softmax(attn_scores, dim=-1)  
        
        graph_embedding = torch.matmul(attn_weights, V) 
        

        phi_emb = self.phi(graph_embedding)  
        psi_emb = self.psi(graph_embedding)  
        
        s = torch.matmul(phi_emb, psi_emb.transpose(-2, -1)) 

        if not self.initialized:
            self.S_proto = s
            self.initialized = torch.tensor(True)
        else:
            self.S_proto = (1 - self.momentum) * self.S_proto.detach() + self.momentum * s
        
        if self.use_gumbel and (batch_seen is not None):
            probs = torch.sigmoid(self.S_proto)
            gumbel_sample = self.binary_gumbel_softmax(probs, self.temperature_gumbel_scheduler.get_tau(batch_seen // (37+1)), hard=True)  # [num_nodes, num_nodes, 2]
            adj_dyna = gumbel_sample
            
        else:
            probs = torch.sigmoid(self.S_proto)
            gumbel_sample = self.binary_gumbel_softmax(probs, self.temperature_gumbel, deterministic=True)  # [num_nodes, num_nodes, 2]

            adj_dyna = gumbel_sample
        
        condition_vec = self.condition_projection(fused_feat)  
        modulation = {'gamma':{}, 'beta':{}}
        for layer_name in self.hook_layer_names:
            gamma = eval(f'self.film_gamma.{layer_name}(condition_vec)')
            beta = eval(f'self.film_beta.{layer_name}(condition_vec)')
            
            modulation['gamma'][layer_name] = eval(f"self.film_shaper.{layer_name}(gamma)")
            modulation['beta'][layer_name] = eval(f"self.film_shaper.{layer_name}(beta)")
        with OutputHook(self.predictor, self.hook_layer_names, modulation) as hook:
            out = self.predictor(x_in[..., :self.input_base_dim], select_dataset, adj_dyna=adj_dyna)
            
        loss_dict = {}
        if batch_seen is not None:
            contrastive_loss = self.compute_contrastive_loss(
                condition_vec, temperature=self.temperature_contrastive
            )
            loss_dict['contrastive_loss'] = contrastive_loss
            irm_loss = self.compute_irm_loss(out, y_in[..., :self.input_base_dim])
            loss_dict['irm_loss'] = irm_loss
            
        
        return out, loss_dict
    
    def forward_eval(self, x_in, y_lbl, select_dataset=None, batch_seen=None, nadj=None, lpls=None, useGNN=None):
        with OutputHook(self.predictor, self.hook_layer_names) as hook:
            out = self.predictor(x_in[..., :self.input_base_dim], select_dataset)  
            node_features_list = hook.activations
            
        scale_embeddings = []
        for i, (grad_name_layer, grad_layer) in enumerate(node_features_list.items()):
            grad_layer = eval(f'self.grad_shaper.{grad_name_layer}(grad_layer)')
            grad_layer = eval(f'self.grad_norm.{grad_name_layer}(grad_layer)')
            grad_layer = eval(f'self.grad_projector.{grad_name_layer}(grad_layer)')
            scale_embeddings.append(grad_layer)
        fused_feat = torch.cat(scale_embeddings, dim=-1)  
        
        Q = self.query_proj(fused_feat.mean(0)) 
        
        M = self.memory  
        K = self.key_proj(M)  
        V = self.value_proj(M)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.memory_dim)  # [num_nodes, memory_size]
        attn_weights = F.softmax(attn_scores, dim=-1)  # [num_nodes, memory_size]
        
        graph_embedding = torch.matmul(attn_weights, V)  # [num_nodes, memory_dim]

        phi_emb = self.phi(graph_embedding)  # [num_nodes, memory_dim]
        psi_emb = self.psi(graph_embedding)# [num_nodes, memory_dim]
        s = torch.matmul(phi_emb, psi_emb.transpose(-2, -1))  # [num_nodes, num_nodes]

        if not self.initialized:
            self.S_proto = s
            self.initialized = torch.tensor(True)
        else:
            self.S_proto = (1 - self.momentum) * self.S_proto.detach() + self.momentum * s
        probs = torch.sigmoid(self.S_proto)
        gumbel_sample = self.binary_gumbel_softmax(probs, self.temperature_gumbel, deterministic=True)  # [num_nodes, num_nodes, 2]
        adj_dyna = gumbel_sample

        condition_vec = self.condition_projection(fused_feat)  # [batch_size, num_nodes, condition_dim]
        modulation = {'gamma':{}, 'beta':{}}
        for layer_name in self.hook_layer_names:
            gamma = eval(f'self.film_gamma.{layer_name}(condition_vec)')
            beta = eval(f'self.film_beta.{layer_name}(condition_vec)')
            
            modulation['gamma'][layer_name] = eval(f"self.film_shaper.{layer_name}(gamma)")
            modulation['beta'][layer_name] = eval(f"self.film_shaper.{layer_name}(beta)")
        with OutputHook(self.predictor, self.hook_layer_names, modulation) as hook:
            out = self.predictor(x_in[..., :self.input_base_dim], select_dataset, adj_dyna=adj_dyna)
        
        return out, {}
        

    def forward_ori(self, source, label=None, select_dataset=None, batch_seen=None):
        if self.model == 'DMSTGCN':
            x_predic = self.predictor(source[..., :self.input_base_dim], source[:, 0, 0, 1], select_dataset)  # MTGNN
        else:
            x_predic = self.predictor(source[..., :self.input_base_dim], select_dataset)
        return x_predic, None

    def compute_contrastive_loss(self, condition_vec: torch.Tensor,
                                 temperature: float = 0.5) -> torch.Tensor:
        batch_size, num_nodes, _ = condition_vec.shape
        
        proj_vec = self.env_projection(condition_vec)  
        proj_dim = proj_vec.shape[-1]
        
        proj_vec = proj_vec.reshape(-1, proj_dim)  # [batch_size * num_nodes, proj_dim]
        node_ids = torch.arange(num_nodes, device=proj_vec.device).unsqueeze(0).repeat(batch_size, 1)
        node_ids_flat = node_ids.reshape(-1)  # [batch_size * num_nodes]
        
        proj_vec_norm = F.normalize(proj_vec, p=2, dim=1)
        similarity_matrix = torch.matmul(proj_vec_norm, proj_vec_norm.t())  # [N, N]
        
        node_mask = (node_ids_flat.unsqueeze(1) == node_ids_flat.unsqueeze(0))  # [N, N]
        positive_mask = node_mask  
        negative_mask = ~node_mask 
        exp_sim = torch.exp(similarity_matrix / temperature)
        positive_sums = (exp_sim * positive_mask.float()).sum(dim=1)  # [N]
        negative_sums = exp_sim.sum(dim=1)  # [N]

        positive_sums = torch.clamp(positive_sums, min=1e-8)
        negative_sums = torch.clamp(negative_sums, min=1e-8)

        contrastive_loss = -torch.log(positive_sums / negative_sums).mean()
        
        return contrastive_loss
    
    def compute_irm_loss(self, predictions: torch.Tensor,
                         targets: torch.Tensor) -> torch.Tensor:
        
        env_losses = torch.mean(torch.mean(torch.abs(predictions - targets), 1), -1)  # [b, s]
        if len(env_losses) < 2:
            return torch.tensor(0.0, device=predictions.device)
        risk_var = torch.var(env_losses, dim=0, unbiased=False).mean()
        irm_loss = risk_var
        
        return irm_loss

    def reset_env_counts(self):
        self.node_env_counts.zero_()
        self.initialized = torch.tensor(False)
    
    def _update_env_stats(self, node_ids: torch.Tensor, env_ids: torch.Tensor):
        batch_size, num_nodes = node_ids.shape
        
        for b in range(batch_size):
            for n in range(num_nodes):
                node_id = node_ids[b, n].item()
                env_id = env_ids[b, n].item()
                
                if node_id < self.node_env_counts.shape[0] and env_id < self.num_environments:
                    self.node_env_counts[node_id, env_id] += 1
        
        self.initialized = torch.tensor(True)

    def gumbel_softmax_sample(self, logits):
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)

        y = logits + gumbel_noise
        y = F.softmax(y / self.temperature_gumbel, dim=-1)
        
        return y
    
    def binary_gumbel_softmax(self, logits, temperature=1.0, hard=False, deterministic=False):
        if deterministic:
            return torch.ge(logits, 0.5).float()

        epsilon = 1e-10
        prob = logits
        logits_0 = torch.log(1.0 - prob) 
        logits_1 = torch.log(prob)   
        binary_logits = torch.stack([logits_0, logits_1], dim=-1)
        noise = torch.rand_like(binary_logits)
        gumbel_noise = -torch.log(-torch.log(noise + epsilon) + epsilon)
        noisy_logits = (binary_logits + gumbel_noise) / temperature
        y_soft = F.softmax(noisy_logits, dim=-1)
        
        if hard:
            y_hard = torch.argmax(y_soft, dim=-1)
            y = y_hard.detach() - y_soft.detach()[..., 1] + y_soft[..., 1]
            return y
        else:
            return y_soft[..., 1]


class TemperatureScheduler:
    def __init__(self, tau0=1.0, tau_min=0.1, decay_rate=0.03):
        self.tau0 = tau0
        self.tau_min = tau_min
        self.decay_rate = decay_rate

    def get_tau(self, epoch):
        tau = self.tau0 * np.exp(-self.decay_rate * epoch)
        return max(self.tau_min, tau)


