import pdb
import torch
import torch.nn as nn
from .attention import TemporalAttention, SpatialAttention

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

class STWA(nn.Module):
    def __init__(self, device, num_nodes, input_dim, output_dim, channels, dynamic, lag, horizon, supports,
                 memory_size, A_dict, dataset_use, dataset_test, mode):
        super(STWA, self).__init__()
        self.supports = supports
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        self.channels = channels
        self.dynamic = dynamic
        self.lag = lag
        self.horizon = horizon
        self.start_fc = nn.Linear(in_features=input_dim, out_features=self.channels)
        self.memory_size = memory_size
        self.mode = mode

        if input_dim != 1:
            self.eval_dimin = nn.Linear(in_features=input_dim, out_features=1)

        cuts_list, cut_size_list, output_num_list = [], [], []
        while lag % 5 == 0:
            cut_size_list.append(5)
            cuts_list.append(lag//5)
            lag = lag // 5
            output_num_list.append(lag)
        while lag % 3 == 0:
            cut_size_list.append(3)
            cuts_list.append(lag//3)
            lag = lag // 3
            output_num_list.append(lag)
        while lag % 2 == 0:
            cut_size_list.append(2)
            cuts_list.append(lag//2)
            lag = lag // 2
            output_num_list.append(lag)
        cut_size_list.append(1)
        cuts_list.append(1)
        self.layers = nn.ModuleList(
            [
                Layer(device=device, input_dim=channels, dynamic=dynamic, num_nodes=num_nodes, cuts=cuts,
                      cut_size=cut_size, no_proxies=2, memory_size=memory_size, A_dict=A_dict, dataset_use=dataset_use, dataset_test=dataset_test, mode=mode) \
                        for cuts, cut_size in zip(cuts_list, cut_size_list)
                
            ])
        self.n_layers = len(self.layers)
        self.dim_l_layers = cuts_list
        self.dim_c_layers = [self.channels] * len(cuts_list)

        self.skip_layers = nn.ModuleList([
            nn.Linear(in_features=output_num * channels, out_features=256) for output_num in output_num_list
        ])
        self.n_skip_layers = len(self.skip_layers)
        self.dim_c_skip_layers = [256] * len(output_num_list)

        self.projections = nn.Sequential(*[
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, horizon * self.output_dim)])

        if self.dynamic:
            self.mu_estimator = nn.Sequential(*[
                nn.Linear(self.lag, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, memory_size)
            ])

            self.logvar_estimator = nn.Sequential(*[
                nn.Linear(self.lag, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, memory_size)
            ])

    def forward(self, x, select_dataset, adj_dyna=None):
        if self.dynamic:
            if x.shape[-1] != 1:
                x_dm = self.eval_dimin(x)
            else:
                x_dm = x
            mu = self.mu_estimator(x_dm.transpose(3, 1).squeeze(1))
            logvar = self.logvar_estimator(x_dm.transpose(3, 1).squeeze(1))
            z_data = reparameterize(mu, logvar)
        else:
            z_data = 0


        x = self.start_fc(x)
        batch_size = x.size(0)
        num_nodes = x.shape[2]

        skip = 0
        for layer, skip_layer in zip(self.layers, self.skip_layers):
            x = layer(x, z_data, select_dataset, adj_dyna)
            skip_inp = x.transpose(2, 1).reshape(batch_size, num_nodes, -1)
            skip = skip + skip_layer(skip_inp)

        x = torch.relu(skip)
        out = self.projections(x)

        if self.output_dim == 1:
            out = out.transpose(2, 1).unsqueeze(-1)
        else:
            out = out.unsqueeze(-1).reshape(batch_size, num_nodes, self.horizon, -1).transpose(2, 1)

        return out
    
    def reset_node_parameters(self):
        if self.mode == 'pretrain':
            for layer in self.layers:
                layer.reset_node_parameters()

    def get_node_parameters(self, with_name=False):
        for i,layer in enumerate(self.layers):
            yield from layer.get_node_parameters(with_name, prefix=f'layers.{i}.')

    def get_node_parameters_eval(self):
        for layer in self.layers:
            yield from layer.get_node_parameters_eval()

    def set_node_parameters(self, new):
        i_new = 0
        for i, _ in enumerate(self.layers):
            self.layers[i], i_new = self.layers[i].set_node_parameters(new, i_new)



class Layer(nn.Module):
    def __init__(self, device, input_dim, num_nodes, cuts, cut_size, dynamic, memory_size, no_proxies, A_dict, dataset_use, dataset_test, mode):
        super(Layer, self).__init__()
        self.device = device
        self.input_dim = input_dim
        self.num_nodes = num_nodes
        self.dynamic = dynamic
        self.cuts = cuts
        self.cut_size = cut_size
        self.no_proxies = no_proxies
        self.mode = mode

        self.dataset2index = {}
        if mode == 'pretrain':
            self.proxies_pretrain = nn.ParameterList()
            self.mu_pretrain = nn.ParameterList()
            self.logvar_pretrain = nn.ParameterList()
            for i, data_graph in enumerate(dataset_use):
                self.dataset2index[data_graph] = i
                n_dataset = A_dict[data_graph].shape[0]
                self.proxies_pretrain.append(nn.Parameter(torch.randn(1, cuts * no_proxies, n_dataset, input_dim).to(device),
                                    requires_grad=True))
                if self.dynamic:
                    self.mu_pretrain.append(nn.Parameter(torch.randn(n_dataset, memory_size).to(device), requires_grad=True).to(
                        device))
                    self.logvar_pretrain.append(nn.Parameter(torch.randn(n_dataset, memory_size).to(device), requires_grad=True).to(
                        device))
        else:
            self.proxies_eval = nn.ParameterList()
            self.mu_eval = nn.ParameterList()
            self.logvar_eval = nn.ParameterList()
            for i, data_graph in enumerate([dataset_test]):
                self.dataset2index[data_graph] = i
                n_dataset = A_dict[data_graph].shape[0]
                self.proxies_eval.append(nn.Parameter(torch.randn(1, cuts * no_proxies, n_dataset, input_dim).to(device),
                                    requires_grad=True).to(device))

                if self.dynamic:
                    self.mu_eval.append(nn.Parameter(torch.randn(n_dataset, memory_size).to(device), requires_grad=True).to(
                        device))
                    self.logvar_eval.append(nn.Parameter(torch.randn(n_dataset, memory_size).to(device), requires_grad=True).to(
                        device))

        
        self.temporal_att = TemporalAttention(input_dim, num_nodes=num_nodes, cut_size=cut_size)
        self.spatial_att = SpatialAttention(input_dim, num_nodes=num_nodes)
        self.temporal_parameter_generators = nn.ModuleList([
            ParameterGenerator(memory_size=memory_size, input_dim=input_dim, output_dim=input_dim,
                               num_nodes=num_nodes, dynamic=dynamic) for _ in range(2)
        ])
        self.spatial_parameter_generators = nn.ModuleList([
            ParameterGenerator(memory_size=memory_size, input_dim=input_dim, output_dim=input_dim,
                               num_nodes=num_nodes, dynamic=dynamic) for _ in range(2)
        ])

        self.aggregator = nn.Sequential(*[
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        ])

    def reset_node_parameters(self):
        if self.mode == 'pretrain':
            for proxy in self.proxies_pretrain:
                nn.init.normal_(proxy)
            if self.dynamic:
                for mu in self.mu_pretrain:
                    nn.init.normal_(mu)
                for logvar in self.logvar_pretrain:
                    nn.init.normal_(logvar)
    
    def get_node_parameters(self, with_name=False, prefix=''):
        for name, proxy in self.proxies_pretrain.named_parameters():
            if with_name:
                yield (f'{prefix}proxies_pretrain.{name}', proxy)
            else:
                yield proxy
        if self.dynamic:
            for name, mu in self.mu_pretrain.named_parameters():
                if with_name:
                    yield (f'{prefix}mu_pretrain.{name}', mu)
                else:
                    yield mu
            for name, logvar in self.logvar_pretrain.named_parameters():
                if with_name:
                    yield (f'{prefix}logvar_pretrain.{name}', logvar)
                else:
                    yield logvar
            
    
    def get_node_parameters_eval(self):
        for proxy in self.proxies_eval:
            yield proxy
        if self.dynamic:
            for mu in self.mu_eval:
                yield mu
            for logvar in self.logvar_eval:
                yield logvar
    
    def set_node_parameters(self, new, i_new):
        for i, _ in enumerate(self.proxies_pretrain):
            self.proxies_pretrain[i] = new[i_new]
            i_new += 1
        if self.dynamic:
            for i, _ in enumerate(self.mu_pretrain):
                self.mu_pretrain[i] = new[i_new]
                i_new += 1
            for i, _ in enumerate(self.logvar_pretrain):
                self.logvar_pretrain[i] = new[i_new]
                i_new += 1
        return self, i_new

    def forward(self, x, z_data, select_dataset, adj_dyna=None):
        batch_size = x.size(0)

        if self.dynamic:
            if self.mode == 'pretrain':
                z_sample = reparameterize(self.mu_pretrain[self.dataset2index[select_dataset]], self.logvar_pretrain[self.dataset2index[select_dataset]])
            else:
                z_sample = reparameterize(self.mu_eval[self.dataset2index[select_dataset]], self.logvar_eval[self.dataset2index[select_dataset]])
            z_data = z_data + z_sample

        temporal_parameters = [layer(x, z_data) for layer in self.temporal_parameter_generators]
        spatial_parameters = [layer(x, z_data) for layer in self.spatial_parameter_generators]

        data_concat = []
        out = 0
        for i in range(self.cuts):
            
            t = x[:, i * self.cut_size:(i + 1) * self.cut_size, :, :]

            if self.mode == 'pretrain':
                proxies = self.proxies_pretrain[self.dataset2index[select_dataset]][:, i * self.no_proxies: (i + 1) * self.no_proxies]
            else:
                proxies = self.proxies_eval[self.dataset2index[select_dataset]][:, i * self.no_proxies: (i + 1) * self.no_proxies]
            proxies = proxies.repeat(batch_size, 1, 1, 1) + out
            t = torch.cat([proxies, t], dim=1)

            out = self.temporal_att(t[:, :self.no_proxies, :, :], t, t, temporal_parameters)
            out = self.spatial_att(out, spatial_parameters, adj_dyna=adj_dyna)
            out = (self.aggregator(out) * out).sum(1, keepdim=True)
            data_concat.append(out)

        return torch.cat(data_concat, dim=1)

class ParameterGenerator(nn.Module):
    def __init__(self, memory_size, input_dim, output_dim, num_nodes, dynamic):
        super(ParameterGenerator, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.dynamic = dynamic

        if self.dynamic:
            print('Using DYNAMIC')
            self.weight_generator = nn.Sequential(*[
                nn.Linear(memory_size, 32),
                nn.ReLU(),
                nn.Linear(32, 5),
                nn.ReLU(),
                nn.Linear(5, input_dim * output_dim)
            ])
            self.bias_generator = nn.Sequential(*[
                nn.Linear(memory_size, 32),
                nn.ReLU(),
                nn.Linear(32, 5),
                nn.ReLU(),
                nn.Linear(5, output_dim)
            ])
        else:
            print('Using FC')
            self.weights = nn.Parameter(torch.rand(input_dim, output_dim), requires_grad=True)
            self.biases = nn.Parameter(torch.rand(input_dim), requires_grad=True)

    def forward(self, x, memory=None):
        if self.dynamic:
            weights = self.weight_generator(memory).view(x.shape[0], -1, self.input_dim, self.output_dim)
            biases = self.bias_generator(memory).view(x.shape[0], -1, self.output_dim)
        else:
            weights = self.weights
            biases = self.biases
        return weights, biases
