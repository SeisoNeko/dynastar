import argparse
# import numpy as np
import configparser

def str2list(string: str):
    string = string.strip()
    string = string.replace('[','')
    string = string.replace(']','')
    string = string.replace("'",'')
    string = string.replace('"','')
    list_string = string.split()
    return list_string

def parse_args(device, config):
    # parser
    args = argparse.ArgumentParser(prefix_chars='-', description='arguments')

    # args.add_argument('-cuda', default=True, type=bool)
    args.add_argument('-device', default=device, type=str, help='indices of GPUs')
    args.add_argument('-mode', default='pretrain', type=str, required=True)
    args.add_argument('-model', default='AGCRN')
    args.add_argument('-data_dir', default='../../Datasets/', type=str)
    args.add_argument('-data_name', default='volume', type=str, help='within [volume, speed]')
    args.add_argument('-data_type', default='volume', type=str)
    args.add_argument('-dataset_test', default=config['data']['dataset_test'], type=str)
    args.add_argument('-dataset_use', default=str2list(config['data']['dataset_use']), type=str, nargs='+')

    # data
    args.add_argument('-his', default=config['data']['his'], type=int)
    args.add_argument('-pred', default=config['data']['pred'], type=int)
    args.add_argument('-adapt_amount', default=config['data']['adapt_amount'], type=int)
    args.add_argument('-val_ratio', default=config['data']['val_ratio'], type=float)
    args.add_argument('-test_ratio', default=config['data']['test_ratio'], type=float, help='test data ratio')
    args.add_argument('-tod', default=config['data']['tod'], type=eval)
    args.add_argument('-normalizer', default=config['data']['normalizer'], type=str)
    args.add_argument('-column_wise', default=config['data']['column_wise'], type=eval)
    args.add_argument('-default_graph', default=config['data']['default_graph'], type=eval)
    # model
    args.add_argument('-input_base_dim', default=config['model']['input_base_dim'], type=int)
    args.add_argument('-input_extra_dim', default=config['model']['input_extra_dim'], type=int)
    args.add_argument('-output_dim', default=config['model']['output_dim'], type=int)
    args.add_argument('-node_dim', default=config['model']['node_dim'], type=int)
    args.add_argument('-embed_dim', default=config['model']['embed_dim'], type=int)
    args.add_argument('-num_layer', default=config['model']['num_layer'], type=int)
    args.add_argument('-temp_dim_tid', default=config['model']['temp_dim_tid'], type=int)
    args.add_argument('-temp_dim_diw', default=config['model']['temp_dim_diw'], type=int)
    args.add_argument('-use_lpls', default=config['model']['use_lpls'], type=eval)
    args.add_argument('-if_time_in_day', default=config['model']['if_time_in_day'], type=eval)
    args.add_argument('-if_day_in_week', default=config['model']['if_day_in_week'], type=eval)
    args.add_argument('-if_spatial', default=config['model']['if_spatial'], type=eval)

    # train
    args.add_argument('-loss_func', default=config['train']['loss_func'], type=str)
    args.add_argument('-loss_weight_dict', default=config['train']['loss_weight_dict'], type=eval)
    args.add_argument('-eval_optimizer', default=eval(config['train']['eval_optimizer']), type=eval)
    args.add_argument('-seed', default=config['train']['seed'], type=int)
    args.add_argument('-batch_size', default=config['train']['batch_size'], type=int)

    args.add_argument('-condition_dim', default=config['model']['condition_dim'], type=int)
    args.add_argument('-temperature_contrastive', default=config['train']['temperature_contrastive'], type=float)
    args.add_argument('-momentum', default=config['model']['momentum'], type=float)
    args.add_argument('-temperature_gumbel', default=config['train']['temperature_gumbel'], type=float)
    args.add_argument('-temperature_decay_rate', default=config['train']['temperature_decay_rate'], type=float)
    args.add_argument('-threshold', default=config['model']['threshold'], type=float)
    args.add_argument('-use_gumbel', default=config['train']['use_gumbel'], type=eval)
    args.add_argument('-memory_num', default=config['model']['memory_num'], type=int)
    args.add_argument('-memory_dim', default=config['model']['memory_dim'], type=int)
    args.add_argument('-lr_init', default=config['train']['lr_init'], type=float)
    args.add_argument('-lr_decay', default=config['train']['lr_decay'], type=eval)
    args.add_argument('-lr_decay_rate', default=config['train']['lr_decay_rate'], type=float)
    args.add_argument('-lr_decay_step', default=config['train']['lr_decay_step'], type=str)
    args.add_argument('-pretrain_early_stop', default=config['train']['pretrain_early_stop'], type=eval)
    args.add_argument('-early_stop', default=config['train']['early_stop'], type=eval)
    args.add_argument('-early_stop_patience', default=config['train']['early_stop_patience'], type=int)
    args.add_argument('-grad_norm', default=config['train']['grad_norm'], type=eval)
    args.add_argument('-max_grad_norm', default=config['train']['max_grad_norm'], type=int)
    args.add_argument('-real_value', default=config['train']['real_value'], type=eval,
                      help='use real value for loss calculation')
    args.add_argument('-pretrain_epochs', default=config['train']['pretrain_epochs'], type=int)
    args.add_argument('-eval_epochs', default=config['train']['eval_epochs'], type=int)
    args.add_argument('-ori_epochs', default=config['train']['ori_epochs'], type=int)
    args.add_argument('-debug', default=config['train']['debug'], type=eval)
    # test
    args.add_argument('-mae_thresh', default=config['test']['mae_thresh'], type=eval)
    args.add_argument('-mape_thresh', default=config['test']['mape_thresh'], type=float)
    # log
    # args.add_argument('-log_dir', default='./', type=str)
    args.add_argument('-log_step', default=config['log']['log_step'], type=int)
    args.add_argument('-plot', default=config['log']['plot'], type=eval)
    args, _ = args.parse_known_args()
    return args