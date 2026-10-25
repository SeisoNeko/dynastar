import importlib
import os
import pdb
import sys
file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(file_dir)
sys.path.append(file_dir)

import torch
import numpy as np
import torch.nn as nn
import argparse
import configparser
from datetime import datetime
from Trainer import Trainer
from lib.TrainInits import init_seed
from lib.TrainInits import print_model_parameters
from lib.metrics import MAE_torch, MSE_torch, huber_loss
from lib.predifineGraph import *
from lib.data_process import define_dataloder, get_val_tst_dataloader, data_type_init
import torch.nn.functional as F


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args = argparse.ArgumentParser(prefix_chars='-', description='pretrain_arguments', add_help=False)
args.add_argument('-framework', default='DynaSTar')
args.add_argument('-weight_decay', default=0, type=float)
args.add_argument('-log_dir', default='/', type=str)
args.add_argument('-test_all_year', default=False, type=bool)

args, _ = args.parse_known_args()
framework = args.framework
weight_decay = args.weight_decay
log_dir = args.log_dir
test_all_year = args.test_all_year

config_file = f'../conf/{framework}/config.conf'
config = configparser.ConfigParser()
config.read(config_file)
params_pretrain = importlib.import_module(f'{framework}.Params_pretrain')

args = params_pretrain.parse_args(device, config)
Framework = importlib.import_module(f'{framework}.{framework}')
Framework = eval(f'Framework.{framework}')

print('Framework: ', framework, ' Mode: ', args.mode, '  model: ', args.model, '  DATASET: ', args.dataset_test,
      )




def infoNCEloss():
    def loss(q, k):
        T = 0.3
        pos_sim = torch.sum(torch.mul(q, q), dim=-1)
        neg_sim = torch.matmul(q, q.transpose(-1, -2))
        pos = torch.exp(torch.div(pos_sim, T))
        neg = torch.sum(torch.exp(torch.div(neg_sim, T)), dim=-1)
        denominator = neg + pos
        return torch.mean(-torch.log(torch.div(pos, denominator)))
    return loss

def scaler_mae_loss(mask_value):
    def loss(preds, labels, scaler, mask=None):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        if mask is not None:
            mae, mae_loss = MAE_torch(pred=preds, true=labels, mask_value=mask)
        else:
            mae, mae_loss = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae, mae_loss
    return loss

def scaler_mse_loss(mask_value):
    def loss(preds, labels, scaler, mask=None):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        if mask is not None:
            mse, mse_loss = MSE_torch(pred=preds, true=labels, mask_value=mask)
        else:
            mse, mse_loss = MSE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mse, mse_loss
    return loss

def scaler_huber_loss(mask_value):
    def loss(preds, labels, scaler, mask=None):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        mae, mae_loss = huber_loss(pred=preds, true=labels, mask_value=mask_value)
        return mae, mae_loss
    return loss

if args.model == 'GWN' or args.model == 'MTGNN' or args.model == 'STFGNN' or args.model == 'STGODE' or args.model == 'DMSTGCN':
    seed_mode = False
else:
    seed_mode = True
init_seed(args.seed, seed_mode)


def Mkdir(path):
    if os.path.isdir(path):
        pass
    else:
        os.makedirs(path)
current_dir = os.path.dirname(os.path.realpath(__file__))
full_log_dir = os.path.join(current_dir, '../SAVE_TEST'+log_dir, args.mode, framework, args.model)
Mkdir(full_log_dir)
args.log_dir = full_log_dir

dataset_graph = []
if args.mode == 'pretrain':
    dataset_graph = args.dataset_use.copy()
    dataset_graph.append(args.dataset_test)
else:
    dataset_graph.append(args.dataset_test)
args.dataset_graph = dataset_graph
pre_graph_dict(args)


if args.model == 'STGODE' or args.model == 'AGCRN' or args.model == 'ASTGCN':
    xavier = True
else:
    xavier = False

args.xavier = xavier

if args.mode == 'pretrain':
    model = Framework(args, {})
    model = model.to(args.device)
else:
    model = Framework(args, {})
    model = model.to(args.device)
    if args.mode == 'eval':
        load_dir = os.path.join(current_dir, '../SAVE_TEST'+log_dir, 'pretrain', framework, args.model)
        model.load_state_dict(torch.load(load_dir + '/' + f'{"+".join(args.dataset_use)}_{args.data_name}_{args.data_type}.pth'), strict=False)
        print('load pretrain model!!!')

if args.mode == 'pretrain':
    x_trn_dict, y_trn_dict, x_val_dict, y_val_dict, _, _, scaler_dict = define_dataloder(stage='Train', args=args)
    train_val_loader_dict = {}
    for ds in args.dataset_use:
        train_val_loader_dict[ds] = get_val_tst_dataloader(x_val_dict, y_val_dict, args, shuffle=False, task_batch_type=model.create_get_pretrain_task_batch, dataset=ds)
    eval_train_loader, eval_val_loader, eval_test_loader, eval_scaler_dict = None, None, None, None
else:
    x_trn_dict, y_trn_dict, scaler_dict = None, None, None
    train_val_loader_dict = None
    if test_all_year:
        args.val_ratio = 0.0003
        args.test_ratio = 0.9997
    eval_x_trn_dict, eval_y_trn_dict, eval_x_val_dict, eval_y_val_dict, eval_x_tst_dict, eval_y_tst_dict, eval_scaler_dict = define_dataloder(stage='eval', args=args)
    if args.adapt_amount <= 0:
        eval_train_loader = None
    else:
        eval_train_loader = get_val_tst_dataloader(eval_x_trn_dict, eval_y_trn_dict, args, shuffle=True, task_batch_type=model.create_get_pretrain_task_batch)
    eval_val_loader = get_val_tst_dataloader(eval_x_val_dict, eval_y_val_dict, args, shuffle=False, task_batch_type=model.create_get_pretrain_task_batch)
    eval_test_loader = get_val_tst_dataloader(eval_x_tst_dict, eval_y_tst_dict, args, shuffle=False, task_batch_type=model.create_get_pretrain_task_batch)


if args.loss_func == 'mask_mae':
    if (args.model == 'STSGCN' or args.model == 'STFGNN' or args.model == 'STGODE'):
        loss = scaler_huber_loss(mask_value=args.mape_thresh)
        print('============================scaler_huber_loss')
    else:
        loss = scaler_mae_loss(mask_value=args.mape_thresh)
        print('============================scaler_mae_loss')
elif args.loss_func == 'mask_mse':
    loss = scaler_mse_loss(mask_value=args.mape_thresh)
    print('============================scaler_mse_loss')
else:
    raise ValueError
args.loss = loss

if args.mode == 'eval':
    optimizer_list = []
    if not len(list(filter(lambda p: p.requires_grad, model.parameters()))) == 0:

        optimizer_list.append(torch.optim.Adam(params=filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_init, 
                                            weight_decay=0, amsgrad=False))
        optimizer_list.append(args.eval_optimizer(params=[], lr=args.inner_lr, 
                                              weight_decay=0)) if args.eval_optimizer else None
else:
    optimizer_list = [torch.optim.Adam(params=model.parameters(), lr=args.lr_init,
                                        weight_decay=0, amsgrad=False)]

lr_scheduler_list = []
if args.lr_decay:
    print('Applying learning rate decay.')
    lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(','))]
    lr_scheduler_list = [torch.optim.lr_scheduler.MultiStepLR(optimizer=opt,
                                                              milestones=lr_decay_steps,
                                                              gamma=args.lr_decay_rate) for opt in optimizer_list]

trainer = Trainer(model, loss, optimizer_list, x_trn_dict, y_trn_dict, train_val_loader_dict, args.A_dict, args.lpls_dict, 
                  eval_train_loader, eval_val_loader, eval_test_loader, 
                  scaler_dict, eval_scaler_dict, args, lr_scheduler=lr_scheduler_list)  

if args.mode == 'pretrain':  
    trainer.train_pretrain()

elif args.mode == 'eval': 
    trainer.train_eval()
elif args.mode == 'ori':
    if framework == 'Vanilla':
        trainer.train_eval()
    else:
        raise ValueError

else:
    raise ValueError
