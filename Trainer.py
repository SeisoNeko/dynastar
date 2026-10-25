import pdb
import random
import nni
import torch
import math
import os
import time
import copy
import numpy as np
from lib.logger import get_logger
from lib.metrics import All_Metrics
from tqdm import tqdm

from itertools import chain

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize


class Trainer(object):
    def __init__(self, model, loss, optimizer, x_trn_dict, y_trn_dict, train_val_dataloader_dict, A_dict, lpls_dict, 
                 eval_train_dataloader, eval_val_dataloader, eval_test_dataloader, 
                 scaler_dict, eval_scaler_dict, args, lr_scheduler=None):
        super(Trainer, self).__init__()
        self.model = model
        self.args = args
        self.loss = loss
        self.optimizer = optimizer
        self.x_trn_dict, self.y_trn_dict = x_trn_dict, y_trn_dict
        self.train_val_loader_dict = train_val_dataloader_dict
        self.A_dict, self.lpls_dict = A_dict, lpls_dict
        self.eval_train_loader = eval_train_dataloader
        self.eval_val_loader = eval_val_dataloader
        self.eval_test_loader = eval_test_dataloader
        self.scaler_dict = scaler_dict
        self.eval_scaler_dict = eval_scaler_dict
        self.lr_scheduler = lr_scheduler
        if eval_val_dataloader is not None:
            if eval_train_dataloader is not None:
                self.eval_train_per_epoch = len(eval_train_dataloader)
            self.eval_val_per_epoch = len(eval_val_dataloader)
        self.batch_seen = 0
        if train_val_dataloader_dict != None:
            self.val_per_epoch = 0
            for loader in train_val_dataloader_dict.values():
                self.val_per_epoch += len(loader)

        self.best_path = os.path.join(self.args.log_dir, f'{"+".join(self.args.dataset_use)}_{self.args.data_name}_{self.args.data_type}.pth')
        self.loss_figure_path = os.path.join(self.args.log_dir, f'{"+".join(self.args.dataset_use)}_{self.args.data_name}_{self.args.data_type}_loss.png')
        
        self.logger = get_logger(args.log_dir, name=f'{"+".join(self.args.dataset_use)}_{self.args.data_name}_{self.args.data_type}', debug=args.debug)
        self.logger.info('Experiment log path in: {}'.format(args.log_dir))
        
    def train_pretrain(self, ):
        
        best_loss = float('inf')
        not_improved_count = 0

        print('preparing pretrain dataset...')
        get_pretrain_task_batch = self.model.create_get_pretrain_task_batch(self.args, self.x_trn_dict, self.y_trn_dict)
        print('preparing pretrain dataset ok!')
        for epoch in tqdm(range(self.args.pretrain_epochs)):
            start_time = time.time()
            
            if hasattr(self.model, 'reset_proto') and callable(getattr(self.model, 'reset_proto')):
                self.model.reset_proto()
            loss, loss_pred, loss_dict = self.train_pretrain_eps(*get_pretrain_task_batch(), epoch=epoch)
            end_time = time.time()

            if epoch <=100:
                if epoch % self.args.log_step == 0:
                    val_epoch_loss = self.train_val_eps()
                    if val_epoch_loss is None: 
                        val_epoch_loss = loss_pred
                    nni.report_intermediate_result({'default': val_epoch_loss})
                
                if epoch % self.args.log_step == 0:
                    
                    self.logger.info("[Source Train] epoch #{}/{}: loss is {} loss pred {} loss dict {}, valid loss is {}, training time is {}".format(
                        epoch + 1, self.args.pretrain_epochs, round(loss, 2), round(loss_pred, 2), {k:round(v, 2) for k,v in loss_dict.items()}, round(val_epoch_loss, 2),
                        round(end_time - start_time, 2)))
                
                if epoch % self.args.log_step == 0:
                    if val_epoch_loss < best_loss:
                        best_loss = val_epoch_loss
                        not_improved_count = 0
                        best_state = True
                    else:
                        not_improved_count += 1
                        best_state = False
                    if self.args.pretrain_early_stop:
                        if not_improved_count == self.args.early_stop_patience:
                            self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                            "Training stops.".format(self.args.early_stop_patience))
                            break
                    if best_state == True:
                        best_model = copy.deepcopy(self.model.state_dict())
                        torch.save(best_model, self.best_path)
                        self.logger.info(f'*********************************Current best model saved to {self.best_path}!')
            else:
                val_epoch_loss = self.train_val_eps()
                if val_epoch_loss is None:  
                    val_epoch_loss = loss_pred
                nni.report_intermediate_result({'default': val_epoch_loss})
            
                if epoch % self.args.log_step == 0:
                    
                    self.logger.info("[Source Train] epoch #{}/{}: loss is {} loss pred {} loss dict {}, valid loss is {}, training time is {}".format(
                        epoch + 1, self.args.pretrain_epochs, round(loss, 2), round(loss_pred, 2), {k:round(v, 2) for k,v in loss_dict.items()}, round(val_epoch_loss, 2),
                        round(end_time - start_time, 2)))
            
            
                if val_epoch_loss < best_loss:
                    best_loss = val_epoch_loss
                    not_improved_count = 0
                    best_state = True
                else:
                    not_improved_count += 1
                    best_state = False
                if self.args.pretrain_early_stop:
                    if not_improved_count == self.args.early_stop_patience:
                        self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                        "Training stops.".format(self.args.early_stop_patience))
                        break
                if best_state == True:
                    best_model = copy.deepcopy(self.model.state_dict())
                    torch.save(best_model, self.best_path)
                    self.logger.info(f'*********************************Current best model saved to {self.best_path}!')

        print("Pre-train finish.")


    def train_pretrain_eps(self, *data, epoch=None):
        if len(data) == 4:
            batch_mode = 'sample_batch'
            spt_task_x, spt_task_y, select_dataset, train_len = data
        elif len(data) == 6:
            batch_mode = 'meta_task_batch'
            spt_task_x, spt_task_y, qry_task_x, qry_task_y, select_dataset, train_len = data
        elif len(data) == 8:
            batch_mode = 'meta_stu_task_batch'
            spt_task_x, spt_task_y, qry_task_x, qry_task_y, spt_st_id_list, qry_st_id_list, select_dataset_list, train_len = data
        else:
            raise ValueError

        self.model.train()
        total_loss = 0
        pred_loss = 0
        aux_loss = {}

        for i in range(train_len):
            x_in, y_in, y_lbl = spt_task_x[i], spt_task_y[i], spt_task_y[i][..., 0:1]
            x_in, y_in, y_lbl = x_in.to(self.args.device), y_in.to(self.args.device), y_lbl.to(self.args.device)
            if len(data) > 4:
                x_in_qry, y_in_qry, y_lbl_qry = qry_task_x[i], qry_task_y[i], qry_task_y[i][..., 0:1]
                x_in_qry, y_in_qry, y_lbl_qry = x_in_qry.to(self.args.device), y_in_qry.to(self.args.device), y_lbl_qry.to(self.args.device)
                if len(data) > 6:
                    select_dataset = select_dataset_list[i]
                    spt_st_id, qry_st_id = spt_st_id_list[i], qry_st_id_list[i]  # [ndarray[n_stu_in_sample1,3],ndarray[n_stu_in_sample2,3],...]
                    spt_st_id, qry_st_id = list(map(lambda x: torch.tensor(x, dtype=torch.long, device=self.args.device), spt_st_id)), list(map(lambda x: torch.tensor(x, dtype=torch.long, device=self.args.device), qry_st_id))  # [longtensor[n_stu_in_sample1,3],longtensor[n_stu_in_sample2,3],...]
            nadj = self.A_dict[select_dataset]
            lpls = self.lpls_dict[select_dataset]

            if len(data) == 4:
                batch_seen_num = train_len * epoch + i
                out, loss_dict = self.model(x_in, y_in, select_dataset, batch_seen=batch_seen_num, nadj=nadj, lpls=lpls, useGNN=True)
                loss_pred, _ = self.loss(out, y_lbl, self.scaler_dict[select_dataset])
            elif len(data) == 6:
                out, loss_dict = self.model(x_in, x_in, y_lbl, x_in_qry, x_in_qry, select_dataset, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True, scaler_dict=self.scaler_dict)
                loss_pred, _ = self.loss(out, y_lbl_qry, self.scaler_dict[select_dataset])
            else:
                out, loss_dict = self.model(x_in, x_in, y_lbl, spt_st_id, x_in_qry, x_in_qry, qry_st_id, select_dataset, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True, scaler_dict=self.scaler_dict)
                out = torch.cat([out[b, :, q[:, -1], :] for b,q in enumerate(qry_st_id)], dim=1)
                y_lbl_qry = torch.cat([y_lbl_qry[b, :, q[:, -1], :] for b,q in enumerate(qry_st_id)], dim=1)
                loss_pred, _ = self.loss(out, y_lbl_qry, self.scaler_dict[select_dataset])
            assert not (np.isnan(loss_pred.item()) or loss_pred.item() > 1e8), f"Loss predictor explosion: {loss_pred.item()}"
            for llllll in loss_dict.values():
                assert not (np.isnan(llllll.item()) or llllll.item() > 1e8), f"Loss dict explosion: {llllll.item()}"
            loss = loss_pred + (torch.stack([loss_dict[k] * self.args.loss_weight_dict[k] for k in loss_dict]).sum() if loss_dict else 0)
            list(opt.zero_grad() for opt in self.optimizer)
            loss.backward()
            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            list(opt.step() for opt in self.optimizer)
            total_loss += loss.item()
            pred_loss += loss_pred.item()
            for lk, lv in loss_dict.items():
                aux_loss[lk] = aux_loss.get(lk, 0.) + lv.item()
            print(f'epoch {epoch} iter {i+1}/{train_len}: total_loss {total_loss}, pred_loss {pred_loss}, aux_loss {aux_loss}')

        train_aux_loss = {}
        train_epoch_loss = total_loss / train_len
        train_pred_loss = pred_loss / train_len
        for lk, lv in aux_loss.items():
            train_aux_loss[lk] = lv / train_len


        return train_epoch_loss, train_pred_loss, train_aux_loss


    def train_val_eps(self):
        self.model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for dataset in self.train_val_loader_dict:
                for batch_idx, batch in enumerate(self.train_val_loader_dict[dataset]):
                    if len(batch) == 2:
                        batch_mode = 'sample_batch'
                        data, target = batch
                    elif len(batch) == 3:
                        return None
                        batch_mode = 'meta_stu_task_batch'
                        data, target, st_id_list = batch
                        st_id_list = list(map(lambda x: torch.tensor(x, dtype=torch.long, device=self.args.device)), st_id_list)  
                    else:
                        raise ValueError
                    data = data.to(self.args.device)
                    target = target.to(self.args.device)
                    data = data[..., :self.args.input_base_dim + self.args.input_extra_dim]
                    label = target[..., :self.args.input_base_dim + self.args.input_extra_dim]
                    if len(batch) == 2:
                        out, _ = self.model(data, data, dataset, batch_seen=None, nadj=self.A_dict[dataset], lpls=self.lpls_dict[dataset], useGNN=True)
                    else:
                        out, _, _ = self.model(data, None, st_id_list, dataset, batch_seen=None, nadj=self.A_dict[dataset], lpls=self.lpls_dict[dataset], useGNN=True)
                        out = torch.cat([out[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
                        label = torch.cat([label[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
                    loss, _ = self.loss(out, label[..., :self.args.output_dim], self.scaler_dict[dataset])
                    if not torch.isnan(loss):
                        total_val_loss += loss.item()
        val_epoch_loss = total_val_loss / self.val_per_epoch
        return val_epoch_loss
    
    
    def train_eval(self):

        best_loss = float('inf')
        not_improved_count = 0
        if self.args.mode == 'eval':
            eps = self.args.eval_epochs
        else:
            eps = self.args.ori_epochs
        if self.eval_train_loader is not None:            
            for epoch in tqdm(range(eps)):
                start_time = time.time()
                train_epoch_loss, loss_pre = self.eval_trn_eps()
                end_time = time.time()
                print('time cost: ', round(end_time-start_time, 2))
                val_epoch_loss = self.eval_val_eps()
                nni.report_intermediate_result({'default': val_epoch_loss})
                if epoch % self.args.log_step == 0:
                    self.logger.info("[Target {}] epoch #{}/{}: loss is {}, val_loss is {}".format(
                        self.args.mode, epoch+1, eps, round(train_epoch_loss, 2), round(val_epoch_loss, 2)))
                if val_epoch_loss < best_loss:
                    best_loss = val_epoch_loss
                    not_improved_count = 0
                    best_state = True
                else:
                    not_improved_count += 1
                    best_state = False

                if self.args.early_stop:
                    if not_improved_count == self.args.early_stop_patience:
                        self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                        "Training stops.".format(self.args.early_stop_patience))
                        break

                if best_state == True:
                    best_model = copy.deepcopy(self.model.state_dict())
                    torch.save(best_model, self.best_path)
                    self.logger.info('*********************************Current best model saved!')

            self.model.load_state_dict(best_model)
        else:
            val_epoch_loss = self.eval_val_eps()
            nni.report_intermediate_result({'default': val_epoch_loss})
            self.logger.info("[Target Zero-shot adapting] : val_loss is {}".format(
                round(val_epoch_loss, 2)))
        mae = self.eval_test(self.model, self.args, self.A_dict, self.lpls_dict, self.eval_test_loader, self.eval_scaler_dict[self.args.dataset_test], self.logger)
        nni.report_final_result({'default': mae.item()})

    
    def eval_trn_eps(self):
        self.model.train()
        total_loss, pred_loss = 0, 0
        nadj = self.A_dict[self.args.dataset_test]
        lpls = self.lpls_dict[self.args.dataset_test]
        for batch_idx, batch in enumerate(self.eval_train_loader):
            self.batch_seen += 1
            if len(batch) == 2:
                batch_mode = 'sample_batch'
                data, target = batch
            elif len(batch) == 3:
                batch_mode = 'meta_stu_task_batch'
                data, target, st_id_list = batch
                st_id_list = list(map(lambda x: torch.tensor(x, dtype=torch.long, device=self.args.device)), st_id_list)  # [longtensor[n_stu_in_sample1,3],longtensor[n_stu_in_sample2,3],...]
            else:
                raise ValueError
            data = data.to(self.args.device)
            target = target.to(self.args.device)
            data = data[..., :self.args.input_base_dim + self.args.input_extra_dim]
            label = target[..., :self.args.input_base_dim + self.args.input_extra_dim]
            if len(batch) == 2:
                out, loss_dict = self.model(data, data, self.args.dataset_test, batch_seen=self.batch_seen, nadj=nadj, lpls=lpls, useGNN=True)
            else:  
                out, loss_dict, param_emb_st_id_new = self.model(data, label, st_id_list, self.args.dataset_test, batch_seen=self.batch_seen, nadj=nadj, lpls=lpls, useGNN=True, scaler_dict=self.scaler_dict)
                if self.args.is_eval_trn_dyn_param:
                    self.optimizer[-1].add_param_group({'params': param_emb_st_id_new}) if param_emb_st_id_new else None
                out = torch.cat([out[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
                label = torch.cat([label[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
            loss_pred, _ = self.loss(out, label[..., :self.args.output_dim], self.eval_scaler_dict[self.args.dataset_test])

            if self.args.mode == 'eval':
                loss = loss_pred + (torch.stack([loss_dict[k] * self.args.loss_weight_dict[k] for k in loss_dict]).sum() if loss_dict else 0)
            else:
                loss = loss_pred
            list(opt.zero_grad() for opt in self.optimizer)
            loss.backward()
            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            list(opt.step() for opt in self.optimizer)
            total_loss += loss.item()
            pred_loss += loss_pred.item()
        train_epoch_loss = total_loss / self.eval_train_per_epoch
        train_pred_loss = pred_loss / self.eval_train_per_epoch

        if self.args.lr_decay:
            list(ls.step() for ls in self.lr_scheduler)
        return train_epoch_loss, train_pred_loss
    


    def eval_val_eps(self):
        self.model.eval()
        total_val_loss = 0
        nadj = self.A_dict[self.args.dataset_test]
        lpls = self.lpls_dict[self.args.dataset_test]
        with torch.no_grad():                
                self.model.reset_proto()
            for batch_idx, batch in enumerate(self.eval_val_loader):
                if len(batch) == 2:
                    batch_mode = 'sample_batch'
                    data, target = batch
                elif len(batch) == 3:
                    batch_mode = 'meta_stu_task_batch'
                    data, target, st_id_list = batch
                    st_id_list = list(map(lambda x: torch.tensor(x, dtype=torch.long, device=self.args.device)), st_id_list)  # [longtensor[n_stu_in_sample1,3],longtensor[n_stu_in_sample2,3],...]
                else:
                    raise ValueError
                data = data.to(self.args.device)
                target = target.to(self.args.device)
                data = data[..., :self.args.input_base_dim + self.args.input_extra_dim]
                label = target[..., :self.args.input_base_dim + self.args.input_extra_dim]
                if len(batch) == 2:
                    out, _ = self.model(data, data, self.args.dataset_test, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True)
                else:
                    out, _, _ = self.model(data, None, st_id_list, self.args.dataset_test, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True)
                    out = torch.cat([out[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
                    label = torch.cat([label[b, :, s[:, -1], :] for b,s in enumerate(st_id_list)], dim=1)
                loss, _ = self.loss(out, label[..., :self.args.output_dim], self.eval_scaler_dict[self.args.dataset_test])
                if not torch.isnan(loss):
                    total_val_loss += loss.item()
        val_epoch_loss = total_val_loss / self.eval_val_per_epoch
        
        return val_epoch_loss

    
    @staticmethod
    def eval_test(model, args, A_dict, lpls_dict, data_loader, scaler, logger, path=None):
        nadj = A_dict[args.dataset_test]
        lpls = lpls_dict[args.dataset_test]
        if path != None:
            check_point = torch.load(path)
            state_dict = check_point['state_dict']
            model.load_state_dict(state_dict)
            model.to(args.device)
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():

            num_per_split = len(data_loader)//8
            acum_point = 2
            mae_sum, rmse_sum, mape_sum = 0,0,0
            mae_list, rmse_list, mape_list = np.zeros(args.pred),np.zeros(args.pred),np.zeros(args.pred)
            sample_sum = 0
            season = 0
            acumulate = 0
            
            batch_ind_start = list(range(0, len(data_loader), num_per_split))
            print(f'each season has {num_per_split} batches, totally {len(data_loader)} batches, season start batch in {batch_ind_start}')
            for batch_idx, batch in enumerate(data_loader):
                if len(batch) == 2:
                    batch_mode = 'sample_batch'
                    data, target = batch
                elif len(batch) == 3:
                    batch_mode = 'meta_stu_task_batch'
                    data, target, st_id_list = batch
                    st_id_list = list(map(lambda x: torch.tensor(x, dtype=torch.long, device=args.device)), st_id_list)  # [longtensor[n_stu_in_sample1,3],longtensor[n_stu_in_sample2,3],...]
                else:
                    raise ValueError
                data = data.to(args.device)
                target = target.to(args.device)
                data = data[..., :args.input_base_dim + args.input_extra_dim]
                if len(batch) == 2:
                    output, _ = model(data, data, args.dataset_test, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True)
                else:
                    output, _ = model(data, None, st_id_list, args.dataset_test, batch_seen=None, nadj=nadj, lpls=lpls, useGNN=True)
                label = target[..., :args.output_dim]
                y_true.append(label)
                y_pred.append(output)

                
                if (batch_idx + 1) in batch_ind_start:
                    if not args.real_value:
                        y_true = scaler.inverse_transform(torch.cat(y_true, dim=0))
                        y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))
                    
                    for t in range(y_true.shape[1]):
                        mae_t, rmse_t, mape_t, _, _ = All_Metrics(y_pred[:, t, ...], y_true[:, t, ...],
                                                            args.mae_thresh, args.mape_thresh)
                        mae_list[t] += mae_t
                        rmse_list[t] += rmse_t
                        mape_list[t] += mape_t
                    y_true, y_pred = [], []

                    acumulate += 1
                    if acumulate % acum_point == 0:
                        acumulate = 0
                        logger.info("Season {:02d}".format(season))
                        season += 1
                        for t in range(args.pred):
                            logger.info("Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                                (t + 1) * args.interval[args.dataset_test], mae_list[t]/acum_point, rmse_list[t]/acum_point, mape_list[t]*100/acum_point))
                        mae = mae_list[t]/acum_point
                        mae_list, rmse_list, mape_list = np.zeros(args.pred),np.zeros(args.pred),np.zeros(args.pred)
            
        return mae

    