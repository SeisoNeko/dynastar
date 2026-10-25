from itertools import chain
import pdb
import pickle

import pandas as pd
import torch
import numpy as np
import random
import os
from torch.utils.data import Dataset


def time_add(data, week_start, interval=5, weekday_only=False, holiday_list=None, day_start=0, hour_of_day=24, his_len=0):
    if weekday_only:
        week_max = 5
    else:
        week_max = 7
    time_slot = hour_of_day * 60 // interval
    day_data = np.zeros((data.shape[0], data.shape[1]))
    week_data = np.zeros((data.shape[0], data.shape[1]))
    holiday_data = np.zeros((data.shape[0], data.shape[1]))
    day_init = day_start + his_len * (interval // 5)
    week_init = week_start
    holiday_init = 1
    for index in range(data.shape[0]):
        if (index+his_len) % time_slot == 0:
            day_init = day_start
        day_init = day_init + 1 * (interval // 5)
        if (index+his_len) % time_slot == 0 and (index+his_len) !=0:
            week_init = week_init + 1
        if week_init > week_max:
            week_init = 1
        if week_init < 6:
            holiday_init = 1
        else:
            holiday_init = 2
        day_data[index:index + 1, :] = day_init
        week_data[index:index + 1, :] = week_init
        holiday_data[index:index + 1, :] = holiday_init
    if holiday_list is not None:
        for j in holiday_list :
            holiday_data[max((j-1) * time_slot - his_len, 0):min(j * time_slot - his_len, holiday_data.shape[0]), :] = 2
    return day_data, week_data, holiday_data

def data_type_init(DATASET, args):
    if DATASET == 'METR_LA' or DATASET == 'SZ_TAXI' or DATASET == 'PEMS07M':
        data_type = 'speed'
    elif DATASET == 'PEMS08' or DATASET == 'PEMS04' or DATASET == 'PEMS03' or DATASET == 'PEMS07':
        data_type = 'flow'
    elif DATASET == 'NYC_BIKE' or DATASET == 'NYC_TAXI' or DATASET == 'CHI_TAXI' or DATASET == 'CHI_BIKE':
        data_type = 'demand'
    elif DATASET == 'Electricity':
        data_type = 'MTS'
    elif DATASET == 'NYC_CRIME' or DATASET == 'CHI_CRIME':
        data_type = 'crime'
    elif DATASET == 'BEIJING_SUBWAY':
        data_type = 'people flow'
    elif DATASET == 'chengdu_didi' or 'shenzhen_didi':
        data_type = 'index'
    else:
        raise ValueError

    args.data_type = data_type

# load dataset
def load_st_dataset(dataset, args):
    #output B, N, D
    #   1/1/2016 - 12/31/2016 Friday
    if dataset == 'NY':
        data_path = os.path.join("%s/%s/%s/%s.npy" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = np.load(data_path).astype(np.float64)
        data_len = data.shape[0]
        data = data.reshape(data_len, -1)
        print(data.dtype,)
        week_start = 5
        weekday_only = False
        interval = 60
        spatial_size = 0.8
        week_day = 7
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        holiday_list = None
        day_data, week_data, holiday_data = time_add(data, week_start, interval, weekday_only,
                                                     holiday_list=holiday_list)
    
    elif dataset == 'CHI':
        data_path = os.path.join("%s/%s/%s/%s.npy" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = np.load(data_path).astype(np.float64)
        data_len = data.shape[0]
        data = data.reshape(data_len, -1)
        print(data.dtype,)
        week_start = 5
        weekday_only = False
        interval = 60
        spatial_size = 3.3
        week_day = 7
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        holiday_list = None
        day_data, week_data, holiday_data = time_add(data, week_start, interval, weekday_only,
                                                     holiday_list=holiday_list)
        
    elif dataset == 'DC':
        data_path = os.path.join("%s/%s/%s/%s.npy" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = np.load(data_path).astype(np.float64)
        data_len = data.shape[0]
        data = data.reshape(data_len, -1)
        print(data.dtype,)
        week_start = 5
        weekday_only = False
        interval = 120
        spatial_size = 0.8
        week_day = 7
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        holiday_list = None
        day_data, week_data, holiday_data = time_add(data, week_start, interval, weekday_only,
                                                     holiday_list=holiday_list)

    #   1/1/2015 - 1/31/2015 Thursday
    elif dataset == 'SZ':
        data_path = os.path.join("%s/%s/%s/%s.csv" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = pd.read_csv(data_path)
        data = np.array(data)
        week_start = 4
        interval = 15
        spatial_size = None
        week_day = 7
        holiday_list = None
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        day_data, week_data, holiday_data = time_add(data, week_start, interval=interval, weekday_only=False, 
                                                     holiday_list=holiday_list)
        
    #   3/1/2012 - 6/30/2012 Thursday
    elif dataset == 'LA':
        data_path = os.path.join("%s/%s/%s/%s.h5" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = pd.read_hdf(data_path).values
        week_start = 4
        interval = 5
        spatial_size = None
        week_day = 7
        holiday_list = None
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        day_data, week_data, holiday_data = time_add(data, week_start, interval=interval, weekday_only=False, 
                                                     holiday_list=holiday_list)
        
    #   10/1/2021 - 12/31/2021 Friday
    elif dataset == 'TK':
        def get_data(data_path, N_link, subdata_path, feature_list):
            data = pd.read_csv(data_path)[feature_list].values
            data = data.reshape(-1, N_link, data.shape[-1])
            data[data<0] = 0
            data[data>200.0] = 100.0
            sub_idx = np.loadtxt(subdata_path).astype(int)
            data = data[:, sub_idx, :]
            return data
        subroad_path = os.path.join("%s/%s/%s/tokyo_link_idx.csv" % (args.data_dir, args.data_name, dataset))
        data_path = [os.path.join("%s/%s/%s/%s_%s.csv.gz" % (args.data_dir, args.data_name, dataset, args.data_type, month)) for month in ['202110', '202111', '202112']]
        data = [get_data(p, 2841, subroad_path, ['speed']) for p in data_path]
        data = [d[:,:,0] for d in data] # better to only use train_data
        data = np.vstack(data)
        week_start = 5
        interval = 10
        spatial_size = None
        week_day = 7
        holiday_list = None
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        day_data, week_data, holiday_data = time_add(data, week_start, interval=interval, weekday_only=False, 
                                                     holiday_list=holiday_list)

    #   1/1/2019 - 12/31/2019 Tuesday
    elif dataset in ['SD-2019', 'mini-GBA-2019']:
        data_path = os.path.join("%s/%s/%s/%s.h5" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = pd.read_hdf(data_path).fillna(0).values
        week_start = 2
        interval = 5
        spatial_size = None
        week_day = 7
        holiday_list = None
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        day_data, week_data, holiday_data = time_add(data, week_start, interval=interval, weekday_only=False, 
                                                     holiday_list=holiday_list)
    
    #   1/1/2020 - 12/31/2020 Wednesday
    elif dataset in ['SD-2020', 'mini-GBA-2020']:
        data_path = os.path.join("%s/%s/%s/%s.h5" % (args.data_dir, args.data_name, dataset, args.data_type))
        data = pd.read_hdf(data_path).fillna(0).values
        week_start = 3
        interval = 5
        spatial_size = None
        week_day = 7
        holiday_list = None
        args.interval[dataset] = interval
        args.spatial_size[dataset] = spatial_size
        args.week_day = week_day
        day_data, week_data, holiday_data = time_add(data, week_start, interval=interval, weekday_only=False, 
                                                     holiday_list=holiday_list)
    
    else:
        raise ValueError

    args.num_nodes[dataset] = data.shape[1]

    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)
        day_data = np.expand_dims(day_data, axis=-1).astype(int)
        week_data = np.expand_dims(week_data, axis=-1).astype(int)
        # holiday_data = np.expand_dims(holiday_data, axis=-1).astype(int)
        data = np.concatenate([data, day_data, week_data], axis=-1)
    elif len(data.shape) > 2:
        day_data = np.expand_dims(day_data, axis=-1).astype(int)
        week_data = np.expand_dims(week_data, axis=-1).astype(int)
        data = np.concatenate([data, day_data, week_data], axis=-1)
    else:
        raise ValueError

    print('Load %s Dataset shaped: ' % dataset, data.shape, data[..., 0:1].max(), data[..., 0:1].min(),
          data[..., 0:1].mean(), np.median(data[..., 0:1]), data.dtype)
    return data

def split_data_by_ratio(data, val_ratio, test_ratio):
    data_len = data.shape[0]
    test_data = data[-int(data_len*test_ratio):]
    val_data = data[-int(data_len*(test_ratio+val_ratio)):-int(data_len*test_ratio)]
    train_data = data[:-int(data_len*(test_ratio+val_ratio))]
    return train_data, val_data, test_data

def Add_Window_Horizon(data, window=3, horizon=1, single=False, inter_step=1):
    
    length = len(data)
    end_index = length - horizon - window + 1
    X = []      #windows
    Y = []      #horizon
    index = 0
    if single:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window+horizon-1:index+window+horizon])
            index = index + inter_step
    else:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window:index+window+horizon])
            index = index + inter_step
    X = np.array(X)
    Y = np.array(Y)

    return X, Y

class StandardScaler:

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        if type(data) == torch.Tensor and type(self.mean) == np.ndarray:
            self.std = torch.from_numpy(self.std).to(data.device).type(data.dtype)
            self.mean = torch.from_numpy(self.mean).to(data.device).type(data.dtype)
        return (data * self.std) + self.mean

def normalize_dataset(data, data_type, input_base_dim, normalize_type="meanstd"):
    if normalize_type == 'maxmin':
        data_ori = data[:, :, 0:input_base_dim]
        data_day = data[:, :, input_base_dim:input_base_dim+1]
        data_week = data[:, :, input_base_dim+1:input_base_dim+2]

        max_data = data_ori.max()
        min_data = data_ori.min()
        mean_day = data_day.mean()
        std_week = data_week.std()

        std_day = data_day.std()
        mean_week = data_week.mean()
        scaler_data = StandardScaler(min_data, max_data-min_data)
        scaler_day = StandardScaler(mean_day, std_day)
        scaler_week = StandardScaler(mean_week, std_week)
    else:
        data_ori = data[:, :, 0:input_base_dim]
        data_day = data[:, :, input_base_dim:input_base_dim+1]
        data_week = data[:, :, input_base_dim+1:input_base_dim+2]

        mean_data = data_ori.mean()
        std_data = data_ori.std()
        mean_day = data_day.mean()
        std_day = data_day.std()
        mean_week = data_week.mean()
        std_week = data_week.std()

        scaler_data = StandardScaler(mean_data, std_data)
        scaler_day = StandardScaler(mean_day, std_day)
        scaler_week = StandardScaler(mean_week, std_week)
    print('Normalize the dataset by Standard Normalization')
    return scaler_data, scaler_day, scaler_week, None

def normalize_grid_dataset(data, data_type, input_base_dim, normalize_type="meanstd"):
    if normalize_type == 'maxmin':
        data_ori = data[:, :, :, 0:input_base_dim]

        max_data = data_ori.max()
        min_data = data_ori.min()

        scaler_data = StandardScaler(min_data, max_data-min_data)
    else:
        data_ori = data[:, :, :, 0:input_base_dim]

        mean_data = data_ori.mean()
        std_data = data_ori.std()

        scaler_data = StandardScaler(mean_data, std_data)
    print('Normalize the dataset by Standard Normalization')
    return scaler_data


def split_x_y_wdayhour(data, lag, pred_len, start_day, val_num = 60 * 24, test_num = 60 * 24):  # 生成样本，同时生成样本所对应的时间戳（周几、几点），start_day设置为数据集开始的第一天是周几（如2016年1月1日是周五，可设置为4）
    train_x = []
    train_y = []
    train_hour_of_days = []
    train_weekdays = []
    val_x = []
    val_y = []
    val_hour_of_days = []
    val_weekdays = []
    test_x = []
    test_y = []
    test_hour_of_days = []
    test_weekdays = []
    num_samples = int(data.shape[0])
    for i in range(-int(min(lag)), num_samples-pred_len+1):
        x_idx = [int(_ + i) for _ in lag]
        y_idx = [i+j for j in range(pred_len)]
        x_ = data[x_idx, :, :]
        y_ = data[y_idx, :, :]
        if i < num_samples - val_num - test_num:
            train_x.append(x_)
            train_y.append(y_)
            
            train_hour_of_days.append([ii % 24 for ii in range(i - (-int(min(lag))), i+pred_len)])
            train_weekdays.append([(ii // 24 + start_day) % 7 for ii in range(i - (-int(min(lag))), i+pred_len)])
        elif i < num_samples - test_num:
            val_x.append(x_)
            val_y.append(y_)
            
            val_hour_of_days.append([ii % 24 for ii in range(i - (-int(min(lag))), i+pred_len)])
            val_weekdays.append([(ii // 24 + start_day) % 7 for ii in range(i - (-int(min(lag))), i+pred_len)])
        else:
            test_x.append(x_)
            test_y.append(y_)
            
            test_hour_of_days.append([ii % 24 for ii in range(i - (-int(min(lag))), i+pred_len)])
            test_weekdays.append([(ii // 24 + start_day) % 7 for ii in range(i - (-int(min(lag))), i+pred_len)])
    return np.stack(train_x, axis = 0), np.stack(train_y, axis = 0), np.array(train_hour_of_days), np.array(train_weekdays),\
        np.stack(val_x, axis = 0), np.stack(val_y, axis = 0), np.array(val_hour_of_days), np.array(val_weekdays),\
        np.stack(test_x, axis = 0), np.stack(test_y, axis = 0), np.array(test_hour_of_days), np.array(test_weekdays)


def define_dataloder(stage, args):
    x_trn_dict, y_trn_dict = {}, {}
    x_val_dict, y_val_dict = {}, {}
    x_tst_dict, y_tst_dict = {}, {}
    scaler_dict = {}
    args.num_nodes = {}
    args.interval = {}
    args.spatial_size= {}

    datause_keys = args.dataset_use
    datatst_keys = args.dataset_test

    data_inlist = []
    if stage in ['eval', 'ori']:
        data_inlist.append(datatst_keys)
    else:
        data_inlist = datause_keys

    for dataset_name in data_inlist:
        print(data_inlist, dataset_name, args.val_ratio, args.test_ratio)

        data = load_st_dataset(dataset_name, args)
        data_train, data_val, data_test = split_data_by_ratio(data, args.val_ratio, args.test_ratio)
        data_train_norm, _, _ = split_data_by_ratio(data, 0.1, 0.2)
        scaler_data, scaler_day, scaler_week, scaler_holiday = normalize_dataset(data_train_norm, args.data_type, args.input_base_dim)
        
        if (stage in ['eval', 'ori']) and (args.adapt_amount <= 0):
            data_train = None
            x_tra, y_tra = None, None
            print(data_train, scaler_data.mean, scaler_data.std)
        else:
            if stage in ['eval', 'ori']:
                data_train = data_train[-args.adapt_amount * (24*60//args.interval[dataset_name]):]
            print(data_train.shape, scaler_data.mean, scaler_data.std)
            x_tra, y_tra = Add_Window_Horizon(data_train, args.his, args.pred)
            if args.real_value == False:
                x_tra[..., :args.input_base_dim] = scaler_data.transform(x_tra[..., :args.input_base_dim])
                y_tra[..., :args.input_base_dim] = scaler_data.transform(y_tra[..., :args.input_base_dim])
            x_tra, y_tra = torch.FloatTensor(x_tra), torch.FloatTensor(y_tra)
        
        x_val, y_val = Add_Window_Horizon(data_val, args.his, args.pred)
        x_test, y_test = Add_Window_Horizon(data_test, args.his, args.pred)



        if args.real_value == False:
            x_val[..., :args.input_base_dim] = scaler_data.transform(x_val[..., :args.input_base_dim])
            y_val[..., :args.input_base_dim] = scaler_data.transform(y_val[..., :args.input_base_dim])
            x_test[..., :args.input_base_dim] = scaler_data.transform(x_test[..., :args.input_base_dim])
            y_test[..., :args.input_base_dim] = scaler_data.transform(y_test[..., :args.input_base_dim])
        x_val, y_val = torch.FloatTensor(x_val), torch.FloatTensor(y_val)
        x_test, y_test = torch.FloatTensor(x_test), torch.FloatTensor(y_test)

        x_trn_dict[dataset_name], y_trn_dict[dataset_name] = x_tra, y_tra
        x_val_dict[dataset_name], y_val_dict[dataset_name] = x_val, y_val
        x_tst_dict[dataset_name], y_tst_dict[dataset_name] = x_test, y_test
        scaler_dict[dataset_name] = scaler_data

    return x_trn_dict, y_trn_dict, x_val_dict, y_val_dict, x_tst_dict, y_tst_dict, scaler_dict

def create_get_custom_task_batch(args, dataset_list, n_his_interstep, n_day_his=1):
    x_trn_dict, y_trn_dict = {}, {}
    scaler_dict = {}
    for dataset_name in dataset_list:
        data = load_st_dataset(dataset_name, args)
        data_train, data_val, data_test = split_data_by_ratio(data, args.val_ratio, args.test_ratio)
        
        if (dataset_name == args.dataset_test) and args.adapt_amount > 0:
            data_train = data_train[-args.adapt_amount * (24*60//args.interval[dataset_name]):]
        elif (dataset_name == args.dataset_test):
            data_train = None
            x_trn_dict[dataset_name], y_trn_dict[dataset_name] = None, None
            scaler_dict[dataset_name] = None
            continue
        
        scaler_data, scaler_day, scaler_week, scaler_holiday = normalize_dataset(data_train, args.data_type, args.input_base_dim)
        
        x_tra, y_tra = Add_Window_Horizon(data_train, n_day_his*24*60// args.interval[dataset_name], args.pred, inter_step=n_his_interstep*args.his)
        x_tra[..., :args.input_base_dim] = scaler_data.transform(x_tra[..., :args.input_base_dim])
        y_tra[..., :args.input_base_dim] = scaler_data.transform(y_tra[..., :args.input_base_dim])
        x_tra, y_tra = torch.FloatTensor(x_tra), torch.FloatTensor(y_tra)
        
        x_trn_dict[dataset_name], y_trn_dict[dataset_name] = x_tra, y_tra
        scaler_dict[dataset_name] = scaler_data

    def get_custom_task_batch(select_dataset, eval):
        batch_size = args.batch_size
        len_dataset = x_trn_dict[select_dataset].shape[0]

        if eval:
            batch_list_norm_part_x = []
            batch_list_part_x = []
            permutation = np.random.permutation(len_dataset)
            select_rand_perm = permutation[:48]
            for idx in range(0, len(select_rand_perm), batch_size):
                start = idx
                end = min(idx + batch_size, len(select_rand_perm))
                
                part_x = x_trn_dict[select_dataset][select_rand_perm[start:end]].permute(0,2,3,1)
                B, N, C, L = part_x.shape
                P = args.his
                norm_part_x = torch.clone(part_x[:,:,0:2,:])
                part_x = part_x[:,:,0,:].reshape(B*N*int(L//P),P)
                part_x = scaler_dict[select_dataset].inverse_transform(part_x)
                batch_list_norm_part_x.append(norm_part_x)
                batch_list_part_x.append(part_x)
            return batch_list_norm_part_x, batch_list_part_x
        else:
            batch_list_x = []
            batch_list_y = []
            permutation = np.random.permutation(len_dataset)
            for index in range(0, len_dataset, batch_size):
                start = index
                end = min(index + batch_size, len_dataset)
                indices = permutation[start:end]
                x_data = x_trn_dict[select_dataset][indices.copy()]
                y_data = y_trn_dict[select_dataset][indices.copy()]
                batch_list_x.append(x_data)
                batch_list_y.append(y_data)
            train_len = len(batch_list_x)
            return batch_list_x, batch_list_y, select_dataset, train_len
    return get_custom_task_batch

def create_get_pretrain_task_batch(args, x_list, y_list):
    def get_pretrain_task_batch():
        select_dataset = random.choice(args.dataset_use)
        print(args.dataset_use, select_dataset)
        batch_size = args.batch_size
        len_dataset = x_list[select_dataset].shape[0]

        batch_list_x = []
        batch_list_y = []
        permutation = np.random.permutation(len_dataset)
        for index in range(0, len_dataset, batch_size):
            start = index
            end = min(index + batch_size, len_dataset)
            indices = permutation[start:end]
            x_data = x_list[select_dataset][indices.copy()]
            y_data = y_list[select_dataset][indices.copy()]
            batch_list_x.append(x_data)
            batch_list_y.append(y_data)
        train_len = len(batch_list_x)
        return batch_list_x, batch_list_y, select_dataset, train_len
    return get_pretrain_task_batch

def create_get_pretrain_chronological_task_batch(args, x_list, y_list):
    
    select_dataset = random.choice(args.dataset_use)
    print(args.dataset_use, select_dataset)
    len_dataset = x_list[select_dataset].shape[0]
    num_samples = x_list[select_dataset].shape[0]
    steps_per_day = getattr(args, 'steps_per_day', 288)
    task_window_steps = 7 * steps_per_day    
    max_samples_per_window = max(1, task_window_steps)
    
    current_start_idx = 0
    def get_pretrain_chronological_task_batch():
        batch_list_x = []
        batch_list_y = []

        for current_start_idx in range(0, len_dataset, task_window_steps):
            current_end_idx = min(current_start_idx + task_window_steps, num_samples)
            actual_samples = min(args.batch_size, max_samples_per_window, 
                            current_end_idx - current_start_idx)
        
            if actual_samples <= 0:
                continue  
        
            if actual_samples > 1:
                start_indices = np.random.choice(
                    np.arange(current_start_idx, current_end_idx),
                    size=actual_samples,
                    replace=False
                )
            else:
                start_indices = np.arange(
                    current_start_idx,
                    current_start_idx + actual_samples
                )
            
            x_data = x_list[select_dataset][start_indices]
            y_data = y_list[select_dataset][start_indices]
            batch_list_x.append(x_data)
            batch_list_y.append(y_data)
        
        train_len = len(batch_list_x)
        return batch_list_x, batch_list_y, select_dataset, train_len
    
    return get_pretrain_chronological_task_batch



def get_val_tst_dataloader(X, Y, args, shuffle, task_batch_type, dataset=None):
    
    if dataset is None:
        X, Y = X[args.dataset_test], Y[args.dataset_test]
    else:
        X, Y = X[dataset], Y[dataset]
    data = torch.utils.data.TensorDataset(X, Y)
    data_loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=shuffle, drop_last=False)
    return data_loader

