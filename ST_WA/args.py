import argparse
import pdb
import numpy as np
import configparser
import torch
from scipy.sparse.linalg import eigs
from lib.predifineGraph import load_pickle, weight_matrix, get_adjacency_matrix
import pandas as pd


def scaled_Laplacian(W):
    assert W.shape[0] == W.shape[1]
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    lambda_max = eigs(L, k=1, which='LR')[0].real
    return (2 * L) / lambda_max - np.identity(W.shape[0])

def parse_args(DATASET, RECEIVED_PARAMS):
    config_file = '../conf/ST-WA/{}.conf'.format(DATASET)
    config = configparser.ConfigParser()
    config.read(config_file)

    def update_config(config: configparser.ConfigParser, update: dict):
        pool = config.sections()
        for k in update:
            for sec in pool:
                if config.has_option(sec, k):
                    config.set(sec, k, str(update[k]))
    update_config(config, RECEIVED_PARAMS)

    parser = argparse.ArgumentParser(prefix_chars='--', description='predictor_based_arguments', add_help=False)
    parser.add_argument('--num_nodes', type=int, default=config['data']['num_nodes'])
    parser.add_argument('--channels', type=int, default=config['model']['channels'])
    parser.add_argument('--dynamic', type=eval, default=config['model']['dynamic'])
    parser.add_argument('--memory_size', type=int, default=config['model']['memory_size'])

    args, _ = parser.parse_known_args()

    args.supports = None
    return args