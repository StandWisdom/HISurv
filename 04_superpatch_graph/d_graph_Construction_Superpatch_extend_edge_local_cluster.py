### 合并superch patch建图
### 合并的时候考虑类别节点数量
'''
    局部聚类合并

'''
import os, sys
from os.path import join
import h5py
import math
from math import floor
import pdb
from time import time
from tqdm import tqdm

### Numerical Packages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import percentileofscore

### Graph Network Packages
import nmslib
import networkx as nx

### PyTorch / PyG
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.utils import convert

from torch_geometric.data import Data as geomData
from itertools import chain

from multiprocessing import Pool
import argparse
from argparse import Namespace
from patch_runtime import ordered_yaml
import yaml
import pickle
from utils.super_patch_generate_for_extend_local_cluster import (
    superpatch_generation, 
    load_aggregator_model
)


class Hnsw:
    def __init__(self, space='cosinesimil', index_params=None,
                 query_params=None, print_progress=False):
        self.space = space
        self.index_params = index_params
        self.query_params = query_params
        self.print_progress = print_progress

    def fit(self, X):
        index_params = self.index_params
        if index_params is None:
            index_params = {'M': 16, 'post': 0, 'efConstruction': 400}

        query_params = self.query_params
        if query_params is None:
            query_params = {'ef': 90}

        # this is the actual nmslib part, hopefully the syntax should
        # be pretty readable, the documentation also has a more verbiage
        # introduction: https://nmslib.github.io/nmslib/quickstart.html
        index = nmslib.init(space=self.space, method='hnsw')
        index.addDataPointBatch(X)
        index.createIndex(index_params, print_progress=self.print_progress)

        # index.setQueryTimeParams(query_params)

        self.index_ = index
        self.index_params_ = index_params
        self.query_params_ = query_params
        return self

    def query(self, vector, topn, idx):
        # the knnQuery returns indices and corresponding distance
        # we will throw the distance away for now
        indices, dist = self.index_.knnQuery(vector, k=topn)

        if indices[0] == idx:
            indices = indices[1:]
            dist = dist[1:]

        indices = indices[:topn - 1]
        dist = dist[:topn - 1]
        return indices, dist


def pt2graph(feature_path, node_type_path, bag_fname, patch_mag, radius=4, 
             aggregator_model=None, device='cpu'):
    feature_dict_pth = f"{feature_path}/{bag_fname}/{str(patch_mag)}x.pkl"
    # node_type_dict_pth = f"{node_type_path}/{bag_fname}/{str(patch_mag)}x.pkl"

    with open(feature_dict_pth, 'rb') as f:
        feature_dict = pickle.load(f)
    
    # 兼容不同的坐标key名称：新版用'coords'，旧版用'address'
    if 'coords' in feature_dict:
        coords = np.array(feature_dict['coords'])
    elif 'address' in feature_dict:
        coords = np.array(feature_dict['address'])
    else:
        raise KeyError(f"特征文件中没有找到'coords'或'address'键！可用键: {list(feature_dict.keys())}")
    
    features = np.array(feature_dict['features'])

    assert coords.shape[0] == features.shape[0]
    num_patches = coords.shape[0]
    print('num_patches before', num_patches)

    # 普通node坐标欧式距离
    model = Hnsw(space='l2')
    model.fit(coords)
    a = np.repeat(range(num_patches), radius)
    b = []
    for v_idx in range(num_patches):
        pt, _ = model.query(coords[v_idx], topn=radius + 1, idx=v_idx)
        b.extend(pt)
    b = np.array(b)
    edge_spatial = np.stack([a, b])

    super_node_feature, super_node_edge, super_node_coords = superpatch_generation(
        features, coords, edge_spatial, args.gridNum,
        aggst=args.aggregation_strategy,
        cluster_num=args.cluster_num,
        aggregator_model=aggregator_model,
        device=device
    )
    super_node_edge = torch.Tensor(super_node_edge).type(torch.LongTensor).permute(1, 0)

    G = geomData(x=torch.Tensor(super_node_feature),
                 edge_index=super_node_edge,
                 centroid=torch.Tensor(super_node_coords),  # ✅ 保存中心坐标
                 )
    return G


def run(inn):
    feature_path, node_type_path, bag_fname, patch_mag, save_path, radius, aggregator_model, device = inn
    print('%s - Creating Graph' % (bag_fname), flush=True)

    current_save_pth = f"{save_path}/{bag_fname}.pt"
    print('current_save_pth', current_save_pth, os.path.exists(current_save_pth))
    if os.path.exists(current_save_pth):
        try:
            tt = torch.load(current_save_pth)
            print(f"{bag_fname} existed: {tt}")
            print(f'skipped {bag_fname}', flush=True)
            # ✅ 返回已存在图的节点数
            return {'wsi': bag_fname, 'num_nodes': tt.x.shape[0], 'num_edges': tt.edge_index.shape[1], 'status': 'existed'}
        except:
            print(f'bad file {current_save_pth}', flush=True)
            os.remove(current_save_pth)
    try:
        print(f"Constructing: {bag_fname}", flush=True)
        G = pt2graph(feature_path, node_type_path, bag_fname, patch_mag, radius=radius,
                     aggregator_model=aggregator_model, device=device)
        if G != None:
            print("save to:", current_save_pth, flush=True)
            torch.save(G, current_save_pth)
            # ✅ 返回新构建图的节点数
            return {'wsi': bag_fname, 'num_nodes': G.x.shape[0], 'num_edges': G.edge_index.shape[1], 'status': 'created'}
        else:
            return {'wsi': bag_fname, 'num_nodes': 0, 'num_edges': 0, 'status': 'failed'}
    except Exception as e:
        print(bag_fname, 'Broken', flush=True)
        print(e)
        return {'wsi': bag_fname, 'num_nodes': 0, 'num_edges': 0, 'status': 'error', 'error': str(e)}

    # print(f"Constructing: {bag_fname}", flush=True)
    # G = pt2graph(feature_path, node_type_path, bag_fname, patch_mag, radius=radius)
    # if G != None:
    #     print("save to:", current_save_pth, flush=True)
    #     torch.save(G, current_save_pth)


def createDir_h5toPyG_poollist(feature_path, node_type_path, save_path, patch_mag, radius, tar_wsi_list,
                               aggregator_model, device):
    inn_lst = []
    print('feature_path',feature_path)

    wsi_list = os.listdir(feature_path)
    wsi_list.sort()
    print('len(wsi_list)', len(wsi_list))

    for x in wsi_list:
        # if x not in tar_wsi_list:
        #     continue
        inn_lst.append([feature_path, node_type_path, x, patch_mag, save_path, radius, aggregator_model, device])

    return inn_lst


global args
parser = argparse.ArgumentParser(description='Feature Extraction')
parser.add_argument('--yml_opt_path', type=str, default='PAAD_20x_plip_adapter_radius4_grid5_cn3_mean')
args = parser.parse_args()

if __name__ == "__main__":

    if not os.path.isfile(args.yml_opt_path) and '/configs/' not in args.yml_opt_path:
        args.yml_opt_path = f"./configs/c_graph_construction_superpatch_extend_edge_cluster/{args.yml_opt_path}"
    if '.yml' not in args.yml_opt_path:
        args.yml_opt_path = f"{args.yml_opt_path}.yml"

    with open(args.yml_opt_path, mode='r') as f:
        loader, _ = ordered_yaml()
        config = yaml.load(f, loader)
        print(f"Loaded configs from {args.yml_opt_path}")

    args = Namespace(**config)

    if not isinstance(args.datasets, list):
        args.datasets = [args.datasets]

    tar_wsi_list = []
    
    # ========================================================================
    # 加载聚合模型（如果启用）
    # ========================================================================
    aggregator_model = None
    device = 'cpu'
    
    if hasattr(args, 'use_aggregator') and args.use_aggregator:
        if not hasattr(args, 'aggregator_model_path'):
            raise ValueError("use_aggregator=True 但未指定 aggregator_model_path!")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n{'='*80}")
        print(f"加载自监督聚合模型")
        print(f"{'='*80}")
        print(f"模型路径: {args.aggregator_model_path}")
        print(f"设备: {device}")
        
        aggregator_model = load_aggregator_model(args.aggregator_model_path, device)
        print(f"✓ 聚合模型加载完成")
        print(f"{'='*80}\n")
    else:
        print(f"\n⚠️ 未启用聚合模型，将使用传统聚合策略: {args.aggregation_strategy}\n")

    args.save_path += '/graph_files_superpatch_extend_edge_local_cluster/'

    args.save_path += '/graph'
    if len(args.datasets) > 1:
        args.save_path += '_union'
    for x in args.datasets:
        args.save_path += f'_{x}'

    args.save_path = f"{args.save_path}_{args.feature_model}_" \
                     f"{args.feature_dim}_{str(args.patch_mag)}x_radius{args.radius}_" \
                     f"gridnum{args.gridNum}_clnm{args.cluster_num}_{args.aggregation_strategy}"
    print('args.save_path', args.save_path)
    os.makedirs(args.save_path, exist_ok=True)

    for dataset_name in args.datasets:
        feature_path = f"{args.feature_path}/feature_{dataset_name}_{args.tile_size}_{args.feature_model}_dim_{args.feature_dim}"
        # node_type_path = f"{args.node_type_path}/patch_type_{dataset_name}_{args.tile_size}_{args.patch_type_model}"
        node_type_path = None
        save_path = args.save_path

        print('feature_path', feature_path)
        print('node_type_path', node_type_path)
        print('save_path', save_path)

        lst = createDir_h5toPyG_poollist(feature_path, node_type_path, save_path, args.patch_mag, args.radius,
                                         tar_wsi_list, aggregator_model, device)

        print('len(lst)', len(lst))

        # ✅ 收集统计信息
        results = []
        for x in lst:
            result = run(x)
            if result is not None:
                results.append(result)
            print()

        # print('args.workers', args.workers)
        # pool = Pool(args.workers)
        # ans = pool.map(run, lst)
        # pool.close()
        # pool.join()

    # ========================================================================
    # ✅ 输出统计信息
    # ========================================================================
    print('\n' + '='*80)
    print('图构建统计信息')
    print('='*80)
    print(f'配置参数:')
    print(f'  cluster_num (K值): {args.cluster_num}')
    print(f'  gridNum: {args.gridNum}')
    print(f'  radius: {args.radius}')
    print(f'  aggregation_strategy: {args.aggregation_strategy}')
    print('='*80)
    
    if results:
        # 过滤出成功的结果
        successful_results = [r for r in results if r['status'] in ['existed', 'created'] and r['num_nodes'] > 0]
        
        if successful_results:
            node_counts = [r['num_nodes'] for r in successful_results]
            edge_counts = [r['num_edges'] for r in successful_results]
            
            print(f'\n成功构建/加载的图数量: {len(successful_results)} / {len(results)}')
            print(f'\n节点数统计:')
            print(f'  平均节点数: {np.mean(node_counts):.1f} ± {np.std(node_counts):.1f}')
            print(f'  最小节点数: {np.min(node_counts)}')
            print(f'  最大节点数: {np.max(node_counts)}')
            print(f'  中位数: {np.median(node_counts):.1f}')
            
            print(f'\n边数统计:')
            print(f'  平均边数: {np.mean(edge_counts):.1f} ± {np.std(edge_counts):.1f}')
            print(f'  最小边数: {np.min(edge_counts)}')
            print(f'  最大边数: {np.max(edge_counts)}')
            
            # 保存统计信息到文件
            stats_file = os.path.join(args.save_path, 'graph_statistics.txt')
            with open(stats_file, 'w') as f:
                f.write('='*80 + '\n')
                f.write('图构建统计信息\n')
                f.write('='*80 + '\n')
                f.write(f'配置参数:\n')
                f.write(f'  cluster_num (K值): {args.cluster_num}\n')
                f.write(f'  gridNum: {args.gridNum}\n')
                f.write(f'  radius: {args.radius}\n')
                f.write(f'  aggregation_strategy: {args.aggregation_strategy}\n')
                f.write('='*80 + '\n\n')
                
                f.write(f'成功构建/加载的图数量: {len(successful_results)} / {len(results)}\n\n')
                
                f.write(f'节点数统计:\n')
                f.write(f'  平均节点数: {np.mean(node_counts):.1f} ± {np.std(node_counts):.1f}\n')
                f.write(f'  最小节点数: {np.min(node_counts)}\n')
                f.write(f'  最大节点数: {np.max(node_counts)}\n')
                f.write(f'  中位数: {np.median(node_counts):.1f}\n\n')
                
                f.write(f'边数统计:\n')
                f.write(f'  平均边数: {np.mean(edge_counts):.1f} ± {np.std(edge_counts):.1f}\n')
                f.write(f'  最小边数: {np.min(edge_counts)}\n')
                f.write(f'  最大边数: {np.max(edge_counts)}\n\n')
                
                f.write('='*80 + '\n')
                f.write('每个WSI的详细信息:\n')
                f.write('='*80 + '\n')
                for r in successful_results:
                    f.write(f"{r['wsi']}: {r['num_nodes']} 节点, {r['num_edges']} 边 ({r['status']})\n")
            
            print(f'\n✓ 统计信息已保存到: {stats_file}')
        else:
            print('\n⚠️  没有成功构建的图')
    else:
        print('\n⚠️  没有收集到任何结果')
    
    print('='*80)
    print('Done')
