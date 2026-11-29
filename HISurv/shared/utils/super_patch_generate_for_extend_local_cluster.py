import os

from sklearn.metrics.pairwise import euclidean_distances
import numpy as np
from scipy.spatial.distance import cosine
from sklearn.metrics.pairwise import cosine_similarity
import copy

# 移除未使用的导入：from utils.dbscan import DBSCAN
# 该文件实际使用sklearn的KMeans，不需要自定义DBSCAN
import torch
import torch.nn as nn

from sklearn.cluster import KMeans


def load_aggregator_model(model_path, device='cpu'):
    """
    加载训练好的自监督聚合模型
    
    Args:
        model_path: str, 模型权重文件路径
        device: str, 'cpu' or 'cuda'
    
    Returns:
        model: TransformerAggregator, 已加载权重并设置为eval模式
    """
    import sys
    sys.path.append('.')
    from train_self_supervised_aggregation import TransformerAggregator
    
    model = TransformerAggregator(
        input_dim=1024,
        hidden_dim=512,
        num_heads=8,
        num_layers=4,
        dropout=0.1
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'N/A')
        # 优先使用val_loss，其次train_loss，最后用loss
        loss = checkpoint.get('val_loss', checkpoint.get('train_loss', checkpoint.get('loss', None)))
        if loss is not None:
            print(f"✓ 加载聚合模型 (Epoch {epoch}, Loss {loss:.6f})")
        else:
            print(f"✓ 加载聚合模型 (Epoch {epoch})")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ 加载聚合模型权重")
    
    model.to(device)
    model.eval()
    return model


def aggregate_features_with_model(features, model, device='cpu'):
    """
    使用训练好的模型聚合特征
    
    Args:
        features: np.array, shape [M, 1024], M个patch的特征
        model: TransformerAggregator, 训练好的聚合模型
        device: str, 'cpu' or 'cuda'
    
    Returns:
        aggregated_feature: np.array, shape [1024], 聚合后的特征
    """
    features = np.array(features, dtype=np.float32)
    M = features.shape[0]
    
    # 构造输入: 保证输入为 [1, 64, 1024]
    if M <= 64:
        # Padding到64
        pad_feats = np.zeros((64 - M, 1024), dtype=np.float32)
        feats_padded = np.vstack([features, pad_feats])
        mask = torch.cat([torch.ones(M), torch.zeros(64 - M)])
    else:
        # 随机采样64个
        indices = np.random.choice(M, 64, replace=False)
        feats_padded = features[indices]
        mask = torch.ones(64)
    
    # 转换为tensor
    feat_tensor = torch.from_numpy(feats_padded).unsqueeze(0).float().to(device)  # [1, 64, 1024]
    mask_tensor = mask.unsqueeze(0).float().to(device)  # [1, 64]
    
    # 推理
    with torch.no_grad():
        output = model(feat_tensor, mask_tensor)  # [1, 1024]
    
    return output.squeeze(0).cpu().numpy()  # [1024]

# view每个subbag内的聚类情况

# 通过聚类选择superpatch合并
def find_similarity(tmp_coor, tmp_feature, cluster_num=10):  # 找相邻的余弦相似度高的
    tmp_feature = np.array(tmp_feature)

    # 数据标准化 欧氏距离转余弦相似度量纲
    X = copy.deepcopy(tmp_feature)
    # 归一化向量，先防止范数为 0 造成除以 0，再将任何 NaN/Inf 替换为 0
    length = np.linalg.norm(X, axis=1, keepdims=True)
    length[length == 0] = 1e-6  # 避免除零
    length[np.isnan(length)] = 1e-6  # 避免 NaN 范数
    X = X / length
    # 若仍有 NaN，全部置 0
    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    n = min(cluster_num, int(tmp_feature.shape[0]))
    kmeans = KMeans(n_clusters=n, n_init=10)
    kmeans.fit(X)
    box_class = kmeans.labels_

    box_class = np.array(box_class)
    p = list(np.unique(box_class))
    # print(box_class)

    kk = len(p)
    if -1 in p:
        kk -= 1

    out_coord = []
    for i in range(kk):
        out_coord.append([])
    for i in range(len(tmp_coor)):
        if box_class[i] == -1:
            continue
        out_coord[box_class[i]].append(tmp_coor[i])

    return out_coord, box_class


def superpatch_generation(features, coords, edge_spatial,
                          gridNum=10,  # gridNum是合并框的大小 正方形gridNum*gridNum
                          bag_fname=None,
                          aggst='add',
                          cluster_num=10,
                          aggregator_model=None,  # 新增：聚合模型
                          device='cpu'  # 新增：设备
                          ):

    print(features.shape, coords.shape, edge_spatial.shape)
    
    # 确保coords是整数类型（Level-0像素坐标必须是整数）
    coords = coords.astype(np.int32)
    
    # 原始节点的数量
    n = coords.shape[0]
    print('num of init node', n)
    
    # 检测坐标间距，并归一化为patch索引坐标
    # Level-0像素坐标间距通常是256或512，需要归一化为0,1,2,3...
    coords_sorted_x = np.sort(coords[:, 0])
    coords_diff_x = np.diff(coords_sorted_x)
    coords_diff_x_nonzero = coords_diff_x[coords_diff_x > 0]
    
    if len(coords_diff_x_nonzero) > 0:
        coord_step = int(np.min(coords_diff_x_nonzero))
        print(f'检测到坐标间距: {coord_step} 像素，归一化坐标...')
        coords_normalized = (coords // coord_step).astype(np.int32)
    else:
        print('警告: 无法检测坐标间距，假设已归一化')
        coords_normalized = coords
        coord_step = 1
    
    min_x, max_x = np.min(coords_normalized[:, 0]), np.max(coords_normalized[:, 0])
    min_y, max_y = np.min(coords_normalized[:, 1]), np.max(coords_normalized[:, 1])
    print(f'归一化坐标范围: X=[{min_x}, {max_x}], Y=[{min_y}, {max_y}]')

    coord_idx_dict = {}  ### 归一化坐标到下标的dict
    for i in range(n):
        coord_tuple = tuple(coords_normalized[i])
        if coord_tuple in coord_idx_dict:
            raise SyntaxError(f'重复坐标: {coord_tuple}')
        coord_idx_dict[coord_tuple] = i

    merge_coord = []
    for i in range(min_x, max_x + 1, gridNum):
        for j in range(min_y, max_y + 1, gridNum):
            tmp_coor, tmp_feature = [], []
            for x in range(i, i + gridNum):
                for y in range(j, j + gridNum):
                    try:
                        row_index = coord_idx_dict[(x, y)]
                    except:
                        continue
                    tmp_coor.append((x, y))
                    tmp_feature.append(features[row_index])
            if len(tmp_coor) == 0:
                continue

            ot, _ = find_similarity(copy.deepcopy(tmp_coor), copy.deepcopy(tmp_feature), cluster_num)

            # print('len(tmp_coor)',len(tmp_coor))
            # print('otlen')
            # for idx,x in enumerate(ot):
            #     print(idx,':',len(x),end=' ')
            # print()

            merge_coord += ot

    print('num of super node', len(merge_coord))
    ord2super_dict = {}  # ord node下标到super node下标的对应关系 supernode间建边用
    super_node_feature = []
    super_node_coords = []  # ✅ 新增：存储super-patch的中心坐标
    
    for i in range(len(merge_coord)):
        tmp_merge_coord = merge_coord[i]  # 当前supernode对应的ord node
        tmpp = []
        tmp_coords_list = []  # ✅ 收集当前super-patch的所有patch坐标
        
        for k in tmp_merge_coord:
            idx = coord_idx_dict[k]  # 原始节点的下标
            tmpp.append(features[idx])
            tmp_coords_list.append(coords[idx])  # ✅ 使用原始像素坐标
            ord2super_dict[idx] = i  # supernode下标

        tmpp = np.array(tmpp)
        tmp_coords_array = np.array(tmp_coords_list)  # ✅ [M, 2]

        # 优先使用聚合模型
        if aggregator_model is not None:
            spn_feature = aggregate_features_with_model(tmpp, aggregator_model, device)
        elif aggst=='mean':
            spn_feature = np.mean(tmpp, axis=0)
        elif aggst == 'sum':
            spn_feature = np.sum(tmpp, axis=0)
        else:
            raise NotImplementedError

        # ✅ 计算super-patch的中心坐标（使用原始像素坐标的均值）
        spn_centroid = np.mean(tmp_coords_array, axis=0)  # [2]
        
        super_node_feature.append(spn_feature)
        super_node_coords.append(spn_centroid)  # ✅ 保存中心坐标
    
    super_node_feature = np.array(super_node_feature)  ### 聚合得到的supernode特征
    super_node_coords = np.array(super_node_coords)  # ✅ [N_super, 2]

    print('super node extend ordinary node edge')
    # 去自环
    edge_spatial_size = edge_spatial.shape[1]
    super_node_edge = []  # superpatch之间的空间关系边
    for i in range(edge_spatial_size):
        a, b = edge_spatial[:, i]
        if ord2super_dict[int(a)] != ord2super_dict[int(b)]:
            super_node_edge.append((ord2super_dict[int(a)], ord2super_dict[int(b)]))
        # else:
        #     print('自环不要', ord2super_dict[int(a)], ord2super_dict[int(b)])

    print('before super_node_edge', len(super_node_edge), end=' ')
    super_node_edge = set(super_node_edge)
    print('after super_node_edge', len(super_node_edge))

    super_node_edge = np.array(list(super_node_edge))

    print(super_node_feature.shape, super_node_edge.shape, super_node_coords.shape)

    return super_node_feature, super_node_edge, super_node_coords  # ✅ 返回坐标
