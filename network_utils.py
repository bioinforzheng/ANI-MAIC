import numpy as np
import scipy.sparse as sp
import logging

logger = logging.getLogger(__name__)

class NetworkManager:
    """
    负责加载 PPI 网络并构建邻接矩阵
    修正版：使用对称归一化 (Symmetric Normalization) 以抑制 Hub 偏好
    """
    def __init__(self, entities, ppi_file_path):
        self.entities = entities
        self.ppi_file_path = ppi_file_path
        self.gene_to_index = {entity.name: i for i, entity in enumerate(entities)}
        self.index_to_gene = {i: name for name, i in self.gene_to_index.items()}
        self.adjacency_matrix = None
        
        self._build_matrix()

    def _build_matrix(self):
        logger.info(f"Loading PPI network from {self.ppi_file_path}...")
        
        edges = []
        weights = []
        
        with open(self.ppi_file_path, 'r') as f:
            next(f) 
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                gene1, gene2, score = parts[0], parts[1], float(parts[2])
                
                if gene1 in self.gene_to_index and gene2 in self.gene_to_index:
                    idx1 = self.gene_to_index[gene1]
                    idx2 = self.gene_to_index[gene2]
                    
                    norm_score = float(score) / 1000.0 # 原始分数归一化到 0-1
                    
                    edges.append((idx1, idx2))
                    weights.append(norm_score)
                    edges.append((idx2, idx1))
                    weights.append(norm_score)

        num_entities = len(self.entities)
        
        # 添加自环
        for i in range(num_entities):
            edges.append((i, i))
            weights.append(1.0)

        if not edges:
            self.adjacency_matrix = sp.eye(num_entities, format='csr')
            return

        rows = [e[0] for e in edges]
        cols = [e[1] for e in edges]
        data = weights
        
        # 初始矩阵 A
        A = sp.csr_matrix((data, (rows, cols)), shape=(num_entities, num_entities))
        
        # --- 核心修正：对称归一化 (Symmetric Normalization) ---
        # 公式: L = D^(-1/2) * A * D^(-1/2)
        # 这种归一化会惩罚高连接度的节点 (Hubs)，防止 RPS/RPL 基因霸榜
        
        logger.info("Applying Symmetric Normalization (Hub Penalty)...")
        
        # 1. 计算度 (Degree)
        degrees = np.array(A.sum(axis=1)).flatten()
        
        # 2. 计算 D^(-1/2)
        # 加上 epsilon 防止除以 0
        d_inv_sqrt = np.power(degrees, -0.5, where=degrees!=0)
        d_inv_sqrt[degrees == 0] = 0.0
        
        D_inv_sqrt = sp.diags(d_inv_sqrt)
        
        # 3. 归一化
        self.adjacency_matrix = D_inv_sqrt @ A @ D_inv_sqrt
        
        logger.info("Symmetric Normalized Matrix built successfully.")

    def propagate(self, current_scores):
        s_vector = np.array(current_scores)
        propagated_scores = self.adjacency_matrix @ s_vector
        return propagated_scores