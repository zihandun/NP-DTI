import os
import sys
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.datasets import make_moons, make_circles
import random
import esm
from collections import OrderedDict
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, MACCSkeys
from rdkit import RDLogger
from rdkit import DataStructs
RDLogger.DisableLog('rdApp.*')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ESM_LAYERS = {'esm2_t6_8M_UR50D': 6, 'esm2_t12_35M_UR50D': 12, 'esm2_t30_150M_UR50D': 30, 'esm2_t33_650M_UR50D': 33, 'esm2_t36_3B_UR50D': 36}
ESM_DIMS = {'esm2_t6_8M_UR50D': 320, 'esm2_t12_35M_UR50D': 480, 'esm2_t30_150M_UR50D': 640, 'esm2_t33_650M_UR50D': 1280, 'esm2_t36_3B_UR50D': 2560}

def get_esm_model(model_name='esm2_t33_650M_UR50D'):
    print(f'loading ESM2 model: {model_name}')
    if model_name == 'esm2_t33_650M_UR50D':
        (model, alphabet) = esm.pretrained.esm2_t33_650M_UR50D()
    elif model_name == 'esm2_t36_3B_UR50D':
        (model, alphabet) = esm.pretrained.esm2_t36_3B_UR50D()
    elif model_name == 'esm2_t30_150M_UR50D':
        (model, alphabet) = esm.pretrained.esm2_t30_150M_UR50D()
    elif model_name == 'esm2_t12_35M_UR50D':
        (model, alphabet) = esm.pretrained.esm2_t12_35M_UR50D()
    elif model_name == 'esm2_t6_8M_UR50D':
        (model, alphabet) = esm.pretrained.esm2_t6_8M_UR50D()
    else:
        raise ValueError(f'不支持的ESM2模型: {model_name}')
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    model_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(model_device)
    print(f'ESM2 model {model_name} loaded to {model_device}')
    return (model, batch_converter, model_device)

class SyntheticDataset(Dataset):

    def __init__(self, n_samples=1000, noise=0.1, dataset_type='moons'):
        if dataset_type == 'moons':
            (X, y) = make_moons(n_samples=n_samples, noise=noise, random_state=42)
        elif dataset_type == 'circles':
            (X, y) = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
        else:
            raise ValueError("dataset_type must be 'moons' or 'circles'")
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (self.X[idx], self.y[idx])

class NaFMFeatureExtractor:
    ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]
    CHIRALITY_LIST = [Chem.rdchem.ChiralType.CHI_UNSPECIFIED, Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.rdchem.ChiralType.CHI_OTHER]
    FORMAL_CHARGE = [-1, -2, 1, 2, 0]
    BOND_LIST = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
    BONDDIR_LIST = [Chem.rdchem.BondDir.NONE, Chem.rdchem.BondDir.ENDUPRIGHT, Chem.rdchem.BondDir.ENDDOWNRIGHT]

    def __init__(self, repo_path, checkpoint_path, output_dim=1024, batch_size=128, device=None):
        self.repo_path = os.path.abspath(repo_path)
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = None
        self.global_mean_pool = None
        self.Data = None
        self.PyGDataLoader = None

    def _load_model(self):
        if self.model is not None:
            return
        if not os.path.isdir(self.repo_path):
            raise FileNotFoundError(f'NaFM repo not found: {self.repo_path}')
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f'NaFM checkpoint not found: {self.checkpoint_path}. Download NaFM.ckpt and pass --nafm_ckpt to predict1.py.')
        if self.repo_path not in sys.path:
            sys.path.insert(0, self.repo_path)
        from torch_geometric.data import Data
        from torch_geometric.loader import DataLoader as PyGDataLoader
        from torch_geometric.nn.pool import global_mean_pool
        from gnn.models.model import load_pretrained_model
        print(f'loading NaFM checkpoint: {self.checkpoint_path}')
        pretrained = load_pretrained_model(self.checkpoint_path, device=self.device)
        self.model = pretrained.pretrain_gnn.to(self.device)
        self.model.eval()
        self.global_mean_pool = global_mean_pool
        self.Data = Data
        self.PyGDataLoader = PyGDataLoader
        print(f'NaFM molecular encoder loaded to {self.device}')

    def _mol_to_graph(self, smiles):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        atom_feats = []
        for atom in mol.GetAtoms():
            atom_feats.append([self.ATOM_LIST.index(atom.GetAtomicNum()) if atom.GetAtomicNum() in self.ATOM_LIST else len(self.ATOM_LIST), self.CHIRALITY_LIST.index(atom.GetChiralTag()) if atom.GetChiralTag() in self.CHIRALITY_LIST else len(self.CHIRALITY_LIST), self.FORMAL_CHARGE.index(atom.GetFormalCharge()) if atom.GetFormalCharge() in self.FORMAL_CHARGE else len(self.FORMAL_CHARGE)])
        x = torch.tensor(atom_feats, dtype=torch.long)
        edge_info = []
        for bond in mol.GetBonds():
            (start, end) = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            edge_feat = [self.BOND_LIST.index(bond.GetBondType()) if bond.GetBondType() in self.BOND_LIST else len(self.BOND_LIST), self.BONDDIR_LIST.index(bond.GetBondDir()) if bond.GetBondDir() in self.BONDDIR_LIST else len(self.BONDDIR_LIST)]
            edge_info.append((start, end, edge_feat))
            edge_info.append((end, start, edge_feat))
        if edge_info:
            edge_index = torch.tensor([(e[0], e[1]) for e in edge_info], dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor([e[2] for e in edge_info], dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.long)
        return self.Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=x.size(0))

    def encode(self, smiles_list, cache_dir=None, return_contrast=False, contrast_cache_dir=None, return_nodes=False, node_cache_dir=None, max_nodes=128):
        self._load_model()
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        if return_contrast and contrast_cache_dir:
            os.makedirs(contrast_cache_dir, exist_ok=True)
        if return_nodes and node_cache_dir:
            os.makedirs(node_cache_dir, exist_ok=True)
        features = np.zeros((len(smiles_list), self.output_dim), dtype=np.float32)
        contrast_features = None
        if return_contrast:
            contrast_features = np.zeros((len(smiles_list), 256), dtype=np.float32)
        node_features = None
        node_masks = None
        if return_nodes:
            node_features = np.zeros((len(smiles_list), max_nodes, self.output_dim), dtype=np.float16)
            node_masks = np.zeros((len(smiles_list), max_nodes), dtype=bool)
        pending_graphs = []
        pending_indices = []
        valid_count = 0
        invalid_count = 0
        for (i, smiles) in enumerate(tqdm(smiles_list, desc='preparing NaFM molecular graphs')):
            smiles_text = str(smiles)
            cache_file = None
            contrast_cache_file = None
            node_cache_file = None
            if cache_dir:
                smiles_hash = hashlib.sha1(smiles_text.encode('utf-8')).hexdigest()
                cache_file = os.path.join(cache_dir, f'mol_{smiles_hash}.npy')
                if return_contrast and contrast_cache_dir:
                    contrast_cache_file = os.path.join(contrast_cache_dir, f'mol_{smiles_hash}.npy')
                if return_nodes and node_cache_dir:
                    node_cache_file = os.path.join(node_cache_dir, f'mol_{smiles_hash}.pt')
                if os.path.exists(cache_file):
                    try:
                        cached = np.load(cache_file)
                        cached_contrast = None
                        cached_nodes = None
                        if return_contrast and contrast_cache_file and os.path.exists(contrast_cache_file):
                            cached_contrast = np.load(contrast_cache_file)
                        if return_nodes and node_cache_file and os.path.exists(node_cache_file):
                            cached_nodes = torch.load(node_cache_file, map_location='cpu', weights_only=False)
                        has_contrast = not return_contrast or cached_contrast is not None
                        has_nodes = not return_nodes or cached_nodes is not None
                        if has_contrast and has_nodes:
                            features[i] = self._fit_dim(cached)
                            if return_contrast:
                                contrast_features[i] = self._fit_contrast_dim(cached_contrast)
                            if return_nodes:
                                (fitted_nodes, fitted_mask) = self._fit_node_dim(cached_nodes['node_features'], max_nodes)
                                cached_mask = cached_nodes.get('node_mask')
                                if cached_mask is not None:
                                    if torch.is_tensor(cached_mask):
                                        cached_mask = cached_mask.detach().cpu().numpy()
                                    cached_mask = np.asarray(cached_mask, dtype=bool).reshape(-1)
                                    fitted_mask = np.zeros(max_nodes, dtype=bool)
                                    keep_mask = min(max_nodes, cached_mask.shape[0])
                                    fitted_mask[:keep_mask] = cached_mask[:keep_mask]
                                node_features[i] = fitted_nodes
                                node_masks[i] = fitted_mask
                            valid_count += 1
                            continue
                    except Exception as e:
                        print(f'error loading NaFM cache {cache_file}: {e}')
            graph = self._mol_to_graph(smiles_text)
            if graph is None:
                invalid_count += 1
                continue
            graph.cache_file = cache_file
            graph.contrast_cache_file = contrast_cache_file
            graph.node_cache_file = node_cache_file
            pending_graphs.append(graph)
            pending_indices.append(i)
            valid_count += 1
        if pending_graphs:
            loader = self.PyGDataLoader(pending_graphs, batch_size=self.batch_size, shuffle=False)
            cursor = 0
            with torch.no_grad():
                for batch in tqdm(loader, desc='extracting NaFM molecular features'):
                    batch = batch.to(self.device)
                    node_repr = self.model.representation_model(batch)
                    graph_repr = self.global_mean_pool(node_repr, batch.batch).detach().cpu().numpy()
                    contrast_repr = None
                    if return_contrast:
                        contrast_repr = self.model.contrast(self.global_mean_pool(node_repr, batch.batch)).detach().cpu().numpy()
                    for (row_idx, row) in enumerate(graph_repr):
                        idx = pending_indices[cursor]
                        fitted = self._fit_dim(row)
                        features[idx] = fitted
                        fitted_contrast = None
                        if return_contrast:
                            fitted_contrast = self._fit_contrast_dim(contrast_repr[row_idx])
                            contrast_features[idx] = fitted_contrast
                        fitted_nodes = None
                        fitted_mask = None
                        if return_nodes:
                            per_graph_nodes = node_repr[batch.batch == row_idx].detach().cpu().numpy()
                            (fitted_nodes, fitted_mask) = self._fit_node_dim(per_graph_nodes, max_nodes)
                            node_features[idx] = fitted_nodes
                            node_masks[idx] = fitted_mask
                        cache_file = getattr(pending_graphs[cursor], 'cache_file', None)
                        if cache_file:
                            try:
                                np.save(cache_file, fitted)
                            except Exception as e:
                                print(f'error saving NaFM cache {cache_file}: {e}')
                        contrast_cache_file = getattr(pending_graphs[cursor], 'contrast_cache_file', None)
                        if return_contrast and contrast_cache_file:
                            try:
                                np.save(contrast_cache_file, fitted_contrast)
                            except Exception as e:
                                print(f'error saving NaFM contrast cache {contrast_cache_file}: {e}')
                        node_cache_file = getattr(pending_graphs[cursor], 'node_cache_file', None)
                        if return_nodes and node_cache_file:
                            try:
                                torch.save({'node_features': torch.from_numpy(fitted_nodes), 'node_mask': torch.from_numpy(fitted_mask)}, node_cache_file)
                            except Exception as e:
                                print(f'error saving NaFM node cache {node_cache_file}: {e}')
                        cursor += 1
        print(f'NaFM molecules processed: {valid_count} valid molecules, {invalid_count} invalid molecules')
        if return_contrast:
            contrast_features = self._l2_normalize(contrast_features)
            if return_nodes:
                return (features, contrast_features, node_features, node_masks)
            return (features, contrast_features)
        if return_nodes:
            return (features, node_features, node_masks)
        return features

    def _fit_dim(self, feature):
        feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        if feature.shape[0] > self.output_dim:
            return feature[:self.output_dim]
        if feature.shape[0] < self.output_dim:
            out = np.zeros(self.output_dim, dtype=np.float32)
            out[:feature.shape[0]] = feature
            return out
        return feature

    def _fit_contrast_dim(self, feature):
        feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        if feature.shape[0] > 256:
            return feature[:256]
        if feature.shape[0] < 256:
            out = np.zeros(256, dtype=np.float32)
            out[:feature.shape[0]] = feature
            return out
        return feature

    def _fit_node_dim(self, nodes, max_nodes):
        if torch.is_tensor(nodes):
            nodes = nodes.detach().cpu().numpy()
        nodes = np.asarray(nodes, dtype=np.float32)
        if nodes.ndim == 1:
            nodes = nodes.reshape(1, -1)
        fitted = np.zeros((max_nodes, self.output_dim), dtype=np.float16)
        mask = np.zeros(max_nodes, dtype=bool)
        if nodes.size == 0:
            return (fitted, mask)
        keep = min(max_nodes, nodes.shape[0])
        width = min(self.output_dim, nodes.shape[1])
        fitted[:keep, :width] = nodes[:keep, :width].astype(np.float16)
        mask[:keep] = True
        return (fitted, mask)

    def _l2_normalize(self, features):
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-08, norms)
        return features / norms

class DrugTargetDataset(Dataset):

    def __init__(self, data_dir, split='train', feature_dim=1024, esm_model='esm2_t33_650M_UR50D', use_esm=True, drug_encoder='nafm', nafm_repo='external/NaFM-Official', nafm_ckpt='external/NaFM-Official/NaFM.ckpt', nafm_batch_size=128, nafm_device=None, nafm_cache_dir=None, use_nafm_attention_pooling=False, nafm_max_nodes=64):
        self.data_dir = data_dir
        self.split = split
        self.feature_dim = feature_dim
        self.esm_model = esm_model
        self.use_esm = use_esm
        self.drug_encoder = drug_encoder
        self.nafm_repo = nafm_repo
        self.nafm_ckpt = nafm_ckpt
        self.nafm_batch_size = nafm_batch_size
        self.nafm_device = nafm_device
        self.nafm_cache_dir = nafm_cache_dir
        self.use_nafm_attention_pooling = use_nafm_attention_pooling
        self.nafm_max_nodes = nafm_max_nodes
        split_dir = os.path.join(data_dir, split).replace('\\', '/')
        self.samples_path = os.path.join(split_dir, 'samples.csv').replace('\\', '/')
        self.smiles_path = os.path.join(split_dir, 'smiles.csv').replace('\\', '/')
        self.sequence_path = os.path.join(split_dir, 'sequence.csv').replace('\\', '/')
        print(f'load dataset - directory: {split_dir}')
        print(f'samples file: {self.samples_path}')
        print(f'SMILES file: {self.smiles_path}')
        print(f'sequence file: {self.sequence_path}')
        for path in [self.samples_path, self.smiles_path, self.sequence_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f'file not found: {path}')
        try:
            self.samples_df = pd.read_csv(self.samples_path)
            print(f'samples data shape: {self.samples_df.shape}')
            print(f'samples data columns: {self.samples_df.columns.tolist()}')
            print(f'samples data first 5 rows:\n{self.samples_df.head()}')
        except Exception as e:
            print(f'error loading samples data: {e}')
            raise
        try:
            try:
                self.smiles_df = pd.read_csv(self.smiles_path)
                if len(self.smiles_df.columns) == 1 and self.smiles_df.columns[0] in [0, '0', 'Unnamed: 0']:
                    self.smiles_df = pd.read_csv(self.smiles_path, header=None)
            except:
                self.smiles_df = pd.read_csv(self.smiles_path, header=None)
            print(f'SMILES data shape: {self.smiles_df.shape}')
            print(f'SMILES data columns: {self.smiles_df.columns.tolist()}')
            print(f'SMILES data first 5 rows:\n{self.smiles_df.head()}')
        except Exception as e:
            print(f'error loading SMILES data: {e}')
            raise
        try:
            try:
                self.sequence_df = pd.read_csv(self.sequence_path)
                if len(self.sequence_df.columns) == 1 and self.sequence_df.columns[0] in [0, '0', 'Unnamed: 0']:
                    self.sequence_df = pd.read_csv(self.sequence_path, header=None)
            except:
                self.sequence_df = pd.read_csv(self.sequence_path, header=None)
            print(f'sequence data shape: {self.sequence_df.shape}')
            print(f'sequence data columns: {self.sequence_df.columns.tolist()}')
            print(f'sequence data first 5 rows:\n{self.sequence_df.head()}')
        except Exception as e:
            print(f'error loading sequence data: {e}')
            raise
        try:
            self.interactions = self.samples_df['interactions'].values.astype(np.int64)
            print(f'interaction label statistics: positive samples={np.sum(self.interactions)}, negative samples={len(self.interactions) - np.sum(self.interactions)}')
        except Exception as e:
            print(f'error extracting interaction labels: {e}')
            raise
        self.processed_cache_path = self._get_processed_cache_path()
        if not self._load_processed_cache():
            self._create_features()
            self._save_processed_cache()
        print(f'loaded {split} dataset: {len(self.interactions)} samples, feature dimension: {self.features.shape[1]}')
        print(f'feature statistics: mean={torch.mean(self.features).item():.4f}, std={torch.std(self.features).item():.4f}')
        print(f'label distribution: {torch.bincount(self.labels).tolist()}')

    def _get_processed_cache_path(self):
        ckpt_name = os.path.basename(str(self.nafm_ckpt)) if self.nafm_ckpt else 'none'
        ckpt_tag = os.path.splitext(ckpt_name)[0]
        esm_tag = self.esm_model if self.use_esm else 'simple_protein'
        cache_name = f'{self.split}_{self.drug_encoder}_{ckpt_tag}_{esm_tag}_dim{self.feature_dim}'
        if self.use_nafm_attention_pooling and self.drug_encoder == 'nafm':
            cache_name += f'_nodeattn{self.nafm_max_nodes}'
        cache_name += '_processed.pt'
        return os.path.join(self.data_dir, 'processed_cache', cache_name)

    def _load_processed_cache(self):
        if not os.path.exists(self.processed_cache_path):
            return False
        try:
            cache = torch.load(self.processed_cache_path, map_location='cpu', weights_only=False)
            expected_version = 2 if self.use_nafm_attention_pooling and self.drug_encoder == 'nafm' else 1
            if cache.get('version') != expected_version:
                return False
            if cache.get('num_samples') != len(self.interactions):
                return False
            self.features = cache['features'].float()
            self.labels = cache['labels'].long()
            self.drug_features = cache['drug_features'].numpy()
            self.target_features = cache['target_features'].numpy()
            self.drug_contrast_features = cache['drug_contrast_features'].numpy() if cache.get('drug_contrast_features') is not None else None
            self.smiles_indices = cache['smiles_indices'].long()
            self.sequence_indices = cache['sequence_indices'].long()
            self.unique_drug_features = cache['unique_drug_features'].float()
            self.unique_target_features = cache['unique_target_features'].float()
            self.unique_drug_seen = cache['unique_drug_seen'].bool()
            self.unique_target_seen = cache['unique_target_seen'].bool()
            self.unique_drug_contrast_features = cache['unique_drug_contrast_features'].float() if cache.get('unique_drug_contrast_features') is not None else None
            self.unique_drug_node_features = cache['unique_drug_node_features'].half() if cache.get('unique_drug_node_features') is not None else None
            self.unique_drug_node_masks = cache['unique_drug_node_masks'].bool() if cache.get('unique_drug_node_masks') is not None else None
            print(f'loaded processed feature cache: {self.processed_cache_path}')
            return True
        except Exception as e:
            print(f'warning: failed to load processed feature cache {self.processed_cache_path}: {e}')
            return False

    def _save_processed_cache(self):
        try:
            os.makedirs(os.path.dirname(self.processed_cache_path), exist_ok=True)
            torch.save({'version': 2 if self.use_nafm_attention_pooling and self.drug_encoder == 'nafm' else 1, 'num_samples': len(self.interactions), 'features': self.features.cpu(), 'labels': self.labels.cpu(), 'drug_features': torch.FloatTensor(self.drug_features), 'target_features': torch.FloatTensor(self.target_features), 'drug_contrast_features': torch.FloatTensor(self.drug_contrast_features) if self.drug_contrast_features is not None else None, 'smiles_indices': self.smiles_indices.cpu(), 'sequence_indices': self.sequence_indices.cpu(), 'unique_drug_features': self.unique_drug_features.cpu(), 'unique_target_features': self.unique_target_features.cpu(), 'unique_drug_seen': self.unique_drug_seen.cpu(), 'unique_target_seen': self.unique_target_seen.cpu(), 'unique_drug_contrast_features': self.unique_drug_contrast_features.cpu() if self.unique_drug_contrast_features is not None else None, 'unique_drug_node_features': self.unique_drug_node_features.cpu() if getattr(self, 'unique_drug_node_features', None) is not None else None, 'unique_drug_node_masks': self.unique_drug_node_masks.cpu() if getattr(self, 'unique_drug_node_masks', None) is not None else None}, self.processed_cache_path)
            print(f'saved processed feature cache: {self.processed_cache_path}')
        except Exception as e:
            print(f'warning: failed to save processed feature cache {self.processed_cache_path}: {e}')

    def _create_features(self):
        smiles_indices = self.samples_df['smiles'].values
        sequence_indices = self.samples_df['sequence'].values
        try:
            smiles_indices = [int(idx) for idx in smiles_indices]
            sequence_indices = [int(idx) for idx in sequence_indices]
        except Exception as e:
            print(f'error converting indices: {e}')
            print(f'smiles_indices type: {type(smiles_indices)}, example: {(smiles_indices[:5] if len(smiles_indices) > 5 else smiles_indices)}')
            print(f'sequence_indices type: {type(sequence_indices)}, example: {(sequence_indices[:5] if len(sequence_indices) > 5 else sequence_indices)}')
        self.smiles_indices = torch.LongTensor(smiles_indices)
        self.sequence_indices = torch.LongTensor(sequence_indices)
        self.smiles_strings = []
        for idx in smiles_indices:
            try:
                if len(self.smiles_df.columns) > 1 and 'smiles' in self.smiles_df.columns:
                    self.smiles_strings.append(self.smiles_df.iloc[idx, self.smiles_df.columns.get_loc('smiles')])
                else:
                    self.smiles_strings.append(self.smiles_df.iloc[idx, 1])
            except Exception as e:
                print(f'error getting SMILES, index: {idx}, error: {e}')
                self.smiles_strings.append('')
        self.sequence_strings = []
        for idx in sequence_indices:
            try:
                if len(self.sequence_df.columns) > 1 and 'sequence' in self.sequence_df.columns:
                    self.sequence_strings.append(self.sequence_df.iloc[idx, self.sequence_df.columns.get_loc('sequence')])
                else:
                    self.sequence_strings.append(self.sequence_df.iloc[idx, 1])
            except Exception as e:
                print(f'error getting sequence, index: {idx}, error: {e}')
                self.sequence_strings.append('')
        print(f'first 5 SMILES strings: {self.smiles_strings[:5]}')
        print(f'first 5 sequence strings: {self.sequence_strings[:5]}')
        self.drug_contrast_features = None
        self.unique_drug_node_features = None
        self.unique_drug_node_masks = None
        if self.drug_encoder == 'nafm' and self.use_nafm_attention_pooling:
            self.drug_features = self._generate_nafm_drug_features_with_nodes(smiles_indices)
        else:
            self.drug_features = self._generate_drug_features(self.smiles_strings)
        self.target_features = self._generate_target_features(self.sequence_strings)
        self._create_unique_feature_tables(smiles_indices, sequence_indices)
        self.features = np.concatenate([self.drug_features, self.target_features], axis=1)
        self.features = torch.FloatTensor(self.features)
        self.labels = torch.LongTensor(self.interactions)

    def _create_unique_feature_tables(self, smiles_indices, sequence_indices):
        drug_dim = self.feature_dim // 2
        target_dim = self.feature_dim // 2
        max_smiles_id = max(smiles_indices) if len(smiles_indices) > 0 else -1
        max_sequence_id = max(sequence_indices) if len(sequence_indices) > 0 else -1
        unique_drug_features = np.zeros((max_smiles_id + 1, drug_dim), dtype=np.float32)
        unique_target_features = np.zeros((max_sequence_id + 1, target_dim), dtype=np.float32)
        unique_drug_seen = np.zeros(max_smiles_id + 1, dtype=bool)
        unique_target_seen = np.zeros(max_sequence_id + 1, dtype=bool)
        unique_contrast_features = None
        if hasattr(self, 'drug_contrast_features') and self.drug_contrast_features is not None:
            unique_contrast_features = np.zeros((max_smiles_id + 1, self.drug_contrast_features.shape[1]), dtype=np.float32)
        for (row_idx, mol_id) in enumerate(smiles_indices):
            if not unique_drug_seen[mol_id]:
                unique_drug_features[mol_id] = self.drug_features[row_idx]
                unique_drug_seen[mol_id] = True
                if unique_contrast_features is not None:
                    unique_contrast_features[mol_id] = self.drug_contrast_features[row_idx]
        for (row_idx, target_id) in enumerate(sequence_indices):
            if not unique_target_seen[target_id]:
                unique_target_features[target_id] = self.target_features[row_idx]
                unique_target_seen[target_id] = True
        self.unique_drug_features = torch.FloatTensor(unique_drug_features)
        self.unique_target_features = torch.FloatTensor(unique_target_features)
        self.unique_drug_seen = torch.BoolTensor(unique_drug_seen)
        self.unique_target_seen = torch.BoolTensor(unique_target_seen)
        self.unique_drug_contrast_features = torch.FloatTensor(unique_contrast_features) if unique_contrast_features is not None else None

    def _generate_drug_features(self, smiles_list):
        if self.drug_encoder == 'nafm':
            return self._generate_nafm_drug_features(smiles_list)
        if self.drug_encoder != 'rdkit':
            raise ValueError(f'Unsupported drug_encoder: {self.drug_encoder}')
        print('using RDKit to generate drug features...')
        drug_dim = self.feature_dim // 2
        features = np.zeros((len(smiles_list), drug_dim))
        morgan_radius = 2
        morgan_nBits = min(1024, drug_dim // 2)
        valid_mol_count = 0
        invalid_mol_count = 0
        for (i, smiles) in enumerate(tqdm(smiles_list, desc='processing molecules')):
            if not isinstance(smiles, str):
                try:
                    smiles = str(smiles)
                except:
                    print(f'warning: SMILES at index {i} cannot be converted to string: {smiles}, type: {type(smiles)}')
                    smiles = ''
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    invalid_mol_count += 1
                    features[i] = np.zeros(drug_dim)
                    continue
                valid_mol_count += 1
                morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, morgan_radius, nBits=morgan_nBits)
                morgan_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(morgan_fp, morgan_features)
                maccs_fp = MACCSkeys.GenMACCSKeys(mol)
                maccs_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(maccs_fp, maccs_features)
                descriptors = []
                descriptors.append(Descriptors.MolWt(mol))
                descriptors.append(Descriptors.MolLogP(mol))
                descriptors.append(Descriptors.TPSA(mol))
                descriptors.append(Lipinski.NumHDonors(mol))
                descriptors.append(Lipinski.NumHAcceptors(mol))
                descriptors.append(Descriptors.NumRotatableBonds(mol))
                descriptors.append(Descriptors.NumAromaticRings(mol))
                descriptors.append(Descriptors.NumAliphaticHeterocycles(mol))
                descriptors.append(Descriptors.NumSaturatedRings(mol))
                descriptors.append(Descriptors.NumHeteroatoms(mol))
                descriptors.append(mol.GetNumHeavyAtoms())
                descriptors.append(mol.GetNumAtoms())
                descriptors = np.array(descriptors)
                descriptors = (descriptors - np.mean(descriptors)) / (np.std(descriptors) + 1e-08)
                all_features = np.concatenate([morgan_features, maccs_features, descriptors])
                if len(all_features) > drug_dim:
                    all_features = all_features[:drug_dim]
                elif len(all_features) < drug_dim:
                    padding = np.zeros(drug_dim - len(all_features))
                    all_features = np.concatenate([all_features, padding])
                features[i] = all_features
            except Exception as e:
                print(f'error processing SMILES: {smiles}, error: {str(e)}')
                features[i] = np.zeros(drug_dim)
        print(f'molecules processed: {valid_mol_count} valid molecules, {invalid_mol_count} invalid molecules')
        features_mean = np.mean(features, axis=0)
        features_std = np.std(features, axis=0)
        features_std = np.where(features_std == 0, 1e-08, features_std)
        features = (features - features_mean) / features_std
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features

    def _generate_nafm_drug_features(self, smiles_list):
        print('using NaFM to generate drug features...')
        drug_dim = self.feature_dim // 2
        repo_path = self.nafm_repo or os.path.join(os.getcwd(), 'external', 'NaFM-Official')
        ckpt_path = self.nafm_ckpt or os.path.join(repo_path, 'NaFM.ckpt')
        cache_dir = self.nafm_cache_dir or os.path.join(self.data_dir, f'nafm_cache_{drug_dim}')
        extractor = NaFMFeatureExtractor(repo_path=repo_path, checkpoint_path=ckpt_path, output_dim=drug_dim, batch_size=self.nafm_batch_size, device=self.nafm_device)
        contrast_cache_dir = os.path.join(self.data_dir, 'nafm_contrast_cache_256')
        (features, contrast_features) = extractor.encode(smiles_list, cache_dir=cache_dir, return_contrast=True, contrast_cache_dir=contrast_cache_dir)
        self.drug_contrast_features = contrast_features
        features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-08)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features

    def _smiles_by_id(self, max_smiles_id):
        smiles_by_id = []
        for idx in range(max_smiles_id + 1):
            try:
                if len(self.smiles_df.columns) > 1 and 'smiles' in self.smiles_df.columns:
                    smiles_by_id.append(self.smiles_df.iloc[idx, self.smiles_df.columns.get_loc('smiles')])
                else:
                    smiles_by_id.append(self.smiles_df.iloc[idx, 1])
            except Exception:
                smiles_by_id.append('')
        return smiles_by_id

    def _generate_nafm_drug_features_with_nodes(self, smiles_indices):
        print('using NaFM to generate drug features with frozen node embeddings...')
        drug_dim = self.feature_dim // 2
        max_smiles_id = max(smiles_indices) if len(smiles_indices) > 0 else -1
        smiles_by_id = self._smiles_by_id(max_smiles_id)
        repo_path = self.nafm_repo or os.path.join(os.getcwd(), 'external', 'NaFM-Official')
        ckpt_path = self.nafm_ckpt or os.path.join(repo_path, 'NaFM.ckpt')
        cache_dir = self.nafm_cache_dir or os.path.join(self.data_dir, f'nafm_cache_{drug_dim}')
        contrast_cache_dir = os.path.join(self.data_dir, 'nafm_contrast_cache_256')
        node_cache_dir = os.path.join(self.data_dir, f'nafm_node_cache_{self.nafm_max_nodes}_{drug_dim}')
        extractor = NaFMFeatureExtractor(repo_path=repo_path, checkpoint_path=ckpt_path, output_dim=drug_dim, batch_size=self.nafm_batch_size, device=self.nafm_device)
        (unique_features, unique_contrast, unique_nodes, unique_masks) = extractor.encode(smiles_by_id, cache_dir=cache_dir, return_contrast=True, contrast_cache_dir=contrast_cache_dir, return_nodes=True, node_cache_dir=node_cache_dir, max_nodes=self.nafm_max_nodes)
        unique_features = (unique_features - np.mean(unique_features, axis=0)) / (np.std(unique_features, axis=0) + 1e-08)
        unique_features = np.nan_to_num(unique_features, nan=0.0, posinf=0.0, neginf=0.0)
        self.unique_drug_features = torch.FloatTensor(unique_features)
        self.unique_drug_contrast_features = torch.FloatTensor(unique_contrast)
        self.unique_drug_node_features = torch.from_numpy(unique_nodes)
        self.unique_drug_node_masks = torch.BoolTensor(unique_masks)
        self.unique_drug_seen = torch.BoolTensor(np.ones(max_smiles_id + 1, dtype=bool))
        sample_features = unique_features[np.asarray(smiles_indices, dtype=np.int64)]
        self.drug_contrast_features = unique_contrast[np.asarray(smiles_indices, dtype=np.int64)]
        return sample_features

    def _generate_target_features(self, sequence_list):
        target_dim = self.feature_dim // 2
        if self.use_esm:
            print(f'using ESM2 model {self.esm_model} to extract protein features...')
            cache_dir = os.path.join(self.data_dir, f'esm_cache_{self.esm_model}')
            os.makedirs(cache_dir, exist_ok=True)
            unique_sequences = {}
            for (i, seq) in enumerate(sequence_list):
                if seq not in unique_sequences:
                    unique_sequences[seq] = []
                unique_sequences[seq].append(i)
            print(f'there are {len(sequence_list)} sequences in the dataset, with {len(unique_sequences)} unique sequences')
            features = np.zeros((len(sequence_list), target_dim))
            (model, batch_converter, model_device) = get_esm_model(self.esm_model)
            last_layer = ESM_LAYERS.get(self.esm_model, 33)
            esm_dim = ESM_DIMS.get(self.esm_model, 1280)
            batch_size = 1
            sequences_to_process = []
            indices_to_process = []
            for (seq, indices) in unique_sequences.items():
                seq_hash = str(hash(seq) % 10000000)
                cache_file = os.path.join(cache_dir, f'seq_{seq_hash}.npy')
                if os.path.exists(cache_file):
                    try:
                        cached_features = np.load(cache_file)
                        for idx in indices:
                            features[idx] = cached_features
                    except Exception as e:
                        print(f'error loading cache file {cache_file}: {e}')
                        sequences_to_process.append(seq)
                        indices_to_process.append(indices)
                else:
                    sequences_to_process.append(seq)
                    indices_to_process.append(indices)
            print(f'number of unique sequences to process: {len(sequences_to_process)}')
            for i in tqdm(range(0, len(sequences_to_process), batch_size), desc='extracting protein features'):
                batch_end = min(i + batch_size, len(sequences_to_process))
                batch_sequences = sequences_to_process[i:batch_end]
                batch_indices = indices_to_process[i:batch_end]
                batch_data = [(f'protein_{j}', seq) for (j, seq) in enumerate(batch_sequences)]
                try:
                    (batch_labels, batch_strs, batch_tokens) = batch_converter(batch_data)
                    max_length = batch_tokens.size(1)
                    if max_length > 8196:
                        print(f'warning: batch contains sequence of length {max_length}, may cause memory issues')
                    batch_tokens = batch_tokens.to(model_device)
                    with torch.no_grad():
                        results = model(batch_tokens, repr_layers=[last_layer], return_contacts=False)
                    token_embeddings = results['representations'][last_layer]
                    for (j, (seq_embedding, seq, indices)) in enumerate(zip(token_embeddings, batch_sequences, batch_indices)):
                        seq_embedding = seq_embedding[1:len(batch_strs[j]) + 1].mean(dim=0)
                        if esm_dim > target_dim:
                            seq_features = seq_embedding[:target_dim].cpu().numpy()
                        else:
                            seq_features = np.zeros(target_dim)
                            seq_features[:esm_dim] = seq_embedding.cpu().numpy()
                        seq_hash = str(hash(seq) % 10000000)
                        cache_file = os.path.join(cache_dir, f'seq_{seq_hash}.npy')
                        try:
                            np.save(cache_file, seq_features)
                        except Exception as e:
                            print(f'error saving cache file {cache_file}: {e}')
                        for idx in indices:
                            features[idx] = seq_features
                except Exception as e:
                    print(f'error processing batch {i}: {str(e)}')
                    for (j, (seq, indices)) in enumerate(zip(batch_sequences, batch_indices)):
                        simple_features = self._extract_simple_protein_features(seq, target_dim)
                        for idx in indices:
                            features[idx] = simple_features
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print('using simple amino acid composition features to extract protein features...')
            features = np.zeros((len(sequence_list), target_dim))
            for (i, seq) in enumerate(sequence_list):
                features[i] = self._extract_simple_protein_features(seq, target_dim)
        features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-08)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features

    def _extract_simple_protein_features(self, seq, target_dim):
        if not isinstance(seq, str):
            try:
                seq = str(seq)
            except:
                print(f'warning: sequence cannot be converted to string: {seq}, type: {type(seq)}')
                seq = ''
        amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        aa_comp = np.zeros(20)
        for (j, aa) in enumerate(amino_acids):
            aa_comp[j] = seq.count(aa) / (len(seq) + 1e-08)
        length = len(seq)
        hydrophobic = seq.count('A') + seq.count('I') + seq.count('L') + seq.count('M') + seq.count('F') + seq.count('W') + seq.count('V')
        polar = seq.count('N') + seq.count('Q') + seq.count('S') + seq.count('T') + seq.count('Y')
        positive = seq.count('R') + seq.count('K') + seq.count('H')
        negative = seq.count('D') + seq.count('E')
        hydrophobic /= length if length > 0 else 1
        polar /= length if length > 0 else 1
        positive /= length if length > 0 else 1
        negative /= length if length > 0 else 1
        seed = hash(seq) % 10000
        np.random.seed(seed)
        base_features = np.concatenate([aa_comp, [hydrophobic, polar, positive, negative]])
        expanded = np.random.normal(0, 0.1, target_dim)
        for (j, val) in enumerate(base_features):
            if j < len(expanded):
                expanded[j] = val
        return expanded

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        return (self.features[idx], self.labels[idx])

class SimpleNN(nn.Module):

    def __init__(self, input_dim=2, hidden_dim=32):
        super(SimpleNN, self).__init__()
        self.model = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2))

    def forward(self, x):
        return self.model(x)

class ResidualMLPAdapter(nn.Module):

    def __init__(self, feature_dim, bottleneck_dim, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, bottleneck_dim), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(bottleneck_dim, feature_dim))

    def forward(self, x):
        return self.net(x)

class LatentCNNAdapter(nn.Module):

    def __init__(self, feature_dim, bottleneck_dim, dropout_rate=0.2, kernels=(3, 5, 7)):
        super().__init__()
        conv_channels = max(8, bottleneck_dim // len(kernels))
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(1, conv_channels, kernel_size=k, padding=k // 2), nn.BatchNorm1d(conv_channels), nn.GELU(), nn.AdaptiveAvgPool1d(1)) for k in kernels])
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(conv_channels * len(kernels), feature_dim))

    def forward(self, x):
        latent = x.unsqueeze(1)
        features = [conv(latent) for conv in self.convs]
        return self.proj(torch.cat(features, dim=1))

class NaFMAttentionReadout(nn.Module):

    def __init__(self, feature_dim, hidden_dim=256, dropout_rate=0.2):
        super().__init__()
        hidden_dim = max(8, min(hidden_dim, feature_dim))
        self.scorer = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout_rate), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, node_features, node_masks):
        scores = self.scorer(node_features).squeeze(-1)
        scores = scores.masked_fill(~node_masks, -10000.0)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (node_features * weights).sum(dim=1)
        empty = ~node_masks.any(dim=1)
        if torch.any(empty):
            pooled[empty] = 0.0
        return pooled

class NaFMNodeTokenMixer(nn.Module):

    def __init__(self, feature_dim, mixer_dim=256, num_heads=4, num_layers=1, dropout_rate=0.2):
        super().__init__()
        mixer_dim = max(16, min(mixer_dim, feature_dim))
        num_heads = max(1, min(num_heads, mixer_dim))
        while mixer_dim % num_heads != 0:
            num_heads -= 1
        self.input_proj = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, mixer_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=mixer_dim, nhead=num_heads, dim_feedforward=mixer_dim * 2, dropout=dropout_rate, activation='gelu', batch_first=True, norm_first=True)
        self.token_mixer = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))
        pool_hidden_dim = max(16, mixer_dim // 2)
        self.scorer = nn.Sequential(nn.LayerNorm(mixer_dim), nn.Linear(mixer_dim, pool_hidden_dim), nn.Tanh(), nn.Dropout(dropout_rate), nn.Linear(pool_hidden_dim, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.output_proj = nn.Sequential(nn.LayerNorm(mixer_dim), nn.Linear(mixer_dim, feature_dim))

    def forward(self, node_features, node_masks):
        h = self.input_proj(node_features)
        key_padding_mask = ~node_masks
        h = self.token_mixer(h, src_key_padding_mask=key_padding_mask)
        scores = self.scorer(h).squeeze(-1)
        scores = scores.masked_fill(~node_masks, -10000.0)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        empty = ~node_masks.any(dim=1)
        if torch.any(empty):
            pooled[empty] = 0.0
        output = self.output_proj(pooled)
        if torch.any(empty):
            output[empty] = 0.0
        return output

def build_feature_adapter(adapter_type, feature_dim, bottleneck_dim, dropout_rate=0.2):
    adapter_type = (adapter_type or 'mlp').lower()
    if adapter_type == 'cnn':
        return LatentCNNAdapter(feature_dim, bottleneck_dim, dropout_rate)
    if adapter_type == 'mlp':
        return ResidualMLPAdapter(feature_dim, bottleneck_dim, dropout_rate)
    raise ValueError(f'Unsupported adapter_type: {adapter_type}')

class CompactFeatureProjector(nn.Module):

    def __init__(self, input_dim, output_dim, dropout_rate=0.2):
        super().__init__()
        if output_dim == input_dim:
            self.projector = nn.Identity()
        else:
            hidden_dim = max(output_dim, min(input_dim, output_dim * 2))
            self.projector = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout_rate), nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim))

    def forward(self, x):
        return self.projector(x)

class FeatureCrossAttention(nn.Module):

    def __init__(self, feature_dim, num_tokens=8, num_heads=4, dropout_rate=0.2):
        super().__init__()
        token_count = min(num_tokens, feature_dim)
        while token_count > 1 and feature_dim % token_count != 0:
            token_count -= 1
        self.token_count = max(1, token_count)
        self.token_dim = feature_dim // self.token_count
        heads = max(1, min(num_heads, self.token_dim))
        while self.token_dim % heads != 0:
            heads -= 1
        self.drug_norm = nn.LayerNorm(self.token_dim)
        self.target_norm = nn.LayerNorm(self.token_dim)
        self.drug_to_target = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=heads, dropout=dropout_rate, batch_first=True)
        self.target_to_drug = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=heads, dropout=dropout_rate, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.out_norm_drug = nn.LayerNorm(feature_dim)
        self.out_norm_target = nn.LayerNorm(feature_dim)

    def _to_tokens(self, x):
        return x.view(x.size(0), self.token_count, self.token_dim)

    def _to_vector(self, tokens):
        return tokens.reshape(tokens.size(0), self.token_count * self.token_dim)

    def forward(self, drug_features, target_features):
        drug_tokens = self._to_tokens(drug_features)
        target_tokens = self._to_tokens(target_features)
        drug_query = self.drug_norm(drug_tokens)
        target_query = self.target_norm(target_tokens)
        (drug_context, drug_attn) = self.drug_to_target(query=drug_query, key=target_query, value=target_tokens, need_weights=True, average_attn_weights=False)
        (target_context, target_attn) = self.target_to_drug(query=target_query, key=drug_query, value=drug_tokens, need_weights=True, average_attn_weights=False)
        enhanced_drug = drug_tokens + self.dropout(drug_context)
        enhanced_target = target_tokens + self.dropout(target_context)
        enhanced_drug = self.out_norm_drug(self._to_vector(enhanced_drug))
        enhanced_target = self.out_norm_target(self._to_vector(enhanced_target))
        return (enhanced_drug, enhanced_target, drug_attn, target_attn)

class DrugTargetNN(nn.Module):

    def __init__(self, input_dim=1024, hidden_dims=[512, 256, 128], dropout_rate=0.2, use_cross_attention=False, use_adapters=False, adapter_bottleneck=256, adapter_type='cnn', use_nafm_attention_pooling=False, use_nafm_token_mixer=False, nafm_token_mixer_dim=256, nafm_token_mixer_heads=4, nafm_token_mixer_layers=1, compact_dim=0):
        super(DrugTargetNN, self).__init__()
        self.use_cross_attention = use_cross_attention
        self.input_dim = input_dim
        feature_dim = input_dim // 2
        self.feature_dim = feature_dim
        self.use_adapters = use_adapters
        self.adapter_type = adapter_type
        self.use_nafm_attention_pooling = use_nafm_attention_pooling
        self.use_nafm_token_mixer = use_nafm_token_mixer
        self.compact_dim = compact_dim or feature_dim
        adapter_bottleneck = max(8, min(adapter_bottleneck, feature_dim))
        if use_nafm_attention_pooling:
            if use_nafm_token_mixer:
                self.nafm_attention_readout = NaFMNodeTokenMixer(feature_dim, mixer_dim=nafm_token_mixer_dim, num_heads=nafm_token_mixer_heads, num_layers=nafm_token_mixer_layers, dropout_rate=dropout_rate)
            else:
                self.nafm_attention_readout = NaFMAttentionReadout(feature_dim, adapter_bottleneck, dropout_rate)
        if use_adapters:
            self.drug_adapter = build_feature_adapter(adapter_type, feature_dim, adapter_bottleneck, dropout_rate)
            self.target_adapter = ResidualMLPAdapter(feature_dim, adapter_bottleneck, dropout_rate)
            self.adapter_norm = nn.LayerNorm(input_dim)
        self.drug_compact_projector = CompactFeatureProjector(feature_dim, self.compact_dim, dropout_rate)
        self.target_compact_projector = CompactFeatureProjector(feature_dim, self.compact_dim, dropout_rate)
        classifier_input_dim = self.compact_dim * 2
        if use_cross_attention:
            self.cross_attention = FeatureCrossAttention(feature_dim=self.compact_dim, num_tokens=8, num_heads=4, dropout_rate=dropout_rate)
        layers = []
        layers.append(nn.Linear(classifier_input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_dims[-1], 2))
        self.model = nn.Sequential(*layers)
        self.attention_weights = None

    def forward(self, x, drug_node_features=None, drug_node_masks=None):
        batch_size = x.size(0)
        feature_dim = self.feature_dim
        drug_features = x[:, :feature_dim]
        target_features = x[:, feature_dim:]
        if self.use_nafm_attention_pooling and drug_node_features is not None and (drug_node_masks is not None):
            drug_features = self.nafm_attention_readout(drug_node_features, drug_node_masks)
        if self.use_adapters:
            drug_features = drug_features + self.drug_adapter(drug_features)
            target_features = target_features + self.target_adapter(target_features)
            adapted = self.adapter_norm(torch.cat([drug_features, target_features], dim=1))
            drug_features = adapted[:, :feature_dim]
            target_features = adapted[:, feature_dim:]
        drug_features = self.drug_compact_projector(drug_features)
        target_features = self.target_compact_projector(target_features)
        x = torch.cat([drug_features, target_features], dim=1)
        if self.use_cross_attention:
            drug_features = x[:, :self.compact_dim]
            target_features = x[:, self.compact_dim:]
            (enhanced_drug, enhanced_target, drug_attn, target_attn) = self.cross_attention(drug_features, target_features)
            self.attention_weights = {'drug_to_target': drug_attn, 'target_to_drug': target_attn}
            x = torch.cat([enhanced_drug, enhanced_target], dim=1)
        return self.model(x)

class ProgressiveSampleManager:

    def __init__(self, dataset, initial_threshold=0.9, threshold_decay=0.1, min_threshold=0.6, min_remaining_ratio=0.5, target_recall_ratio=0.7):
        self.dataset = dataset
        self.initial_threshold = initial_threshold
        self.current_threshold = initial_threshold
        self.threshold_decay = threshold_decay
        self.min_threshold = min_threshold
        self.min_remaining_ratio = min_remaining_ratio
        self.target_recall_ratio = target_recall_ratio
        self.n_total = len(dataset)
        self.remaining_indices = list(range(self.n_total))
        self.easy_positive_indices = []
        self.easy_negative_indices = []
        self.recalled_indices = []

    def update_samples(self, model, device):
        current_ratio = len(self.remaining_indices) / self.n_total
        if current_ratio < self.min_remaining_ratio:
            self._recall_samples()
            return False
        subset = Subset(self.dataset, self.remaining_indices)
        loader = DataLoader(subset, batch_size=64, shuffle=False)
        model.eval()
        all_probs = []
        all_labels = []
        with torch.no_grad():
            for (X, y) in loader:
                (X, y) = (X.to(device), y.to(device))
                outputs = model(X)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                probs = torch.softmax(logits, dim=1)
                all_probs.append(probs.cpu())
                all_labels.append(y.cpu())
        all_probs = torch.cat(all_probs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        new_remaining = []
        new_easy_pos = []
        new_easy_neg = []
        for (i, idx) in enumerate(self.remaining_indices):
            label = all_labels[i].item()
            prob = all_probs[i, label].item()
            if prob >= self.current_threshold:
                if label == 1:
                    new_easy_pos.append(idx)
                else:
                    new_easy_neg.append(idx)
            else:
                new_remaining.append(idx)
        self.easy_positive_indices.extend(new_easy_pos)
        self.easy_negative_indices.extend(new_easy_neg)
        self.remaining_indices = new_remaining
        print(f'current threshold: {self.current_threshold:.2f}, removed {len(new_easy_pos)} easy positive samples, {len(new_easy_neg)} easy negative samples, remaining samples: {len(self.remaining_indices)}/{self.n_total} ({len(self.remaining_indices) / self.n_total * 100:.1f}%)')
        if len(new_easy_pos) + len(new_easy_neg) < 0.05 * self.n_total:
            self.current_threshold = max(self.current_threshold - self.threshold_decay, self.min_threshold)
            print(f'sample selection efficiency low, decrease threshold to {self.current_threshold:.2f}')
        if len(self.remaining_indices) / self.n_total < self.min_remaining_ratio:
            self._recall_samples()
        return True

    def _recall_samples(self):
        current_ratio = len(self.remaining_indices) / self.n_total
        if current_ratio >= self.target_recall_ratio:
            return
        recall_needed = int(self.n_total * self.target_recall_ratio) - len(self.remaining_indices)
        available_samples = len(self.easy_positive_indices) + len(self.easy_negative_indices)
        recall_count = min(recall_needed, available_samples)
        if recall_count <= 0:
            return
        pos_ratio = len(self.easy_positive_indices) / (len(self.easy_positive_indices) + len(self.easy_negative_indices))
        recall_pos_count = int(recall_count * pos_ratio)
        recall_neg_count = recall_count - recall_pos_count
        recall_pos_count = min(recall_pos_count, len(self.easy_positive_indices))
        recall_neg_count = min(recall_neg_count, len(self.easy_negative_indices))
        recall_pos_indices = []
        if recall_pos_count > 0:
            recall_pos_indices = random.sample(self.easy_positive_indices, recall_pos_count)
            self.easy_positive_indices = [idx for idx in self.easy_positive_indices if idx not in recall_pos_indices]
        recall_neg_indices = []
        if recall_neg_count > 0:
            recall_neg_indices = random.sample(self.easy_negative_indices, recall_neg_count)
            self.easy_negative_indices = [idx for idx in self.easy_negative_indices if idx not in recall_neg_indices]
        recalled_indices = recall_pos_indices + recall_neg_indices
        self.remaining_indices.extend(recalled_indices)
        self.recalled_indices.extend(recalled_indices)
        print(f'sample recall: recall {len(recalled_indices)} samples ({len(recall_pos_indices)} positive samples, {len(recall_neg_indices)} negative samples), current training set size: {len(self.remaining_indices)}/{self.n_total} ({len(self.remaining_indices) / self.n_total * 100:.1f}%)')

    def get_training_indices(self):
        return self.remaining_indices

    def get_contrastive_batch(self, batch_size=32):
        pos_samples = min(batch_size // 2, len(self.easy_positive_indices))
        neg_samples = min(batch_size // 2, len(self.easy_negative_indices))
        if pos_samples == 0 or neg_samples == 0:
            return (None, None, None, None)
        pos_indices = random.sample(self.easy_positive_indices, pos_samples)
        neg_indices = random.sample(self.easy_negative_indices, neg_samples)
        if len(self.remaining_indices) > batch_size:
            contrast_indices = random.sample(self.remaining_indices, batch_size)
        else:
            contrast_indices = self.remaining_indices
        X_easy = torch.stack([self.dataset[i][0] for i in pos_indices + neg_indices])
        y_easy = torch.stack([self.dataset[i][1] for i in pos_indices + neg_indices])
        X_contrast = torch.stack([self.dataset[i][0] for i in contrast_indices])
        y_contrast = torch.stack([self.dataset[i][1] for i in contrast_indices])
        return (X_easy, y_easy, X_contrast, y_contrast)

def train_model(model, dataset, sample_manager, n_epochs=50, batch_size=64, learning_rate=0.001, contrastive_start_ratio=0.5, device=device, val_dataset=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history = {'loss': [], 'accuracy': [], 'remaining_ratio': [], 'threshold': []}
    if val_dataset is not None:
        history['val_loss'] = []
        history['val_accuracy'] = []
        history['val_auc'] = []
        history['val_aupr'] = []
        history['val_f1'] = []
        history['val_fpr'] = []
        history['val_tpr'] = []
        history['val_precision'] = []
        history['val_recall'] = []
    sample_update_epochs = 5
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        train_indices = sample_manager.get_training_indices()
        train_subset = Subset(dataset, train_indices)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        remaining_ratio = len(train_indices) / len(dataset)
        history['remaining_ratio'].append(remaining_ratio)
        use_contrastive = remaining_ratio <= contrastive_start_ratio
        for (X, y) in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{n_epochs}'):
            (X, y) = (X.to(device), y.to(device))
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            if use_contrastive:
                (X_easy, y_easy, X_contrast, y_contrast) = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    (X_easy, y_easy) = (X_easy.to(device), y_easy.to(device))
                    (X_contrast, y_contrast) = (X_contrast.to(device), y_contrast.to(device))
                    easy_outputs = model(X_easy)
                    contrast_outputs = model(X_contrast)
                    contrastive_loss = criterion(easy_outputs, y_easy)
                    loss = loss + 0.5 * contrastive_loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            (_, predicted) = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_accuracy)
        if val_dataset is not None and (epoch + 1) % 5 == 0:
            (val_loss, val_accuracy, val_auc, fpr, tpr, val_aupr, precision, recall, val_f1) = evaluate_model(model, val_dataset, criterion, device, batch_size)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_auc'].append(val_auc)
            history['val_aupr'].append(val_aupr)
            history['val_f1'].append(val_f1)
            history['val_fpr'].append(fpr)
            history['val_tpr'].append(tpr)
            history['val_precision'].append(precision)
            history['val_recall'].append(recall)
            print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val AUC: {val_auc:.4f}, Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}, Remaining: {remaining_ratio:.2%}')
        else:
            print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, Remaining: {remaining_ratio:.2%}')
        if (epoch + 1) % sample_update_epochs == 0:
            sample_manager.update_samples(model, device)
            history['threshold'].append(sample_manager.current_threshold)
    return history

def _batch_nafm_nodes(dataset, mol_ids, device):
    if getattr(dataset, 'unique_drug_node_features', None) is None:
        return (None, None)
    if getattr(dataset, 'unique_drug_node_masks', None) is None:
        return (None, None)
    mol_ids = mol_ids.detach().cpu().long()
    return (dataset.unique_drug_node_features[mol_ids].to(device).float(), dataset.unique_drug_node_masks[mol_ids].to(device))

class _EvalPairIdDataset(Dataset):

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        (x, y) = self.dataset[idx]
        return (x, y, self.dataset.smiles_indices[idx])

def evaluate_model(model, dataset, criterion, device, batch_size=64):
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score
    model.eval()
    use_node_readout = getattr(model, 'use_nafm_attention_pooling', False)
    loader_dataset = _EvalPairIdDataset(dataset) if use_node_readout else dataset
    loader = DataLoader(loader_dataset, batch_size=batch_size, shuffle=False)
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            if use_node_readout:
                (X, y, mol_ids) = batch
                (drug_nodes, drug_node_masks) = _batch_nafm_nodes(dataset, mol_ids, device)
            else:
                (X, y) = batch
                (drug_nodes, drug_node_masks) = (None, None)
            (X, y) = (X.to(device), y.to(device))
            outputs = model(X, drug_node_features=drug_nodes, drug_node_masks=drug_node_masks)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            loss = criterion(logits, y)
            running_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs[:, 1].cpu().numpy())
            all_labels.append(y.cpu().numpy())
            (_, predicted) = torch.max(logits.data, 1)
            all_preds.append(predicted.cpu().numpy())
            total += y.size(0)
            correct += (predicted == y).sum().item()
    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    (fpr, tpr, _) = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    (precision, recall, _) = precision_recall_curve(all_labels, all_probs)
    aupr = average_precision_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)
    return (avg_loss, accuracy, roc_auc, fpr, tpr, aupr, precision, recall, f1)

def plot_decision_boundary(model, X, y, title=None):
    model.eval()
    (x_min, x_max) = (X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
    (y_min, y_max) = (X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)
    h = 0.01
    (xx, yy) = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    with torch.no_grad():
        grid_points = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()]).to(device)
        outputs = model(grid_points)
        (_, predicted) = torch.max(outputs, 1)
        Z = predicted.cpu().numpy().reshape(xx.shape)
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    if title:
        plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    return plt

def visualize_training_process(model, dataset, sample_manager, history, output_dir='picture'):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(history['loss'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.subplot(1, 3, 2)
    plt.plot(history['accuracy'])
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.subplot(1, 3, 3)
    plt.plot(history['remaining_ratio'])
    plt.title('Remaining Samples Ratio')
    plt.xlabel('Epoch')
    plt.ylabel('Ratio')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_metrics.png'))
    plt.close()
    if hasattr(dataset, 'X') and dataset.X.shape[1] == 2:
        X_all = dataset.X.numpy()
        y_all = dataset.y.numpy()
        remaining_indices = np.array(sample_manager.remaining_indices)
        easy_pos_indices = np.array(sample_manager.easy_positive_indices)
        easy_neg_indices = np.array(sample_manager.easy_negative_indices)
        recalled_indices = np.array(sample_manager.recalled_indices)
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.scatter(X_all[:, 0], X_all[:, 1], c=y_all, cmap=plt.cm.coolwarm, edgecolors='k')
        plt.title('Original Data Distribution')
        plt.subplot(1, 3, 2)
        if len(remaining_indices) > 0:
            plt.scatter(X_all[remaining_indices, 0], X_all[remaining_indices, 1], c=y_all[remaining_indices], cmap=plt.cm.coolwarm, edgecolors='k')
        plt.title('Remaining Samples')
        plt.subplot(1, 3, 3)
        if len(easy_pos_indices) > 0:
            plt.scatter(X_all[easy_pos_indices, 0], X_all[easy_pos_indices, 1], c='green', marker='^', label='Easy Positive')
        if len(easy_neg_indices) > 0:
            plt.scatter(X_all[easy_neg_indices, 0], X_all[easy_neg_indices, 1], c='red', marker='x', label='Easy Negative')
        if len(recalled_indices) > 0:
            plt.scatter(X_all[recalled_indices, 0], X_all[recalled_indices, 1], c='blue', marker='o', label='Recalled')
        plt.title('Sample Distribution')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sample_distribution.png'))
        plt.close()
        plot = plot_decision_boundary(model, X_all, y_all, title='Final Decision Boundary')
        plot.savefig(os.path.join(output_dir, 'decision_boundary.png'))
        plt.close()
    else:
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        remaining = len(sample_manager.remaining_indices)
        easy_pos = len(sample_manager.easy_positive_indices)
        easy_neg = len(sample_manager.easy_negative_indices)
        recalled = len(sample_manager.recalled_indices)
        labels = ['Remaining', 'Easy Positive', 'Easy Negative', 'Recalled']
        sizes = [remaining, easy_pos, easy_neg, recalled]
        colors = ['blue', 'green', 'red', 'orange']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
        plt.title('Sample Distribution')
        plt.subplot(1, 3, 2)
        train_indices = sample_manager.get_training_indices()
        if len(train_indices) > 0:
            y_train = np.array([dataset[i][1].item() for i in train_indices])
            pos_count = np.sum(y_train == 1)
            neg_count = np.sum(y_train == 0)
            plt.bar(['Negative', 'Positive'], [neg_count, pos_count])
            plt.title('Class Distribution in Training Set')
            plt.ylabel('Count')
        plt.subplot(1, 3, 3)
        plt.plot(range(len(history['threshold'])), history['threshold'])
        plt.title('Confidence Threshold')
        plt.xlabel('Update Step')
        plt.ylabel('Threshold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sample_statistics.png'))
        plt.close()
        if 'val_auc' in history:
            plt.figure(figsize=(15, 6))
            plt.subplot(1, 2, 1)
            if 'val_fpr' in history and 'val_tpr' in history:
                for (i, (fpr, tpr, auc_score)) in enumerate(zip(history['val_fpr'], history['val_tpr'], history['val_auc'])):
                    plt.plot(fpr, tpr, lw=2, label=f'Epoch {i * 5}: AUC = {auc_score:.3f}')
                plt.plot([0, 1], [0, 1], 'k--', lw=2)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curves')
                plt.legend(loc='lower right')
            plt.subplot(1, 2, 2)
            if 'val_precision' in history and 'val_recall' in history and ('val_aupr' in history):
                for (i, (precision, recall, aupr_score)) in enumerate(zip(history['val_precision'], history['val_recall'], history['val_aupr'])):
                    plt.plot(recall, precision, lw=2, label=f'Epoch {i * 5}: AUPR = {aupr_score:.3f}')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title('Precision-Recall Curves')
                plt.legend(loc='lower left')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'performance_curves.png'))
            plt.close()
            if 'val_f1' in history:
                plt.figure(figsize=(8, 6))
                plt.plot(range(0, len(history['val_f1']) * 5, 5), history['val_f1'], marker='o')
                plt.title('F1 Score')
                plt.xlabel('Epoch')
                plt.ylabel('F1 Score')
                plt.grid(True)
                plt.savefig(os.path.join(output_dir, 'f1_score.png'))
                plt.close()

def main(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, batch_size=64, initial_threshold=0.9, min_threshold=0.6, contrastive_start_ratio=0.5, target_recall_ratio=0.7, use_drug_target=False, data_dir=None, output_dir='picture', learning_rate=0.001, dropout=0.2, hidden_dims=None, use_esm=True, esm_model='esm2_t33_650M_UR50D', use_cross_attention=False):
    os.makedirs(output_dir, exist_ok=True)
    if use_drug_target:
        if data_dir is None:
            raise ValueError('when using drug-target dataset, data_dir must be provided')
        train_dataset = DrugTargetDataset(data_dir=data_dir, split='train', esm_model=esm_model, use_esm=use_esm)
        val_dataset = DrugTargetDataset(data_dir=data_dir, split='valid', esm_model=esm_model, use_esm=use_esm)
        test_dataset = DrugTargetDataset(data_dir=data_dir, split='test', esm_model=esm_model, use_esm=use_esm)
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        model = DrugTargetNN(input_dim=train_dataset.features.shape[1], hidden_dims=hidden_dims, dropout_rate=dropout, use_cross_attention=use_cross_attention).to(device)
        print(f'drug-target dataset loaded:')
        print(f'  training set: {len(train_dataset)} samples')
        print(f'  validation set: {len(val_dataset)} samples')
        print(f'  test set: {len(test_dataset)} samples')
        print(f"  feature extraction: {('ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition')}")
        print(f"  cross attention: {('enabled' if use_cross_attention else 'disabled')}")
    else:
        train_dataset = SyntheticDataset(n_samples=n_samples, noise=noise, dataset_type=dataset_type)
        val_dataset = None
        test_dataset = None
        model = SimpleNN(input_dim=2, hidden_dim=32).to(device)
        print(f'synthetic dataset created ({dataset_type}):')
        print(f'  sample number: {n_samples}')
        print(f'  noise level: {noise}')
    sample_manager = ProgressiveSampleManager(train_dataset, initial_threshold=initial_threshold, threshold_decay=0.1, min_threshold=min_threshold, min_remaining_ratio=0.5, target_recall_ratio=target_recall_ratio)
    history = train_model(model, train_dataset, sample_manager, n_epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate, contrastive_start_ratio=contrastive_start_ratio, device=device, val_dataset=val_dataset)
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    if test_dataset is not None:
        criterion = nn.CrossEntropyLoss()
        (test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1) = evaluate_model(model, test_dataset, criterion, device, batch_size)
        if use_drug_target:
            path_parts = data_dir.replace('\\', '/').strip('/').split('/')
            dataset_names = ['bindingdb', 'biosnap', 'celegans', 'human']
            dataset_name = 'unknown dataset'
            for part in path_parts:
                if part.lower() in dataset_names:
                    dataset_name = part
                    break
            if len(path_parts) > 1 and path_parts[-1] in ['random', 'cold', 'cluster']:
                dataset_name += f'/{path_parts[-1]}'
        else:
            dataset_name = dataset_type
        print(f'\nfinal test set performance (dataset: {dataset_name}):')
        print(f'  test loss: {test_loss:.4f}')
        print(f'  test accuracy: {test_accuracy:.4f}')
        print(f'  test AUC: {test_auc:.4f}')
        print(f'  test AUPR: {test_aupr:.4f}')
        print(f'  test F1: {test_f1:.4f}')
        print(f'\ntraining parameters:')
        print(f'  training epochs: {n_epochs}')
        print(f'  batch size: {batch_size}')
        print(f'  initial confidence threshold: {initial_threshold}')
        print(f'  min confidence threshold: {min_threshold}')
        print(f'  contrastive learning start ratio: {contrastive_start_ratio}')
        print(f'  target recall ratio: {target_recall_ratio}')
        if use_esm:
            print(f'  protein feature extraction: ESM2 ({esm_model})')
        if use_cross_attention:
            print(f'  feature fusion method: cross attention')
    print(f'training completed, visualization results saved in {output_dir} folder.')
    return (model, history)

class ModalityProjector(nn.Module):

    def __init__(self, input_dim, projection_dim):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(input_dim, projection_dim * 2), nn.BatchNorm1d(projection_dim * 2), nn.ReLU(), nn.Linear(projection_dim * 2, projection_dim))

    def forward(self, x):
        projected = self.projector(x)
        return F.normalize(projected, dim=1)

class CLIPDrugTargetNN(nn.Module):

    def __init__(self, input_dim=1024, hidden_dims=[512, 256, 128], dropout_rate=0.2, use_cross_attention=False, projection_dim=128, clip_temperature=0.07, use_adapters=False, adapter_bottleneck=256, adapter_type='cnn', use_nafm_attention_pooling=False, use_nafm_token_mixer=False, nafm_token_mixer_dim=256, nafm_token_mixer_heads=4, nafm_token_mixer_layers=1, compact_dim=0):
        super(CLIPDrugTargetNN, self).__init__()
        self.use_cross_attention = use_cross_attention
        self.input_dim = input_dim
        self.feature_dim = input_dim // 2
        self.use_adapters = use_adapters
        self.adapter_type = adapter_type
        self.use_nafm_attention_pooling = use_nafm_attention_pooling
        self.use_nafm_token_mixer = use_nafm_token_mixer
        self.compact_dim = compact_dim or self.feature_dim
        adapter_bottleneck = max(8, min(adapter_bottleneck, self.feature_dim))
        if use_nafm_attention_pooling:
            if use_nafm_token_mixer:
                self.nafm_attention_readout = NaFMNodeTokenMixer(self.feature_dim, mixer_dim=nafm_token_mixer_dim, num_heads=nafm_token_mixer_heads, num_layers=nafm_token_mixer_layers, dropout_rate=dropout_rate)
            else:
                self.nafm_attention_readout = NaFMAttentionReadout(self.feature_dim, adapter_bottleneck, dropout_rate)
        if use_adapters:
            self.drug_adapter = build_feature_adapter(adapter_type, self.feature_dim, adapter_bottleneck, dropout_rate)
            self.target_adapter = ResidualMLPAdapter(self.feature_dim, adapter_bottleneck, dropout_rate)
            self.adapter_norm = nn.LayerNorm(input_dim)
        self.drug_compact_projector = CompactFeatureProjector(self.feature_dim, self.compact_dim, dropout_rate)
        self.target_compact_projector = CompactFeatureProjector(self.feature_dim, self.compact_dim, dropout_rate)
        classifier_input_dim = self.compact_dim * 2
        if use_cross_attention:
            self.cross_attention = FeatureCrossAttention(feature_dim=self.compact_dim, num_tokens=8, num_heads=4, dropout_rate=dropout_rate)
        self.drug_projector = ModalityProjector(self.compact_dim, projection_dim)
        self.protein_projector = ModalityProjector(self.compact_dim, projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / clip_temperature))
        layers = []
        layers.append(nn.Linear(classifier_input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_dims[-1], 2))
        self.classifier = nn.Sequential(*layers)
        self.attention_weights = None

    def forward(self, x, drug_node_features=None, drug_node_masks=None):
        batch_size = x.size(0)
        drug_features = x[:, :self.feature_dim]
        target_features = x[:, self.feature_dim:]
        if self.use_nafm_attention_pooling and drug_node_features is not None and (drug_node_masks is not None):
            drug_features = self.nafm_attention_readout(drug_node_features, drug_node_masks)
        if self.use_adapters:
            drug_features = drug_features + self.drug_adapter(drug_features)
            target_features = target_features + self.target_adapter(target_features)
            adapted = self.adapter_norm(torch.cat([drug_features, target_features], dim=1))
            drug_features = adapted[:, :self.feature_dim]
            target_features = adapted[:, self.feature_dim:]
        drug_features = self.drug_compact_projector(drug_features)
        target_features = self.target_compact_projector(target_features)
        original_drug = drug_features
        original_target = target_features
        if self.use_cross_attention:
            (enhanced_drug, enhanced_target, drug_attn, target_attn) = self.cross_attention(drug_features, target_features)
            self.attention_weights = {'drug_to_target': drug_attn, 'target_to_drug': target_attn}
            drug_features = enhanced_drug
            target_features = enhanced_target
        combined_features = torch.cat([drug_features, target_features], dim=1)
        drug_embed = self.drug_projector(original_drug)
        protein_embed = self.protein_projector(original_target)
        logit_scale = self.logit_scale.exp()
        similarity = logit_scale * (drug_embed @ protein_embed.t())
        logits = self.classifier(combined_features)
        return {'logits': logits, 'similarity': similarity, 'drug_embed': drug_embed, 'protein_embed': protein_embed, 'combined_features': combined_features}

    def compute_clip_loss(self, similarity, labels=None):
        batch_size = similarity.size(0)
        if labels is not None and batch_size > 1:
            pos_mask = labels.float()
            neg_mask = 1 - pos_mask
            pos_sim = similarity * pos_mask
            neg_sim = similarity * neg_mask + -1000000000.0 * pos_mask
            (neg_sim_max, _) = neg_sim.max(dim=1, keepdim=True)
            pos_sim_sum = pos_sim.sum(dim=1, keepdim=True)
            pos_sim_count = pos_mask.sum(dim=1, keepdim=True)
            pos_sim_avg = pos_sim_sum / (pos_sim_count + 1e-08)
            loss_drug = torch.mean(F.relu(neg_sim_max - pos_sim_avg + 0.1))
            (neg_sim_max, _) = neg_sim.max(dim=0, keepdim=True)
            pos_sim_sum = pos_sim.sum(dim=0, keepdim=True)
            pos_sim_count = pos_mask.sum(dim=0, keepdim=True)
            pos_sim_avg = pos_sim_sum / (pos_sim_count + 1e-08)
            loss_protein = torch.mean(F.relu(neg_sim_max - pos_sim_avg + 0.1))
            return (loss_drug + loss_protein) / 2
        else:
            labels = torch.arange(batch_size, device=similarity.device)
            loss_drug = F.cross_entropy(similarity, labels)
            loss_protein = F.cross_entropy(similarity.t(), labels)
            return (loss_drug + loss_protein) / 2

def evaluate_model_with_clip(model, dataset, criterion, device, batch_size=64):
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score
    model.eval()
    use_node_readout = getattr(model, 'use_nafm_attention_pooling', False)
    loader_dataset = _EvalPairIdDataset(dataset) if use_node_readout else dataset
    loader = DataLoader(loader_dataset, batch_size=batch_size, shuffle=False)
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            if use_node_readout:
                (X, y, mol_ids) = batch
                (drug_nodes, drug_node_masks) = _batch_nafm_nodes(dataset, mol_ids, device)
            else:
                (X, y) = batch
                (drug_nodes, drug_node_masks) = (None, None)
            (X, y) = (X.to(device), y.to(device))
            outputs = model(X, drug_node_features=drug_nodes, drug_node_masks=drug_node_masks)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            loss = criterion(logits, y)
            running_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs[:, 1].cpu().numpy())
            all_labels.append(y.cpu().numpy())
            (_, predicted) = torch.max(logits.data, 1)
            all_preds.append(predicted.cpu().numpy())
            total += y.size(0)
            correct += (predicted == y).sum().item()
    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    (fpr, tpr, _) = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    (precision, recall, _) = precision_recall_curve(all_labels, all_probs)
    aupr = average_precision_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)
    return (avg_loss, accuracy, roc_auc, fpr, tpr, aupr, precision, recall, f1)
if __name__ == '__main__':
    main()
