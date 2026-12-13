import os
import argparse
import copy
import torch
import numpy as np
from pathlib import Path
from npdti_model import main, DrugTargetDataset, DrugTargetNN, evaluate_model, ProgressiveSampleManager, visualize_training_process
from npdti_model import CLIPDrugTargetNN, evaluate_model_with_clip
from torch.utils.data import Subset, DataLoader, Dataset
import torch.nn as nn
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def resolve_project_path(path):
    if not path:
        return path
    if os.path.exists(path):
        return path
    script_parent = Path(__file__).resolve().parent.parent
    candidate = script_parent / path
    if candidate.exists():
        return str(candidate)
    return path

class PairIdSubset(Dataset):

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        (x, y) = self.dataset[real_idx]
        mol_id = self.dataset.smiles_indices[real_idx]
        target_id = self.dataset.sequence_indices[real_idx]
        return (x, y, mol_id, target_id)

def batch_nafm_nodes(dataset, mol_ids, device):
    if getattr(dataset, 'unique_drug_node_features', None) is None:
        return (None, None)
    if getattr(dataset, 'unique_drug_node_masks', None) is None:
        return (None, None)
    mol_ids = mol_ids.detach().cpu().long()
    return (dataset.unique_drug_node_features[mol_ids].to(device).float(), dataset.unique_drug_node_masks[mol_ids].to(device))

def build_spp_knn(dataset, k=5, threshold=0.85, chunk_size=512):
    if getattr(dataset, 'unique_drug_contrast_features', None) is None:
        return (None, None)
    present_mol_ids = torch.unique(dataset.smiles_indices.cpu()).long()
    contrast = dataset.unique_drug_contrast_features[present_mol_ids].float()
    contrast = contrast / (contrast.norm(dim=1, keepdim=True) + 1e-08)
    k = min(k, max(1, len(present_mol_ids) - 1))
    max_mol_id = dataset.unique_drug_features.shape[0] - 1
    knn_indices = torch.full((max_mol_id + 1, k), -1, dtype=torch.long)
    knn_soft_labels = torch.zeros((max_mol_id + 1, k), dtype=torch.float32)
    for start in range(0, len(present_mol_ids), chunk_size):
        end = min(start + chunk_size, len(present_mol_ids))
        sims = contrast[start:end] @ contrast.t()
        row_count = end - start
        sims[torch.arange(row_count), torch.arange(start, end)] = -1.0
        (values, positions) = torch.topk(sims, k=k, dim=1)
        neighbor_ids = present_mol_ids[positions]
        source_ids = present_mol_ids[start:end]
        soft_labels = torch.clamp(values, min=0.0, max=1.0)
        knn_indices[source_ids] = neighbor_ids
        knn_soft_labels[source_ids] = soft_labels
    return (knn_indices, knn_soft_labels)

def _load_external_shard(shard_path):
    shard = torch.load(shard_path, map_location='cpu', weights_only=False)
    if 'drug_features' not in shard or 'contrast_features' not in shard:
        raise ValueError(f'invalid external SPP shard: {shard_path}')
    return shard

def _fit_external_feature_dim(features, target_dim):
    if features.shape[1] == target_dim:
        return features
    if features.shape[1] > target_dim:
        return features[:, :target_dim].contiguous()
    padding = torch.zeros((features.shape[0], target_dim - features.shape[1]), dtype=features.dtype)
    return torch.cat([features, padding], dim=1)

def build_external_spp_knn(dataset, bank_dir, k=5, min_sim=0.0, query_chunk_size=256, cache_path=None):
    if getattr(dataset, 'unique_drug_contrast_features', None) is None:
        return (None, None, None)
    if cache_path and os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location='cpu', weights_only=False)
        if cache.get('k') == k and abs(float(cache.get('min_sim', -1.0)) - float(min_sim)) < 1e-12:
            print(f'loaded external SPP KNN cache: {cache_path}')
            drug_dim = dataset.unique_drug_features.shape[1]
            return (cache['knn_indices'].long(), cache['knn_soft_labels'].float(), _fit_external_feature_dim(cache['external_drug_features'].float(), drug_dim))
        print(f'warning: external SPP KNN cache parameters mismatch, rebuilding: {cache_path}')
    shard_dir = Path(bank_dir) / 'shards'
    shard_paths = sorted(shard_dir.glob('shard_*.pt'))
    if not shard_paths:
        raise FileNotFoundError(f'no external SPP shard files found in {shard_dir}')
    present_mol_ids = torch.unique(dataset.smiles_indices.cpu()).long()
    query = dataset.unique_drug_contrast_features[present_mol_ids].float()
    query = query / (query.norm(dim=1, keepdim=True) + 1e-08)
    if query.numel() == 0:
        return (None, None, None)
    k = max(1, k)
    top_vals = torch.full((len(present_mol_ids), k), -1.0, dtype=torch.float32)
    top_global_ids = torch.full((len(present_mol_ids), k), -1, dtype=torch.long)
    print(f'building external SPP KNN from {len(shard_paths)} shards: k={k}, min_sim={min_sim}')
    global_offset = 0
    from tqdm import tqdm
    for shard_path in tqdm(shard_paths, desc='external SPP KNN shards'):
        shard = _load_external_shard(shard_path)
        bank_contrast = shard['contrast_features'].float()
        bank_contrast = bank_contrast / (bank_contrast.norm(dim=1, keepdim=True) + 1e-08)
        if bank_contrast.numel() == 0:
            continue
        local_k = min(k, bank_contrast.shape[0])
        for start in range(0, len(query), query_chunk_size):
            end = min(start + query_chunk_size, len(query))
            sims = query[start:end] @ bank_contrast.t()
            (values, positions) = torch.topk(sims, k=local_k, dim=1)
            global_ids = positions.long() + global_offset
            merged_vals = torch.cat([top_vals[start:end], values], dim=1)
            merged_ids = torch.cat([top_global_ids[start:end], global_ids], dim=1)
            (new_vals, new_pos) = torch.topk(merged_vals, k=k, dim=1)
            new_ids = torch.gather(merged_ids, 1, new_pos)
            top_vals[start:end] = new_vals
            top_global_ids[start:end] = new_ids
        global_offset += bank_contrast.shape[0]
    if min_sim > 0:
        top_global_ids[top_vals < min_sim] = -1
        top_vals[top_vals < min_sim] = 0.0
    else:
        top_vals = torch.clamp(top_vals, min=0.0, max=1.0)
        top_global_ids[top_vals <= 0] = -1
    selected_global = torch.unique(top_global_ids[top_global_ids >= 0]).long()
    if selected_global.numel() == 0:
        print('warning: external SPP found no neighbors after filtering')
        max_mol_id = dataset.unique_drug_features.shape[0] - 1
        return (torch.full((max_mol_id + 1, k), -1, dtype=torch.long), torch.zeros((max_mol_id + 1, k), dtype=torch.float32), torch.empty((0, dataset.unique_drug_features.shape[1]), dtype=torch.float32))
    global_to_compact = {int(g): i for (i, g) in enumerate(selected_global.tolist())}
    drug_dim = dataset.unique_drug_features.shape[1]
    external_drug_features = torch.empty((len(selected_global), drug_dim), dtype=torch.float32)
    selected_set = set((int(g) for g in selected_global.tolist()))
    global_offset = 0
    for shard_path in tqdm(shard_paths, desc='loading selected external neighbor features'):
        shard = _load_external_shard(shard_path)
        drug_features = _fit_external_feature_dim(shard['drug_features'].float(), drug_dim)
        shard_size = drug_features.shape[0]
        shard_selected = [g for g in selected_set if global_offset <= g < global_offset + shard_size]
        for g in shard_selected:
            external_drug_features[global_to_compact[g]] = drug_features[g - global_offset]
        global_offset += shard_size
    max_mol_id = dataset.unique_drug_features.shape[0] - 1
    knn_indices = torch.full((max_mol_id + 1, k), -1, dtype=torch.long)
    knn_soft_labels = torch.zeros((max_mol_id + 1, k), dtype=torch.float32)
    compact_ids = torch.full_like(top_global_ids, -1)
    valid = top_global_ids >= 0
    for (row, col) in valid.nonzero(as_tuple=False).tolist():
        compact_ids[row, col] = global_to_compact[int(top_global_ids[row, col])]
    knn_indices[present_mol_ids] = compact_ids
    knn_soft_labels[present_mol_ids] = torch.clamp(top_vals, min=0.0, max=1.0)
    print(f'external SPP KNN ready: {len(present_mol_ids)} query NPs, {len(selected_global)} selected external neighbors')
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save({'k': k, 'min_sim': float(min_sim), 'query_mol_ids': present_mol_ids.cpu(), 'knn_indices': knn_indices.cpu(), 'knn_soft_labels': knn_soft_labels.cpu(), 'external_drug_features': external_drug_features.cpu()}, cache_path)
        print(f'saved external SPP KNN cache: {cache_path}')
    return (knn_indices, knn_soft_labels, external_drug_features)

def soft_positive_propagation_loss(model, dataset, labels, molecule_ids, target_ids, knn_indices, knn_soft_labels, device, external_drug_features=None, eps=1e-08):
    if knn_indices is None or knn_soft_labels is None:
        return labels.float().sum() * 0.0
    anchor_mask = (labels == 0) | (labels == 1)
    if not torch.any(anchor_mask):
        return labels.float().sum() * 0.0
    anchor_mol_ids = molecule_ids[anchor_mask].detach().cpu()
    anchor_target_ids = target_ids[anchor_mask].detach().cpu()
    anchor_labels = labels[anchor_mask].detach().cpu().long()
    neighbor_ids = knn_indices[anchor_mol_ids]
    soft_labels = knn_soft_labels[anchor_mol_ids]
    valid = (neighbor_ids >= 0) & (soft_labels > 0)
    if not torch.any(valid):
        return labels.float().sum() * 0.0
    flat_neighbors = neighbor_ids[valid].long()
    flat_confidence = soft_labels[valid].to(device).clamp(min=0.0, max=1.0)
    repeated_targets = anchor_target_ids[:, None].expand_as(neighbor_ids)[valid].long()
    repeated_labels = anchor_labels[:, None].expand_as(neighbor_ids)[valid].long().to(device)
    if flat_neighbors.numel() < 2:
        return labels.float().sum() * 0.0
    if external_drug_features is None:
        drug_features = dataset.unique_drug_features[flat_neighbors].to(device)
    else:
        drug_features = external_drug_features[flat_neighbors].to(device)
    target_features = dataset.unique_target_features[repeated_targets].to(device)
    pseudo_x = torch.cat([drug_features, target_features], dim=1)
    (pseudo_nodes, pseudo_node_masks) = (None, None)
    if external_drug_features is None and getattr(model, 'use_nafm_attention_pooling', False):
        (pseudo_nodes, pseudo_node_masks) = batch_nafm_nodes(dataset, flat_neighbors, device)
    pseudo_outputs = model(pseudo_x, drug_node_features=pseudo_nodes, drug_node_masks=pseudo_node_masks)
    pseudo_logits = pseudo_outputs['logits'] if isinstance(pseudo_outputs, dict) else pseudo_outputs
    pseudo_log_probs = torch.log_softmax(pseudo_logits, dim=1)
    anchor_one_hot = torch.zeros((repeated_labels.numel(), 2), device=device)
    anchor_one_hot.scatter_(1, repeated_labels.view(-1, 1), 1.0)
    uniform_targets = torch.full_like(anchor_one_hot, 0.5)
    confidence = flat_confidence.view(-1, 1)
    soft_targets = uniform_targets * (1.0 - confidence) + anchor_one_hot * confidence
    per_sample_loss = -(soft_targets * pseudo_log_probs).sum(dim=1)
    class_losses = []
    pos_neighbor_mask = repeated_labels == 1
    neg_neighbor_mask = repeated_labels == 0
    if torch.any(pos_neighbor_mask):
        class_losses.append(per_sample_loss[pos_neighbor_mask].mean())
    if torch.any(neg_neighbor_mask):
        class_losses.append(per_sample_loss[neg_neighbor_mask].mean())
    if not class_losses:
        return labels.float().sum() * 0.0
    return torch.stack(class_losses).mean()

def enhanced_train_model(model, dataset, sample_manager, n_epochs=50, batch_size=64, learning_rate=0.001, contrastive_start_ratio=0.5, device=device, val_dataset=None, test_dataset=None, use_spp=False, spp_weight=0.0, spp_k=5, spp_threshold=0.85, spp_warmup_epochs=10, external_spp_bank_dir=None, external_spp_min_sim=0.0, external_spp_query_chunk_size=256, external_spp_knn_cache=None, use_progressive_selection=False, use_contrastive=False, contrastive_weight=0.5):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if use_contrastive and (not use_progressive_selection):
        print('original ESP-DTI contrastive loss needs easy-sample pools; enabling progressive sample selection.')
        use_progressive_selection = True
    history = {'loss': [], 'cls_loss': [], 'spp_loss': [], 'spp_weight': [], 'contrastive_loss': [], 'accuracy': [], 'remaining_ratio': [], 'threshold': []}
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
    if test_dataset is not None:
        history['test_loss'] = []
        history['test_accuracy'] = []
        history['test_auc'] = []
        history['test_aupr'] = []
        history['test_f1'] = []
    sample_update_epochs = 5
    best_val_auc = 0.0
    best_val_aupr = 0.0
    best_val_f1 = 0.0
    best_val_model_state = None
    best_val_epoch = 0
    best_val_metrics = {}
    best_test_auc = 0.0
    best_test_aupr = 0.0
    best_test_f1 = 0.0
    best_test_model_state = None
    best_test_epoch = 0
    best_test_metrics = {}
    from tqdm import tqdm
    (knn_indices, knn_weights, external_spp_drug_features) = (None, None, None)
    if use_spp:
        if external_spp_bank_dir and external_spp_knn_cache is None:
            data_tag = str(getattr(dataset, 'data_dir', 'dataset')).replace('\\', '_').replace('/', '_')
            cache_name = f'external_spp_knn_{data_tag}_k{spp_k}_min{external_spp_min_sim:.3f}.pt'
            external_spp_knn_cache = os.path.join(external_spp_bank_dir, cache_name)
        shard_ready = external_spp_bank_dir and list((Path(external_spp_bank_dir) / 'shards').glob('shard_*.pt'))
        cache_ready = external_spp_knn_cache and os.path.exists(external_spp_knn_cache)
        if external_spp_bank_dir and (not shard_ready) and (not cache_ready):
            print(f'warning: external SPP bank is not ready: {external_spp_bank_dir}. Fallback to in-dataset SPP.')
            external_spp_bank_dir = None
        if external_spp_bank_dir:
            print(f'building external NaFM contrast-space balanced SPP neighbors: k={spp_k}, bank={external_spp_bank_dir}')
            (knn_indices, knn_weights, external_spp_drug_features) = build_external_spp_knn(dataset, bank_dir=external_spp_bank_dir, k=spp_k, min_sim=external_spp_min_sim, query_chunk_size=external_spp_query_chunk_size, cache_path=external_spp_knn_cache)
        else:
            print(f'building in-dataset NaFM contrast-space balanced SPP neighbors: k={spp_k}, anchor labels with cosine confidence')
            (knn_indices, knn_weights) = build_spp_knn(dataset, k=spp_k, threshold=spp_threshold)
        if knn_indices is None:
            print('warning: SPP disabled because NaFM contrast features are unavailable')
            use_spp = False
    for epoch in range(n_epochs):
        model.train()
        if use_spp and spp_warmup_epochs > 0:
            current_spp_weight = spp_weight * min(1.0, float(epoch + 1) / float(spp_warmup_epochs))
        else:
            current_spp_weight = spp_weight
        running_loss = 0.0
        running_cls_loss = 0.0
        running_spp_loss = 0.0
        running_contrastive_loss = 0.0
        correct = 0
        total = 0
        train_indices = sample_manager.get_training_indices() if use_progressive_selection else list(range(len(dataset)))
        needs_pair_ids = use_spp or getattr(model, 'use_nafm_attention_pooling', False)
        train_subset = PairIdSubset(dataset, train_indices) if needs_pair_ids else Subset(dataset, train_indices)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        remaining_ratio = len(train_indices) / len(dataset)
        history['remaining_ratio'].append(remaining_ratio)
        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{n_epochs}'):
            if needs_pair_ids:
                (X, y, mol_ids, target_ids) = batch
                mol_ids = mol_ids.to(device)
                target_ids = target_ids.to(device)
            else:
                (X, y) = batch
                mol_ids = None
                target_ids = None
            (X, y) = (X.to(device), y.to(device))
            (drug_nodes, drug_node_masks) = (None, None)
            if getattr(model, 'use_nafm_attention_pooling', False):
                (drug_nodes, drug_node_masks) = batch_nafm_nodes(dataset, mol_ids, device)
            optimizer.zero_grad()
            outputs = model(X, drug_node_features=drug_nodes, drug_node_masks=drug_node_masks)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            cls_loss = criterion(logits, y)
            if use_spp:
                spp_loss = soft_positive_propagation_loss(model, dataset, y, mol_ids, target_ids, knn_indices, knn_weights, device, external_drug_features=external_spp_drug_features)
                loss = cls_loss + current_spp_weight * spp_loss
            else:
                spp_loss = cls_loss.detach() * 0.0
                loss = cls_loss
            contrastive_loss = cls_loss.detach() * 0.0
            use_epoch_contrastive = use_contrastive and remaining_ratio <= contrastive_start_ratio
            if use_epoch_contrastive:
                (X_easy, y_easy, X_contrast, y_contrast) = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    (X_easy, y_easy) = (X_easy.to(device), y_easy.to(device))
                    easy_outputs = model(X_easy)
                    if isinstance(easy_outputs, dict):
                        easy_logits = easy_outputs['logits']
                    else:
                        easy_logits = easy_outputs
                    contrastive_loss = criterion(easy_logits, y_easy)
                    loss = loss + contrastive_weight * contrastive_loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            running_cls_loss += cls_loss.item()
            running_spp_loss += spp_loss.item()
            running_contrastive_loss += contrastive_loss.item()
            (_, predicted) = torch.max(logits.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        epoch_loss = running_loss / len(train_loader)
        epoch_cls_loss = running_cls_loss / len(train_loader)
        epoch_spp_loss = running_spp_loss / len(train_loader)
        epoch_contrastive_loss = running_contrastive_loss / len(train_loader)
        epoch_accuracy = correct / total
        history['loss'].append(epoch_loss)
        history['cls_loss'].append(epoch_cls_loss)
        history['spp_loss'].append(epoch_spp_loss)
        history['spp_weight'].append(current_spp_weight if use_spp else 0.0)
        history['contrastive_loss'].append(epoch_contrastive_loss)
        history['accuracy'].append(epoch_accuracy)
        val_metrics = {}
        if val_dataset is not None:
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
            val_metrics = {'loss': val_loss, 'accuracy': val_accuracy, 'auc': val_auc, 'aupr': val_aupr, 'f1': val_f1}
        test_metrics = {}
        if test_dataset is not None:
            (test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1) = evaluate_model(model, test_dataset, criterion, device, batch_size)
            history['test_loss'].append(test_loss)
            history['test_accuracy'].append(test_accuracy)
            history['test_auc'].append(test_auc)
            history['test_aupr'].append(test_aupr)
            history['test_f1'].append(test_f1)
            test_metrics = {'loss': test_loss, 'accuracy': test_accuracy, 'auc': test_auc, 'aupr': test_aupr, 'f1': test_f1}
        log_str = f'Epoch {epoch + 1}/{n_epochs}, Loss: {epoch_loss:.4f} (CLS: {epoch_cls_loss:.4f}, SPP: {epoch_spp_loss:.4f}, ESP: {epoch_contrastive_loss:.4f}), Accuracy: {epoch_accuracy:.4f}, Remaining: {remaining_ratio:.2%}'
        if use_spp:
            log_str += f', SPPw: {current_spp_weight:.4f}'
        if val_dataset is not None:
            log_str += f', Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val AUC: {val_auc:.4f}, Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}'
        if test_dataset is not None:
            log_str += f', Test AUC: {test_auc:.4f}, Test AUPR: {test_aupr:.4f}, Test F1: {test_f1:.4f}'
        print(log_str)
        if val_dataset is not None and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_aupr = val_aupr
            best_val_f1 = val_f1
            best_val_model_state = copy.deepcopy(model.state_dict())
            best_val_epoch = epoch + 1
            best_val_metrics = {'val': val_metrics, 'test': test_metrics if test_dataset is not None else None, 'best_epoch': best_val_epoch}
            print(f'*** 新的最佳验证集模型! Epoch {best_val_epoch}, Val AUC: {best_val_auc:.4f}, Val AUPR: {best_val_aupr:.4f}, Val F1: {best_val_f1:.4f} ***')
        if test_dataset is not None and test_auc > best_test_auc:
            best_test_auc = test_auc
            best_test_aupr = test_aupr
            best_test_f1 = test_f1
            best_test_model_state = copy.deepcopy(model.state_dict())
            best_test_epoch = epoch + 1
            best_test_metrics = {'val': val_metrics if val_dataset is not None else None, 'test': test_metrics, 'best_epoch': best_test_epoch}
            print(f'*** 新的最佳测试集模型! Epoch {best_test_epoch}, Test AUC: {best_test_auc:.4f}, Test AUPR: {best_test_aupr:.4f}, Test F1: {best_test_f1:.4f} ***')
        if use_progressive_selection and (epoch + 1) % sample_update_epochs == 0:
            sample_manager.update_samples(model, device)
            history['threshold'].append(sample_manager.current_threshold)
    result = {'val_model': {'state_dict': best_val_model_state, 'epoch': best_val_epoch, 'metrics': best_val_metrics, 'auc': best_val_auc, 'aupr': best_val_aupr, 'f1': best_val_f1}, 'test_model': {'state_dict': best_test_model_state, 'epoch': best_test_epoch, 'metrics': best_test_metrics, 'auc': best_test_auc, 'aupr': best_test_aupr, 'f1': best_test_f1} if test_dataset is not None else None}
    if best_val_model_state is not None:
        model.load_state_dict(best_val_model_state)
        print(f'\n训练完成! 恢复最佳验证集模型 (Epoch {best_val_epoch})')
        print(f'最佳验证集性能: AUC: {best_val_auc:.4f}, AUPR: {best_val_aupr:.4f}, F1: {best_val_f1:.4f}')
        if test_dataset is not None and best_val_metrics['test'] is not None:
            print(f"对应测试集性能: AUC: {best_val_metrics['test']['auc']:.4f}, AUPR: {best_val_metrics['test']['aupr']:.4f}, F1: {best_val_metrics['test']['f1']:.4f}")
    if test_dataset is not None and best_test_model_state is not None:
        print(f'\n最佳测试集模型 (Epoch {best_test_epoch}):')
        print(f'测试集性能: AUC: {best_test_auc:.4f}, AUPR: {best_test_aupr:.4f}, F1: {best_test_f1:.4f}')
        if val_dataset is not None and best_test_metrics['val'] is not None:
            print(f"对应验证集性能: AUC: {best_test_metrics['val']['auc']:.4f}, AUPR: {best_test_metrics['val']['aupr']:.4f}, F1: {best_test_metrics['val']['f1']:.4f}")
    return (model, history, result)

def enhanced_train_model_with_clip(model, dataset, sample_manager, n_epochs=50, batch_size=64, learning_rate=0.001, contrastive_start_ratio=0.5, device=device, val_dataset=None, test_dataset=None, clip_weight=0.5, use_progressive_selection=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {'loss': [], 'clip_loss': [], 'cls_loss': [], 'accuracy': [], 'remaining_ratio': [], 'threshold': []}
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
    if test_dataset is not None:
        history['test_loss'] = []
        history['test_accuracy'] = []
        history['test_auc'] = []
        history['test_aupr'] = []
        history['test_f1'] = []
    sample_update_epochs = 5
    best_val_auc = 0.0
    best_val_aupr = 0.0
    best_val_f1 = 0.0
    best_val_model_state = None
    best_val_epoch = 0
    best_val_metrics = {}
    best_test_auc = 0.0
    best_test_aupr = 0.0
    best_test_f1 = 0.0
    best_test_model_state = None
    best_test_epoch = 0
    best_test_metrics = {}
    from tqdm import tqdm
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        running_clip_loss = 0.0
        running_cls_loss = 0.0
        correct = 0
        total = 0
        train_indices = sample_manager.get_training_indices() if use_progressive_selection else list(range(len(dataset)))
        use_node_readout = getattr(model, 'use_nafm_attention_pooling', False)
        train_subset = PairIdSubset(dataset, train_indices) if use_node_readout else Subset(dataset, train_indices)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        remaining_ratio = len(train_indices) / len(dataset)
        history['remaining_ratio'].append(remaining_ratio)
        use_contrastive = use_progressive_selection and remaining_ratio <= contrastive_start_ratio
        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{n_epochs}'):
            if use_node_readout:
                (X, y, mol_ids, _) = batch
                (drug_nodes, drug_node_masks) = batch_nafm_nodes(dataset, mol_ids, device)
            else:
                (X, y) = batch
                (drug_nodes, drug_node_masks) = (None, None)
            (X, y) = (X.to(device), y.to(device))
            optimizer.zero_grad()
            outputs = model(X, drug_node_features=drug_nodes, drug_node_masks=drug_node_masks)
            logits = outputs['logits']
            similarity = outputs['similarity']
            cls_loss = criterion(logits, y)
            clip_loss = model.compute_clip_loss(similarity)
            total_loss = cls_loss + clip_weight * clip_loss
            if use_contrastive:
                (X_easy, y_easy, X_contrast, y_contrast) = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    (X_easy, y_easy) = (X_easy.to(device), y_easy.to(device))
                    (X_contrast, y_contrast) = (X_contrast.to(device), y_contrast.to(device))
                    easy_outputs = model(X_easy)
                    if isinstance(easy_outputs, dict):
                        easy_logits = easy_outputs['logits']
                    else:
                        easy_logits = easy_outputs
                    contrast_outputs = model(X_contrast)
                    if isinstance(contrast_outputs, dict):
                        contrast_logits = contrast_outputs['logits']
                    else:
                        contrast_logits = contrast_outputs
                    contrastive_loss = criterion(easy_logits, y_easy)
                    total_loss = total_loss + 0.5 * contrastive_loss
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()
            running_clip_loss += clip_loss.item()
            running_cls_loss += cls_loss.item()
            (_, predicted) = torch.max(logits.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        epoch_loss = running_loss / len(train_loader)
        epoch_clip_loss = running_clip_loss / len(train_loader)
        epoch_cls_loss = running_cls_loss / len(train_loader)
        epoch_accuracy = correct / total
        history['loss'].append(epoch_loss)
        history['clip_loss'].append(epoch_clip_loss)
        history['cls_loss'].append(epoch_cls_loss)
        history['accuracy'].append(epoch_accuracy)
        val_metrics = {}
        if val_dataset is not None:
            (val_loss, val_accuracy, val_auc, fpr, tpr, val_aupr, precision, recall, val_f1) = evaluate_model_with_clip(model, val_dataset, criterion, device, batch_size)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_auc'].append(val_auc)
            history['val_aupr'].append(val_aupr)
            history['val_f1'].append(val_f1)
            history['val_fpr'].append(fpr)
            history['val_tpr'].append(tpr)
            history['val_precision'].append(precision)
            history['val_recall'].append(recall)
            val_metrics = {'loss': val_loss, 'accuracy': val_accuracy, 'auc': val_auc, 'aupr': val_aupr, 'f1': val_f1}
        test_metrics = {}
        if test_dataset is not None:
            (test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1) = evaluate_model_with_clip(model, test_dataset, criterion, device, batch_size)
            history['test_loss'].append(test_loss)
            history['test_accuracy'].append(test_accuracy)
            history['test_auc'].append(test_auc)
            history['test_aupr'].append(test_aupr)
            history['test_f1'].append(test_f1)
            test_metrics = {'loss': test_loss, 'accuracy': test_accuracy, 'auc': test_auc, 'aupr': test_aupr, 'f1': test_f1}
        log_str = f'Epoch {epoch + 1}/{n_epochs}, Loss: {epoch_loss:.4f} (CLS: {epoch_cls_loss:.4f}, CLIP: {epoch_clip_loss:.4f}), Accuracy: {epoch_accuracy:.4f}, Remaining: {remaining_ratio:.2%}'
        if val_dataset is not None:
            log_str += f', Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}, Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}'
        if test_dataset is not None:
            log_str += f', Test AUC: {test_auc:.4f}, Test AUPR: {test_aupr:.4f}, Test F1: {test_f1:.4f}'
        print(log_str)
        if val_dataset is not None and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_aupr = val_aupr
            best_val_f1 = val_f1
            best_val_model_state = copy.deepcopy(model.state_dict())
            best_val_epoch = epoch + 1
            best_val_metrics = {'val': val_metrics, 'test': test_metrics if test_dataset is not None else None, 'best_epoch': best_val_epoch}
            print(f'*** new best validation set model! Epoch {best_val_epoch}, Val AUC: {best_val_auc:.4f}, Val AUPR: {best_val_aupr:.4f}, Val F1: {best_val_f1:.4f} ***')
        if test_dataset is not None and test_auc > best_test_auc:
            best_test_auc = test_auc
            best_test_aupr = test_aupr
            best_test_f1 = test_f1
            best_test_model_state = copy.deepcopy(model.state_dict())
            best_test_epoch = epoch + 1
            best_test_metrics = {'val': val_metrics if val_dataset is not None else None, 'test': test_metrics, 'best_epoch': best_test_epoch}
            print(f'*** new best test set model! Epoch {best_test_epoch}, Test AUC: {best_test_auc:.4f}, Test AUPR: {best_test_aupr:.4f}, Test F1: {best_test_f1:.4f} ***')
        if use_progressive_selection and (epoch + 1) % sample_update_epochs == 0:

            class ModelWrapper:

                def __init__(self, model):
                    self.model = model

                def eval(self):
                    self.model.eval()

                def __call__(self, X):
                    outputs = self.model(X)
                    return outputs['logits']
            model_wrapper = ModelWrapper(model)
            sample_manager.update_samples(model_wrapper, device)
            history['threshold'].append(sample_manager.current_threshold)
    result = {'val_model': {'state_dict': best_val_model_state, 'epoch': best_val_epoch, 'metrics': best_val_metrics, 'auc': best_val_auc, 'aupr': best_val_aupr, 'f1': best_val_f1}, 'test_model': {'state_dict': best_test_model_state, 'epoch': best_test_epoch, 'metrics': best_test_metrics, 'auc': best_test_auc, 'aupr': best_test_aupr, 'f1': best_test_f1} if test_dataset is not None else None}
    if best_val_model_state is not None:
        model.load_state_dict(best_val_model_state)
        print(f'\ntraining finished! restore best validation set model (Epoch {best_val_epoch})')
        print(f'best validation set performance: AUC: {best_val_auc:.4f}, AUPR: {best_val_aupr:.4f}, F1: {best_val_f1:.4f}')
        if test_dataset is not None and best_val_metrics['test'] is not None:
            print(f"corresponding test set performance: AUC: {best_val_metrics['test']['auc']:.4f}, AUPR: {best_val_metrics['test']['aupr']:.4f}, F1: {best_val_metrics['test']['f1']:.4f}")
    if test_dataset is not None and best_test_model_state is not None:
        print(f'\nbest test set model (Epoch {best_test_epoch}):')
        print(f'test set performance: AUC: {best_test_auc:.4f}, AUPR: {best_test_aupr:.4f}, F1: {best_test_f1:.4f}')
        if val_dataset is not None and best_test_metrics['val'] is not None:
            print(f"corresponding validation set performance: AUC: {best_test_metrics['val']['auc']:.4f}, AUPR: {best_test_metrics['val']['aupr']:.4f}, F1: {best_test_metrics['val']['f1']:.4f}")
    return (model, history, result)

def enhanced_main(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, batch_size=64, initial_threshold=0.9, min_threshold=0.6, contrastive_start_ratio=0.5, target_recall_ratio=0.7, use_drug_target=False, data_dir=None, output_dir='picture', learning_rate=0.001, dropout=0.2, hidden_dims=None, use_esm=True, esm_model='esm2_t33_650M_UR50D', use_cross_attention=False, feature_dim=1024, drug_encoder='nafm', nafm_repo='external/NaFM-Official', nafm_ckpt='external/NaFM-Official/NaFM.ckpt', nafm_batch_size=128, nafm_device=None, nafm_cache_dir=None, use_spp=False, spp_weight=0.1, spp_k=5, spp_threshold=0.85, spp_warmup_epochs=10, external_spp_bank_dir=None, external_spp_min_sim=0.0, external_spp_query_chunk_size=256, external_spp_knn_cache=None, use_adapters=False, adapter_bottleneck=256, adapter_type='cnn', use_nafm_attention_pooling=False, use_nafm_token_mixer=False, nafm_token_mixer_dim=256, nafm_token_mixer_heads=4, nafm_token_mixer_layers=1, nafm_max_nodes=64, compact_dim=0, use_progressive_selection=False, use_contrastive=True, contrastive_weight=0.5):
    os.makedirs(output_dir, exist_ok=True)
    if use_contrastive and (not use_progressive_selection):
        print('original ESP-DTI contrastive loss needs easy-sample pools; enabling progressive sample selection.')
        use_progressive_selection = True
    if use_drug_target:
        if data_dir is None:
            raise ValueError('data_dir must be provided when using drug-target dataset')
        train_dataset = DrugTargetDataset(data_dir=data_dir, split='train', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        val_dataset = DrugTargetDataset(data_dir=data_dir, split='valid', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        test_dataset = DrugTargetDataset(data_dir=data_dir, split='test', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        model = DrugTargetNN(input_dim=train_dataset.features.shape[1], hidden_dims=hidden_dims, dropout_rate=dropout, use_cross_attention=use_cross_attention, use_adapters=use_adapters, adapter_bottleneck=adapter_bottleneck, adapter_type=adapter_type, use_nafm_attention_pooling=use_nafm_attention_pooling, use_nafm_token_mixer=use_nafm_token_mixer, nafm_token_mixer_dim=nafm_token_mixer_dim, nafm_token_mixer_heads=nafm_token_mixer_heads, nafm_token_mixer_layers=nafm_token_mixer_layers, compact_dim=compact_dim).to(device)
        print(f'loaded drug-target dataset:')
        print(f'  training set: {len(train_dataset)} samples')
        print(f'  validation set: {len(val_dataset)} samples')
        print(f'  test set: {len(test_dataset)} samples')
        print(f"  feature extraction: {('ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition')}")
        print(f'  drug encoder: {drug_encoder}')
        print(f"  cross attention: {('enabled' if use_cross_attention else 'disabled')}")
        print(f"  progressive easy-sample removal: {('enabled' if use_progressive_selection else 'disabled')}")
        print(f"  lightweight adapters: {('enabled' if use_adapters else 'disabled')}")
        if use_adapters:
            print(f'  drug adapter type: {adapter_type}')
            print(f'  adapter bottleneck: {adapter_bottleneck}')
        print(f"  NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}")
        if use_nafm_attention_pooling:
            print(f'  NaFM max nodes per molecule: {nafm_max_nodes}')
            print(f"  NaFM node token mixer: {('enabled' if use_nafm_token_mixer else 'disabled')}")
            if use_nafm_token_mixer:
                print(f'  token mixer dim: {nafm_token_mixer_dim}, heads: {nafm_token_mixer_heads}, layers: {nafm_token_mixer_layers}')
        print(f'  compact modality dimension: {compact_dim}')
        print(f"  balanced soft neighbor propagation: {('enabled' if use_spp else 'disabled')}")
        if use_spp:
            print(f'  SPP weight: {spp_weight}, k: {spp_k}, anchors: positive and negative, confidence: NaFM cosine similarity')
            print(f'  SPP warm-up epochs: {spp_warmup_epochs}')
            print(f"  external SPP bank: {(external_spp_bank_dir if external_spp_bank_dir else 'disabled')}")
            if external_spp_bank_dir:
                print(f'  external SPP min similarity: {external_spp_min_sim}')
        print(f"  original ESP-DTI contrastive loss: {('enabled' if use_contrastive else 'disabled')}")
        if use_contrastive:
            print(f'  contrastive loss weight: {contrastive_weight}')
    else:
        raise ValueError('enhanced version only supports drug-target dataset')
    sample_manager = ProgressiveSampleManager(train_dataset, initial_threshold=initial_threshold, threshold_decay=0.1, min_threshold=min_threshold, min_remaining_ratio=0.5, target_recall_ratio=target_recall_ratio)
    (model, history, result) = enhanced_train_model(model, train_dataset, sample_manager, n_epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate, contrastive_start_ratio=contrastive_start_ratio, device=device, val_dataset=val_dataset, test_dataset=test_dataset, use_spp=use_spp, spp_weight=spp_weight, spp_k=spp_k, spp_threshold=spp_threshold, spp_warmup_epochs=spp_warmup_epochs, external_spp_bank_dir=external_spp_bank_dir, external_spp_min_sim=external_spp_min_sim, external_spp_query_chunk_size=external_spp_query_chunk_size, external_spp_knn_cache=external_spp_knn_cache, use_progressive_selection=use_progressive_selection, use_contrastive=use_contrastive, contrastive_weight=contrastive_weight)
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    esm_info = esm_model.replace('esm2_', '').replace('_UR50D', '') if use_esm else 'noESM'
    drug_info = drug_encoder
    attn_info = 'with_attn' if use_cross_attention else 'no_attn'
    dataset_name = 'unknown'
    if use_drug_target and data_dir:
        path_parts = data_dir.replace('\\', '/').strip('/').split('/')
        dataset_names = ['bindingdb', 'biosnap', 'celegans', 'human', 'npbind']
        for part in path_parts:
            if part.lower() in dataset_names:
                dataset_name = part
                break
        if len(path_parts) > 1 and path_parts[-1] in ['random', 'cold', 'cluster']:
            dataset_name += f'_{path_parts[-1]}'
    if result['val_model']['state_dict'] is not None:
        val_epoch = result['val_model']['epoch']
        val_auc = result['val_model']['auc']
        val_aupr = result['val_model']['aupr']
        val_f1 = result['val_model']['f1']
        val_model_filename = f'model_val_{dataset_name}_{drug_info}_{esm_info}_{attn_info}_epoch{val_epoch}_auc{val_auc:.4f}_aupr{val_aupr:.4f}_f1{val_f1:.4f}.pth'
        val_model_save_path = os.path.join(output_dir, val_model_filename)
        torch.save({'model_state_dict': result['val_model']['state_dict'], 'dataset': dataset_name, 'drug_encoder': drug_encoder, 'esm_model': esm_model if use_esm else 'None', 'use_cross_attention': use_cross_attention, 'use_progressive_selection': use_progressive_selection, 'use_adapters': use_adapters, 'adapter_bottleneck': adapter_bottleneck if use_adapters else None, 'adapter_type': adapter_type if use_adapters else None, 'use_nafm_attention_pooling': use_nafm_attention_pooling, 'use_nafm_token_mixer': use_nafm_token_mixer, 'nafm_token_mixer_dim': nafm_token_mixer_dim if use_nafm_token_mixer else None, 'nafm_token_mixer_heads': nafm_token_mixer_heads if use_nafm_token_mixer else None, 'nafm_token_mixer_layers': nafm_token_mixer_layers if use_nafm_token_mixer else None, 'nafm_max_nodes': nafm_max_nodes if use_nafm_attention_pooling else None, 'compact_dim': compact_dim, 'use_spp': use_spp, 'spp_weight': spp_weight if use_spp else None, 'spp_k': spp_k if use_spp else None, 'spp_threshold': spp_threshold if use_spp else None, 'best_epoch': val_epoch, 'hidden_dims': hidden_dims, 'dropout': dropout, 'learning_rate': learning_rate, 'initial_threshold': initial_threshold, 'min_threshold': min_threshold, 'contrastive_ratio': contrastive_start_ratio, 'use_contrastive': use_contrastive, 'contrastive_weight': contrastive_weight if use_contrastive else None, 'recall_ratio': target_recall_ratio, 'metrics': result['val_model']['metrics'], 'model_type': 'validation_best'}, val_model_save_path)
        print(f'best validation set model saved to: {val_model_save_path}')
    if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
        test_epoch = result['test_model']['epoch']
        test_auc = result['test_model']['auc']
        test_aupr = result['test_model']['aupr']
        test_f1 = result['test_model']['f1']
        test_model_filename = f'model_test_{dataset_name}_{drug_info}_{esm_info}_{attn_info}_epoch{test_epoch}_auc{test_auc:.4f}_aupr{test_aupr:.4f}_f1{test_f1:.4f}.pth'
        test_model_save_path = os.path.join(output_dir, test_model_filename)
        torch.save({'model_state_dict': result['test_model']['state_dict'], 'dataset': dataset_name, 'drug_encoder': drug_encoder, 'esm_model': esm_model if use_esm else 'None', 'use_cross_attention': use_cross_attention, 'use_progressive_selection': use_progressive_selection, 'use_adapters': use_adapters, 'adapter_bottleneck': adapter_bottleneck if use_adapters else None, 'adapter_type': adapter_type if use_adapters else None, 'use_nafm_attention_pooling': use_nafm_attention_pooling, 'use_nafm_token_mixer': use_nafm_token_mixer, 'nafm_token_mixer_dim': nafm_token_mixer_dim if use_nafm_token_mixer else None, 'nafm_token_mixer_heads': nafm_token_mixer_heads if use_nafm_token_mixer else None, 'nafm_token_mixer_layers': nafm_token_mixer_layers if use_nafm_token_mixer else None, 'nafm_max_nodes': nafm_max_nodes if use_nafm_attention_pooling else None, 'compact_dim': compact_dim, 'use_spp': use_spp, 'spp_weight': spp_weight if use_spp else None, 'spp_k': spp_k if use_spp else None, 'spp_threshold': spp_threshold if use_spp else None, 'best_epoch': test_epoch, 'hidden_dims': hidden_dims, 'dropout': dropout, 'learning_rate': learning_rate, 'initial_threshold': initial_threshold, 'min_threshold': min_threshold, 'contrastive_ratio': contrastive_start_ratio, 'use_contrastive': use_contrastive, 'contrastive_weight': contrastive_weight if use_contrastive else None, 'recall_ratio': target_recall_ratio, 'metrics': result['test_model']['metrics'], 'model_type': 'test_best'}, test_model_save_path)
        print(f'best test set model saved to: {test_model_save_path}')
    summary_filename = f'summary_{dataset_name}_{drug_info}_{esm_info}_{attn_info}.txt'
    summary_path = os.path.join(output_dir, summary_filename)
    with open(summary_path, 'w') as f:
        f.write(f'dataset: {dataset_name}\n')
        f.write(f'drug encoder: {drug_encoder}\n')
        f.write(f"ESM model: {(esm_model if use_esm else 'None')}\n")
        f.write(f"cross attention: {('enabled' if use_cross_attention else 'disabled')}\n")
        f.write(f"progressive easy-sample removal: {('enabled' if use_progressive_selection else 'disabled')}\n")
        f.write(f"lightweight adapters: {('enabled' if use_adapters else 'disabled')}\n")
        if use_adapters:
            f.write(f'drug adapter type: {adapter_type}\n')
            f.write(f'adapter bottleneck: {adapter_bottleneck}\n')
        f.write(f"NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}\n")
        if use_nafm_attention_pooling:
            f.write(f'NaFM max nodes per molecule: {nafm_max_nodes}\n')
            f.write(f"NaFM node token mixer: {('enabled' if use_nafm_token_mixer else 'disabled')}\n")
            if use_nafm_token_mixer:
                f.write(f'NaFM token mixer dim: {nafm_token_mixer_dim}, heads: {nafm_token_mixer_heads}, layers: {nafm_token_mixer_layers}\n')
        f.write(f'compact modality dimension: {compact_dim}\n')
        f.write(f"balanced soft neighbor propagation: {('enabled' if use_spp else 'disabled')}\n")
        if use_spp:
            f.write(f'SPP weight: {spp_weight}\n')
            f.write(f'SPP k: {spp_k}\n')
            f.write(f'SPP warm-up epochs: {spp_warmup_epochs}\n')
            f.write('SPP anchors: positive and negative; confidence: NaFM cosine similarity\n')
        f.write(f"original ESP-DTI contrastive loss: {('enabled' if use_contrastive else 'disabled')}\n")
        if use_contrastive:
            f.write(f'contrastive loss weight: {contrastive_weight}\n')
        f.write(f'hidden layer dimensions: {hidden_dims}\n')
        f.write(f'dropout rate: {dropout}\n')
        f.write(f'learning rate: {learning_rate}\n')
        f.write(f'initial threshold: {initial_threshold}\n')
        f.write(f'minimum threshold: {min_threshold}\n')
        f.write(f'contrastive learning start ratio: {contrastive_start_ratio}\n')
        f.write(f'target recall ratio: {target_recall_ratio}\n')
        if result['val_model']['state_dict'] is not None:
            f.write(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):\n")
            if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
                val_metrics = result['val_model']['metrics']['val']
                f.write(f'  validation set performance:\n')
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
            if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
                test_metrics = result['val_model']['metrics']['test']
                f.write(f'  corresponding test set performance:\n')
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
        if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
            f.write(f"\nbest test set model (Epoch {result['test_model']['epoch']}):\n")
            if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
                test_metrics = result['test_model']['metrics']['test']
                f.write(f'  test set performance:\n')
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
            if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
                val_metrics = result['test_model']['metrics']['val']
                f.write(f'  corresponding validation set performance:\n')
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
    print(f'summary of running results saved to: {summary_path}')
    print(f'\n=== final performance summary (dataset: {dataset_name}) ===')
    print(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):")
    if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
        val_metrics = result['val_model']['metrics']['val']
        print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
        test_metrics = result['val_model']['metrics']['test']
        print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
    if result['test_model'] is not None:
        print(f"\nbest test set model (Epoch {result['test_model']['epoch']}):")
        if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
            test_metrics = result['test_model']['metrics']['test']
            print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
        if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
            val_metrics = result['test_model']['metrics']['val']
            print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    print(f'\ntraining parameters:')
    print(f'  training epochs: {n_epochs}')
    print(f'  batch size: {batch_size}')
    print(f'  initial threshold: {initial_threshold}')
    print(f'  minimum threshold: {min_threshold}')
    print(f'  contrastive learning start ratio: {contrastive_start_ratio}')
    print(f'  target recall ratio: {target_recall_ratio}')
    if use_esm:
        print(f'  protein feature extraction: ESM2 ({esm_model})')
    print(f'  drug feature extraction: {drug_encoder}')
    print(f"  progressive easy-sample removal: {('enabled' if use_progressive_selection else 'disabled')}")
    print(f"  lightweight adapters: {('enabled' if use_adapters else 'disabled')}")
    if use_adapters:
        print(f'  drug adapter type: {adapter_type}')
        print(f'  adapter bottleneck: {adapter_bottleneck}')
    print(f"  NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}")
    if use_nafm_attention_pooling:
        print(f'  NaFM max nodes per molecule: {nafm_max_nodes}')
    print(f'  compact modality dimension: {compact_dim}')
    print(f"  balanced soft neighbor propagation: {('enabled' if use_spp else 'disabled')}")
    if use_spp:
        print(f'  SPP weight: {spp_weight}, k: {spp_k}, anchors: positive and negative, confidence: NaFM cosine similarity')
    if use_cross_attention:
        print(f'  feature fusion method: cross attention')
    print(f'training finished, visualization results saved to {output_dir} folder.')
    return (model, history, result)

def enhanced_main_with_clip(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, batch_size=64, initial_threshold=0.9, min_threshold=0.6, contrastive_start_ratio=0.5, target_recall_ratio=0.7, use_drug_target=False, data_dir=None, output_dir='picture', learning_rate=0.001, dropout=0.2, hidden_dims=None, use_esm=True, esm_model='esm2_t33_650M_UR50D', use_cross_attention=False, use_clip=True, projection_dim=128, clip_weight=0.5, clip_temperature=0.07, feature_dim=1024, drug_encoder='nafm', nafm_repo='external/NaFM-Official', nafm_ckpt='external/NaFM-Official/NaFM.ckpt', nafm_batch_size=128, nafm_device=None, nafm_cache_dir=None, use_adapters=False, adapter_bottleneck=256, adapter_type='cnn', use_nafm_attention_pooling=False, use_nafm_token_mixer=False, nafm_token_mixer_dim=256, nafm_token_mixer_heads=4, nafm_token_mixer_layers=1, nafm_max_nodes=64, compact_dim=0, use_progressive_selection=False):
    os.makedirs(output_dir, exist_ok=True)
    if use_drug_target:
        if data_dir is None:
            raise ValueError('data_dir must be provided when using drug-target dataset')
        train_dataset = DrugTargetDataset(data_dir=data_dir, split='train', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        val_dataset = DrugTargetDataset(data_dir=data_dir, split='valid', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        test_dataset = DrugTargetDataset(data_dir=data_dir, split='test', feature_dim=feature_dim, esm_model=esm_model, use_esm=use_esm, drug_encoder=drug_encoder, nafm_repo=nafm_repo, nafm_ckpt=nafm_ckpt, nafm_batch_size=nafm_batch_size, nafm_device=nafm_device, nafm_cache_dir=nafm_cache_dir, use_nafm_attention_pooling=use_nafm_attention_pooling, nafm_max_nodes=nafm_max_nodes)
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        if use_clip:
            model = CLIPDrugTargetNN(input_dim=train_dataset.features.shape[1], hidden_dims=hidden_dims, dropout_rate=dropout, use_cross_attention=use_cross_attention, projection_dim=projection_dim, clip_temperature=clip_temperature, use_adapters=use_adapters, adapter_bottleneck=adapter_bottleneck, adapter_type=adapter_type, use_nafm_attention_pooling=use_nafm_attention_pooling, use_nafm_token_mixer=use_nafm_token_mixer, nafm_token_mixer_dim=nafm_token_mixer_dim, nafm_token_mixer_heads=nafm_token_mixer_heads, nafm_token_mixer_layers=nafm_token_mixer_layers, compact_dim=compact_dim).to(device)
            print('CLIP enhanced DTI prediction model')
        else:
            model = DrugTargetNN(input_dim=train_dataset.features.shape[1], hidden_dims=hidden_dims, dropout_rate=dropout, use_cross_attention=use_cross_attention, use_adapters=use_adapters, adapter_bottleneck=adapter_bottleneck, adapter_type=adapter_type, use_nafm_attention_pooling=use_nafm_attention_pooling, use_nafm_token_mixer=use_nafm_token_mixer, nafm_token_mixer_dim=nafm_token_mixer_dim, nafm_token_mixer_heads=nafm_token_mixer_heads, nafm_token_mixer_layers=nafm_token_mixer_layers, compact_dim=compact_dim).to(device)
            print('standard DTI prediction model')
        print(f'loaded drug-target dataset:')
        print(f'  training set: {len(train_dataset)} samples')
        print(f'  validation set: {len(val_dataset)} samples')
        print(f'  test set: {len(test_dataset)} samples')
        print(f"  feature extraction: {('ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition')}")
        print(f'  drug encoder: {drug_encoder}')
        print(f"  cross attention: {('enabled' if use_cross_attention else 'disabled')}")
        print(f"  lightweight adapters: {('enabled' if use_adapters else 'disabled')}")
        if use_adapters:
            print(f'  drug adapter type: {adapter_type}')
            print(f'  adapter bottleneck: {adapter_bottleneck}')
        print(f"  NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}")
        if use_nafm_attention_pooling:
            print(f'  NaFM max nodes per molecule: {nafm_max_nodes}')
            print(f"  NaFM node token mixer: {('enabled' if use_nafm_token_mixer else 'disabled')}")
            if use_nafm_token_mixer:
                print(f'  token mixer dim: {nafm_token_mixer_dim}, heads: {nafm_token_mixer_heads}, layers: {nafm_token_mixer_layers}')
        print(f'  compact modality dimension: {compact_dim}')
        print(f"  CLIP framework: {('enabled' if use_clip else 'disabled')}")
        if use_clip:
            print(f'  projection dimension: {projection_dim}')
            print(f'  CLIP loss weight: {clip_weight}')
            print(f'  temperature parameter: {clip_temperature}')
    else:
        raise ValueError('enhanced version only supports drug-target dataset')
    sample_manager = ProgressiveSampleManager(train_dataset, initial_threshold=initial_threshold, threshold_decay=0.1, min_threshold=min_threshold, min_remaining_ratio=0.5, target_recall_ratio=target_recall_ratio)
    if use_clip:
        (model, history, result) = enhanced_train_model_with_clip(model, train_dataset, sample_manager, n_epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate, contrastive_start_ratio=contrastive_start_ratio, device=device, val_dataset=val_dataset, test_dataset=test_dataset, clip_weight=clip_weight, use_progressive_selection=use_progressive_selection)
    else:
        (model, history, result) = enhanced_train_model(model, train_dataset, sample_manager, n_epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate, contrastive_start_ratio=contrastive_start_ratio, device=device, val_dataset=val_dataset, test_dataset=test_dataset)
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    clip_info = f'clip{projection_dim}' if use_clip else 'no_clip'
    esm_info = esm_model.replace('esm2_', '').replace('_UR50D', '') if use_esm else 'noESM'
    drug_info = drug_encoder
    attn_info = 'with_attn' if use_cross_attention else 'no_attn'
    dataset_name = 'unknown'
    if use_drug_target and data_dir:
        path_parts = data_dir.replace('\\', '/').strip('/').split('/')
        dataset_names = ['bindingdb', 'biosnap', 'celegans', 'human', 'npbind']
        for part in path_parts:
            if part.lower() in dataset_names:
                dataset_name = part
                break
        if len(path_parts) > 1 and path_parts[-1] in ['random', 'cold', 'cluster']:
            dataset_name += f'_{path_parts[-1]}'
    if result['val_model']['state_dict'] is not None:
        val_epoch = result['val_model']['epoch']
        val_auc = result['val_model']['auc']
        val_aupr = result['val_model']['aupr']
        val_f1 = result['val_model']['f1']
        val_model_filename = f'model_val_{dataset_name}_{drug_info}_{esm_info}_{attn_info}_{clip_info}_epoch{val_epoch}_auc{val_auc:.4f}_aupr{val_aupr:.4f}_f1{val_f1:.4f}.pth'
        val_model_save_path = os.path.join(output_dir, val_model_filename)
        torch.save({'model_state_dict': result['val_model']['state_dict'], 'dataset': dataset_name, 'drug_encoder': drug_encoder, 'esm_model': esm_model if use_esm else 'None', 'use_cross_attention': use_cross_attention, 'use_clip': use_clip, 'use_adapters': use_adapters, 'adapter_bottleneck': adapter_bottleneck if use_adapters else None, 'adapter_type': adapter_type if use_adapters else None, 'use_nafm_attention_pooling': use_nafm_attention_pooling, 'nafm_max_nodes': nafm_max_nodes if use_nafm_attention_pooling else None, 'compact_dim': compact_dim, 'projection_dim': projection_dim if use_clip else None, 'clip_weight': clip_weight if use_clip else None, 'best_epoch': val_epoch, 'hidden_dims': hidden_dims, 'dropout': dropout, 'learning_rate': learning_rate, 'initial_threshold': initial_threshold, 'min_threshold': min_threshold, 'contrastive_ratio': contrastive_start_ratio, 'recall_ratio': target_recall_ratio, 'metrics': result['val_model']['metrics'], 'model_type': 'validation_best'}, val_model_save_path)
        print(f'best validation set model saved to: {val_model_save_path}')
    if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
        test_epoch = result['test_model']['epoch']
        test_auc = result['test_model']['auc']
        test_aupr = result['test_model']['aupr']
        test_f1 = result['test_model']['f1']
        test_model_filename = f'model_test_{dataset_name}_{drug_info}_{esm_info}_{attn_info}_{clip_info}_epoch{test_epoch}_auc{test_auc:.4f}_aupr{test_aupr:.4f}_f1{test_f1:.4f}.pth'
        test_model_save_path = os.path.join(output_dir, test_model_filename)
        torch.save({'model_state_dict': result['test_model']['state_dict'], 'dataset': dataset_name, 'drug_encoder': drug_encoder, 'esm_model': esm_model if use_esm else 'None', 'use_cross_attention': use_cross_attention, 'use_clip': use_clip, 'use_adapters': use_adapters, 'adapter_bottleneck': adapter_bottleneck if use_adapters else None, 'adapter_type': adapter_type if use_adapters else None, 'use_nafm_attention_pooling': use_nafm_attention_pooling, 'nafm_max_nodes': nafm_max_nodes if use_nafm_attention_pooling else None, 'compact_dim': compact_dim, 'projection_dim': projection_dim if use_clip else None, 'clip_weight': clip_weight if use_clip else None, 'best_epoch': test_epoch, 'hidden_dims': hidden_dims, 'dropout': dropout, 'learning_rate': learning_rate, 'initial_threshold': initial_threshold, 'min_threshold': min_threshold, 'contrastive_ratio': contrastive_start_ratio, 'recall_ratio': target_recall_ratio, 'metrics': result['test_model']['metrics'], 'model_type': 'test_best'}, test_model_save_path)
        print(f'best test set model saved to: {test_model_save_path}')
    summary_filename = f'summary_{dataset_name}_{drug_info}_{esm_info}_{attn_info}_{clip_info}.txt'
    summary_path = os.path.join(output_dir, summary_filename)
    with open(summary_path, 'w') as f:
        f.write(f'dataset: {dataset_name}\n')
        f.write(f'drug encoder: {drug_encoder}\n')
        f.write(f"ESM model: {(esm_model if use_esm else 'None')}\n")
        f.write(f"cross attention: {('enabled' if use_cross_attention else 'disabled')}\n")
        f.write(f"lightweight adapters: {('enabled' if use_adapters else 'disabled')}\n")
        if use_adapters:
            f.write(f'drug adapter type: {adapter_type}\n')
            f.write(f'adapter bottleneck: {adapter_bottleneck}\n')
        f.write(f"NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}\n")
        if use_nafm_attention_pooling:
            f.write(f'NaFM max nodes per molecule: {nafm_max_nodes}\n')
        f.write(f'compact modality dimension: {compact_dim}\n')
        f.write(f"CLIP framework: {('enabled' if use_clip else 'disabled')}\n")
        if use_clip:
            f.write(f'CLIP projection dimension: {projection_dim}\n')
            f.write(f'CLIP loss weight: {clip_weight}\n')
            f.write(f'CLIP temperature parameter: {clip_temperature}\n')
        f.write(f'hidden layer dimensions: {hidden_dims}\n')
        f.write(f'dropout rate: {dropout}\n')
        f.write(f'learning rate: {learning_rate}\n')
        f.write(f'initial threshold: {initial_threshold}\n')
        f.write(f'minimum threshold: {min_threshold}\n')
        f.write(f'contrastive learning start ratio: {contrastive_start_ratio}\n')
        f.write(f'target recall ratio: {target_recall_ratio}\n')
        if result['val_model']['state_dict'] is not None:
            f.write(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):\n")
            if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
                val_metrics = result['val_model']['metrics']['val']
                f.write(f'  validation set performance:\n')
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
            if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
                test_metrics = result['val_model']['metrics']['test']
                f.write(f'  corresponding test set performance:\n')
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
        if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
            f.write(f"\nbest test set model (Epoch {result['test_model']['epoch']}):\n")
            if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
                test_metrics = result['test_model']['metrics']['test']
                f.write(f'  test set performance:\n')
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
            if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
                val_metrics = result['test_model']['metrics']['val']
                f.write(f'  corresponding validation set performance:\n')
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
    print(f'summary of running results saved to: {summary_path}')
    print(f'\n=== final performance summary (dataset: {dataset_name}) ===')
    print(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):")
    if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
        val_metrics = result['val_model']['metrics']['val']
        print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
        test_metrics = result['val_model']['metrics']['test']
        print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
    if result['test_model'] is not None:
        print(f"\nbest test set model (Epoch {result['test_model']['epoch']}):")
        if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
            test_metrics = result['test_model']['metrics']['test']
            print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
        if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
            val_metrics = result['test_model']['metrics']['val']
            print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    print(f'\ntraining parameters:')
    print(f'  training epochs: {n_epochs}')
    print(f'  batch size: {batch_size}')
    print(f'  initial threshold: {initial_threshold}')
    print(f'  minimum threshold: {min_threshold}')
    print(f'  contrastive learning start ratio: {contrastive_start_ratio}')
    print(f'  target recall ratio: {target_recall_ratio}')
    print(f'  drug feature extraction: {drug_encoder}')
    print(f"  protein feature extraction: {('ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition')}")
    print(f"  feature fusion method: {('cross attention' if use_cross_attention else 'simple concatenation')}")
    print(f"  CLIP framework: {('enabled' if use_clip else 'disabled')}")
    if use_clip:
        print(f'  CLIP projection dimension: {projection_dim}')
        print(f'  CLIP loss weight: {clip_weight}')
        print(f'  CLIP temperature parameter: {clip_temperature}')
    print(f"  NaFM frozen attention pooling: {('enabled' if use_nafm_attention_pooling else 'disabled')}")
    if use_nafm_attention_pooling:
        print(f'  NaFM max nodes per molecule: {nafm_max_nodes}')
    print(f'  compact modality dimension: {compact_dim}')
    print(f'training finished, results saved to {output_dir} folder.')
    return (model, history, result)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enhanced Drug-Target Interaction Prediction with Progressive Sample Selection')
    parser.add_argument('--data_dir', type=str, default='npbind/cold', help='Directory containing the drug-target dataset (train/random/test)')
    parser.add_argument('--hidden_dims', type=str, default='512,256,128', help='Hidden dimensions for the neural network, comma-separated')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate for regularization')
    parser.add_argument('--use_cross_attention', action='store_true', default=True, help='Whether to use cross attention mechanism for feature fusion')
    parser.add_argument('--no_cross_attention', dest='use_cross_attention', action='store_false', help='Disable cross attention and use simple concatenation')
    parser.add_argument('--feature_dim', type=int, default=1024, help='Total concatenated feature dimension. Default 1024 keeps 512-d NaFM + 512-d ESM-side features.')
    parser.add_argument('--drug_encoder', type=str, default='nafm', choices=['rdkit', 'nafm'], help='Drug-side feature extractor: RDKit handcrafted features or NaFM graph encoder')
    parser.add_argument('--nafm_repo', type=str, default='external/NaFM-Official', help='Path to the NaFM official repository')
    parser.add_argument('--nafm_ckpt', type=str, default='external/NaFM-Official/NaFM.ckpt', help='Path to NaFM.ckpt. Defaults to <nafm_repo>/NaFM.ckpt')
    parser.add_argument('--nafm_batch_size', type=int, default=128, help='Batch size for NaFM molecular feature extraction')
    parser.add_argument('--nafm_device', type=str, default=None, help='Device for NaFM feature extraction, e.g. cuda or cpu')
    parser.add_argument('--nafm_cache_dir', type=str, default=None, help='Optional cache directory for NaFM molecular features')
    parser.add_argument('--use_adapters', action='store_true', default=False, help='Use lightweight residual adapters on frozen NaFM/ESM features')
    parser.add_argument('--no_adapters', dest='use_adapters', action='store_false', help='Disable lightweight residual adapters')
    parser.add_argument('--adapter_bottleneck', type=int, default=256, help='Bottleneck dimension for lightweight feature adapters')
    parser.add_argument('--adapter_type', type=str, default='cnn', choices=['cnn', 'mlp'], help='Drug-side adapter after NaFM features: cnn latent-channel adapter or mlp residual adapter')
    parser.add_argument('--use_nafm_attention_pooling', action='store_true', default=False, help='Use trainable attention pooling over frozen NaFM node embeddings')
    parser.add_argument('--no_nafm_attention_pooling', dest='use_nafm_attention_pooling', action='store_false', help='Disable trainable attention pooling and use cached NaFM graph-level embeddings')
    parser.add_argument('--use_nafm_token_mixer', action='store_true', default=False, help='Use lightweight self-attention token mixer before NaFM node pooling')
    parser.add_argument('--nafm_token_mixer_dim', type=int, default=256, help='Hidden dimension of the NaFM node token mixer')
    parser.add_argument('--nafm_token_mixer_heads', type=int, default=4, help='Number of attention heads in the NaFM node token mixer')
    parser.add_argument('--nafm_token_mixer_layers', type=int, default=1, help='Number of Transformer encoder layers in the NaFM node token mixer')
    parser.add_argument('--nafm_max_nodes', type=int, default=64, help='Maximum number of NaFM molecular nodes kept for attention pooling')
    parser.add_argument('--compact_dim', type=int, default=0, help='Compact task-space dimension for each modality before classification; 0 keeps raw NaFM/ESM features')
    parser.add_argument('--use_progressive_selection', default=False, help='Enable original progressive easy-sample removal')
    parser.add_argument('--use_contrastive', default=False, help='Enable original ESP-DTI easy-sample contrastive loss')
    parser.add_argument('--no_contrastive', dest='use_contrastive', action='store_false', help='Disable original ESP-DTI easy-sample contrastive loss')
    parser.add_argument('--contrastive_weight', type=float, default=0.5, help='Weight for original ESP-DTI easy-sample contrastive loss')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for optimizer')
    parser.add_argument('--initial_threshold', type=float, default=0.9, help='Initial confidence threshold for sample selection')
    parser.add_argument('--min_threshold', type=float, default=0.5, help='Minimum confidence threshold for sample selection')
    parser.add_argument('--contrastive_ratio', type=float, default=0.5, help='Remaining-sample ratio at which original ESP-DTI contrastive loss starts')
    parser.add_argument('--recall_ratio', type=float, default=0.5, help='Target ratio for sample recall')
    parser.add_argument('--output_dir', type=str, default='drug_target_results', help='Directory to save results and visualizations')
    parser.add_argument('--use_esm', action='store_true', default=True, help='Whether to use ESM2 model for protein feature extraction')
    parser.add_argument('--esm_model', type=str, default='esm2_t12_35M_UR50D', choices=['esm2_t6_8M_UR50D', 'esm2_t12_35M_UR50D', 'esm2_t30_150M_UR50D', 'esm2_t33_650M_UR50D', 'esm2_t36_3B_UR50D'], help='ESM2 model version to use for protein feature extraction')
    parser.add_argument('--use_clip', action='store_true', default=False, help='Whether to use CLIP framework for training')
    parser.add_argument('--projection_dim', type=int, default=128, help='Projection dimension for CLIP')
    parser.add_argument('--clip_weight', type=float, default=0.5, help='Weight for CLIP loss')
    parser.add_argument('--clip_temperature', type=float, default=0.07, help='Temperature parameter for CLIP')
    parser.add_argument('--use_spp', action='store_true', default=True, help='Whether to use NaFM-guided balanced soft neighbor propagation')
    parser.add_argument('--no_spp', dest='use_spp', action='store_false', help='Disable NaFM-guided balanced soft neighbor propagation')
    parser.add_argument('--spp_weight', type=float, default=0.3, help='Weight for balanced SPP loss')
    '\n    0.30 5 Test AUC: 0.7530, Test AUPR: 0.6112, Test F1: 0.6026\n    0.35 5\n    '
    parser.add_argument('--spp_k', type=int, default=5, help='Number of NaFM contrast-space neighbors for SPP')
    parser.add_argument('--spp_threshold', type=float, default=0.85, help='Deprecated; SPP now uses KNN cosine similarity as soft-label confidence')
    parser.add_argument('--spp_warmup_epochs', type=int, default=10, help='Linearly warm up SPP loss weight over this many epochs; 0 disables warm-up')
    parser.add_argument('--external_spp_bank_dir', type=str, default='unlabeled_np/coconut_nafm_bank', help='External unlabeled NP NaFM bank directory. If set, SPP uses external KNN instead of in-dataset KNN.')
    parser.add_argument('--external_spp_min_sim', type=float, default=0.0, help='Minimum cosine similarity for external SPP neighbors; 0 keeps all positive similarities.')
    parser.add_argument('--external_spp_query_chunk_size', type=int, default=256, help='Query chunk size when building external SPP KNN from static shards.')
    parser.add_argument('--external_spp_knn_cache', type=str, default=None, help='Optional path for cached external SPP KNN table.')
    args = parser.parse_args()
    args.data_dir = resolve_project_path(args.data_dir)
    args.nafm_repo = resolve_project_path(args.nafm_repo)
    args.nafm_ckpt = resolve_project_path(args.nafm_ckpt)
    args.nafm_cache_dir = resolve_project_path(args.nafm_cache_dir)
    args.external_spp_bank_dir = resolve_project_path(args.external_spp_bank_dir)
    args.external_spp_knn_cache = resolve_project_path(args.external_spp_knn_cache)
    if isinstance(args.external_spp_bank_dir, str) and (not args.external_spp_bank_dir.strip()):
        args.external_spp_bank_dir = None
    os.makedirs(args.output_dir, exist_ok=True)
    hidden_dims = [int(dim) for dim in args.hidden_dims.split(',')]
    print('Running enhanced drug-target interaction prediction with parameters:')
    for (arg, value) in vars(args).items():
        print(f'  {arg}: {value}')
    if args.use_clip:
        (model, history, best_metrics) = enhanced_main_with_clip(use_drug_target=True, data_dir=args.data_dir, n_epochs=args.epochs, batch_size=args.batch_size, initial_threshold=args.initial_threshold, min_threshold=args.min_threshold, contrastive_start_ratio=args.contrastive_ratio, target_recall_ratio=args.recall_ratio, output_dir=args.output_dir, learning_rate=args.learning_rate, dropout=args.dropout, hidden_dims=hidden_dims, feature_dim=args.feature_dim, use_esm=args.use_esm, esm_model=args.esm_model, use_cross_attention=args.use_cross_attention, use_clip=args.use_clip, projection_dim=args.projection_dim, clip_weight=args.clip_weight, clip_temperature=args.clip_temperature, drug_encoder=args.drug_encoder, nafm_repo=args.nafm_repo, nafm_ckpt=args.nafm_ckpt, nafm_batch_size=args.nafm_batch_size, nafm_device=args.nafm_device, nafm_cache_dir=args.nafm_cache_dir, use_adapters=args.use_adapters, adapter_bottleneck=args.adapter_bottleneck, adapter_type=args.adapter_type, use_nafm_attention_pooling=args.use_nafm_attention_pooling, use_nafm_token_mixer=args.use_nafm_token_mixer, nafm_token_mixer_dim=args.nafm_token_mixer_dim, nafm_token_mixer_heads=args.nafm_token_mixer_heads, nafm_token_mixer_layers=args.nafm_token_mixer_layers, nafm_max_nodes=args.nafm_max_nodes, compact_dim=args.compact_dim, use_progressive_selection=args.use_progressive_selection)
    else:
        (model, history, best_metrics) = enhanced_main(use_drug_target=True, data_dir=args.data_dir, n_epochs=args.epochs, batch_size=args.batch_size, initial_threshold=args.initial_threshold, min_threshold=args.min_threshold, contrastive_start_ratio=args.contrastive_ratio, target_recall_ratio=args.recall_ratio, output_dir=args.output_dir, learning_rate=args.learning_rate, dropout=args.dropout, hidden_dims=hidden_dims, feature_dim=args.feature_dim, use_esm=args.use_esm, esm_model=args.esm_model, use_cross_attention=args.use_cross_attention, drug_encoder=args.drug_encoder, nafm_repo=args.nafm_repo, nafm_ckpt=args.nafm_ckpt, nafm_batch_size=args.nafm_batch_size, nafm_device=args.nafm_device, nafm_cache_dir=args.nafm_cache_dir, use_spp=args.use_spp, spp_weight=args.spp_weight, spp_k=args.spp_k, spp_threshold=args.spp_threshold, spp_warmup_epochs=args.spp_warmup_epochs, external_spp_bank_dir=args.external_spp_bank_dir, external_spp_min_sim=args.external_spp_min_sim, external_spp_query_chunk_size=args.external_spp_query_chunk_size, external_spp_knn_cache=args.external_spp_knn_cache, use_adapters=args.use_adapters, adapter_bottleneck=args.adapter_bottleneck, adapter_type=args.adapter_type, use_nafm_attention_pooling=args.use_nafm_attention_pooling, use_nafm_token_mixer=args.use_nafm_token_mixer, nafm_token_mixer_dim=args.nafm_token_mixer_dim, nafm_token_mixer_heads=args.nafm_token_mixer_heads, nafm_token_mixer_layers=args.nafm_token_mixer_layers, nafm_max_nodes=args.nafm_max_nodes, compact_dim=args.compact_dim, use_progressive_selection=args.use_progressive_selection, use_contrastive=args.use_contrastive, contrastive_weight=args.contrastive_weight)
    print(f'Training complete. Results saved to {args.output_dir}')
