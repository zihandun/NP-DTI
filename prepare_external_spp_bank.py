import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from npdti_model import NaFMFeatureExtractor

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

def count_csv_rows(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return max(0, sum((1 for _ in f)) - 1)

def read_chunks(path, chunk_size, max_rows=None):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        required = {'id', 'smiles'}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f'input CSV must contain columns {sorted(required)}, missing {sorted(missing)}')
        (ids, smiles) = ([], [])
        seen = 0
        for row in reader:
            if max_rows is not None and seen >= max_rows:
                break
            seen += 1
            smi = (row.get('smiles') or '').strip()
            mol_id = (row.get('id') or f'mol_{seen}').strip()
            if not smi:
                continue
            ids.append(mol_id)
            smiles.append(smi)
            if len(smiles) >= chunk_size:
                yield (ids, smiles)
                (ids, smiles) = ([], [])
        if smiles:
            yield (ids, smiles)

def atomic_torch_save(obj, path):
    tmp_path = f'{path}.tmp'
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)

def main():
    parser = argparse.ArgumentParser(description='Extract static NaFM features for external SPP KNN bank.')
    parser.add_argument('--input', default='unlabeled_np/coconut_unlabeled_clean.csv', help='Clean unlabeled NP CSV with columns id,smiles.')
    parser.add_argument('--output_dir', default='unlabeled_np/coconut_nafm_bank', help='Directory for shard files and metadata.')
    parser.add_argument('--nafm_repo', default='external/NaFM-Official')
    parser.add_argument('--nafm_ckpt', default='external/NaFM-Official/NaFM.ckpt')
    parser.add_argument('--feature_dim', type=int, default=512, help='NaFM graph feature dimension used by the DTI model drug side.')
    parser.add_argument('--nafm_batch_size', type=int, default=128, help='PyG batch size inside NaFM extraction.')
    parser.add_argument('--chunk_size', type=int, default=4096, help='Number of molecules per saved shard.')
    parser.add_argument('--device', default=None, help='cuda, cpu, or empty for auto.')
    parser.add_argument('--resume', action='store_true', help='Skip shards that already exist.')
    parser.add_argument('--max_rows', type=int, default=None, help='Optional smoke-test limit.')
    args = parser.parse_args()
    args.input = resolve_project_path(args.input)
    args.output_dir = resolve_project_path(args.output_dir)
    args.nafm_repo = resolve_project_path(args.nafm_repo)
    args.nafm_ckpt = resolve_project_path(args.nafm_ckpt)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    shard_dir = output_dir / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    total_rows = count_csv_rows(input_path)
    if args.max_rows is not None:
        total_rows = min(total_rows, args.max_rows)
    config = {'input': str(input_path), 'output_dir': str(output_dir), 'nafm_repo': args.nafm_repo, 'nafm_ckpt': args.nafm_ckpt, 'feature_dim': args.feature_dim, 'contrast_dim': 256, 'nafm_batch_size': args.nafm_batch_size, 'chunk_size': args.chunk_size, 'max_rows': args.max_rows, 'total_input_rows': total_rows, 'format': {'ids': 'list[str]', 'smiles': 'list[str]', 'drug_features': 'float32 tensor [n, feature_dim]', 'contrast_features': 'float32 tensor [n, 256], L2-normalized'}}
    with open(output_dir / 'bank_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    extractor = NaFMFeatureExtractor(repo_path=args.nafm_repo, checkpoint_path=args.nafm_ckpt, output_dim=args.feature_dim, batch_size=args.nafm_batch_size, device=args.device)
    total_kept = 0
    total_skipped_shards = 0
    total_written_shards = 0
    pbar = tqdm(total=total_rows, desc='COCONUT rows', unit='mol')
    for (shard_idx, (ids, smiles)) in enumerate(read_chunks(input_path, args.chunk_size, args.max_rows)):
        shard_path = shard_dir / f'shard_{shard_idx:06d}.pt'
        if args.resume and shard_path.exists():
            try:
                cached = torch.load(shard_path, map_location='cpu', weights_only=False)
                n_cached = len(cached.get('smiles', []))
            except Exception:
                n_cached = len(smiles)
            total_kept += n_cached
            total_skipped_shards += 1
            pbar.update(len(smiles))
            continue
        (drug_features, contrast_features) = extractor.encode(smiles, cache_dir=None, return_contrast=True, contrast_cache_dir=None)
        drug_features = np.asarray(drug_features, dtype=np.float32)
        contrast_features = np.asarray(contrast_features, dtype=np.float32)
        shard = {'shard_index': shard_idx, 'ids': ids, 'smiles': smiles, 'drug_features': torch.from_numpy(drug_features), 'contrast_features': torch.from_numpy(contrast_features)}
        atomic_torch_save(shard, shard_path)
        total_kept += len(smiles)
        total_written_shards += 1
        pbar.update(len(smiles))
        pbar.set_postfix({'written': total_written_shards, 'skipped': total_skipped_shards, 'kept': total_kept})
    pbar.close()
    summary = {'total_rows_seen': total_rows, 'total_molecules_saved_or_skipped': total_kept, 'written_shards': total_written_shards, 'skipped_shards': total_skipped_shards, 'shard_dir': str(shard_dir)}
    with open(output_dir / 'bank_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('\nfinished external NaFM bank extraction')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
