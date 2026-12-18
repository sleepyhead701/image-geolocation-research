"""Read released metadata and tensor factors without executing archive code."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import pickletools
import statistics
import zipfile


def canonical(state):
    result = {}
    for key, value in state.items():
        while key.startswith('base_model.model.'):
            key = key[len('base_model.model.'):]
        if key in result:
            raise ValueError('Ambiguous adapter wrapper prefix')
        result[key] = value
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapters', type=Path, required=True)
    args = p.parse_args()
    import torch
    root = args.adapters
    raw_a = torch.load(root/'train_reason/adapter_model.bin', map_location='cpu', weights_only=True)
    raw_b = torch.load(root/'train_loc/adapter_model.bin', map_location='cpu', weights_only=True)
    a, b = canonical(raw_a), canonical(raw_b)
    if set(a) != set(b):
        raise ValueError('Adapter targets differ after wrapper-prefix normalization')
    rows = []
    for key, x in a.items():
        y = b[key]
        u, v = x.float().flatten(), y.float().flatten()
        nx, ny = u.norm(), v.norm()
        rows.append({'key': key, 'kind': 'A' if 'lora_A' in key else 'B',
                     'identical_after_cast': torch.equal(x.to(y.dtype), y),
                     'cosine': float(torch.dot(u,v)/(nx*ny)) if nx>0 and ny>0 else None})
    report = {'tensor_count': len(rows), 'raw_reason_key_example': next(iter(raw_a)),
              'raw_location_key_example': next(iter(raw_b)), 'factor_groups': {}}
    for kind in ('A', 'B'):
        items = [r for r in rows if r['kind']==kind]
        cos = [r['cosine'] for r in items if r['cosine'] is not None]
        report['factor_groups'][kind] = {'tensors': len(items),
            'identical_after_cast': sum(r['identical_after_cast'] for r in items),
            'mean_cosine': statistics.mean(cos), 'min_cosine': min(cos), 'max_cosine': max(cos)}
    metadata = {}
    for name in ('train_reason', 'train_loc'):
        with zipfile.ZipFile(root/(name+'.zip')) as z:
            metadata[name] = {'README': z.read(name+'/README.md').decode(errors='replace'),
                'tokenizer_config': json.loads(z.read(name+'/tokenizer_config.json')),
                'vocab_sha256': hashlib.sha256(z.read(name+'/qwen.tiktoken')).hexdigest(),
                'tokenizer_code_sha256': hashlib.sha256(z.read(name+'/tokenization_qwen.py')).hexdigest()}
            raw = z.read(name+'/training_args.bin')
            if zipfile.is_zipfile(io.BytesIO(raw)):
                with zipfile.ZipFile(io.BytesIO(raw)) as q:
                    pkl = q.read(next(n for n in q.namelist() if n.endswith('/data.pkl')))
                    ops = list(pickletools.genops(pkl))  # Static inspection, never unpickle.
                    wanted = {'output_dir','run_name','bf16','fp16','num_train_epochs','learning_rate',
                              'per_device_train_batch_size','gradient_accumulation_steps'}
                    found = {}
                    for i, (op, arg, pos) in enumerate(ops):
                        if isinstance(arg,str) and arg in wanted:
                            values = [{'op':o.name,'value':v} for o,v,_ in ops[i+1:i+5]
                                      if o.name not in {'BINPUT','MEMOIZE','LONG_BINPUT'}]
                            found[arg] = values[:2]
                    metadata[name]['training_args_static_fields'] = found
    report['metadata'] = metadata
    print(json.dumps(report))


if __name__ == '__main__':
    main()
