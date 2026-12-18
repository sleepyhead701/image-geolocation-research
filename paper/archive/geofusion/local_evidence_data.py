"""Audited frozen features for GeoGuessr and the existing OSV spatial subset."""
from pathlib import Path
import json

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json
from .cache import canonical_hash
from .discriminative_local import lme
from .discriminative_local_study import load_split, records_for, verify_inputs
from .foundation_train import CountryHead
from .fulltrain_dense_study import load_heads
from .geobench_train import MANIFEST, verify_split


class GeoFrozenData:
    def __init__(self, config, output):
        self.config = config
        self.labels, self.rows, self.support, _ = verify_split(Path(config['prepared']))
        self.proof = verify_inputs(config, self.labels, self.rows)
        self.manifest = MANIFEST
        self.counts = np.bincount([int(r['label_id']) for r in self.rows if r['split']=='train'],
                                  minlength=len(self.labels))
        self.cohorts = np.array([int(r['unique_images']) for r in self.support])
        self.protocol = {'dataset':'GeoGuessr', 'fixed_global_candidates':10, 'final_predictions':5,
                         'train_val_test':{s:sum(r['split']==s for r in self.rows) for s in ('train','val','test')},
                         'dense':'Frozen uniform dense score on validation/test; no dense feature train cache',
                         'training_objective':'Covered-candidate LA-CE on G + 0.9*P; dense omitted from gate training only',
                         'baseline':'Frozen 65.727508% three-seed reference'}

    def heads(self, seed):
        return load_heads(Path(self.config['base_run']), seed, self.labels, torch.device('cpu'))[:2]

    def load(self, seed, split):
        ids, records = records_for(self.rows, split)
        folder = Path(self.config['base_run'])/f'seed_{seed}/features'
        crops = np.load(folder/'crops.npy', mmap_mode='r')[ids].copy()
        gx = np.load(folder/'global.npy', mmap_mode='r')[ids].copy()
        head, local = self.heads(seed)
        if split != 'train':
            result = load_split(self.config, seed, split, self.labels, self.rows)
        else:
            result = feature_table(gx, crops, records, head, local, 0., 0.)
        result.update(crops=crops, global_features=gx)
        return result

    def unchanged(self):
        return verify_inputs(self.config, self.labels, self.rows) == self.proof


@torch.no_grad()
def feature_table(gx, crops, records, head, local, local_weight, beta=0.):
    chunks, global_parts = [], []
    for start in range(0,len(gx),2048):
        x = torch.from_numpy(crops[start:start+2048])
        chunks.append(local(x.reshape(-1,x.shape[-1])).reshape(len(x),4,-1).numpy())
        global_parts.append(head(torch.from_numpy(gx[start:start+2048])).numpy())
    all_global = np.concatenate(global_parts)
    candidates = np.argsort(-all_global, axis=1, kind='stable')[:,:10]
    logits = np.take_along_axis(np.concatenate(chunks), candidates[:,None,:], axis=2).astype(np.float64)
    g = np.take_along_axis(all_global, candidates, axis=1).astype(np.float64)
    local_score = lme(logits)
    return dict(global_features=gx, crops=crops, global_logits_all=all_global, logits=logits,
                **{'global':g}, candidates=candidates, old_lme=local_score,
                baseline=g+local_weight*local_score, dense=np.zeros_like(g), base_lambda=local_weight,
                base_beta=beta, records=records, y=np.array([int(r['label_id']) for r in records]),
                provenance={'paths_sha256':canonical_hash([r['relative_path'] for r in records])})


class OsvFrozenData:
    """Method replication on 100k/10k/10k OSV data, not the whole five-million set.

    No existing uniform dense head is available. Beta is explicitly zero in all
    arms, and the matched baseline and proposed methods share the legacy views.
    This preserves the old checkpoint/cache preprocessing, including its masks;
    it is not represented as a corrected OSV encoder or a full-pipeline replica.
    """
    def __init__(self, config, output):
        from .osv_pretrained_train import read_protocol
        from .osv_best_train import validate_disjoint
        self.config, self.output = config, Path(output)
        self.base = Path(config['base_run'])
        proof, self.labels, self.rows, test, self.support, counts = read_protocol(Path(config['prepared']))
        validate_disjoint(self.rows, test)
        self.test = [dict(r, split='test', relative_path='osv_test/'+r['relative_path']) for r in test]
        self.counts = counts.numpy()
        self.cohorts = np.array([int(r['unique_images']) for r in self.support])
        self.manifest = proof['sha256']['test.csv']
        self.prepared_sha256 = file_sha256(Path(config['prepared'])/'complete.json')
        self.proof = self.verify()
        self.protocol = {'dataset':'OSV-5M spatial 100k subset', 'train_val_test':proof['split_counts'],
                         'full_5m_dataset':False,'fixed_global_candidates':10,'final_predictions':5,
                         'geoguessr_weights_or_images':False,'gate_training':'OSV train only; fresh per seed',
                         'dense':'No compatible OSV uniform-dense checkpoint; beta=0 for every arm',
                         'views':'Existing OSV-native checkpoint protocol: footer redaction plus legacy GeoGuessr UI masks',
                         'baseline':'Matched frozen OSV G+lambda*LME, global Top10; old reported baseline was Top5',
                         'cohorts':'Original GeoGuessr unique-image counts are metadata, not OSV rarity; also report actual OSV train counts'}

    def verify(self):
        proof = {}
        if load_json(self.base/'complete.json')['geoguessr_checkpoints_loaded']:
            raise ValueError('OSV must have independent OSV-only initialization')
        native=Path(self.config['native_model'])
        original=load_json(native/'verified_weights.json')
        for name,wanted in original['sha256'].items():
            if file_sha256(native/name)!=wanted:raise ValueError('OSV native model changed')
        for seed in (406,407,408):
            folder = self.base/f'seed_{seed}'
            complete = load_json(folder/'complete.json')
            if complete['initialization']!='original-streetclip-pretrained-osv-only':
                raise ValueError('Wrong OSV initialization')
            if complete['pretrained']!=original:raise ValueError('OSV pretrained origin differs')
            init=load_json(folder/'initialization.json')
            if init['prepared_sha256']!=self.prepared_sha256 or init['geoguessr_checkpoints_loaded']:
                raise ValueError('OSV checkpoint was trained on another protocol')
            selected = load_json(folder/'selected_by_validation.json')
            paths = dict(complete['checkpoint_sha256'])
            cache = load_json(folder/'adapted_features/complete.json')
            spec=load_json(folder/'adapted_features/spec.json')
            if (spec['global_sha256']!=complete['global']['checkpoint_sha256'] or
                spec['prepared_sha256']!=self.prepared_sha256 or spec['seed']!=seed):
                raise ValueError('OSV cache has another encoder or split')
            paths.update({'adapted_features/'+n:sha for n,sha in cache['sha256'].items()})
            if cache['images']!=110000:
                raise ValueError('Unexpected OSV train/validation cache')
            for name, wanted in paths.items():
                actual = file_sha256(folder/name)
                if actual != wanted:
                    raise ValueError('OSV checkpoint or cache changed: '+name)
                proof[f'{seed}/{name}'] = actual
            if selected['test_used_for_selection']:
                raise ValueError('Existing OSV heads used test selection')
            if load_json(folder/'adapted_features/paths.json') != [r['relative_path'] for r in self.rows]:
                raise ValueError('OSV feature rows differ')
        return proof

    def heads(self, seed):
        folder = self.base/f'seed_{seed}'
        g = torch.load(folder/'global/best.pt',map_location='cpu',weights_only=True)
        l = torch.load(folder/'local/best.pt',map_location='cpu',weights_only=True)
        if g['spec']['outputs']!=self.labels or g['spec']['seed']!=seed:
            raise ValueError('OSV head label order or seed changed')
        head, local = CountryHead(768,len(self.labels)), CountryHead(768,len(self.labels))
        head.load_state_dict(g['head']);local.load_state_dict(l['model'])
        return head.eval().requires_grad_(False), local.eval().requires_grad_(False)

    def load_encoder(self, seed, device):
        from .foundation_backbones import load_encoder
        from .streetclip_adapt import attach_lora, restore_adapters

        folder = self.base/f'seed_{seed}'
        checkpoint = torch.load(folder/'global/best.pt',map_location='cpu',weights_only=True)
        model,processor = load_encoder('streetclip',Path(self.config['native_model']),device)
        attach_lora(model, checkpoint['spec']['lora'])
        restore_adapters(model, checkpoint['adapters'])
        return model.eval().requires_grad_(False), processor

    def extract_test(self, seed):
        from .osv_adapt import build_feature_cache

        device = torch.device('cuda')
        model,processor = self.load_encoder(seed, device)
        head,_ = self.heads(seed);head = head.to(device)
        cache = self.output/f'seed_{seed}/osv_test_features'
        build_feature_cache(cache,self.base/'input_bridge',self.test,model,head,processor,device,
                            {'study':'local-evidence-osv-test-v1','seed':seed,'manifest_sha256':self.manifest,
                             'global_checkpoint_sha256':self.proof[f'{seed}/global/best.pt'],
                             'same_legacy_views_as_train_cache':True},batch_size=8,workers=4)
        del model,processor,head;torch.cuda.empty_cache()
        return cache

    def load(self, seed, split):
        if split=='test':
            if not (self.output/'all_seeds_sealed_before_test.json').exists():
                raise ValueError('Seal every learned arm and seed before OSV test extraction')
            cache = self.extract_test(seed)
            records = self.test
            ids = np.arange(len(records))
        else:
            cache = self.base/f'seed_{seed}/adapted_features'
            ids, records = records_for(self.rows,split)
        gx = np.load(cache/'global.npy',mmap_mode='r')[ids].copy()
        crops = np.load(cache/'crops.npy',mmap_mode='r')[ids].copy()
        head,local = self.heads(seed)
        weight = load_json(self.base/f'seed_{seed}/selected_by_validation.json')['local']['weight']
        result = feature_table(gx,crops,records,head,local,weight)
        result['provenance'].update(dataset='OSV spatial subset', seed=seed, split=split,
                                    no_dense_head=True, legacy_views_preserved=True)
        return result

    def unchanged(self):
        return self.verify() == self.proof
