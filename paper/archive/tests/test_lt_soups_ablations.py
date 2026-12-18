import copy
from pathlib import Path

import pytest
import torch

from geobaseline.io import load_json
from geofusion.lt_soups_ablations import validate_ablation,verify_identity
from geofusion.lt_soups_math import lora_deltas


def test_random_is_only_sampling_change_and_full_is_all_data_identity():
    root=Path(__file__).resolve().parents[1]
    ref=load_json(root/'configs/lt_soups_classifier_tau05.json')
    random=load_json(root/'configs/lt_soups_random_tau05.json')
    full=load_json(root/'configs/lt_soups_full_train_ema_tau05.json')
    validate_ablation('random',random,ref,8407)
    validate_ablation('full_train',full,ref,8407)
    bad=copy.deepcopy(random);bad['finetune']['tau']=.5
    with pytest.raises(ValueError):validate_ablation('random',bad,ref,8407)
    bad=copy.deepcopy(full);bad['caps']=[1024]
    with pytest.raises(ValueError):validate_ablation('full_train',bad,ref,8407)
    bad=copy.deepcopy(full);bad['merge']['old_weights']=[.3]
    with pytest.raises(ValueError):validate_ablation('full_train',bad,ref,8407)


def test_single_model_identity_cannot_silently_shrink_or_average(tmp_path):
    config={'caps':[4],'lora':{'rank':2,'alpha':4}}
    p=tmp_path/'members/cap_4_member_0/finetune';p.mkdir(parents=True)
    adapters={'layer.lora_a.weight':torch.randn(2,3),'layer.lora_b.weight':torch.randn(3,2)}
    head={'linear.weight':torch.randn(5,3)}
    torch.save({'adapters':adapters,'head':head},p/'best.pt')
    merged={'deltas':lora_deltas(adapters,config['lora']),'head':head,
            'selected':{'old_weight':0.},'members':[{}]}
    torch.save(merged,tmp_path/'merged.pt')
    assert verify_identity(tmp_path,config)['identity_verified']
    merged['deltas']={k:v*.7 for k,v in merged['deltas'].items()}
    torch.save(merged,tmp_path/'merged.pt')
    with pytest.raises(ValueError):verify_identity(tmp_path,config)
