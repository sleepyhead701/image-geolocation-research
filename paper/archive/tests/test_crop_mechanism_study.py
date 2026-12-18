import numpy as np
from PIL import Image
import pytest
import torch

from geofusion.crop_mechanism_encoder import encode_rendered
from geofusion.crop_mechanism_study import cohort_indices, evaluate_split, seal_plan
from geofusion.crop_mechanism_views import (ARMS, CANVAS, OBJECT_ARMS, native_scale_geometry, patch_area,
                                           render_object_controls, render_quadrants, scale_summary)
from geofusion.streetclip_views import image_canvas, overlapping_tiles


def source(width=400,height=175):
    return Image.fromarray(np.random.default_rng(179).integers(0,256,(height,width,3),dtype=np.uint8))


def pixels(view):
    return np.asarray(view.image.crop(view.core))


def test_native_replay_and_scale_ratios_for_two_aspects():
    fill = (123,117,104)
    image = source(1280,560)
    views = render_quadrants(image,ARMS['native_e2'],fill)
    for actual, tile in zip(views,overlapping_tiles(image)):
        np.testing.assert_array_equal(actual.image,image_canvas(tile,336,336,fill))
    ratios = native_scale_geometry(image.size,0,box=(200,100,400,180))
    assert ratios['crop_to_global_scale']==pytest.approx([.7692,.7692],abs=.003)
    assert ratios['object_fully_contained']
    cropped = native_scale_geometry(image.size,0,box=(790,100,870,180))
    assert cropped['object_box_visible_fraction']==pytest.approx(.525)
    tall = native_scale_geometry((800,1000),0)
    assert min(tall['crop_to_global_scale'])>1
    summary = scale_summary(np.array([[ratios['crop_to_global_scale']]*4,[tall['crop_to_global_scale']]*4]))
    assert summary['fraction_images_all_four_crops_smaller_both_axes']==.5


def test_context_padding_position_and_resolution_invariants():
    image,fill = source(),(123,117,104)
    view = {name:render_quadrants(image,arm,fill)[0] for name,arm in ARMS.items()}
    anchor = view['small_scope_65']
    for name in ('small_scope_85','small_scope_100','small_scope_85_blur_context','small_scope_100_blur_context',
                 'small_scope_65_edge_padding','small_scope_65_gray_padding'):
        np.testing.assert_array_equal(pixels(anchor),pixels(view[name]))
        assert view[name].core==anchor.core
    real = view['small_scope_85']; blurred = view['small_scope_85_blur_context']
    assert real.visible==blurred.visible and real.image.size==blurred.image.size
    assert not np.array_equal(real.image,blurred.image)
    for name,delta in [('small_scope_65_upper_left',-28),('small_scope_65_lower_right',28)]:
        shifted = view[name]
        np.testing.assert_array_equal(pixels(anchor),pixels(shifted))
        assert tuple(np.array(shifted.core)-np.array(anchor.core))==(delta,)*4
    low = view['small_scope_65_lower_detail']
    assert low.visible==anchor.visible and not np.array_equal(pixels(low),pixels(anchor))
    large_grid = view['small_scope_65_larger_grid']
    assert large_grid.image.size==tuple(x+56 for x in CANVAS)
    np.testing.assert_array_equal(pixels(large_grid),pixels(anchor))
    assert patch_area(large_grid.core,large_grid.image.size,14).sum()==pytest.approx(
        patch_area(anchor.core,anchor.image.size,14).sum())


def test_sample_and_protocol_are_paired_and_cannot_silently_change(tmp_path):
    rows = [{'relative_path':f'{i:02d}.jpg','label_id':i%2} for i in range(12)]
    a = cohort_indices(rows,5)
    b = cohort_indices([dict(r,label_id=1-r['label_id']) for r in rows],5)
    np.testing.assert_array_equal(a,b)
    assert np.all(np.diff(a)>0)
    assert cohort_indices(rows,0).tolist()==list(range(12))
    out = tmp_path/'study'
    assert seal_plan(out,{'arms':('a','b')})==seal_plan(out,{'arms':['a','b']})
    with pytest.raises(ValueError,match='Protocol changed|protocol changed'):
        seal_plan(out,{'arms':['b','a']})


def test_object_only_and_same_area_control_edit_only_their_predefined_boxes():
    im = source()
    references = render_quadrants(im,ARMS['small_scope_65'],(120,114,102))
    views, changes = render_object_controls(im,references,[('sign',(.10,.13,.22,.24))])
    assert changes and len(changes)==1
    for name,key in zip(OBJECT_ARMS, ('object_box_on_canvas','control_box_on_canvas')):
        change = changes[0]
        a = np.asarray(references[change['tile']].image)
        b = np.asarray(views[name][change['tile']].image)
        x0,y0,x1,y1 = change[key]
        modified = (a!=b).any(axis=2)
        assert (y1-y0)*(x1-x0)==change['degraded_pixel_area']
        assert modified.any() and modified.sum()==modified[y0:y1,x0:x1].sum()
    _, missing = render_object_controls(im,references,[('oversized',(.05,.05,.95,.95))])
    assert missing==[]


@pytest.mark.parametrize('attention_backend',['eager','sdpa'])
def test_masking_and_pruning_give_same_clip_features_and_keep_absolute_positions(attention_backend):
    transformers = pytest.importorskip('transformers')
    torch.manual_seed(1)
    torch.set_num_threads(2)
    config = transformers.CLIPVisionConfig(hidden_size=24,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=4,image_size=28,patch_size=14,projection_dim=12,attention_dropout=0.)
    config._attn_implementation = attention_backend
    model = transformers.CLIPVisionModelWithProjection(config).eval()
    processor = transformers.CLIPImageProcessor()
    device = torch.device('cpu')
    views = [render_quadrants(source(w,h),ARMS['small_scope_65'],(123,117,104))[0] for w,h in [(60,30),(30,60)]]
    masked, stats_masked, _ = encode_rendered(model,processor,views,device,'mask_padding')
    pruned, stats_pruned, _ = encode_rendered(model,processor,views,device,'prune_padding')
    full, stats_full, attn = encode_rendered(model,processor,views,device,collect_attention=True)
    torch.testing.assert_close(masked,pruned,atol=2e-6,rtol=2e-6)
    assert not torch.allclose(full,pruned,atol=1e-4,rtol=1e-4)
    assert stats_pruned['transformer_tokens']==stats_masked['accessible_tokens']
    assert stats_pruned['attention_pair_proxy']<stats_masked['attention_pair_proxy']==stats_full['attention_pair_proxy']
    assert model.vision_model.config._attn_implementation==attention_backend
    for row in attn:
        for layer in row['layers']:
            assert sum(layer[k] for k in ('cls_self','core','other_visible','padding'))==pytest.approx(1.,abs=1e-5)


def test_real_clip_end_to_end_on_two_frozen_image_records(tmp_path,monkeypatch):
    from argparse import Namespace
    import hashlib
    import geofusion.crop_mechanism_study as study
    from geofusion.discriminative_local import lme
    from geobaseline.preprocessing import mask_interface

    transformers = pytest.importorskip('transformers')
    torch.manual_seed(3)
    torch.set_num_threads(2)
    model = transformers.CLIPVisionModelWithProjection(transformers.CLIPVisionConfig(hidden_size=16,
        intermediate_size=24,num_hidden_layers=1,num_attention_heads=4,image_size=28,patch_size=14,projection_dim=12)).eval()
    processor, local = transformers.CLIPImageProcessor(), torch.nn.Linear(12,12).eval()
    device = torch.device('cpu')
    image_root = tmp_path/'data'/'compressed_dataset'
    image_root.mkdir(parents=True)
    records, tiles = [], []
    for i in range(2):
        path = image_root/f'{i}.png'
        im = source(128+i*16,56)
        im.save(path)
        records.append({'relative_path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'label_id':i,'split':'val','group_id':str(i)})
        fill = tuple(round(255*v) for v in processor.image_mean)
        tiles.extend(render_quadrants(mask_interface(im),ARMS['native_e2'],fill))
    with torch.no_grad():
        z = local(encode_rendered(model,processor,tiles,device)[0]).numpy().reshape(2,4,12)[:,:,:10]
    g = np.arange(20,dtype=float).reshape(2,10)/10
    l = lme(z)
    data = {'records':records,'y':np.array([0,1]),'base_lambda':.5,'base_beta':.75,
            'candidates':np.tile(np.arange(10),(2,1)),'global':g,'old_lme':l,'logits':z,
            'baseline':g+.5*l+.3}
    monkeypatch.setattr(study,'frozen_geo',lambda *args:(model,processor,local,data))
    arms = ['native_e2','small_scope_65','small_scope_65_mask_padding','small_scope_65_prune_padding',*OBJECT_ARMS]
    args = Namespace(dataset='geo',seeds=[406],arms=arms,val_limit=0,test_limit=0,image_batch=2,view_batch=2,
                     workers=0,attention_images=0,replay_logit_tolerance=.1)
    out = tmp_path/'run'
    result = evaluate_split(args,406,'val',{'root':str(tmp_path)},[str(i) for i in range(12)],records,
                            np.ones(12,dtype=int),{'0.png':[('sign',(.1,.13,.22,.24))]},out,device)
    assert result['images']==2 and result['native_replay']['max_raw_logit_abs_error']<2e-5
    assert result['masked_pruned_equivalence']['max_score_abs_diff']<2e-5
    assert result['contrasts']['annotated_object_eligibility']['eligible_images']==1
    assert (out/'object_interventions.csv').is_file()
    with np.load(out/'predictions.npz') as values:
        np.testing.assert_allclose(values['logits_native_e2'],data['baseline'],atol=2e-5)
