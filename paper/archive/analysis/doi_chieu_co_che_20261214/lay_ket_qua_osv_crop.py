from lien_ket_du_lieu import *
crop='crop_contribution_20261214_141600/'
fetch([p2+'complete.json',p2+'osv/complete.json',p2+'osv/experiment.json',p2+'osv/all_seeds_sealed_before_test.json',crop+'complete.json',crop+'protocol.json']+[p2+f'osv/seed_{s}/E10_selective/test_mask_summary.json' for s in seeds]+[p2+f'osv/seed_{s}/inference_recipe.json' for s in seeds])
fetch([crop+f'{split}_seed_{s}_crop_ablation.csv' for split in ['test','val'] for s in seeds])
for s in seeds:
    fetch([p2+f'osv/seed_{s}/{name}/test/predictions.csv' for name in arms])
for s in seeds:
    fetch([p2+f'osv/seed_{s}/{name}/test/predictions.csv' for name in ['E1_mean','E2_max','E3_pair_uniform','E4_pair_softmax','E5_pair_softmax_plus_lme','E0_retuned']])

