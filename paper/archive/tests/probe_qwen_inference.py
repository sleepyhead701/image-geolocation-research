"""CPU API probe with the real pinned processor and a tiny random Qwen3-VL.

Downloads tokenizer/processor files only, never the 4B pretrained weights.
This verifies the inference API, not model accuracy or T4 memory consumption.
"""
import json
import os
from pathlib import Path
import sys

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from geobaseline.vlm_benchmark import generate_batch
from geobaseline.vlm_protocol import MODEL_ID, MODEL_REVISION, PROMPT


def main():
    if transformers.__version__ != '4.57.6':
        raise RuntimeError('Run using the requirements-vlm.txt environment (Transformers 4.57.6).')
    cache = Path(__file__).resolve().parents[1] / 'artifacts/qwen_processor_probe'
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                             cache_dir=cache, min_pixels=4096, max_pixels=4096)
    processor.tokenizer.padding_side = 'left'
    config = Qwen3VLConfig(
        text_config={'vocab_size': 151936, 'hidden_size': 32, 'intermediate_size': 64,
                     'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 2,
                     'head_dim': 8, 'bos_token_id': 151643, 'eos_token_id': 151645,
                     'pad_token_id': 151643, 'tie_word_embeddings': True,
                     'rope_scaling': {'rope_type': 'default', 'mrope_section': [1, 1, 2],
                                      'mrope_interleaved': True}},
        vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                       'out_hidden_size': 32, 'patch_size': 16, 'spatial_merge_size': 2,
                       'temporal_patch_size': 2, 'num_position_embeddings': 64,
                       'deepstack_visual_indexes': [0]},
        image_token_id=151655, video_token_id=151656, vision_start_token_id=151652,
        vision_end_token_id=151653, tie_word_embeddings=True)
    torch.manual_seed(406)
    torch.set_num_threads(2)
    model = Qwen3VLForConditionalGeneration(config).eval()
    images = [Image.new('RGB', (64, 64), 'green'), Image.new('RGB', (128, 64), 'blue')]
    outputs, counts = generate_batch(model, processor, images, PROMPT, max_new_tokens=4)
    assert len(outputs) == len(counts) == 2
    assert all(isinstance(text, str) for text in outputs)
    assert all(1 <= count <= 4 for count in counts)
    print(json.dumps({'transformers': transformers.__version__, 'torch': str(torch.__version__),
                      'python': sys.version.split()[0], 'real_processor': MODEL_ID,
                      'processor_revision': MODEL_REVISION, 'random_tiny_model': True,
                      'batch_size': 2, 'greedy_generate_success': True,
                      'full_4b_weights_downloaded': False}))


if __name__ == '__main__':
    main()
