from types import SimpleNamespace
import pytest
import torch
from geofusion.geobench_vlm import configure_native_processor,verify_pixel_budget


class FastImageProcessor:
    def __init__(self):
        self.size={'shortest_edge':65536,'longest_edge':16777216}
        self.max_pixels=802816
        self.patch_size=16
    def to_dict(self):return dict(size=self.size,max_pixels=self.max_pixels)


def test_qwen_fast_processor_uses_size_and_preserves_native_minimum():
    processor=SimpleNamespace(image_processor=FastImageProcessor())
    configure_native_processor(processor,'qwen2',802816)
    assert processor.image_processor.size=={'shortest_edge':65536,'longest_edge':802816}
    verify_pixel_budget({'image_grid_thw':torch.tensor([[1,36,86]])},processor,'qwen2',802816)
    with pytest.raises(ValueError,match='actual Qwen image grid'):
        verify_pixel_budget({'image_grid_thw':torch.tensor([[1,42,96]])},processor,'qwen2',802816)


def test_llava_native_image_sizes_are_not_reinterpreted_as_pixel_areas():
    processor=SimpleNamespace(image_processor=FastImageProcessor())
    original=processor.image_processor.to_dict()
    configure_native_processor(processor,'llava_mistral',802816)
    assert processor.image_processor.to_dict()==original


def test_qwen_unrecognized_interface_never_silently_ignores_budget():
    processor=SimpleNamespace(image_processor=SimpleNamespace())
    with pytest.raises(ValueError,match='Unsupported Qwen processor'):
        configure_native_processor(processor,'qwen8',802816)
