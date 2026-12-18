"""Inference adapters preserving author-released prompts and generation recipes.

Imports of heavy/legacy packages are deliberately inside the selected backend.
GLOBE native inference uses a local OpenAI-compatible server, as its authors do;
its frequency/presence penalties are not approximated with repetition_penalty.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import requests

from .geopaper_protocol import RANK_QUESTION, fingerprint
from .geopaper_scoring import score_trie


def checked_local_api(url):
    parsed = urlparse(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Only a loopback inference server inside the allocation is allowed")
    return url.rstrip("/")


class GlobeAPI:
    def __init__(self, spec, api_base):
        self.spec, self.url = spec, checked_local_api(api_base)
        self.name = "globe-native-" + spec["checkpoint"]["revision"][:12]
        response = requests.get(self.url + "/models", timeout=15)
        response.raise_for_status()
        if self.name not in {x["id"] for x in response.json()["data"]}:
            raise ValueError("The server did not advertise the pinned GLOBE model")
        self.proof = {"backend": "author_openai_compatible_api", "served_model": self.name,
                      "native_request_parameters": spec["generation"]}

    def native(self, image, seed):
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
        response = requests.post(self.url + "/chat/completions", timeout=(15, 300), json={
            "model": self.name, **self.spec["generation"], "seed": seed,
            "messages": [
                {"role": "system", "content": self.spec["system"]},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": self.spec["prompt"]},
                ]},
            ],
        })
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        return choice["message"]["content"], {"finish_reason": choice.get("finish_reason"),
                                               "usage": result.get("usage"), "seed": seed}


class ModernHF:
    def __init__(self, spec, models_root):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from .geobench_peft import load_released_adapter
        self.torch, self.spec = torch, spec
        root = Path(models_root)
        checkpoint = root / spec["checkpoint"]["directory"]
        base = root / spec.get("base", spec["checkpoint"])["directory"]
        self.processor = AutoProcessor.from_pretrained(
            checkpoint,
            local_files_only=True, trust_remote_code=False, use_fast=False,
            **spec.get("processor_overrides", {}))
        model, loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base if spec["key"] == "gaea" else checkpoint,
            torch_dtype=torch.bfloat16, attn_implementation=spec["attention"],
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise ValueError("Pretrained model failed strict initialization: " + str(loading))
        model = model.eval().requires_grad_(False).cuda()
        self.proof = {"loading": loading, "dtype": "bfloat16", "attention": spec["attention"],
                      "processor": self.processor.image_processor.to_dict(),
                      "model_generation_defaults": model.generation_config.to_dict()}
        if spec["key"] == "gaea":
            model, adapter = load_released_adapter(model, checkpoint)
            self.proof["released_adapter"] = adapter
        self.model = model.eval().requires_grad_(False)

    def inputs(self, image, *, ranking=False):
        from qwen_vl_utils import process_vision_info
        text = self.spec["rank_prompt"] if ranking else self.spec["prompt"]
        messages = []
        if self.spec.get("system"):
            messages.append({"role": "system", "content": self.spec["system"]})
        content = {"type": "image", "image": image}
        # Native author-repo GAEA spells these keys in the singular. Its actual
        # resize budget is also passed to the slow image processor above.
        content.update(self.spec.get("image_message_parameters", {}))
        messages.append({"role": "user", "content": [content, {"type": "text", "text": text}]})
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos,
                                padding=True, return_tensors="pt").to("cuda")
        return inputs

    def native(self, image, seed):
        from transformers import set_seed
        set_seed(seed)
        inputs = self.inputs(image)
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, **self.spec["generation"],
                                         return_dict_in_generate=True)
        generated = result.sequences[:, inputs["input_ids"].shape[1]:]
        answer = self.processor.batch_decode(generated, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)[0]
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos or []
        return answer, {"seed": seed, "generated_tokens": int(generated.shape[1]),
                        "last_token_is_eos": int(generated[0, -1]) in eos,
                        "image_grid_thw": inputs["image_grid_thw"].tolist()}

    def ranking(self, image):
        inputs = self.inputs(image, ranking=True)
        tokenizer = self.processor.tokenizer
        end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if end is None or end == tokenizer.unk_token_id:
            raise ValueError("Missing end-of-turn token")
        sequences = [tokenizer.encode(label, add_special_tokens=False) + [int(end)]
                     for label in self.spec["labels"]]
        length = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            prefill = self.model(**inputs, use_cache=True, return_dict=True, logits_to_keep=1)
            def advance(token, cache, parent_length):
                token = self.torch.tensor([[token]], device="cuda")
                out = self.model(
                    input_ids=token, past_key_values=cache,
                    attention_mask=self.torch.ones((1, parent_length + 1), device="cuda", dtype=self.torch.long),
                    cache_position=self.torch.tensor([parent_length], device="cuda"),
                    use_cache=True, return_dict=True, logits_to_keep=1)
                return out.logits[0, -1], out.past_key_values
            return score_trie(sequences, prefill.logits[0, -1], prefill.past_key_values, length, advance)

    def reference_scores(self, image, candidate_indices):
        """Slow full-forward reference, used on validation only to check KV math."""
        torch = self.torch
        tokenizer = self.processor.tokenizer
        end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        result = []
        for index in candidate_indices:
            inputs = self.inputs(image, ranking=True)
            suffix = tokenizer.encode(self.spec["labels"][index], add_special_tokens=False) + [end]
            targets = torch.tensor([suffix], device="cuda")
            inputs["input_ids"] = torch.cat([inputs["input_ids"], targets], dim=1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            with torch.inference_mode():
                out = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=len(suffix)+1)
            logits = out.logits[0, :len(suffix)].float().log_softmax(-1)
            result.append(float(logits.gather(1, targets[0, :, None]).sum().item()))
        return result


def _tensor_hash(tensor):
    data = tensor.detach().cpu().contiguous().view(__import__("torch").uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def canonical_legacy_keys(state):
    """Normalise only the nested PEFT wrapper prefix; never drop collisions."""
    output = {}
    for name, value in state.items():
        while name.startswith("base_model.model."):
            name = name[len("base_model.model."):]
        if name in output:
            raise ValueError("Nested PEFT adapter key mapping is ambiguous")
        output[name] = value
    return output


def verify_legacy_adapter(model, directory, *, restore_wrapper_prefix=False, adapter_name="default"):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    directory = Path(directory)
    safe = directory / "adapter_model.safetensors"
    if safe.exists():
        from safetensors.torch import load_file
        released_raw = load_file(str(safe))
    else:
        # Tensor-only loading; do not execute the pickle payload of old archives.
        released_raw = torch.load(directory / "adapter_model.bin", map_location="cpu", weights_only=True)
    released = canonical_legacy_keys(released_raw)
    expected_raw = get_peft_model_state_dict(model, adapter_name=adapter_name)
    restored = canonical_legacy_keys(expected_raw)
    if set(released) != set(restored):
        raise ValueError("Released GeoReasoner adapter tensors were missing/unexpected")
    for key, value in released.items():
        if value.shape != restored[key].shape:
            raise ValueError("Released GeoReasoner tensor shape differs: " + key)
    prefix_mapping = {}
    if restore_wrapper_prefix and set(released_raw) != set(expected_raw):
        # This only changes repeated leading wrapper prefixes. The same adapter
        # remains active; every value comes from the released location file.
        # It is NOT a weighted merge, adapter sum, or a new training stage.
        original_names = {next(iter(canonical_legacy_keys({k: v}))): k for k, v in released_raw.items()}
        actual_names = {next(iter(canonical_legacy_keys({k: v}))): k for k, v in expected_raw.items()}
        prefix_mapping = {original_names[k]: actual_names[k] for k in released}
        mapped = {actual_names[k]: v for k, v in released.items()}
        loaded = set_peft_model_state_dict(model, mapped, adapter_name=adapter_name)
        if loaded.unexpected_keys:
            raise ValueError("Unexpected tensor after explicit wrapper-prefix mapping")
        restored = canonical_legacy_keys(get_peft_model_state_dict(model, adapter_name=adapter_name))
    for key, value in released.items():
        actual = restored[key].detach().cpu()
        if value.shape != actual.shape or not torch.equal(value.to(actual.dtype), actual):
            raise ValueError("Released GeoReasoner tensor did not load exactly: " + key)
    return {"tensor_count": len(released), "all_values_verified_after_loading": True,
            "adapter_name": adapter_name,
            "normalization": "strip_only_repeated_base_model_model_wrapper_prefix",
            "wrapper_prefix_compatibility_mapping": prefix_mapping}


def load_stacked_georeasoner(model, reason, location):
    """Paper-consistent additive LoRA branches; not literal infer.py behavior.

    Two separately named adapters remain active with their released alpha/r
    scaling. No tunable mixture, tensor averaging, or irreversible BF16 merge.
    Checkpoint lineage is undocumented, so this is explicitly a reconstruction.
    """
    import torch
    from peft import PeftModel
    from peft.tuners.lora.layer import LoraLayer
    model = PeftModel.from_pretrained(model, reason, adapter_name="reasoning",
                                     torch_dtype=torch.bfloat16)
    before = verify_legacy_adapter(model, reason, adapter_name="reasoning")
    model.load_adapter(location, adapter_name="location", is_trainable=False,
                       torch_dtype=torch.bfloat16)
    # The released location file has an extra PEFT wrapper prefix. Normalize
    # prefixes bijectively, as for the released literal-loading control.
    location_proof = verify_legacy_adapter(model, location, adapter_name="location",
                                          restore_wrapper_prefix=True)
    reason_proof = verify_legacy_adapter(model, reason, adapter_name="reasoning")
    model.base_model.set_adapter(["reasoning", "location"])
    model.eval().requires_grad_(False)
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, LoraLayer)]
    if not layers:
        raise ValueError("No active LoRA layers")
    scaling = {}
    for name, layer in layers:
        if (list(layer.active_adapters) != ["reasoning", "location"]
                or layer.disable_adapters or layer.merged
                or set(layer.lora_A) != {"reasoning", "location"}
                or set(layer.lora_B) != {"reasoning", "location"}):
            raise ValueError("Both released adapters must be independently active: " + name)
        scaling[name] = {key: layer.scaling[key] for key in ("reasoning", "location")}
    active_tensors = sum(1 for name, _ in model.named_parameters() if "lora_" in name)
    if active_tensors != reason_proof["tensor_count"] + location_proof["tensor_count"]:
        raise ValueError("A released adapter tensor disappeared or was duplicated")
    proof = {"composition": "paper_stacked_named_additive_adapters",
             "active_adapter_names": ["reasoning", "location"],
             "reasoning_tensors_before": before["tensor_count"],
             "reasoning_tensors_preserved": reason_proof["tensor_count"],
             "active_lora_tensors_after": active_tensors, "active_lora_layers": len(layers),
             "both_simultaneously_preserved": True,
             "reasoning_load": reason_proof, "location_load": location_proof,
             "layer_scaling": scaling, "base_weights_merged": False,
             "faithful_to_author_loading_code": False, "author_verified_composition": False,
             "training_lineage_not_verified": True,
             "interpretation": "Paper-consistent reconstruction of two active LoRAs; compare separately with literal released infer.py"}
    return model, proof


class GeoReasonerHF:
    """Literal two-PeftModel loading from the released infer.py, with an audit.

    No merge/sum of adapters is silently invented. Overwrite behaviour is
    recorded, not assumed to mean the paper trained two simultaneously active
    adapters: the location checkpoint may be a later training state. Its training
    lineage is not documented sufficiently to settle that question from code.
    Missing/mismatched released tensors always block inference.
    """
    def __init__(self, spec, models_root):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from peft import PeftModel, PeftConfig
        if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
            raise RuntimeError("Legacy checkpoint loading requires torch>=2.6 tensor-only deserialization")
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        self.torch, self.spec = torch, spec
        root = Path(models_root)
        base = root / spec["base"]["directory"]
        for name, sha in spec["base"]["reviewed_python_sha256"].items():
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != sha:
                raise ValueError("Legacy model code differs from the reviewed snapshot")
        reason = root / spec["checkpoint"]["directory"] / "train_reason"
        location = root / spec["checkpoint"]["directory"] / "train_loc"
        # Parse BOTH released configurations before allocating the large base.
        # Synthetic adapter configs alone do not test release compatibility.
        for adapter in (reason, location):
            PeftConfig.from_pretrained(adapter)
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True,
            trust_remote_code=True, device_map="cuda", use_flash_attn=False).eval()
        loading_mode = spec.get("adapter_loading", "literal_author")
        if loading_mode == "paper_stacked_named":
            model, self.proof = load_stacked_georeasoner(model, reason, location)
        elif loading_mode == "literal_author":
            model, self.proof = self._literal_adapters(model, reason, location)
        else:
            raise ValueError("Unrecognized GeoReasoner adapter composition")
        model.generation_config = GenerationConfig.from_pretrained(base, local_files_only=True)
        self.model = model.eval().requires_grad_(False)
        module = importlib.util.spec_from_file_location("reviewed_qwen_context", base / "qwen_generation_utils.py")
        self.context_module = importlib.util.module_from_spec(module)
        module.loader.exec_module(self.context_module)

    @staticmethod
    def _literal_adapters(model, reason, location):
        import torch
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, reason, torch_dtype=torch.bfloat16)
        reason_proof = verify_legacy_adapter(model, reason)
        original = {id(p): _tensor_hash(p) for n, p in model.named_parameters() if "lora_" in n}
        if not original:
            raise ValueError("The released reasoning adapter did not initialize")
        model = PeftModel.from_pretrained(model, location, torch_dtype=torch.bfloat16)
        location_proof = verify_legacy_adapter(model, location, restore_wrapper_prefix=True)
        after = {id(p): p for n, p in model.named_parameters() if "lora_" in n}
        preserved = sum(i in after and _tensor_hash(after[i]) == sha for i, sha in original.items())
        proof = {"composition": "literal_author_nested_PeftModel_from_pretrained",
                      "reasoning_tensors_before": len(original), "reasoning_tensors_preserved": preserved,
                      "active_lora_tensors_after": len(after),
                      "reasoning_load": reason_proof, "location_load": location_proof,
                      "both_simultaneously_preserved": preserved == len(original) and len(after) >= 2 * len(original),
                      "faithful_to_author_loading_code": True,
                      "training_lineage_not_verified": True,
                      "interpretation": "Do not claim two active adapters or an author-verified repair; evaluate the literal released recipe"}
        return model, proof

    def _query(self, path, prompt):
        query = self.tokenizer.from_list_format([{"image": str(path)}, {"text": prompt}])
        template = self.spec.get("image_query_template", "pinned_base")
        if template == "released_checkpoint":
            # Both released tokenizer files omit the space after Picture 1:.
            # Keep the reviewed base tokenizer and identical vocabulary; align
            # only this audited template difference, without running ZIP code.
            if query.startswith("Picture 1: "):
                query = "Picture 1:" + query[len("Picture 1: "):]
            elif not query.startswith("Picture 1:"):
                raise ValueError("Unrecognized original Qwen image-query format")
        elif template != "pinned_base":
            raise ValueError("Unknown image-query template")
        return query

    def native(self, path, seed):
        from transformers import set_seed
        set_seed(seed)
        with self.torch.inference_mode():
            answer, _ = self.model.chat(self.tokenizer, query=self._query(path, self.spec["prompt"]), history=None)
        return answer, {"seed": seed, "generation": self.model.generation_config.to_dict(),
                        "termination": "author_chat_does_not_return_token_ids"}

    def ranking(self, path):
        query = self._query(path, self.spec["rank_prompt"])
        _, ids = self.context_module.make_context(self.tokenizer, query, history=[],
            system="You are a helpful assistant.", max_window_size=self.model.generation_config.max_window_size,
            chat_format="chatml")
        ids = self.torch.tensor([ids], device="cuda")
        length = ids.shape[1]
        sequences = [self.tokenizer.encode(label) + [self.tokenizer.im_end_id] for label in self.spec["labels"]]
        with self.torch.inference_mode():
            prefill = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                  use_cache=True, return_dict=True)
            def advance(token, cache, parent_length):
                out = self.model(input_ids=self.torch.tensor([[token]], device="cuda"),
                    past_key_values=cache, position_ids=self.torch.tensor([[parent_length]], device="cuda"),
                    attention_mask=self.torch.ones((1, parent_length + 1), device="cuda", dtype=self.torch.long),
                    use_cache=True, return_dict=True)
                return out.logits[0, -1], out.past_key_values
            return score_trie(sequences, prefill.logits[0, -1], prefill.past_key_values, length, advance)

    def reference_scores(self, path, candidate_indices):
        torch = self.torch
        query = self._query(path, self.spec["rank_prompt"])
        _, prefix = self.context_module.make_context(self.tokenizer, query, history=[],
            system="You are a helpful assistant.", max_window_size=self.model.generation_config.max_window_size,
            chat_format="chatml")
        result = []
        for index in candidate_indices:
            suffix = self.tokenizer.encode(self.spec["labels"][index]) + [self.tokenizer.im_end_id]
            ids = torch.tensor([prefix + suffix], device="cuda")
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            logits = out.logits[0, len(prefix)-1:len(prefix)-1+len(suffix)].float().log_softmax(-1)
            targets = torch.tensor(suffix, device="cuda")
            result.append(float(logits.gather(1, targets[:, None]).sum().item()))
        return result
