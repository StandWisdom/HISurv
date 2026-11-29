from collections import OrderedDict
from importlib import import_module
import os

import yaml
from yaml import Loader, Dumper


def ordered_yaml():

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


def get_model(args, **kwargs):
    """Load UNI/HIPT from local weights or use a caller-supplied factory."""
    factory_spec = os.environ.get("HISURV_ENCODER_FACTORY", "")
    module_name, separator, factory_name = factory_spec.partition(":")
    if not factory_spec:
        if args.model_name == "hipt_l1_extractor":
            from models.model_hipt_l1_extractor import HIPT_L1_Extractor

            return HIPT_L1_Extractor(checkpoint_pth=args.ckpt_path_lvl1)
        if args.model_name == "hipt_l2_aggregator":
            from models.model_hipt_l2_aggregator import HIPT_L2_Aggregator

            return HIPT_L2_Aggregator(checkpoint_pth=args.ckpt_path_lvl2)
        if args.model_name == "uni":
            return load_local_uni(args)
    if not module_name or not separator or not factory_name:
        raise ValueError("Set HISURV_ENCODER_FACTORY to module:factory")
    return getattr(import_module(module_name), factory_name)(args, **kwargs)



def load_local_uni(args):
    """Load the same frozen UNI ViT as the server feature pipeline."""
    from pathlib import Path

    import timm
    import torch

    weights = Path(args.uni_model_path) / "pytorch_model.bin"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
    state_dict = torch.load(weights, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    model.requires_grad_(False)
    return model.eval()
