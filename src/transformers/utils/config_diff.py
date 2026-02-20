from ..configuration_utils import PreTrainedConfig


def diff_configs(config_a: PreTrainedConfig, config_b: PreTrainedConfig) -> dict:
    """Compare two configuration objects and return their differences.

    Returns a dict with keys ``"added"``, ``"removed"``, and ``"changed"``.
    Private attributes (starting with ``_``) are ignored.
    """
    dict_a = {k: v for k, v in config_a.__dict__.items() if not k.startswith("_")}
    dict_b = {k: v for k, v in config_b.__dict__.items() if not k.startswith("_")}

    keys_a = set(dict_a.keys())
    keys_b = set(dict_b.keys())

    added = {k: dict_b[k] for k in keys_b - keys_a}
    removed = {k: dict_a[k] for k in keys_a - keys_b}
    changed = {}
    for k in keys_a & keys_b:
        if dict_a[k] != dict_b[k]:
            changed[k] = {"old": dict_a[k], "new": dict_b[k]}

    return {"added": added, "removed": removed, "changed": changed}
