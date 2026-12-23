import json

from quaterion_models.utils import restore_class, save_class_import


def test_restore_class():
    model_class = restore_class({"module": "torch.nn", "class": "Linear"})

    from torch.nn import Linear

    model: Linear = model_class(10, 10)

    assert model.out_features == 10


def test_save_class_import():
    from collections import Counter

    class_serialized = save_class_import(Counter())

    assert class_serialized["class"] == "Counter"
    assert class_serialized["module"] == "collections"


class ClassContainer:
    class NestedClass:
        pass


def test_restore_nested_class_round_trip():
    obj = ClassContainer.NestedClass()
    saved = json.loads(json.dumps(save_class_import(obj)))

    assert restore_class(saved) is ClassContainer.NestedClass


def test_restore_top_level_class_round_trip():
    from collections import Counter

    saved = json.loads(json.dumps(save_class_import(Counter())))

    assert restore_class(saved) is Counter
