import importlib
import sys


def get_module_name_and_module_file_name_and_class_name(class_type):
    return sys.modules[class_type.__module__].__name__.replace("\\", "/"), sys.modules[class_type.__module__].__file__.replace("\\", "/"), class_type.__name__.replace("\\", "/")


def get_class(module_name: str, class_name: str):
    class_type = getattr(importlib.import_module(module_name), class_name)
    return class_type
