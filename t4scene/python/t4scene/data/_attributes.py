"""Validation for descriptive string maps carried by Scenes and outputs."""


def validate_attributes(attributes):
    if not isinstance(attributes, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in attributes.items()
    ):
        raise ValueError("attributes must be a dictionary with string keys and values")
