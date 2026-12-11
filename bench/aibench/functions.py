"""Function registry. Fixtures come from the plugin's fake backend module."""

from pyspark.sql.types import BooleanType, LongType, StringType


def registry() -> dict:
    from ai_udf_transpile.backends import fake as f

    # name -> (callable, return type, input kinds, tolerates NULL input, element-wise on a pandas Series)
    return {
        "backwards": (f.backwards, StringType(), ["str"], True, False),
        "zfill3": (f.zfill3, StringType(), ["str"], False, False),
        "edit_distance": (f.edit_distance, LongType(), ["str", "str"], True, False),
        "always_decline": (f.always_decline, LongType(), ["int"], False, False),
        "plus_one": (f.plus_one, LongType(), ["int"], False, True),
        "is_none_branch": (f.is_none_branch, LongType(), ["int"], True, False),
        "both_positive": (f.both_positive, BooleanType(), ["int", "int"], False, False),
        "greet": (f.greet, StringType(), ["str"], False, True),
        "mod_bucket": (f.mod_bucket, LongType(), ["int", "int_pos"], False, True),
    }
