"""Unit tests and verification suite for stubs."""

from __future__ import annotations

import os
from pathlib import Path

from ml_ecosystem_snapshots.models import JsonValue
from ml_ecosystem_snapshots.stubs import generate_stubs


def test_generate_stubs(tmp_path: Path) -> None:
    """Verify generate stubs behavior.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    snap: dict[str, JsonValue] = {
        "categories": {
            "layer": [
                {
                    "api_path": "test_fw.nn.Linear",
                    "kind": "class",
                    "params": [
                        {
                            "name": "in_features",
                            "annotation": "int",
                            "default": None,
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                        {
                            "name": "out_features",
                            "annotation": "int",
                            "default": None,
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                    ],
                    "returns_type": "None",
                },
                {
                    "api_path": "test_fw.nn.EmptyClass",
                    "kind": "class",
                    "params": [],
                    "returns_type": None,
                },
                {
                    "api_path": "test_fw.functional.relu",
                    "kind": "function",
                    "params": [
                        {
                            "name": "x",
                            "annotation": "Tensor",
                            "default": None,
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                        {
                            "name": "args",
                            "kind": "VAR_POSITIONAL",
                            "default": None,
                            "annotation": None,
                        },
                        {
                            "name": "kwargs",
                            "kind": "VAR_KEYWORD",
                            "default": None,
                            "annotation": None,
                        },
                    ],
                    "has_varargs": True,
                    "returns_type": "Tensor",
                },
                {
                    "api_path": "test_fw.functional.varargs_func",
                    "kind": "function",
                    "params": [{"name": "x", "kind": "POSITIONAL_OR_KEYWORD"}],
                    "has_varargs": True,
                    "returns_type": None,
                },
                {"api_path": "", "kind": "function", "params": []},
            ]
        }
    }

    out_dir = Path(os.path.join(tmp_path, "stubs"))
    generate_stubs(snap, str(out_dir))

    nn_init = Path(
        os.path.join(
            Path(os.path.join(Path(os.path.join(out_dir, "test_fw")), "nn")),
            "__init__.pyi",
        )
    )
    assert nn_init.exists()

    content = nn_init.read_text()
    assert "import typing" in content
    assert "from _typeshed import Incomplete" in content
    assert "class Linear:" in content
    assert "def __init__(self, in_features: int, out_features: int) -> None: ..." in content
    assert "class EmptyClass:" in content
    assert "def __init__(self) -> Incomplete: ..." in content

    func_init = Path(
        os.path.join(
            Path(os.path.join(Path(os.path.join(out_dir, "test_fw")), "functional")),
            "__init__.pyi",
        )
    )
    assert func_init.exists()
    content = func_init.read_text()
    assert "def relu(x: Tensor, *args, **kwargs) -> Tensor: ..." in content
    assert "def varargs_func(x: Incomplete, *args: Incomplete) -> Incomplete: ..." in content


def test_generate_stubs_empty(tmp_path: Path) -> None:
    """Verify generate stubs empty behavior.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    out_dir = Path(os.path.join(tmp_path, "stubs"))
    generate_stubs({}, str(out_dir))
    assert not Path(os.path.join(out_dir, "test_fw")).exists()


def test_generate_stubs_default_vals(tmp_path: Path) -> None:
    """Verify generate stubs default vals behavior.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    snap: dict[str, JsonValue] = {
        "categories": {
            "layer": [
                {
                    "api_path": "test_fw.nn.Linear",
                    "kind": "class",
                    "params": [
                        {
                            "name": "in_features",
                            "annotation": "int",
                            "default": "10",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                    ],
                }
            ]
        }
    }
    out_dir = Path(os.path.join(tmp_path, "stubs"))
    generate_stubs(snap, str(out_dir))

    nn_init = Path(
        os.path.join(
            Path(os.path.join(Path(os.path.join(out_dir, "test_fw")), "nn")),
            "__init__.pyi",
        )
    )
    content = nn_init.read_text()
    assert "def __init__(self, in_features: int = 10) -> Incomplete: ..." in content


def test_generate_stubs_no_module(tmp_path: Path) -> None:
    """Verify generate stubs no module behavior.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    data: dict[str, JsonValue] = {
        "categories": {
            "losses": [
                {
                    "api_path": "NoModuleObj",
                    "name": "NoModuleObj",
                    "kind": "function",
                    "params": [],
                    "has_varargs": False,
                }
            ]
        }
    }

    generate_stubs(data, str(tmp_path))
    assert not list(tmp_path.glob("**/*.pyi"))


def test_generate_stubs_include_nonpublic(tmp_path: Path) -> None:
    """Verify generate stubs include nonpublic behavior.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    snap: dict[str, JsonValue] = {
        "categories": {
            "layer": [
                {
                    "api_path": "test_fw.nn._PrivateLinear",
                    "kind": "class",
                    "is_public": False,
                    "params": [],
                    "returns_type": "None",
                }
            ]
        }
    }

    out_dir = Path(os.path.join(tmp_path, "stubs_priv"))
    generate_stubs(snap, str(out_dir))

    nn_init = Path(
        os.path.join(
            Path(os.path.join(Path(os.path.join(out_dir, "test_fw")), "nn")),
            "__init__.pyi",
        )
    )
    assert not nn_init.exists()

    generate_stubs(snap, str(out_dir), include_nonpublic=True)
    assert nn_init.exists()
    content = nn_init.read_text()
    assert "class _PrivateLinear:" in content


def test_generate_stubs_list_and_non_dict(tmp_path: Path) -> None:
    """Test generate_stubs when snapshot_data is a list or an unsupported type.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    from ml_ecosystem_snapshots.stubs import validate_pyi_stub

    # Test snapshot_data as list
    list_data: list[dict[str, JsonValue]] = [
        {
            "api_path": "list_fw.mod.helper",
            "kind": "function",
            "params": [{"name": "x", "kind": "POSITIONAL_OR_KEYWORD"}],
        }
    ]
    list_out_dir = Path(os.path.join(tmp_path, "stubs_list"))
    generate_stubs(list_data, str(list_out_dir))
    helper_init = Path(os.path.join(list_out_dir, "list_fw", "mod", "__init__.pyi"))
    assert helper_init.exists()
    assert "def helper(x: Incomplete) -> Incomplete: ..." in helper_init.read_text()

    # Malformed categories (non-dict categories, non-list category items, and non-list params)
    generate_stubs({"categories": "not_a_dict"}, str(tmp_path / "bad_cats"))
    generate_stubs({"categories": {"ops": "not_a_list"}}, str(tmp_path / "bad_cat_list"))
    generate_stubs(
        {"categories": {"ops": [{"name": "fn", "api_path": "m.fn", "kind": "function", "params": "bad"}]}},
        str(tmp_path / "bad_params"),
    )

    # Test snapshot_data as unsupported non-dict non-list type (e.g. tuple)
    invalid_out_dir = Path(os.path.join(tmp_path, "stubs_invalid"))
    invalid_data: tuple[dict[str, JsonValue], ...] = ()
    generate_stubs(invalid_data, str(invalid_out_dir))
    assert not list(invalid_out_dir.glob("**/*.pyi"))

    from ml_switcheroo_types.typeclasses.outcome import Err

    # Test validate_pyi_stub returning Err(SnapshotSchemaError)
    stub_res = validate_pyi_stub("def invalid syntax ::::")
    assert isinstance(stub_res, Err)


def test_generate_stubs_overloads_and_dsl(tmp_path: Path) -> None:
    """Test stub generation with overloads and non-Python domain DSL items.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    snap: dict[str, JsonValue] = {
        "categories": {
            "ops": [
                {
                    "api_path": "dsl_fw.math.add",
                    "kind": "function",
                    "params": [
                        {
                            "name": "x",
                            "annotation": "Tensor",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                        {
                            "name": "y",
                            "annotation": "Tensor",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                    ],
                    "returns_type": "Tensor",
                    "overloads": [
                        {
                            "params": [
                                {
                                    "name": "x",
                                    "annotation": "int",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                },
                                {
                                    "name": "y",
                                    "annotation": "int",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                },
                            ],
                            "returns_type": "int",
                        },
                        {
                            "params": [
                                {
                                    "name": "x",
                                    "annotation": "float",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                },
                                {
                                    "name": "y",
                                    "annotation": "float",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                },
                            ],
                            "returns_type": "float",
                        },
                        {
                            "params": [
                                {"name": "args", "kind": "VAR_POSITIONAL"},
                                {"name": "kwargs", "kind": "VAR_KEYWORD"},
                            ],
                            "returns_type": "Any",
                        },
                    ],
                },
                {
                    "api_path": "dsl_fw.ops.Dense",
                    "kind": "class",
                    "params": [
                        {
                            "name": "units",
                            "annotation": "int",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                    ],
                    "overloads": [
                        {
                            "params": [
                                {
                                    "name": "units",
                                    "annotation": "int",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                },
                                {
                                    "name": "activation",
                                    "annotation": "str",
                                    "default": "'relu'",
                                },
                            ],
                            "returns_type": "None",
                        }
                    ],
                },
                {
                    "api_path": "HMMA16816",
                    "framework": "nvidia_sass",
                    "kind": "function",
                    "params": [
                        {
                            "name": "d",
                            "annotation": "str",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        },
                    ],
                },
            ]
        }
    }

    out_dir = Path(os.path.join(tmp_path, "stubs_overload"))
    generate_stubs(snap, str(out_dir))

    # Math stubs with overloads
    math_pyi = Path(os.path.join(out_dir, "dsl_fw", "math", "__init__.pyi"))
    assert math_pyi.exists()
    math_text = math_pyi.read_text()
    assert "@typing.overload" in math_text
    assert "def add(x: int, y: int) -> int: ..." in math_text
    assert "def add(x: float, y: float) -> float: ..." in math_text
    assert "def add(x: Tensor, y: Tensor) -> Tensor: ..." in math_text

    # Class overloads
    ops_pyi = Path(os.path.join(out_dir, "dsl_fw", "ops", "__init__.pyi"))
    assert ops_pyi.exists()
    ops_text = ops_pyi.read_text()
    assert "@typing.overload" in ops_text
    assert "def __init__(self, units: int, activation: str = 'relu') -> None: ..." in ops_text

    # DSL instruction with single token api_path
    sass_pyi = Path(os.path.join(out_dir, "nvidia_sass", "__init__.pyi"))
    assert sass_pyi.exists()
    sass_text = sass_pyi.read_text()
    assert "def HMMA16816(d: str) -> Incomplete: ..." in sass_text


def test_generate_stubs_class_methods(tmp_path: Path) -> None:
    """Verify that class methods are nested inside class definitions in stubs.

    Args:
        tmp_path: Temporary directory fixture.
    """
    snap: dict[str, JsonValue] = {
        "categories": {
            "tensor": [
                {
                    "api_path": "torch.Tensor",
                    "kind": "class",
                    "params": [],
                    "returns_type": "Tensor",
                },
                {
                    "api_path": "torch.Tensor.add",
                    "kind": "method",
                    "params": [
                        {
                            "name": "other",
                            "annotation": "Tensor",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        }
                    ],
                    "overloads": [
                        {
                            "params": [
                                {
                                    "name": "other",
                                    "annotation": "int",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                }
                            ],
                            "returns_type": "Tensor",
                        }
                    ],
                    "returns_type": "Tensor",
                },
                {
                    "api_path": "torch.Tensor.dim",
                    "kind": "method",
                    "params": [],
                    "returns_type": "int",
                },
                {
                    "api_path": "torch.StandaloneClass.method",
                    "kind": "method",
                    "params": [
                        {
                            "name": "x",
                            "annotation": "float",
                            "kind": "POSITIONAL_OR_KEYWORD",
                        }
                    ],
                    "overloads": [
                        {
                            "params": [
                                {
                                    "name": "x",
                                    "annotation": "int",
                                    "kind": "POSITIONAL_OR_KEYWORD",
                                }
                            ],
                            "returns_type": "int",
                        }
                    ],
                    "returns_type": "float",
                },
                {
                    "api_path": "Parent.foo",
                    "kind": "method",
                    "framework": "standalone_fw",
                    "params": [{"name": "val", "annotation": "str"}],
                    "returns_type": "str",
                },
            ]
        }
    }

    out_dir = Path(os.path.join(tmp_path, "class_methods_stubs"))
    generate_stubs(snap, str(out_dir))

    torch_pyi = Path(os.path.join(out_dir, "torch", "__init__.pyi"))
    assert torch_pyi.exists()
    content = torch_pyi.read_text()

    assert "class Tensor:" in content
    assert "    def __init__(self) -> Tensor: ..." in content
    assert "    @typing.overload" in content
    assert "    def add(self, other: int) -> Tensor: ..." in content
    assert "    def add(self, other: Tensor) -> Tensor: ..." in content
    assert "    def dim(self) -> int: ..." in content
    assert "class StandaloneClass:" in content
    assert "    def method(self, x: float) -> float: ..." in content


def test_generate_stubs_posonly_and_kwonly_separators(tmp_path: Path) -> None:
    """Verify `.pyi` stub formatting preserves `/` and `*` parameter kind separators.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    from ml_switcheroo_types.typeclasses.outcome import Ok, Valid

    from ml_ecosystem_snapshots import (
        extract_snapshot,
        upgrade_to_deterministic,
        upgrade_to_hydrated,
    )

    snap: dict[str, JsonValue] = {
        "categories": {
            "ops": [
                {
                    "api_path": "sep_fw.api.only_pos",
                    "kind": "function",
                    "params": [{"name": "x", "annotation": "int", "kind": "POSITIONAL_ONLY"}],
                    "returns_type": "int",
                },
                {
                    "api_path": "sep_fw.api.pos_then_kw",
                    "kind": "function",
                    "params": [
                        {"name": "x", "annotation": "int", "kind": "POSITIONAL_ONLY"},
                        {"name": "y", "annotation": "int", "default": "1", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "flag", "annotation": "bool", "kind": "KEYWORD_ONLY"},
                    ],
                    "returns_type": "bool",
                },
                {
                    "api_path": "sep_fw.api.vararg_then_kw",
                    "kind": "function",
                    "params": [
                        {"name": "args", "kind": "VAR_POSITIONAL"},
                        {"name": "strict", "annotation": "bool", "kind": "KEYWORD_ONLY"},
                    ],
                    "returns_type": "None",
                },
            ]
        }
    }

    out_dir = tmp_path / "sep_stubs"
    gen_res = generate_stubs(snap, str(out_dir))
    assert isinstance(gen_res, Ok)

    api_pyi = (out_dir / "sep_fw" / "api" / "__init__.pyi").read_text(encoding="utf-8")
    assert "def only_pos(x: int, /) -> int: ..." in api_pyi
    assert "def pos_then_kw(x: int, /, y: int = 1, *, flag: bool) -> bool: ..." in api_pyi
    assert "def vararg_then_kw(*args, strict: bool) -> None: ..." in api_pyi

    ir_res = extract_snapshot("ir")
    assert isinstance(ir_res, Ok)
    hyd_val = upgrade_to_hydrated(ir_res.value)
    assert isinstance(hyd_val, Valid)
    det_val = upgrade_to_deterministic(hyd_val.value)
    assert isinstance(det_val, Valid)
