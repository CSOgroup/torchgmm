from __future__ import annotations

import copy
import inspect
import json
import logging
import pickle
import warnings
from abc import ABC
from pathlib import Path
from typing import Any, TypeVar

from torchgmm.base.runtime import RuntimeConfig
from torchgmm.base.utils.path import PathType

from .exception import NotFittedError

E = TypeVar("E", bound="BaseEstimator")  # type: ignore
T = TypeVar("T")

logger = logging.getLogger(__name__)


def _fitted_annotations(cls: type) -> dict[str, Any]:
    """Return the annotations of the nearest class in the MRO that declares any.

    ``instance.__annotations__`` is not available on Python 3.14 (PEP 649) for classes that
    declare no annotations themselves, so walk the MRO explicitly.
    """
    for klass in cls.__mro__:
        annotations = inspect.get_annotations(klass)
        if annotations:
            return annotations
    return {}


class BaseEstimator(ABC):
    """
    Base estimator class that all estimators should inherit from.

    Provides Scikit-learn-compatible parameter inspection (``get_params``, ``set_params``,
    ``clone``), serialization (``save``, ``load``), and a unified pure-PyTorch
    :class:`~torchgmm.base.runtime.RuntimeConfig` that accepts both direct keyword arguments
    (``accelerator``, ``devices``, ``max_epochs``, ``precision``, ``strategy``,
    ``enable_progress_bar``) and legacy ``trainer_params`` dictionaries.
    """

    def __init__(
        self,
        *,
        default_params: dict[str, Any] | None = None,
        user_params: dict[str, Any] | None = None,
        overwrite_params: dict[str, Any] | None = None,
    ):
        self.trainer_params = user_params
        self.trainer_params_user = user_params
        self._default_trainer_params = default_params or {}
        self._overwrite_trainer_params = overwrite_params or {}

    def runtime_config(
        self,
        *,
        default_max_epochs: int | None = None,
        max_epochs: int | None = None,
        accelerator: Any = None,
        devices: Any = None,
        precision: Any = None,
        strategy: str | None = None,
        enable_progress_bar: bool | None = None,
    ) -> RuntimeConfig:
        """Resolve the :class:`~torchgmm.base.runtime.RuntimeConfig` for this estimator."""
        merged_tp = {
            **self._default_trainer_params,
            **(self.trainer_params or {}),
            **self._overwrite_trainer_params,
        }
        eff_default_max_epochs = (
            default_max_epochs
            if default_max_epochs is not None
            else int(self._default_trainer_params.get("max_epochs", 100))
        )
        return RuntimeConfig.resolve(
            default_max_epochs=eff_default_max_epochs,
            max_epochs=max_epochs if max_epochs is not None else getattr(self, "max_epochs", None),
            accelerator=accelerator if accelerator is not None else getattr(self, "accelerator", None),
            devices=devices if devices is not None else getattr(self, "devices", None),
            precision=precision if precision is not None else getattr(self, "precision", None),
            strategy=strategy if strategy is not None else getattr(self, "strategy", None),
            enable_progress_bar=(
                enable_progress_bar if enable_progress_bar is not None else getattr(self, "enable_progress_bar", None)
            ),
            trainer_params=merged_tp,
        )

    # ---------------------------------------------------------------------------------------------
    # PERSISTENCE

    @property
    def persistent_attributes(self) -> list[str]:
        """Returns the list of fitted attributes that ought to be saved and loaded."""
        return list(_fitted_annotations(type(self)))

    def save(self, path: PathType) -> None:
        """Saves the estimator to the provided directory."""
        path = Path(path)
        assert not path.exists() or path.is_dir(), "Estimators can only be saved to a directory."

        path.mkdir(parents=True, exist_ok=True)
        self.save_parameters(path)
        try:
            self.save_attributes(path)
        except NotFittedError:
            pass

    def save_parameters(self, path: Path) -> None:
        """Saves the parameters of this estimator using JSON (falling back to pickle)."""
        params = self.get_params()
        try:
            data = json.dumps(params, indent=4)
            with (path / "params.json").open("w+") as f:
                f.write(data)
        except TypeError:
            warnings.warn(
                f"Failed to serialize parameters of `{self.__class__.__name__}` to JSON. Falling back to `pickle`.",
                stacklevel=2,
            )
            with (path / "params.pickle").open("wb+") as f:
                pickle.dump(params, f)

    def save_attributes(self, path: Path) -> None:
        """Saves the fitted attributes of this estimator using JSON (falling back to pickle)."""
        if len(self.persistent_attributes) == 0:
            return

        attributes = {attribute: getattr(self, attribute) for attribute in self.persistent_attributes}
        try:
            data = json.dumps(attributes, indent=4)
            with (path / "attributes.json").open("w+") as f:
                f.write(data)
        except TypeError:
            warnings.warn(
                f"Failed to serialize fitted attributes of `{self.__class__.__name__}` to JSON. "
                "Falling back to `pickle`.",
                stacklevel=2,
            )
            with (path / "attributes.pickle").open("wb+") as f:
                pickle.dump(attributes, f)

    @classmethod
    def load(cls: type[E], path: PathType) -> E:
        """Loads the estimator and (if available) the fitted model from ``path``."""
        path = Path(path)
        assert path.is_dir(), "Estimators can only be loaded from a directory."

        estimator = cls.load_parameters(path)
        try:
            estimator.load_attributes(path)
        except FileNotFoundError:
            warnings.warn(f"Failed to read fitted attributes of `{cls.__name__}` at path '{path}'", stacklevel=2)

        return estimator

    @classmethod
    def load_parameters(cls: type[E], path: Path) -> E:
        """Initializes this estimator by loading its parameters from ``path``."""
        json_path = path / "params.json"
        pickle_path = path / "params.pickle"

        if json_path.exists():
            with json_path.open() as f:
                params = json.load(f)
        else:
            with pickle_path.open("rb") as f:
                params = pickle.load(f)

        return cls(**params)

    def load_attributes(self, path: Path) -> None:
        """Loads the fitted attributes that are stored at ``path``."""
        json_path = path / "attributes.json"
        pickle_path = path / "attributes.pickle"

        if json_path.exists():
            with json_path.open() as f:
                self.set_params(json.load(f))
        else:
            with pickle_path.open("rb") as f:
                self.set_params(pickle.load(f))

    # ---------------------------------------------------------------------------------------------
    # SKLEARN INTERFACE

    def get_params(self, deep: bool = True) -> dict[str, Any]:  # pylint: disable=unused-argument
        """Returns the estimator's parameters as passed to the initializer."""
        signature = inspect.signature(self.__class__.__init__)
        parameters = [p.name for p in signature.parameters.values() if p.name != "self"]
        return {p: getattr(self, p) for p in parameters}

    def set_params(self: E, values: dict[str, Any]) -> E:
        """Sets the provided values on the estimator."""
        for key, value in values.items():
            setattr(self, key, value)
        return self

    def clone(self: E) -> E:
        """Clones the estimator without copying any fitted attributes."""
        return self.__class__(
            **{
                name: param.clone() if isinstance(param, BaseEstimator) else copy.deepcopy(param)
                for name, param in self.get_params().items()
            }
        )

    # ---------------------------------------------------------------------------------------------
    # SPECIAL METHODS

    def __getattr__(self, key: str) -> Any:
        if key in self.__dict__:
            return self.__dict__[key]
        if key.endswith("_") and not key.endswith("__") and key in _fitted_annotations(type(self)):
            raise NotFittedError(f"`{self.__class__.__name__}` has not been fitted yet")
        raise AttributeError(f"Attribute `{key}` does not exist on type `{self.__class__.__name__}`.")
