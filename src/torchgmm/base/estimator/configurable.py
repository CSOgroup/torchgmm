from pathlib import Path
from typing import Any, Generic, TypeVar

from torchgmm.base.nn._protocols import ConfigurableModule
from torchgmm.base.utils import get_generic_type

from .base import BaseEstimator, _fitted_annotations
from .exception import NotFittedError

M = TypeVar("M", bound=ConfigurableModule)  # type: ignore


class ConfigurableBaseEstimator(BaseEstimator, Generic[M]):
    """
    Extension of the base estimator which allows to manage a single model that uses the
    :class:`torchgmm.base.nn.Configurable` mixin.
    """

    model_: M

    @property
    def persistent_attributes(self) -> list[str]:
        # Store the module separately. Initialization-only fits may lack optional metrics.
        return [name for name in super().persistent_attributes if name != "model_" and name in vars(self)]

    def save_attributes(self, path: Path) -> None:
        # First, store simple attributes
        super().save_attributes(path)

        # Then, store the model
        self.model_.save(path / "model")

    def load_attributes(self, path: Path) -> None:
        # Estimators without fitted attributes besides the model save no scalar attributes file.
        model_only = set(_fitted_annotations(type(self))) <= {"model_"}
        has_attributes = (path / "attributes.json").exists() or (path / "attributes.pickle").exists()
        if has_attributes or not model_only or not (path / "model").is_dir():
            super().load_attributes(path)

        # Then, load the model
        model_cls = get_generic_type(self.__class__, ConfigurableBaseEstimator)
        try:
            self.model_ = model_cls.load(path / "model")  # type: ignore
        except FileNotFoundError as error:
            # BaseEstimator.load treats missing scalar attributes as an unfitted estimator.
            raise RuntimeError(f"Incomplete model checkpoint at {path / 'model'}") from error

    def __getattr__(self, key: str) -> Any:
        try:
            return super().__getattr__(key)
        except AttributeError as e:
            if key.endswith("_") and not key.endswith("__") and not key.startswith("_"):
                raise NotFittedError(f"`{self.__class__.__name__}` has not been fitted yet") from e
            raise e
