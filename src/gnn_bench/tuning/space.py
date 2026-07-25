"""Generic categorical search-space protocol for the tuning harness.

The tuning loop is model-agnostic; the caller injects a concrete `Space`
describing their categorical grid. The tuning package never references
specific hyperparameter names. Architecture / model-specific knobs
(e.g. ``num_layers``, ``hidden_dim``, GAT ``heads``) belong in the
caller's space definition, not here.

Reference implementation: :class:`CategoricalGridSpace`, which materialises
a fixed Cartesian product of named axes.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable, Iterator, Protocol, runtime_checkable


@runtime_checkable
class Space(Protocol):
    """Protocol for a categorical search space over a fixed finite grid.

    Implementations MUST guarantee:
      * ``suggest`` uses ``trial.suggest_categorical`` so TPE works with
        exact cell identities and JournalStorage round-trips are lossless.
      * ``cell_key`` returns a stable hashable identity such that two
        params dicts produced by ``suggest`` (or recovered from the
        journal, where ``int`` may be promoted to ``float``) hash equal
        iff they describe the same cell.
      * ``all_cells`` enumerates the entire grid in deterministic order.
      * ``grid_size`` equals ``len(list(all_cells()))``.
      * ``param_names`` lists every key produced by ``suggest``.
      * ``random_unseen`` returns one params dict whose ``cell_key`` is
        not in ``seen``, or ``None`` when every cell has been visited.
    """

    @property
    def grid_size(self) -> int: ...

    @property
    def param_names(self) -> tuple[str, ...]: ...

    def suggest(self, trial: Any) -> dict[str, Any]: ...

    def cell_key(self, params: dict[str, Any]) -> tuple: ...

    def all_cells(self) -> Iterable[dict[str, Any]]: ...

    def random_unseen(
        self, seen: set[tuple], rng: random.Random
    ) -> dict[str, Any] | None: ...


@dataclass(frozen=True)
class CategoricalGridSpace:
    """Concrete :class:`Space` backed by an ordered tuple of (name, values)
    axes.

    Args:
        axes: ordered tuple ``((name, values), ...)``. Order determines
            both ``param_names`` order and ``cell_key`` tuple order.
            Each ``values`` element must be a tuple (immutable, hashable).

    Type coercion in ``cell_key``: uses the first element of each axis as
    a type witness, then coerces incoming values to ``bool``, ``int``,
    or ``float`` accordingly. This makes the key invariant under the
    int -> float promotion that Optuna's journal storage performs on
    round-trip.
    """

    axes: tuple[tuple[str, tuple[Any, ...]], ...]

    def __post_init__(self) -> None:
        if not self.axes:
            raise ValueError("CategoricalGridSpace requires at least one axis")
        names = [n for n, _ in self.axes]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate axis names: {names}")
        for name, vals in self.axes:
            if len(vals) == 0:
                raise ValueError(f"axis {name!r} has no values")

    @property
    def grid_size(self) -> int:
        n = 1
        for _, vals in self.axes:
            n *= len(vals)
        return n

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.axes)

    def suggest(self, trial: Any) -> dict[str, Any]:
        return {
            name: trial.suggest_categorical(name, list(vals))
            for name, vals in self.axes
        }

    def cell_key(self, params: dict[str, Any]) -> tuple:
        out: list[Any] = []
        for name, vals in self.axes:
            v = params[name]
            ref = vals[0]
            if isinstance(ref, bool):
                out.append(bool(v))
            elif isinstance(ref, int):
                out.append(int(v))
            elif isinstance(ref, float):
                out.append(float(v))
            else:
                out.append(v)
        return tuple(out)

    def all_cells(self) -> Iterator[dict[str, Any]]:
        names = [n for n, _ in self.axes]
        value_lists = [list(v) for _, v in self.axes]
        for combo in product(*value_lists):
            yield dict(zip(names, combo))

    def random_unseen(
        self, seen: set[tuple], rng: random.Random
    ) -> dict[str, Any] | None:
        cells = list(self.all_cells())
        rng.shuffle(cells)
        for c in cells:
            if self.cell_key(c) not in seen:
                return c
        return None
