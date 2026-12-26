"""Per-entity configuration: weapon profiles, models and objectives."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from wargame_rl.wargame.envs.types.config._validation import (
    _validate_coords_both_or_neither,
)
from wargame_rl.wargame.envs.types.geometry import Polygon

# A 32mm infantry figure, in inches. Vehicles and monsters set their own.
INFANTRY_HEIGHT_IN = 1.85


class WeaponProfile(BaseModel):
    """Weapon stat block with range and resolution stats."""

    model_config = ConfigDict(extra="forbid")

    range: int = Field(gt=0, description="Maximum range in grid cells")
    attacks: int = Field(
        default=2, gt=0, description="Number of hit rolls per shooting action"
    )
    ballistic_skill: int = Field(
        default=3, ge=2, le=6, description="D6 roll needed to hit (e.g. 3 means 3+)"
    )
    strength: int = Field(
        default=4, gt=0, description="For wound roll comparison vs target toughness"
    )
    ap: int = Field(
        default=1,
        ge=0,
        description="Armour penetration (worsens target save by this amount)",
    )
    damage: int = Field(default=1, gt=0, description="Wounds inflicted per failed save")


class MeleeWeaponProfile(BaseModel):
    """A melee weapon: the same attack sequence, hit on Melee Skill, no range.

    A separate type rather than fields on `WeaponProfile`, for two reasons that
    are both silent-failure shaped. `max_weapon_ranges` takes
    `max(w.range for w in model.weapons)`, so a melee profile carrying any range
    at all would widen the model's SHOOTING reach. And `expected_damage_matrix`
    packs `WeaponProfile` into a fixed `(n, 5)` array that feeds the observation
    tensor, so widening that model risks the observation golden for nothing.

    ⚠ **Cover does not apply.** `docs/rules/12-fight-phase.md` grants none, and
    cover here is a property of sight. So a charge is the one attack that strips
    the defender's only structural advantage on a board where every objective is
    a ruin -- which also means the expected damage of a melee weapon is NOT
    comparable to a shooting figure measured with cover in play.

    ⚠ **There is no lethality-neutral profile by default, but there is one.**
    Holding melee's expected damage to what an engaged model forfeits in
    shooting needs roughly 0.024 per model per fight. `strength` is what gets
    you there, not skill: `wound_roll_threshold` returns 6 whenever
    `2 * strength <= toughness`, so S1 against T3 wounds on 6+ and
    `A1 / MS6+ / S1 / AP2` lands at 0.0232. The defaults below are NOT that
    profile -- they are an ordinary weapon, and a scenario that wants
    lethality-neutral melee must say so.
    """

    model_config = ConfigDict(extra="forbid")

    attacks: int = Field(default=2, gt=0, description="Number of hit rolls per fight")
    melee_skill: int = Field(
        default=3, ge=2, le=6, description="D6 roll needed to hit (e.g. 3 means 3+)"
    )
    strength: int = Field(
        default=4, gt=0, description="For wound roll comparison vs target toughness"
    )
    ap: int = Field(
        default=1,
        ge=0,
        description="Armour penetration (worsens target save by this amount)",
    )
    damage: int = Field(default=1, gt=0, description="Wounds inflicted per failed save")


class ModelConfig(BaseModel):
    """Per-model configuration (position, group, stats, etc.).

    When *x* and *y* are provided the model is placed at that exact cell;
    otherwise it is placed randomly in the deployment zone.
    """

    model_config = ConfigDict(extra="forbid")

    x: float | None = Field(
        default=None,
        ge=0,
        description="X coordinate on the board. If None, placed randomly.",
    )
    y: float | None = Field(
        default=None,
        ge=0,
        description="Y coordinate on the board. If None, placed randomly.",
    )
    group_id: int = Field(
        default=0,
        ge=0,
        description=(
            "The group this model belongs to -- this project's name for the "
            "rules' *unit*, chosen to keep the vocabulary its own. It is the "
            "rules concept wherever one is needed: models in a group ignore "
            "each other, and their target's group, when tracing line of sight. "
            "It also drives cohesion rewards, spawn clustering and the "
            "observation one-hot. Group numbering is per army, so player group "
            "0 and opponent group 0 are different groups."
        ),
    )
    move: float | None = Field(
        default=None,
        gt=0,
        description=(
            "The rules' Move (M) characteristic for this model, in inches: the "
            "furthest it may travel in one normal move. None takes the "
            "scenario's `max_move_speed`, which is what every config did before "
            "this field existed, so leaving it unset is an exact no-op. Set it "
            "when the two armies -- or two units in one army -- are not equally "
            "fast. The speed bins stay uniform in *count*; each model's bins "
            "just span its own M, so the action space is unchanged."
        ),
    )
    max_wounds: int = Field(default=1, gt=0)
    toughness: int = Field(default=3, gt=0, description="Wound roll comparison stat")
    save: int = Field(
        default=4,
        ge=2,
        le=7,
        description="Base armour save (e.g. 4 means 4+, 7 means no armour)",
    )
    height: float = Field(
        default=INFANTRY_HEIGHT_IN,
        gt=0,
        description="How tall the model is, in inches, which decides what it "
        "sees over walls. Read only when `base_edge_shooting` is on.",
    )
    can_hide: bool = Field(
        default=True,
        description="Whether the model can hide in dense terrain, as infantry "
        "can. Read only when `hidden_units` is on.",
    )
    weapons: list[WeaponProfile] = Field(
        default_factory=list,
        description="Weapon profiles. Empty = cannot shoot.",
    )
    melee_weapons: list[MeleeWeaponProfile] = Field(
        default_factory=list,
        description=(
            "Melee weapons. Empty (the default) means this model cannot fight "
            "in melee at all, which is an exact no-op for every config written "
            "before the fight phase existed."
        ),
    )

    @model_validator(mode="after")
    def coords_both_or_neither(self) -> "ModelConfig":
        _validate_coords_both_or_neither(self.x, self.y)
        return self


class ObjectiveConfig(BaseModel):
    """Per-objective configuration (position, radius, etc.).

    When *x* and *y* are provided the objective is placed at that exact cell;
    otherwise it is placed randomly outside the deployment zone.
    """

    model_config = ConfigDict(extra="forbid")

    x: float | None = Field(
        default=None,
        ge=0,
        description="X coordinate on the board. If None, placed randomly.",
    )
    y: float | None = Field(
        default=None,
        ge=0,
        description="Y coordinate on the board. If None, placed randomly.",
    )
    radius_size: float | None = Field(
        default=None,
        gt=0,
        description="Override the global objective_radius_size for this objective",
    )
    area: list[tuple[float, float]] | None = Field(
        default=None,
        min_length=3,
        description="Make this objective an *area* rather than a marker: the "
        "outline is the objective, and a model controls it by standing inside. "
        "Its `location` becomes the outline's centroid so anything steering "
        "toward an objective still has a point to aim at. Mutually exclusive "
        "with x/y and with radius_size.",
    )

    @model_validator(mode="after")
    def coords_both_or_neither(self) -> "ObjectiveConfig":
        _validate_coords_both_or_neither(self.x, self.y)
        return self

    @model_validator(mode="after")
    def an_area_is_not_also_a_disc(self) -> "ObjectiveConfig":
        """An area objective has no centre and no radius to override.

        Accepting both would leave two definitions of "in range" and no way to
        tell which one a result was measured under.
        """
        if self.area is None:
            return self
        if self.x is not None or self.y is not None:
            raise ValueError(
                "an area objective is positioned by its outline; drop x and y"
            )
        if self.radius_size is not None:
            raise ValueError(
                "an area objective has no radius; control is standing inside it"
            )
        return self

    def to_polygon(self) -> Polygon | None:
        """The objective's area, or None when it is a marker with a radius."""
        return None if self.area is None else Polygon.from_points(self.area)
