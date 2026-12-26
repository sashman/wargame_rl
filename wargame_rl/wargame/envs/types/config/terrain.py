"""Terrain configuration: fixed pieces, named maps and the random generator."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from wargame_rl.wargame.envs.types.config.entities import ObjectiveConfig
from wargame_rl.wargame.envs.types.geometry import Polygon


class WallConfig(BaseModel):
    """A solid block: a turned rectangle, or a pillar if it has no width or depth.

    Lengths are in board units. `angle` is in radians, and a point is brought
    into the block's own frame by turning it by that angle.
    """

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    width: float = Field(ge=0)
    depth: float = Field(ge=0)
    angle: float = 0.0
    rounding: float = Field(
        default=0.0, ge=0, description="How far the block is grown outwards."
    )
    height: float = Field(
        default=5.0, gt=0, description="Sight passes over it above this height."
    )


class TerrainPieceConfig(BaseModel):
    """One terrain piece: either an axis-aligned rectangle or an explicit outline.

    Exactly one of the two. A rectangle is the historical form and is authored in
    *inclusive cell* coordinates, so `(5, 5, 5, 5)` is one cell; an outline is
    authored in continuous board units and is taken literally. Mixing the two
    conventions in one field is how a layout silently comes out a unit small, so
    they are separate fields with a validator rather than one overloaded one.
    """

    model_config = ConfigDict(extra="forbid")

    footprint: tuple[int, int, int, int] | None = Field(
        default=None,
        description="Bounding rectangle (x0, y0, x1, y1) in inclusive grid cells.",
    )
    outline: list[tuple[float, float]] | None = Field(
        default=None,
        min_length=3,
        description="Closed outline as (x, y) vertices in board units. May be "
        "concave. Mutually exclusive with `footprint`.",
    )
    walls: list[WallConfig] = Field(
        default_factory=list,
        description="Solid blocks standing in this piece. They do nothing until "
        "`solid_walls` or `base_edge_shooting` is on.",
    )
    dense: bool = Field(
        default=True,
        description="Whether units can hide in this piece. Read only when "
        "`hidden_units` is on.",
    )

    @model_validator(mode="after")
    def exactly_one_shape(self) -> "TerrainPieceConfig":
        """A piece is a rectangle or an outline, never both and never neither."""
        if (self.footprint is None) == (self.outline is None):
            raise ValueError(
                "a terrain piece needs exactly one of `footprint` or `outline`"
            )
        return self

    def to_polygon(self) -> Polygon:
        """Resolve whichever form was authored into the one shape type."""
        if self.outline is not None:
            return Polygon.from_points(self.outline)
        assert self.footprint is not None
        return Polygon.from_cell_rect(*self.footprint)


class DeploymentConfig(BaseModel):
    """The two zones a layout is played with, as outlines rather than rectangles.

    The real deployments are mostly not rectangles: of the six the tables use,
    one is a pair of triangles split by a board diagonal, two are stepped
    staircases and one is bounded by arcs. Only `long_edges` and `short_edges`
    resemble the axis-aligned bands `deployment_zone` describes -- 11 of the 45
    tables -- which is why a map carries its own.

    The names are **ours** -- `long_edges`, `stepped_columns` and so on describe
    the shape, because the published names belong to the product the rules
    derive from and `tests/test_no_ip_references.py` keeps those out of the repo.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="Geometric name for the shape, ours rather than the "
        "published one. Useful as a stratum: 'does the agent do worse when the "
        "armies face each other across the short axis' is a real question."
    )
    player: list[tuple[float, float]] = Field(
        min_length=3, description="The player's zone, as a closed outline."
    )
    opponent: list[tuple[float, float]] = Field(
        min_length=3, description="The opponent's zone, as a closed outline."
    )

    def player_polygon(self) -> Polygon:
        return Polygon.from_points(self.player)

    def opponent_polygon(self) -> Polygon:
        return Polygon.from_points(self.opponent)


class TerrainMapConfig(BaseModel):
    """A named fixed terrain layout, stored on its own in `configs/evaluation/maps/`.

    Kept out of `WargameEnvConfig` deliberately. A map is meant to be swapped
    onto an *existing* scenario — `just measure-maps` overrides `terrain` on the
    golden config once per map — so that final evaluation runs the same reward,
    opponent and force composition the agent was trained under. A config per map
    would duplicate a 13 KB scenario N times and let evaluation drift from
    training the first time a reward term changed.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Map identifier, used as the row label.")
    terrain: list[TerrainPieceConfig] = Field(
        description="The layout's pieces. Replaces the scenario's own terrain."
    )
    objectives: list[ObjectiveConfig] | None = Field(
        default=None,
        description="The layout's objectives, replacing the scenario's own and "
        "setting `number_of_objectives` to this length. Optional, so a map that "
        "carries terrain alone keeps scoring under the scenario's own objective "
        "placement. Every entry must be determined — an `area` outline or x/y — "
        "since a map's objectives are part of the layout and a randomly placed "
        "one would make the map's rows differ run to run.",
    )

    deployment: DeploymentConfig | None = Field(
        default=None,
        description="The layout's own deployment zones, replacing the "
        "scenario's rectangular ones. Optional, so a map without them keeps "
        "deploying under `deployment_zone` exactly as before.",
    )

    @model_validator(mode="after")
    def objectives_are_determined(self) -> "TerrainMapConfig":
        """Reject an objective with neither an area nor coordinates.

        A fixed map exists so a row means the same thing every time it is run.
        A random objective inside one would reintroduce exactly the variance the
        map was written to remove, and `place_for_episode` only honours fixed
        positions when *every* entry has them — so one bare entry would silently
        randomise all of them.
        """
        if self.objectives is None:
            return self
        undetermined = [
            i
            for i, objective in enumerate(self.objectives)
            if objective.x is None and objective.area is None
        ]
        if undetermined:
            raise ValueError(
                f"map '{self.name}': objectives {undetermined} have neither an "
                "area nor x/y; every objective in a fixed map must be determined"
            )
        return self


class MapPoolConfig(BaseModel):
    """Draw a whole layout — terrain *and* objectives — from a set of fixed maps.

    The third terrain mode, beside a fixed `terrain` list and a generated
    `random_terrain`, and the only one that trains on real tables. A layout is
    drawn per episode from the pool, so a run sees the distribution the maps
    describe rather than one board or a generator's idea of one.

    `names` is what splits the pool. Training on every map in `directory` leaves
    no layout the agent has not seen, and a transfer number quoted against it
    means nothing; naming a subset here and its complement in the evaluation
    config keeps a held-out set. None means every map in the directory, which is
    the right default for *evaluation* and the wrong one for training.
    """

    model_config = ConfigDict(extra="forbid")

    directory: str = Field(
        description="Directory of `TerrainMapConfig` YAML files, relative to the "
        "working directory."
    )
    mirror: bool = Field(
        default=False,
        description=(
            "Draw each layout in one of four orientations — as authored, "
            "reflected in x, in y, or in both — chosen uniformly per episode. "
            "This targets a *measured* defect: the same checkpoint scored "
            "-1.4 vp on tables it trained on and -23.8 on tables it had not, so "
            "the gap was generalisation and 36 layouts is a small distribution. "
            "**It buys exactly 2x, not 4x** — provably, since the tables are "
            "generated from the layout API. They are point-symmetric to the "
            "measurement floor: over all 45, a table sits a median of 0.00 and "
            "at worst 0.71 board units from its own 180-degree rotation, where "
            "the hand-traced ones sat 1.7 out and at worst 3.9. So rot180 is the "
            "identity, and because it commutes with the x reflection, flip_y IS "
            "flip_x and flip_xy IS the original: four orientations collapse to "
            "two, the table and its side-swap. The side-swap is legitimate only "
            "while the two deployment zones mirror each other — check that "
            "before enabling it on an asymmetric scenario. All four are still "
            "drawn; two are now exact duplicates and the redundancy costs "
            "nothing. Off by default, so an existing pool draws exactly what "
            "it always did."
        ),
    )
    names: list[str] | None = Field(
        default=None,
        description="Map names to draw from, by `name` rather than filename. "
        "None = every map in the directory. Name the split explicitly for a "
        "training run, or it consumes the evaluation set.",
    )


class RandomTerrainConfig(BaseModel):
    """Regenerate terrain footprints randomly at the start of every episode.

    The piece *count* is fixed while size and position vary. This is a hard
    constraint, not a simplification: `observations_to_tensor_batch` stacks the
    terrain arrays of a whole batch with `np.stack`, so a batch containing
    episodes with different piece counts cannot be collated.

    Randomising terrain is what makes a cover result falsifiable. With a fixed
    layout a policy can memorise a handful of rectangles; with a fresh layout
    every episode it has to read the terrain tokens in the observation.
    """

    model_config = ConfigDict(extra="forbid")

    count: int = Field(
        gt=0,
        default=7,
        description="Number of terrain pieces. Constant across episodes.",
    )
    min_size: int = Field(
        gt=0, default=5, description="Minimum footprint side length in cells."
    )
    max_size: int = Field(
        gt=0, default=7, description="Maximum footprint side length in cells."
    )
    mirror_mode: str = Field(
        default="reflect_x",
        pattern="^(reflect_x|rotate_180)$",
        description=(
            "How `mirror` pairs pieces. `reflect_x` puts a mirror line down the "
            "middle of the table. `rotate_180` makes the layout point-symmetric "
            "about the board centre, which is **what the real tables actually "
            "are**: measured over all 45 generated layouts, a table sits a median "
            "of 0.00 board units from its own 180-degree rotation and at worst "
            "0.71, because a fair tournament table is built so neither side gets "
            "the better ground. The 1.7 median recorded here before 2026-08-20 "
            "was tracing error, not the tables. A generated table reflected in x alone has a "
            "mirror line the real ones do not, and that is a regularity a policy "
            "can learn and the eval maps will never reward. `reflect_x` remains "
            "the default so existing runs are unchanged."
        ),
    )
    angled_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Share of *small* pieces given a random facing rather than sitting "
            "square to the board. A layout of perfectly axis-aligned boxes is a "
            "tell, and the real tables are not laid out that way. Small only — "
            "the lower half of the spec's size range — because a large ruin "
            "turned off-axis reads as a mistake, and because an angled piece is "
            "shrunk to fit the footprint it was allotted, which costs a bigger "
            "piece more coverage. That shrink is not optional: the rectangles "
            "are chosen to be mutually clear, and a turned rectangle sweeps "
            "outside its box, so turning without shrinking would generate "
            "overlapping ruins. 0.0 by default, which is the exact no-op."
        ),
    )
    mirror: bool = Field(
        default=True,
        description="Mirror the layout across the vertical centre line. Deployment "
        "zones are fixed to the left and right of the board, so an asymmetric "
        "random layout would systematically favour one side.",
    )
    edge_margin: int = Field(
        ge=0, default=2, description="Keep footprints this far from the board edge."
    )
    min_gap: int = Field(
        ge=0,
        default=1,
        description="Minimum clear cells between two footprints. 0 lets them touch.",
    )
    n_vertices: int | None = Field(
        default=None,
        ge=3,
        description="Generate convex n-gons with this many vertices instead of "
        "axis-aligned rectangles. None (the default) keeps rectangles, which is "
        "what every terrain profile in the repo was tuned against. Outlines hide "
        "*less* board than the rectangles they replace at equal size, and pack "
        "*tighter* — so re-derive a profile with `just measure-terrain` after "
        "turning this on rather than porting the old numbers.",
    )

    @model_validator(mode="after")
    def sizes_ordered(self) -> "RandomTerrainConfig":
        """Reject an inverted size range."""
        if self.min_size > self.max_size:
            raise ValueError(
                f"min_size ({self.min_size}) must not exceed max_size ({self.max_size})"
            )
        return self
