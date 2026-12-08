"""Simulated trip, weather and local time behind `get_vehicle_status` (no network, no real map).

One invented route (`configs/trip.yaml`): places with km marks from km 0 and the road of each stretch.
The vehicle state holds the trip: `destination`, `trip_from_km` (route km mark where the trip started),
`trip_km_done` and `clock` (HH:MM). A destination on the route is `|D - S|` km away in the direction of
travel; any other destination is `default_distance_km` away, off the route (the position stays at the
start mark). Tests and benchmarks use the fixed state. The demo's live mode takes the clock from a
callable (the system clock, or a `SimClock` that runs `scale` times faster and can be paused) and advances
the position at `speed_kmh` from the moment the trip started. It starts at `start_place` (default: the
route start) and heads for the last place of the route (from the last place: the first).
`Trip.snapshot` is the read-only view of the trip that the demo's cockpit shows.
"""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ova.agent.vehicle import ToolResult, VehicleState

Sky = Literal["clear", "cloudy", "rain", "fog", "snow"]
TRIP_FIELDS = ("local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination")
_NEEDS_DESTINATION = ("trip_progress", "trip_eta", "weather_destination")


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Waypoint(_Cfg):
    place: str
    km: int
    road: str


class WeatherBand(_Cfg):
    start: str = Field(alias="from", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    sky: Sky
    temp_c: int


class TripCfg(_Cfg):
    speed_kmh: int = Field(gt=0)
    default_distance_km: int = Field(gt=0)
    route: list[Waypoint] = Field(min_length=1)
    weather: dict[str, list[WeatherBand]]

    @model_validator(mode="after")
    def _check(self) -> TripCfg:
        if self.route[0].km != 0:
            raise ValueError("the route must start at km 0")
        marks = [w.km for w in self.route]
        if any(b <= a for a, b in pairwise(marks)):
            raise ValueError("route km marks must increase")
        if "default" not in self.weather:
            raise ValueError("weather needs a 'default' entry")
        for place, bands in self.weather.items():
            starts = [b.start for b in bands]
            if not bands or starts != sorted(starts):
                raise ValueError(f"weather for {place!r}: bands must be non-empty and in time order")
            if starts[0] != "00:00":
                raise ValueError(f"weather for {place!r}: the first band must start at 00:00")
        return self


def load_trip(path: Path) -> TripCfg:
    return TripCfg.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _key(place: str) -> str:
    """Casefold, no accents ("Salo" is Salò), single spaces, no leading "the "."""
    t = "".join(c for c in unicodedata.normalize("NFKD", place.casefold()) if not unicodedata.combining(c))
    return " ".join(t.split()).removeprefix("the ")


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _hhmm(minutes: int) -> str:
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


class SimClock:
    """A pausable clock that runs `scale` times faster than real time: `() -> datetime`.

    Returns `start` plus the unpaused real seconds since creation, times `scale`.
    """

    def __init__(
        self, start: datetime, scale: float, monotonic: Callable[[], float] = time.monotonic
    ) -> None:
        self.start, self.scale, self._monotonic = start, scale, monotonic
        self._elapsed = 0.0  # real seconds run before the current stretch
        self._since: float | None = monotonic()  # start of the current stretch; None while paused

    @property
    def paused(self) -> bool:
        return self._since is None

    def pause(self) -> None:
        if self._since is not None:
            self._elapsed += self._monotonic() - self._since
            self._since = None

    def resume(self) -> None:
        if self._since is None:
            self._since = self._monotonic()

    def __call__(self) -> datetime:
        real = self._elapsed + (0.0 if self._since is None else self._monotonic() - self._since)
        return self.start + timedelta(seconds=real * self.scale)


class Trip:
    def __init__(
        self,
        cfg: TripCfg,
        live: bool = False,
        now: Callable[[], datetime] = datetime.now,
        start_place: str | None = None,
    ) -> None:
        self.cfg, self.live, self._now = cfg, live, now
        self._marks = {_key(w.place): w.km for w in cfg.route}
        self._anchor: datetime | None = None  # live mode: when the current trip started
        self._start_km = 0
        if start_place is not None:
            if _key(start_place) not in self._marks:
                raise ValueError(f"trip_start_place {start_place} is not on the route")
            self._start_km = self._marks[_key(start_place)]

    def pause(self) -> None:
        if isinstance(self._now, SimClock):
            self._now.pause()

    def resume(self) -> None:
        if isinstance(self._now, SimClock):
            self._now.resume()

    # --- state changes ------------------------------------------------------------------

    def start_session(self, state: VehicleState) -> None:
        """Live mode only: the demo starts at the start place, heading for the route's last place (the first, from the last), now."""
        if not self.live:
            return
        first, last = self.cfg.route[0], self.cfg.route[-1]
        # North (the route's last place) unless the start is already there: then the first place.
        state.destination = (first if self._start_km >= last.km else last).place
        state.trip_from_km, state.trip_km_done = self._start_km, 0
        self._anchor = self._now()
        state.clock = _hhmm(self._anchor.hour * 60 + self._anchor.minute)

    def navigate(self, state: VehicleState, destination: str) -> ToolResult:
        """A new trip from the current position."""
        self._advance(state)
        state.trip_from_km = self._position(state)
        state.trip_km_done = 0
        state.destination = destination
        self._anchor = self._now() if self.live else None
        return ToolResult(ok=True, data={"destination": destination})

    def state_problem(self, state: VehicleState) -> str | None:
        """Why this (scenario) trip state cannot happen on the route, or None."""
        end = self.cfg.route[-1].km
        if not 0 <= state.trip_from_km <= end:
            return f"trip_from_km {state.trip_from_km}: must be within the route (0-{end} km)"
        if state.destination is None:
            return None if state.trip_km_done == 0 else "trip_km_done without a destination"
        total = self._total(state)
        if not 0 <= state.trip_km_done <= total:
            return f"trip_km_done {state.trip_km_done}: must be 0-{total} km for this trip"
        return None

    # --- reads --------------------------------------------------------------------------

    def read(self, state: VehicleState, field: str) -> ToolResult:
        self._advance(state)
        if field == "local_time":
            return ToolResult(ok=True, data={"time": state.clock})
        if field == "speed_kmh":
            return ToolResult(ok=True, data={"speed_kmh": self.cfg.speed_kmh if state.destination else 0})
        if field == "weather_here":
            place = self._last_waypoint(state)
            band = self._weather(place, state.clock)
            return ToolResult(
                ok=True, data={"place": place, "sky": band.sky, "temp_c": state.outside_temp_c}
            )
        if field not in _NEEDS_DESTINATION:
            return ToolResult(ok=False, error="bad_arguments")
        if state.destination is None:
            return ToolResult(ok=False, error="no_trip")
        km_left = self._total(state) - state.trip_km_done
        minutes_left = round(km_left / self.cfg.speed_kmh * 60)
        eta = _hhmm(_minutes(state.clock) + minutes_left)
        if field == "trip_progress":
            data = {
                "last_waypoint": self._last_waypoint(state),
                "road": self._road(state),
                "km_done": state.trip_km_done,
                "km_left": km_left,
            }
        elif field == "trip_eta":
            data = {
                "destination": state.destination,
                "eta": eta,
                "km_left": km_left,
                "minutes_left": minutes_left,
            }
        else:  # weather_destination: the forecast for the arrival time
            band = self._weather(state.destination, eta)
            data = {"place": state.destination, "at": eta, "sky": band.sky, "temp_c": band.temp_c}
        return ToolResult(ok=True, data=data)

    def snapshot(self, state: VehicleState) -> dict:
        """The trip as the cockpit shows it (advances a live trip first)."""
        self._advance(state)
        mark = self._dest_mark(state)
        eta = self.read(state, "trip_eta")
        pos = None if state.destination is not None and mark is None else self._position(state)
        heading = None if mark is None else ("north" if mark > state.trip_from_km else "south")
        return {
            "from": next((w.place for w in self.cfg.route if w.km == state.trip_from_km), None),
            "to": state.destination,
            "km_done": state.trip_km_done,
            "km_total": 0 if state.destination is None else self._total(state),
            "clock": state.clock,
            "eta": eta.data["eta"] if eta.ok else None,
            "speed_kmh": self.cfg.speed_kmh,
            "time_scale": self._now.scale if isinstance(self._now, SimClock) else 1.0,
            "fixed": not self.live,
            "position_km": pos,
            "heading": heading,
        }

    # --- geometry -----------------------------------------------------------------------

    def _dest_mark(self, state: VehicleState) -> int | None:
        return None if state.destination is None else self._marks.get(_key(state.destination))

    def _total(self, state: VehicleState) -> int:
        mark = self._dest_mark(state)
        return self.cfg.default_distance_km if mark is None else abs(mark - state.trip_from_km)

    def _direction(self, state: VehicleState) -> int:
        mark = self._dest_mark(state)
        if mark is None:
            return 0  # off the route: the position stays at the start mark
        return -1 if mark < state.trip_from_km else 1

    def _position(self, state: VehicleState) -> int:
        return state.trip_from_km + self._direction(state) * state.trip_km_done

    def _last_waypoint(self, state: VehicleState) -> str:
        pos, route = self._position(state), self.cfg.route
        if self._direction(state) < 0:
            return next(w.place for w in route if w.km >= pos)
        return [w.place for w in route if w.km <= pos][-1]

    def _road(self, state: VehicleState) -> str | None:
        """The road of the stretch being driven (None off the route)."""
        direction = self._direction(state)
        if direction == 0:
            return None
        pos, route, mark = self._position(state), self.cfg.route, self._dest_mark(state)
        dest = next(i for i, w in enumerate(route) if w.km == mark)
        if direction > 0:
            if pos >= mark:  # arrived: the stretch that ends at the destination
                return route[dest].road
            ahead = [i for i, w in enumerate(route) if w.km > pos]
            return route[ahead[0]].road
        if pos <= mark:  # arrived backwards: the stretch from the place after the destination
            return route[dest + 1].road
        behind = [i for i, w in enumerate(route) if w.km < pos]  # the next place is behind us
        return route[behind[-1] + 1 if behind else 0].road

    def _weather(self, place: str, hhmm: str) -> WeatherBand:
        bands = next(
            (b for p, b in self.cfg.weather.items() if p != "default" and _key(p) == _key(place)),
            self.cfg.weather["default"],
        )
        now = _minutes(hhmm)
        passed = [b for b in bands if _minutes(b.start) <= now]
        return passed[-1] if passed else bands[0]

    # --- live mode ----------------------------------------------------------------------

    def _advance(self, state: VehicleState) -> None:
        if not self.live:
            return
        now = self._now()
        state.clock = _hhmm(now.hour * 60 + now.minute)
        if state.destination is None:
            return
        if self._anchor is None:
            self._anchor = now
        total = self._total(state)
        done = int(self.cfg.speed_kmh * (now - self._anchor).total_seconds() / 3600)
        if done < total:
            state.trip_km_done = done
            return
        mark = self._dest_mark(state)  # arrived: the trip ends at the destination
        if mark is not None:
            state.trip_from_km = mark
        state.destination, state.trip_km_done, self._anchor = None, 0, None
