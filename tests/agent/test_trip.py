from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ova.agent.trip import SimClock, Trip, load_trip
from ova.agent.vehicle import VehicleState, execute

TRIP_PATH = Path(__file__).resolve().parents[2] / "configs" / "trip.yaml"


@pytest.fixture
def trip() -> Trip:
    return Trip(load_trip(TRIP_PATH))


def _on_route(**kw) -> VehicleState:
    return VehicleState(**{"destination": "Riva del Garda", "trip_km_done": 48, **kw})


def _read(trip: Trip, state: VehicleState, field: str) -> dict:
    r = execute(state, "get_vehicle_status", {"field": field}, trip)
    assert r.ok, r.error
    return r.data


def test_trip_progress(trip):
    assert _read(trip, _on_route(), "trip_progress") == {
        "last_waypoint": "Peschiera del Garda", "road": "Strada Statale 572", "km_done": 48, "km_left": 62,
    }  # fmt: skip


def test_trip_eta(trip):
    assert _read(trip, _on_route(), "trip_eta") == {
        "destination": "Riva del Garda", "eta": "15:23", "km_left": 62, "minutes_left": 53,
    }  # fmt: skip


def test_weather_destination_is_for_arrival_time(trip):
    assert _read(trip, _on_route(), "weather_destination") == {
        "place": "Riva del Garda", "at": "15:23", "sky": "rain", "temp_c": 8,
    }  # fmt: skip


def test_weather_here(trip):
    assert _read(trip, _on_route(), "weather_here") == {"place": "Peschiera del Garda", "sky": "cloudy", "temp_c": 7}


def test_local_time(trip):
    assert _read(trip, _on_route(), "local_time") == {"time": "14:30"}


def test_no_destination(trip):
    s = VehicleState()
    for field in ("trip_progress", "trip_eta", "weather_destination"):
        assert execute(s, "get_vehicle_status", {"field": field}, trip).error == "no_trip"
    assert _read(trip, s, "weather_here")["place"] == "Verona"
    assert _read(trip, s, "local_time") == {"time": "14:30"}


def test_trip_fields_need_a_trip_simulator():
    r = execute(_on_route(), "get_vehicle_status", {"field": "trip_eta"})
    assert not r.ok and r.error == "unavailable"


def test_navigate_mid_trip_starts_new_trip(trip):
    s = _on_route()
    assert execute(s, "navigate_to", {"destination": "Salò"}, trip).ok
    assert (s.trip_from_km, s.trip_km_done, s.destination) == (48, 0, "Salò")
    assert _read(trip, s, "trip_eta")["km_left"] == 12


def test_destination_matched_loosely(trip):
    s = VehicleState()
    execute(s, "navigate_to", {"destination": "the riva del garda"}, trip)
    assert _read(trip, s, "trip_eta")["km_left"] == 110


def test_destination_behind(trip):
    s = VehicleState(destination="Peschiera del Garda", trip_from_km=60, trip_km_done=10)
    p = _read(trip, s, "trip_progress")
    assert p["km_left"] == 25 and p["last_waypoint"] == "Salò" and p["road"] == "Strada Statale 572"


def test_unknown_destination(trip):
    s = VehicleState()
    execute(s, "navigate_to", {"destination": "Larkspur Avenue"}, trip)
    assert _read(trip, s, "trip_eta") == {
        "destination": "Larkspur Avenue", "eta": "15:21", "km_left": 60, "minutes_left": 51,
    }  # fmt: skip
    assert _read(trip, s, "trip_progress")["road"] is None
    assert _read(trip, s, "weather_destination")["sky"] == "cloudy"


def test_eta_wraps_midnight(trip):
    assert _read(trip, _on_route(clock="23:50"), "trip_eta")["eta"] == "00:43"


def test_live_mode_advances_and_arrives():
    t0 = datetime(2026, 12, 3, 14, 30)
    now = [t0]
    trip = Trip(load_trip(TRIP_PATH), live=True, now=lambda: now[0])
    s = VehicleState()
    trip.start_session(s)
    assert s.destination == "Riva del Garda" and s.trip_km_done == 0
    now[0] = t0 + timedelta(minutes=20)
    assert _read(trip, s, "trip_progress")["km_done"] == 23
    assert _read(trip, s, "local_time") == {"time": "14:50"}
    now[0] = t0 + timedelta(hours=2)
    assert execute(s, "get_vehicle_status", {"field": "trip_eta"}, trip).error == "no_trip"
    assert (s.destination, s.trip_from_km, s.trip_km_done) == (None, 110, 0)


def test_start_session_is_a_no_op_when_not_live(trip):
    s = VehicleState()
    trip.start_session(s)
    assert s == VehicleState()


def test_old_status_fields_unchanged(trip):
    assert execute(VehicleState(), "get_vehicle_status", {"field": "outside_temp_c"}).data == {"outside_temp_c": 7}
    assert _read(trip, VehicleState(), "fuel_percent") == {"fuel_percent": 62}


def test_load_trip_rejects_missing_default_weather(tmp_path):
    p = tmp_path / "trip.yaml"
    p.write_text(
        "speed_kmh: 90\ndefault_distance_km: 60\n"
        "route: [{place: A, km: 0, road: R}]\nweather: {A: [{from: '00:00', sky: clear, temp_c: 5}]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="default"):
        load_trip(p)


def test_load_trip_rejects_route_not_starting_at_zero(tmp_path):
    p = tmp_path / "trip.yaml"
    p.write_text(
        "speed_kmh: 90\ndefault_distance_km: 60\n"
        "route: [{place: A, km: 5, road: R}]\nweather: {default: [{from: '00:00', sky: clear, temp_c: 5}]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="km 0"):
        load_trip(p)


@pytest.mark.parametrize("state, road", [
    (VehicleState(destination="Salò", trip_km_done=60), "Strada Statale 572"),  # arrived, forward
    (VehicleState(destination="Peschiera del Garda", trip_from_km=60, trip_km_done=35), "Strada Statale 572"),  # arrived, back
])  # fmt: skip
def test_road_at_the_destination_is_the_last_stretch_driven(trip, state, road):
    """Review minor: at the destination mark the road was the stretch beyond it."""
    p = _read(trip, state, "trip_progress")
    assert p["km_left"] == 0 and p["road"] == road


def test_load_trip_rejects_weather_not_starting_at_midnight(tmp_path):
    p = tmp_path / "trip.yaml"
    p.write_text(
        "speed_kmh: 90\ndefault_distance_km: 60\nroute: [{place: A, km: 0, road: R}]\n"
        "weather: {default: [{from: '06:00', sky: clear, temp_c: 5}]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="00:00"):
        load_trip(p)


def test_destination_matched_without_accents(trip):
    """The English ASR writes "Salo" for Salò: it is still the place on the route."""
    s = VehicleState(clock="16:00")
    execute(s, "navigate_to", {"destination": "Salo"}, trip)
    assert _read(trip, s, "trip_eta")["km_left"] == 60
    assert _read(trip, s, "weather_destination")["sky"] == "fog"  # Salò's bands, not the default


# --- sped-up live trip: SimClock, start place, snapshot ---------------------------------


def _fixed_clock(hhmm: str):
    h, m = hhmm.split(":")
    return lambda: datetime(2026, 12, 8, int(h), int(m))


def _sim_trip(start_place: str | None = "Salò") -> tuple[Trip, VehicleState, list[float]]:
    """A live trip on an 8x SimClock from 21:00; `t[0]` is the real (monotonic) seconds."""
    t = [0.0]
    clock = SimClock(datetime(2026, 12, 8, 21, 0), 8.0, monotonic=lambda: t[0])
    trip = Trip(load_trip(TRIP_PATH), live=True, now=clock, start_place=start_place)
    s = VehicleState()
    trip.start_session(s)
    return trip, s, t


def test_simclock_scales_and_pauses():
    t = [0.0]
    c = SimClock(datetime(2026, 12, 8, 21, 0), 8.0, monotonic=lambda: t[0])
    t[0] = 60.0
    assert c() == datetime(2026, 12, 8, 21, 8)
    c.pause()
    t[0] = 120.0
    assert c() == datetime(2026, 12, 8, 21, 8) and c.paused
    c.resume()
    t[0] = 180.0
    assert c() == datetime(2026, 12, 8, 21, 16) and not c.paused and c.scale == 8.0


def test_live_trip_starts_at_start_place_heading_to_far_end():
    trip = Trip(load_trip(TRIP_PATH), live=True, now=_fixed_clock("21:00"), start_place="Salò")
    s = VehicleState()
    trip.start_session(s)
    assert (s.trip_from_km, s.destination, s.clock) == (60, "Riva del Garda", "21:00")


def test_live_trip_start_place_near_the_north_end_heads_south():
    trip = Trip(load_trip(TRIP_PATH), live=True, now=_fixed_clock("21:00"), start_place="riva del garda")
    s = VehicleState()
    trip.start_session(s)
    assert (s.trip_from_km, s.destination) == (110, "Verona")


def test_start_place_off_route_is_refused():
    with pytest.raises(ValueError, match="trip_start_place Atlantis is not on the route"):
        Trip(load_trip(TRIP_PATH), live=True, start_place="Atlantis")


def test_pause_and_resume_do_nothing_without_a_simclock():
    trip = Trip(load_trip(TRIP_PATH), live=True, now=_fixed_clock("21:00"))
    trip.pause()
    trip.resume()


def test_trip_pause_freezes_the_trip():
    trip, s, t = _sim_trip()
    t[0] = 180.0
    trip.pause()
    t[0] = 600.0
    assert trip.snapshot(s)["km_done"] == 28
    trip.resume()
    t[0] = 660.0  # 60 more real seconds = 8 simulated minutes
    assert trip.snapshot(s)["clock"] == "21:32"


def test_snapshot_on_route_moving_north():
    trip, s, t = _sim_trip()
    t[0] = 180.0  # 3 real minutes at 8x = 24 simulated minutes = 28 km at 70 km/h
    snap = trip.snapshot(s)
    assert snap == {
        "from": "Salò", "to": "Riva del Garda", "km_done": 28, "km_total": 50, "clock": "21:24",
        "eta": trip.read(s, "trip_eta").data["eta"], "speed_kmh": 70, "time_scale": 8.0,
        "fixed": False, "position_km": 88, "heading": "north",
    }  # fmt: skip
    assert snap["eta"] == "21:43"


def test_snapshot_heading_south():
    trip = Trip(load_trip(TRIP_PATH))
    s = VehicleState(destination="Verona", trip_from_km=60, trip_km_done=10)
    snap = trip.snapshot(s)
    assert (snap["heading"], snap["position_km"], snap["km_total"], snap["to"]) == ("south", 50, 60, "Verona")


def test_snapshot_off_route_has_no_position():
    trip, s, _ = _sim_trip()
    execute(s, "navigate_to", {"destination": "the central station"}, trip)
    snap = trip.snapshot(s)
    assert snap["position_km"] is None and snap["heading"] is None and snap["km_total"] == 60
    assert snap["to"] == "the central station" and snap["from"] == "Salò"


def test_snapshot_without_destination():
    trip = Trip(load_trip(TRIP_PATH))
    s = VehicleState(trip_from_km=25)
    snap = trip.snapshot(s)
    assert snap["to"] is None and snap["position_km"] == s.trip_from_km
    assert snap["eta"] is None and snap["heading"] is None and snap["from"] == "Peschiera del Garda"


def test_snapshot_from_is_none_between_places():
    trip = Trip(load_trip(TRIP_PATH))
    assert trip.snapshot(VehicleState(trip_from_km=48))["from"] is None


def test_fixed_trip_snapshot_is_flagged_and_unchanged():
    trip = Trip(load_trip(TRIP_PATH))
    s = _on_route()
    before = replace(s)
    snap = trip.snapshot(s)
    assert snap["fixed"] is True and snap["time_scale"] == 1.0 and snap["clock"] == "14:30"
    assert s == before


def test_speed_is_the_route_speed_while_driving_and_zero_after_arrival():
    t0 = datetime(2026, 12, 3, 14, 30)
    now = [t0]
    trip = Trip(load_trip(TRIP_PATH), live=True, now=lambda: now[0])
    s = VehicleState()
    trip.start_session(s)
    assert _read(trip, s, "speed_kmh") == {"speed_kmh": trip.cfg.speed_kmh}
    now[0] = t0 + timedelta(hours=2)
    assert _read(trip, s, "speed_kmh") == {"speed_kmh": 0}
    assert s.destination is None
