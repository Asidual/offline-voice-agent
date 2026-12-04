from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ova.agent.trip import Trip, load_trip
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
