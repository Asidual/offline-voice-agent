from ova.agent.vehicle import CONTACTS, FUNCTIONS, STATUS_FIELDS, VehicleState, execute


def test_set_temperature_in_range_updates_state():
    s = VehicleState()
    r = execute(s, "set_temperature", {"celsius": 22})
    assert r.ok and s.temperature_c == 22 and r.data == {"temperature_c": 22}


def test_out_of_range_leaves_state_unchanged():
    s = VehicleState()
    r = execute(s, "set_temperature", {"celsius": 35})
    assert not r.ok and r.error == "out_of_range" and s.temperature_c == 20


def test_call_contact_first_name_and_unknown():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "priya"}).data == {"active_call": "Priya Natarajan"}
    r = execute(s, "call_contact", {"name": "Marco"})
    assert r.error == "unknown_contact" and s.active_call == "Priya Natarajan"


def test_call_contact_by_surname():
    # Third live session (2026-12-08): "Can you call Moreno" failed.
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "Moreno"}).data == {"active_call": "Alex Moreno"}
    assert execute(s, "call_contact", {"name": "okafor"}).data == {"active_call": "Sam Okafor"}


def test_call_contact_other_full_name_with_a_known_surname_is_unknown():
    # Session two: "call my friend" became an invented "Marco Moreno": not Alex Moreno.
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "Marco Moreno"}).error == "unknown_contact"


def test_read_status_and_unknown_function():
    s = VehicleState()
    assert execute(s, "get_vehicle_status", {"field": "fuel_percent"}).data == {"fuel_percent": 62}
    assert execute(s, "open_sunroof", {}).error == "unknown_function"
    assert execute(s, "set_fan", {"lvl": 3}).error == "bad_arguments"


def test_exactly_eight_functions_and_one_needs_result():
    assert len(FUNCTIONS) == 8
    assert [f.name for f in FUNCTIONS if f.needs_result] == ["get_vehicle_status"]


def test_call_contact_full_name_case_insensitive():
    s = VehicleState()
    r = execute(s, "call_contact", {"name": "ALEX MORENO"})
    assert r.ok and s.active_call == "Alex Moreno"


def test_bad_arguments_cover_missing_extra_and_wrong_types():
    s = VehicleState()
    assert execute(s, "set_fan", {}).error == "bad_arguments"
    assert execute(s, "set_fan", {"level": 3, "extra": 1}).error == "bad_arguments"
    assert execute(s, "set_fan", {"level": "3"}).error == "bad_arguments"
    assert execute(s, "set_fan", {"level": True}).error == "bad_arguments"
    assert execute(s, "navigate_to", {"destination": 5}).error == "bad_arguments"
    assert execute(s, "set_media", {"action": "rewind"}).error == "bad_arguments"
    assert execute(s, "get_vehicle_status", {"field": "oil"}).error == "bad_arguments"
    assert s == VehicleState()


def test_out_of_range_bounds_are_inclusive():
    s = VehicleState()
    assert execute(s, "set_temperature", {"celsius": 16}).ok
    assert execute(s, "set_temperature", {"celsius": 28}).ok
    assert execute(s, "set_temperature", {"celsius": 15}).error == "out_of_range"
    assert execute(s, "set_fan", {"level": 6}).error == "out_of_range"
    assert execute(s, "set_volume", {"level": -1}).error == "out_of_range"
    assert s.temperature_c == 28 and s.fan_level == 2 and s.volume == 5


def test_setters_update_state():
    s = VehicleState()
    assert execute(s, "set_fan", {"level": 4}).data == {"fan_level": 4}
    assert execute(s, "set_volume", {"level": 8}).data == {"volume": 8}
    assert execute(s, "navigate_to", {"destination": "Central Station"}).data == {
        "destination": "Central Station"
    }
    r = execute(s, "play_media", {"query": "jazz"})
    assert r.data == {"media_query": "jazz", "media_state": "playing"}
    assert execute(s, "set_media", {"action": "pause"}).data == {"media_state": "paused"}
    assert execute(s, "set_media", {"action": "resume"}).data == {"media_state": "playing"}
    assert execute(s, "set_media", {"action": "stop"}).data == {"media_state": "stopped"}
    assert (s.fan_level, s.volume, s.destination) == (4, 8, "Central Station")
    assert (s.media_query, s.media_state) == ("jazz", "stopped")


def test_read_status_other_fields():
    s = VehicleState()
    assert execute(s, "get_vehicle_status", {"field": "tire_pressure_ok"}).data == {
        "tire_pressure_ok": True
    }
    assert execute(s, "get_vehicle_status", {"field": "range_km"}).data == {"range_km": 410}


def test_every_spec_is_executable_and_status_fields_exist():
    from dataclasses import asdict

    from ova.agent.vehicle import TRIP_STATUS_FIELDS

    status = next(f for f in FUNCTIONS if f.needs_result).params[0].enum
    grouped = {"climate", "media", "speed_kmh"}
    assert all(f in asdict(VehicleState()) for f in status if f not in TRIP_STATUS_FIELDS | grouped)
    for f in grouped:
        assert execute(VehicleState(), "get_vehicle_status", {"field": f}).ok
    assert TRIP_STATUS_FIELDS < set(status)
    for spec in FUNCTIONS:
        assert execute(VehicleState(), spec.name, {"bogus": 1}).error == "bad_arguments"


def test_prepare_call_resolves_and_validates_without_side_effects():
    from ova.agent.vehicle import prepare_call

    assert prepare_call("call_contact", {"name": "sam"}) == ({"name": "Sam Okafor"}, None)
    assert prepare_call("call_contact", {"name": "him"}) == (None, "unknown_contact")
    assert prepare_call("set_fan", {"level": 9}) == (None, "out_of_range")
    assert prepare_call("set_temperature", {"celsius": 22}) == ({"celsius": 22}, None)


def test_status_description_tells_range_from_trip():
    """Dev check 2026-12-03: "What's the range left?" went to trip_eta until the prompt said which is which.
    Dev check 2026-12-05: a meaning next to every field value fixed it (174 -> 192 of 198 calls)."""
    from ova.agent.prompt import _function_line

    line = _function_line(next(f for f in FUNCTIONS if f.name == "get_vehicle_status"))
    for field in STATUS_FIELDS:
        assert f'"{field}" = ' in line
    assert "the range" in line.split('"range_km" = ')[1].split(";")[0]

# Names the frozen scenarios and ASR scripts call and expect to be unknown, plus "Marco" (live demo).
EXCLUDED = {"jordan", "pike", "robin", "ellis", "doctor", "marisa", "quint", "dmitri", "hale",
            "tobias", "wren", "ines", "calloway", "marco"}


def test_contact_book_has_twelve_entries_and_keeps_the_first_four():
    assert len(CONTACTS) == 12
    assert CONTACTS[:4] == ["Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home"]


def test_contact_book_leaves_out_the_names_frozen_scenarios_expect_unknown():
    words = {w.casefold() for c in CONTACTS for w in c.split()}
    assert not words & EXCLUDED


def test_contact_book_first_names_and_surnames_are_unique():
    tokens = [w.casefold() for c in CONTACTS for w in {c.split()[0], c.split()[-1]}]
    assert len(tokens) == len(set(tokens))


def test_call_contact_new_entries_by_first_name_surname_and_full_name():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "Emma"}).data == {"active_call": "Emma Clarke"}
    assert execute(s, "call_contact", {"name": "bianchi"}).data == {"active_call": "Luca Bianchi"}
    assert execute(s, "call_contact", {"name": "Hannah Price"}).data == {"active_call": "Hannah Price"}


def test_call_contact_ignores_a_leading_the_or_my():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "the office"}).data == {"active_call": "Office"}
    assert execute(s, "call_contact", {"name": "My Home"}).data == {"active_call": "Home"}
    assert execute(s, "call_contact", {"name": "the"}).error == "unknown_contact"
    assert execute(s, "call_contact", {"name": "my"}).error == "unknown_contact"


def test_status_climate_and_media_read_the_state():
    s = VehicleState(temperature_c=22, fan_level=1, media_query="jazz", media_state="playing", volume=4)
    assert execute(s, "get_vehicle_status", {"field": "climate"}).data == {"temperature_c": 22, "fan_level": 1}
    assert execute(s, "get_vehicle_status", {"field": "media"}).data == {
        "media_query": "jazz", "media_state": "playing", "volume": 4}


def test_status_speed_without_a_trip_is_zero():
    assert execute(VehicleState(), "get_vehicle_status", {"field": "speed_kmh"}).data == {"speed_kmh": 0}


def test_trip_status_fields_are_named():
    from ova.agent.vehicle import STATUS_FIELDS, TRIP_STATUS_FIELDS

    assert TRIP_STATUS_FIELDS == {"local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination"}
    assert STATUS_FIELDS[9:] == ["climate", "media", "speed_kmh"]
