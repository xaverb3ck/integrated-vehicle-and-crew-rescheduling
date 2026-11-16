"""Schedule driver duties with physical repositioning and a consistent shift span."""

import math
from collections.abc import Callable, Mapping, Sequence


class DriverDutyError(ValueError):
    """A duty cannot be operated within its travel windows or shift limit."""


def schedule_driver_legs(
    legs: Sequence[Mapping],
    *,
    home_station,
    available_time,
    distance_km: Callable,
    driver_speed_kmh: float = 57.0,
    loco_speed_kmh: float = 57.0,
    return_station=None,
    max_work_s: float = 43200.0,
    prior_work_s: float = 0.0,
    duty_start: str = "travel",
    max_drive_s: float | None = None,
    night_weight: Callable | None = None,
) -> list[dict]:
    """Schedule a fixed-order duty backwards, including passenger positioning.

    ``duty_start`` sets when the shift clock starts: "travel" (default) when the
    driver leaves the available station, "first_task" at the first assigned leg
    (initial travel must still fit after availability), or "available" at the
    availability time. Prior work is added in every case.

    With ``max_drive_s``, the driving time of the trips and crewed deadheads, each
    scaled by ``night_weight(departure, arrival)``, may not exceed it; the driver's
    own passenger travel (positioning, return) counts toward the shift only.
    """
    tolerance = 1e-5
    if duty_start not in ("travel", "first_task", "available"):
        raise ValueError(f"Unknown duty start rule: {duty_start!r}")
    if not legs:
        return []
    if driver_speed_kmh <= 0 or loco_speed_kmh <= 0:
        raise DriverDutyError("Travel speeds must be positive")
    prior_work_s = float(prior_work_s)
    if not math.isfinite(prior_work_s) or prior_work_s < 0:
        raise DriverDutyError("Prior duty time must be finite and non-negative")

    def travel(origin, destination, when, speed):
        if origin is None or destination is None:
            raise DriverDutyError("Missing station in driver duty")
        if str(origin) == str(destination):
            return 0.0, 0.0
        km = distance_km(origin, destination, when)
        if km is None or not math.isfinite(km) or km < 0:
            raise DriverDutyError(f"No finite travel distance: {origin} -> {destination}")
        return float(km), float(km) / speed * 3600.0

    def latest_trip(origin, destination, arrival, speed):
        departure = arrival
        longest = 0.0
        for _ in range(8):
            km, duration = travel(origin, destination, departure, speed)
            longest = max(longest, duration)
            candidate = arrival - longest
            if abs(candidate - departure) <= tolerance:
                return departure, departure + duration, km
            departure = candidate
        raise DriverDutyError(f"Unstable travel window: {origin} -> {destination}")

    ordered = [dict(leg) for leg in legs]
    def fixed_train(leg):
        return (
            leg.get("leg_type") == "productive"
            or leg.get("positioning_mode") == "passenger_train"
            or leg.get("positioning_mode") == "unoperated_trip"
        )

    productive = [index for index, leg in enumerate(ordered) if fixed_train(leg)]
    # A driver who crews A and its outgoing deadhead can finish as soon as
    # the move is complete; B's later departure must not extend that shift.
    if productive and productive[-1] < len(ordered) - 1:
        previous = ordered[productive[-1]]
        when, station = previous.get("arrival_time"), previous.get("destination_station_id")
        if when is None or not math.isfinite(when):
            raise DriverDutyError(f"Missing arrival for {previous.get('trip_id')}")
        for leg in ordered[productive[-1] + 1:]:
            _, positioning = travel(station, leg.get("origin_station_id"), when, driver_speed_kmh)
            departure = max(when + positioning, leg.get("departure_time") or when)
            _, duration = travel(
                leg.get("origin_station_id"), leg.get("destination_station_id"),
                departure,
                driver_speed_kmh if leg.get("leg_type") == "driver_deadhead" else loco_speed_kmh,
            )
            arrival = departure + duration
            latest = leg.get("arrival_time")
            if latest is None or arrival > latest + tolerance:
                raise DriverDutyError(f"Insufficient deadhead window for {leg.get('trip_id')}")
            leg["arrival_time"] = arrival
            when, station = arrival, leg["destination_station_id"]

    result = []
    following = None
    for original in reversed(ordered):
        leg = dict(original)
        origin, destination = leg.get("origin_station_id"), leg.get("destination_station_id")
        earliest, latest = leg.get("departure_time"), leg.get("arrival_time")
        if latest is None or not math.isfinite(latest):
            raise DriverDutyError(f"Missing arrival for {leg.get('trip_id')}")
        limit = float(latest)
        reposition = None
        if following is not None:
            board, reach, km = latest_trip(
                destination, following["origin_station_id"],
                following["actual_departure_time"], driver_speed_kmh,
            )
            limit = min(limit, board)
            if str(destination) != str(following["origin_station_id"]):
                reposition = {
                    "trip_id": f"driverdh_{destination}_{following['origin_station_id']}",
                    "leg_type": "driver_deadhead", "locomotive": None,
                    "origin_station_id": destination,
                    "destination_station_id": following["origin_station_id"],
                    "departure_time": board, "arrival_time": reach,
                    "actual_departure_time": board, "actual_arrival_time": reach,
                    "deadhead_km": km,
                }
        if fixed_train(leg):
            if earliest is None or not math.isfinite(earliest) or latest < earliest:
                raise DriverDutyError(f"Invalid productive window for {leg.get('trip_id')}")
            departure, arrival = float(earliest), float(latest)
            if arrival > limit + tolerance:
                raise DriverDutyError(f"Overlapping driver legs at {leg.get('trip_id')}")
        else:
            speed = driver_speed_kmh if leg.get("leg_type") == "driver_deadhead" else loco_speed_kmh
            departure, arrival, km = latest_trip(origin, destination, limit, speed)
            if earliest is not None and departure < earliest - tolerance:
                raise DriverDutyError(f"Insufficient deadhead window for {leg.get('trip_id')}")
            leg["deadhead_km"] = km
        leg["actual_departure_time"], leg["actual_arrival_time"] = departure, arrival
        if leg.get("leg_type") != "productive":
            leg["departure_time"] = departure
        if reposition is not None:
            result.insert(0, reposition)
        result.insert(0, leg)
        following = leg

    first = result[0]
    # Leading passenger travel is positioning, not the first assigned task.
    first_task_departure = next(
        (leg["actual_departure_time"] for leg in result
         if leg.get("leg_type") != "driver_deadhead"),
        first["actual_departure_time"],
    )
    if home_station is None:
        raise DriverDutyError("Missing driver home station")
    departure, arrival, km = latest_trip(
        home_station, first["origin_station_id"], first["actual_departure_time"], driver_speed_kmh
    )
    if available_time is not None and departure < available_time - tolerance:
        raise DriverDutyError(
            f"Driver cannot reach the first duty after availability: "
            f"first leg {first.get('trip_id')}, home {home_station} -> "
            f"{first['origin_station_id']}, required departure {departure:.6f}, "
            f"available {available_time:.6f}, short by {available_time - departure:.6f}s"
        )
    if str(home_station) != str(first["origin_station_id"]):
        result.insert(0, {
            "trip_id": f"driverdh_{home_station}_{first['origin_station_id']}",
            "leg_type": "driver_deadhead", "locomotive": None,
            "origin_station_id": home_station,
            "destination_station_id": first["origin_station_id"],
            "departure_time": departure, "arrival_time": arrival,
            "actual_departure_time": departure, "actual_arrival_time": arrival,
            "deadhead_km": km,
        })
    last = result[-1]
    if return_station is not None and str(return_station) != str(last["destination_station_id"]):
        departure = last["actual_arrival_time"]
        km, duration = travel(last["destination_station_id"], return_station, departure, driver_speed_kmh)
        arrival = departure + duration
        result.append({
            "trip_id": f"driverdh_{last['destination_station_id']}_{return_station}",
            "leg_type": "driver_deadhead", "locomotive": None,
            "origin_station_id": last["destination_station_id"],
            "destination_station_id": return_station,
            "departure_time": departure, "arrival_time": arrival,
            "actual_departure_time": departure, "actual_arrival_time": arrival,
            "deadhead_km": km,
        })
    if duty_start == "first_task":
        shift_start = first_task_departure
    elif duty_start == "available":
        if available_time is None or not math.isfinite(available_time):
            raise DriverDutyError("Duty start at availability requires an availability time")
        shift_start = float(available_time)
    else:
        shift_start = result[0]["actual_departure_time"]
    span = result[-1]["actual_arrival_time"] - shift_start
    if span + prior_work_s > max_work_s + tolerance:
        raise DriverDutyError(
            f"Driver shift {span:.6f}s plus prior duty {prior_work_s:.6f}s "
            f"exceeds {max_work_s:.6f}s"
        )
    if max_drive_s is not None:
        driving = sum(
            (leg["actual_arrival_time"] - leg["actual_departure_time"])
            * (night_weight(leg["actual_departure_time"], leg["actual_arrival_time"])
               if night_weight is not None else 1.0)
            for leg in result
            if leg.get("leg_type") != "driver_deadhead"
        )
        if driving > max_drive_s + tolerance:
            raise DriverDutyError(
                f"Driver driving time {driving:.6f}s exceeds {max_drive_s:.6f}s"
            )
    for index, leg in enumerate(result):
        leg["leg_index"] = index
        next_leg = result[index + 1] if index + 1 < len(result) else None
        leg["idle_before_next_s"] = (
            max(0.0, next_leg["actual_departure_time"] - leg["actual_arrival_time"])
            if next_leg is not None else None
        )
    return result
