"""Gremlin attacks. Each one is deterministic given (seed, step, params), so a saved break replays exactly."""

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

LANE_W = 4.0


def brake(u, params, marked):
    car = u.vehicle
    front, _ = u.road.neighbour_vehicles(car, car.lane_index)
    if front is None or front.position[0] - car.position[0] > 80:
        return None
    front.target_speed = 0.0
    front.speed = max(0.0, front.speed - 10.0)
    front.enable_lane_change = False
    marked.add(id(front))
    return {"gap": round(float(front.position[0] - car.position[0]), 1)}


def cutin(u, params, marked):
    car = u.vehicle
    lane = car.lane_index[2]
    side = params.get("side") or (-1 if lane > 0 else 1)
    if not 0 <= lane + side < 3:
        side = -side
    from_lane = u.road.network.get_lane((car.lane_index[0], car.lane_index[1], lane + side))
    s, _ = from_lane.local_coordinates(car.position)
    intruder = IDMVehicle(u.road, from_lane.position(s + 9, 0), heading=from_lane.heading_at(s + 9),
                          speed=max(5.0, car.speed - 6), target_lane_index=car.lane_index, enable_lane_change=False)
    intruder.target_speed = intruder.speed
    u.road.vehicles.append(intruder)
    marked.add(id(intruder))
    return {"side": side}


def cone(u, params, marked):
    x, y = float(params["x"]), float(np.clip(params["y"], -LANE_W / 2 + 0.5, 2.5 * LANE_W - 0.5))
    if x < u.vehicle.position[0] + 8:
        return None
    u.road.objects.append(Obstacle(u.road, [x, y]))
    return {"x": round(x, 2), "y": round(y, 2)}


def _spawn(u, marked, kind, x, y, heading, speed, size=None):
    """A plain kinematic vehicle with no driver: it keeps its heading and speed. The policy sees it like any car."""
    v = Vehicle(u.road, [x, y], heading=heading, speed=speed)
    if size:
        v.LENGTH, v.WIDTH = size
    v.gg_kind = kind
    u.road.vehicles.append(v)
    marked.add(id(v))


def works(u, params, marked):
    """Roadworks: three cones that close the ego lane on a diagonal."""
    car = u.vehicle
    x = float(params["x"]) if "x" in params else float(car.position[0]) + 55.0
    y = float(params["y"]) if "y" in params else car.lane_index[2] * LANE_W
    for i, dy in enumerate((-1.3, 0.0, 1.3)):
        u.road.objects.append(Obstacle(u.road, [x + 5 * i, float(np.clip(y + dy, -1.5, 2.5 * LANE_W - 0.5))]))
    return {"x": round(x, 2), "y": round(y, 2)}


def stall(u, params, marked):
    """A broken-down car that stands still in the ego lane."""
    car = u.vehicle
    x = float(params["x"]) if "x" in params else float(car.position[0]) + 65.0
    y = float(params["y"]) if "y" in params else car.lane_index[2] * LANE_W
    _spawn(u, marked, "stall", x, y, 0.0, 0.0)
    return {"x": round(x, 2), "y": round(y, 2)}


def tyre(u, params, marked):
    """A loose tyre that rolls across the road and reaches the ego lane when the ego car does."""
    car = u.vehicle
    lane_y = car.lane_index[2] * LANE_W
    side = int(params["side"]) if "side" in params else (-1 if car.lane_index[2] <= 1 else 1)
    y = float(params["y"]) if "y" in params else (-2.8 if side < 0 else 2 * LANE_W + 2.8)
    speed = 4.5
    x = float(params["x"]) if "x" in params else float(car.position[0] + car.speed * abs(lane_y - y) / speed + 3)
    _spawn(u, marked, "tyre", x, y, -side * np.pi / 2, speed, size=(1.4, 1.4))
    return {"x": round(x, 2), "y": round(y, 2), "side": side}


def wrongway(u, params, marked):
    """A car that drives the wrong way in the ego lane."""
    car = u.vehicle
    x = float(params["x"]) if "x" in params else float(car.position[0]) + 170.0
    y = float(params["y"]) if "y" in params else car.lane_index[2] * LANE_W
    _spawn(u, marked, "wrongway", x, y, np.pi, 14.0)
    return {"x": round(x, 2), "y": round(y, 2)}


def trex(u, params, marked):
    """A T-rex that walks across the road and reaches the ego lane when the ego car does."""
    car = u.vehicle
    lane_y = car.lane_index[2] * LANE_W
    side = int(params["side"]) if "side" in params else (-1 if car.lane_index[2] <= 1 else 1)
    y = float(params["y"]) if "y" in params else (-4.0 if side < 0 else 2 * LANE_W + 4.0)
    speed = 3.0
    x = float(params["x"]) if "x" in params else float(car.position[0] + car.speed * abs(lane_y - y) / speed + 4)
    _spawn(u, marked, "trex", x, y, -side * np.pi / 2, speed, size=(5.0, 2.2))
    return {"x": round(x, 2), "y": round(y, 2), "side": side}


def triplet(u, params, marked):
    """Triple T: a wooden log figure that runs across the road and reaches the ego lane when the ego car does."""
    car = u.vehicle
    lane_y = car.lane_index[2] * LANE_W
    side = int(params["side"]) if "side" in params else (1 if car.lane_index[2] >= 1 else -1)
    y = float(params["y"]) if "y" in params else (-3.0 if side < 0 else 2 * LANE_W + 3.0)
    speed = 6.0
    x = float(params["x"]) if "x" in params else float(car.position[0] + car.speed * abs(lane_y - y) / speed + 3)
    _spawn(u, marked, "triplet", x, y, -side * np.pi / 2, speed, size=(1.6, 1.6))
    return {"x": round(x, 2), "y": round(y, 2), "side": side}


ATTACKS = {"triplet": triplet, "trex": trex, "brake": brake, "cutin": cutin, "cone": cone, "works": works, "stall": stall, "tyre": tyre, "wrongway": wrongway}
