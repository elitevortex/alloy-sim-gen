"""Gremlin attacks. Each one is deterministic given (seed, step, params), so a saved break replays exactly."""

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle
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


ATTACKS = {"brake": brake, "cutin": cutin, "cone": cone}
