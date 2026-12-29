"""Подготовка маршрутов, стартовое решение и нижняя оценка."""
from __future__ import annotations

# ИМПОРТЫ

import json
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linear_sum_assignment


# НАСТРОЙКИ И ШТРАФЫ

DROP = 1_000_000_000
LATE_RATE = 110_000
LATE_OFFSET = 5_000_000


# МОДЕЛИ ДАННЫХ

@dataclass(frozen=True)
class Order:
    """Заказ и его временные окна, груз и специальные ограничения."""
    id: int
    pickup: int
    delivery: int
    weight: int
    volume: int
    ready: int
    closes: int
    opens: int
    due: int
    region: bool
    split: bool


@dataclass(frozen=True)
class Courier:
    """Курьер, его рабочая смена, вместимость и матрицы переездов."""
    id: int
    start: int
    end: int
    weight: int
    volume: int
    car: bool
    duration: list
    distance: list
    shortest: list

    def fits(self, weight, volume):
        """Проверить, помещается ли груз в ограничения вместимости курьера."""
        return weight <= self.weight and volume <= self.volume


@dataclass(frozen=True)
class Option:
    """Допустимый интервал доставки заказа конкретным курьером."""
    earliest: int
    latest: int
    roles: tuple


@dataclass(frozen=True)
class RoutePlan:
    """Внутреннее представление маршрутов и назначений oversize-заказов."""
    routes: dict[int, list[list[int]]]
    pairs: dict[int, list[int] | tuple[int, int]]
    cost: int

    @classmethod
    def from_schedule(cls, problem, schedule, cost):
        """Восстановить внутренний план маршрутов из сериализованного решения."""
        routes = {cid: [] for cid in problem.couriers}
        for trip in schedule["trips"]:
            routes[trip["courier_id"]].append([
                int(action[1:]) for action in trip["actions"] if action.startswith("D")
            ])
        pairs = {entry["order_id"]: entry["couriers"] for entry in schedule["oversize"]}
        return cls(routes, pairs, cost)


# РАСЧЁТ СТОИМОСТИ И ДОПУСТИМОСТИ

def penalty(order, arrival):
    """Посчитать штраф за опоздание с учётом критической границы в 600 секунд."""
    late = max(0, arrival - order.due)
    return (5_000_000 * (late > 0) + 10_000 * late
            + 50_000_000 * (late > 600) + 100_000 * max(0, late - 600))


def option(order, courier):
    """Проверить, может ли курьер выполнить заказ отдельно и в допустимое время."""
    # Региональные заказы доступны только курьерам на автомобиле
    if order.region and not courier.car:
        return None
    # Для oversize-заказа проверяем, какую половину груза может взять курьер
    if order.split:
        roles = tuple(role for role in (0, 1)
                      if courier.fits((order.weight + 1 - role) // 2,
                                      (order.volume + 1 - role) // 2))
    else:
        roles = (0,) if courier.fits(order.weight, order.volume) else ()
    pickup, delivery = order.pickup, order.delivery
    arrival = courier.start + courier.shortest[0][pickup]
    if not roles or arrival > order.closes:
        return None
    travel = courier.duration if pickup or order.split else courier.shortest
    earliest = max(arrival, order.ready) + travel[pickup][delivery]
    back = courier.duration if order.split else courier.shortest
    latest = courier.end - back[delivery][0]
    if max(earliest, order.opens) <= latest:
        return Option(earliest, latest, roles)
    return None


# ЭКОНОМИЧЕСКИЕ ГРАНИЦЫ ДОСТАВКИ

def economic_latest(orders, couriers):
    """Последнее время прибытия, когда выгоднее доставить заказ, чем дропнуть."""
    deadlines = {}
    bypass_costs = {}
    # Отсекаем варианты, которые уже дороже штрафа за отказ от заказа
    for cid, courier in couriers.items():
        # При неметричных расстояниях удаление точки может увеличить путь
        if courier.duration != courier.shortest:
            continue
        key = id(courier.distance)
        if key not in bypass_costs:
            distances = np.asarray(courier.distance, dtype=np.int64)
            bypass_costs[key] = {
                order.delivery: max(0, int(np.max(distances - distances[:,
                    j:j+1] - distances[j:j+1, :])))
                for order in orders.values() if not order.pickup and not order.split
                for j in (order.delivery,)
            }
        # Учитываем максимально возможное удорожание пути после удаления точки
        for order in orders.values():
            if not order.pickup and not order.split:
                surcharge = bypass_costs[key][order.delivery]
                deadlines[cid, order.id] = (
                    order.due + (DROP + surcharge + LATE_OFFSET) // LATE_RATE
                )
    # При удалении совместки убираются обе отдельные поездки
    for order in orders.values():
        if order.split:
            for cid in couriers:
                deadlines[cid, order.id] = order.due + (DROP + LATE_OFFSET) // LATE_RATE
    return deadlines



# ЗАГРУЗКА ИНСТАНСА И ПОДГОТОВКА ДАННЫХ
class Problem:
    """Подготовить заказы, курьеров и допустимые варианты их назначения."""
    def __init__(self, path: Path):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        data = json.loads(path.read_text(encoding="utf-8"))
        self.id = data["instance_id"]
        largest_weight = max(c["capacity_weight_g"] for c in data["couriers"])
        largest_volume = max(c["capacity_volume"] for c in data["couriers"])
        self.orders = {}
        for raw in data["orders"]:
            split = raw["weight_g"] > largest_weight or raw["volume"] > largest_volume
            pickup = raw["pickup_node"]
            if bool(pickup) != bool(raw["consequent"]) or (pickup and split):
                raise ValueError(
                    f"{self.id}: unsupported pickup pattern for order {raw['id']}"
                )
            close = raw.get("pickup_tw_to")
            if not pickup and close is not None:
                raise ValueError(f"{self.id}: warehouse pickup has a closing time")
            order = Order(
                raw["id"], pickup, raw["delivery_node"], raw["weight_g"], raw["volume"],
                raw["pickup_tw_from"] or 0,
                    close if close is not None else float("inf"),
                raw["tw_from"], raw["tw_to"], raw["area"] == "REGION", split,
            )
            self.orders[order.id] = order

        # Кратчайшие времена нужны для безопасных проверок достижимости
        shortest = {}
        self.couriers = {}
        for raw in data["couriers"]:
            vehicle = raw["vehicle_type"]
            matrix = data["matrices"][vehicle]
            duration, distance = matrix["durations"], matrix["distances"]
            if vehicle not in shortest:
                # Floyd–Warshall даёт нижнюю оценку пути через промежуточные узлы
                if duration[0][0] or distance[0][0]:
                    raise ValueError(
                        f"{self.id}: nonzero cost of staying at the warehouse"
                    )
                paths = np.array(duration, dtype=np.int64)
                for k in range(len(paths)):
                    np.minimum(paths, paths[:, k:k + 1] + paths[k:k + 1, :], out=paths)
                shortest[vehicle] = paths.tolist()
            courier = Courier(
                raw["id"], raw["available_from"], raw["shift_end"],
                    raw["capacity_weight_g"],
                raw["capacity_volume"], vehicle == "CAR", duration, distance,
                    shortest[vehicle],
            )
            self.couriers[courier.id] = courier

        self.delivery_deadlines = economic_latest(self.orders, self.couriers)
        physical_options = {
            oid: {cid: choice for cid, courier in self.couriers.items()
                  if (choice := option(order, courier)) is not None}
            for oid, order in self.orders.items()
        }
        self.options = {}
        for oid, choices in physical_options.items():
            self.options[oid] = {}
            for cid, choice in choices.items():
                latest = min(choice.latest, self.delivery_deadlines.get((cid, oid),
                    choice.latest))
                if choice.earliest <= latest:
                    self.options[oid][cid] = Option(choice.earliest, latest,
                        choice.roles)

    # ПРОВЕРКА И СЕРИАЛИЗАЦИЯ МАРШРУТОВ

    def evaluate(self, cid, trips):
        """Пересчитать маршрут курьера и вернуть его стоимость или None."""
        courier = self.couriers[cid]
        time, cost = courier.start, 0
        portions = {}
        for trip in trips:
            orders = [self.orders[oid] for oid in trip]
            warehouse = [o for o in orders if not o.pickup]
            weight = sum(o.weight for o in warehouse if not o.split)
            volume = sum(o.volume for o in warehouse if not o.split)
            if not courier.fits(weight, volume):
                return None
            time = max([time] + [o.ready for o in warehouse])
            node = 0
            # После каждого действия обновляем текущее место и остаток груза
            for order in orders:
                if order.pickup:
                    time += courier.duration[node][order.pickup]
                    cost += courier.distance[node][order.pickup]
                    if time > order.closes or not courier.fits(weight + order.weight,
                                                               volume + order.volume):
                        return None
                    time, node = max(time, order.ready), order.pickup
                elif not order.split:
                    weight -= order.weight
                    volume -= order.volume
                time += courier.duration[node][order.delivery]
                cost += courier.distance[node][order.delivery]
                limit = self.delivery_deadlines.get((cid, order.id))
                if limit is not None and time > limit:
                    return None
                if order.split:
                    portions[order.id] = penalty(order, time)
                else:
                    cost += penalty(order, time)
                time, node = max(time, order.opens), order.delivery
            time += courier.duration[node][0]
            cost += courier.distance[node][0]
            if time > courier.end:
                return None
        return cost + 500 * (time - courier.start), portions

    def serialize(self, plans, pairs):
        """Преобразовать внутреннее представление маршрутов в формат checker.py."""
        trips = []
        for cid, route in plans.items():
            for trip in route:
                actions = [f"P{oid}" for oid in trip if not self.orders[oid].pickup]
                for oid in trip:
                    if self.orders[oid].pickup:
                        actions.append(f"P{oid}")
                    actions.append(f"D{oid}")
                trips.append({"courier_id": cid, "actions": actions})
        return {"instance_id": self.id, "trips": trips,
                "oversize": [{"order_id": oid, "couriers": list(pair)}
                             for oid, pair in sorted(pairs.items())]}


# ВСПОМОГАТЕЛЬНЫЕ ОПЕРАЦИИ С МАРШРУТАМИ

def cost_of(routes):
    """Сложить стоимости отдельных маршрутов курьеров."""
    cost = 0
    portions = {}
    for own_cost, own_portions in routes:
        cost += own_cost
        for oid, value in own_portions.items():
            portions[oid] = max(portions.get(oid, 0), value)
    return cost + sum(portions.values())


def insertions(route, oid, orders):
    """Сгенерировать варианты вставки заказа в существующие поездки."""
    for i, trip in enumerate(route):
        yield route[:i] + [[oid]] + route[i:]
        if not orders[trip[0]].split:
            for j in range(len(trip) + 1):
                yield route[:i] + [trip[:j] + [oid] + trip[j:]] + route[i + 1:]
    yield route + [[oid]]


# ЖАДНОЕ ПОСТРОЕНИЕ И УЛУЧШЕНИЕ РЕШЕНИЯ

# ПОСТРОЕНИЕ НАЧАЛЬНОГО РЕШЕНИЯ
def greedy(problem, deadline, order_key=None, *, routes=None, pairs=None):
    """Добавлять заказы в маршруты, пока остаётся время и снижается objective."""
    plans = {cid: [] for cid in problem.couriers} if routes is None else routes.copy()
    stats = {cid: problem.evaluate(cid, route) if route else (0, {})
             for cid, route in plans.items()}
    pairs = {} if pairs is None else pairs.copy()
    served = {oid for route in plans.values() for trip in route for oid in trip}
    best = DROP * (len(problem.orders) - len(served)) + cost_of(stats.values())
    if order_key is None:
        order_key = lambda o: (o.due, o.ready, o.id)
    missing = (order for order in problem.orders.values() if order.id not in served)
    # Каждому добавлению соответствует сравнение со стоимостью дропа
    for order in sorted(missing, key=lambda o: (not o.split, order_key(o))):
        if process_time() >= deadline:
            break
        oid, choices = order.id, problem.options[order.id]
        move = {}
        base = best - cost_of(stats.values()) - DROP
        if order.split:
            appended = {cid: plans[cid] + [[oid]] for cid in choices}
            evaluated = {cid: problem.evaluate(cid, route) for cid,
                route in appended.items()}
            for a, b in permutations(choices, 2):
                if routes is not None and process_time() >= deadline:
                    break
                if (0 not in choices[a].roles or 1 not in choices[b].roles
                        or evaluated[a] is None or evaluated[b] is None):
                    continue
                updated = {a: evaluated[a], b: evaluated[b]}
                value = base + cost_of((stats | updated).values())
                if value < best:
                    best, move = value, {a: (appended[a], evaluated[a]),
                        b: (appended[b], evaluated[b])}
                    chosen_pair = (a, b)
            if move:
                pairs[oid] = chosen_pair
        else:
            for cid in choices:
                if routes is not None and process_time() >= deadline:
                    break
                for route in insertions(plans[cid], oid, problem.orders):
                    evaluated = problem.evaluate(cid, route)
                    if evaluated is not None:
                        value = base + cost_of((stats | {cid: evaluated}).values())
                        if value < best:
                            best, move = value, {cid: (route, evaluated)}
        for cid, (route, evaluation) in move.items():
            plans[cid], stats[cid] = route, evaluation
    return plans, pairs, best


# НИЖНЯЯ ОЦЕНКА ПО ВРЕМЕННЫМ СЛОТАМ

def slot_bound(problem):
    """Построить допустимую нижнюю оценку по независимым заказам и слотам."""
    ordinary = [o for o in problem.orders.values() if not o.split]
    destinations = {o.delivery for o in problem.orders.values()}
    distinct = (len(destinations) == len(problem.orders)
                and not destinations & {o.pickup for o in problem.orders.values()})
    inbound, round_trip = {}, {}
    for order in problem.orders.values():
        for cid in problem.options[order.id]:
            courier = problem.couriers[cid]
            j = order.delivery
            costs = [500 * courier.duration[i][j] + courier.distance[i][j]
                     for i in range(len(courier.duration))]
            if order.split:
                round_trip[order.id, cid] = (costs[0] + 500 * courier.duration[j][0]
                                             + courier.distance[j][0])
            elif distinct:
                inbound[order.id, cid] = costs[order.pickup] if order.pickup else min(
                    cost for i, cost in enumerate(costs) if i != j
                )

    bound, dedicated = 0, 0
    # Для каждого заказа выбираем самый дешёвый из доступных вариантов или DROP
    for order in problem.orders.values():
        options = problem.options[order.id]
        if order.split:
            dedicated += min([DROP] + [
                penalty(order, max(a.earliest, b.earliest))
                + round_trip[order.id, a_id] + round_trip[order.id, b_id]
                for a_id, a in options.items() for b_id, b in options.items()
                if a_id != b_id and 0 in a.roles and 1 in b.roles
            ])
        else:
            bound += min([DROP] + [penalty(order,
                choice.earliest) + inbound.get((order.id, cid), 0)
                                   for cid, choice in options.items()])

    if not ordinary or not distinct:
        return bound + dedicated
    widths = {c.id: min(c.duration[i][j] for j in destinations
                        for i in range(len(c.duration)) if i != j)
              for c in problem.couriers.values()}
    if min(widths.values()) <= 0:
        return bound + dedicated
    # Несколько сдвигов сетки уменьшают зависимость оценки от границ слотов
    for offset in range(3):
        slots = []
        for cid, courier in problem.couriers.items():
            step = widths[cid]
            for start in range(courier.start - offset * step // 3, courier.end + 1,
                step):
                slots.append((cid, max(start, courier.start), min(start + step - 1,
                    courier.end)))
        n = len(slots)
        costs = np.full((len(ordinary), n + len(ordinary)),
            DROP * (1 + len(ordinary)), dtype=np.int64)
        for i, order in enumerate(ordinary):
            costs[i, n + i] = DROP
            options = problem.options[order.id]
            for j, (cid, start, end) in enumerate(slots):
                if cid in options:
                    option = options[cid]
                    time = max(start, option.earliest)
                    if time <= min(end, option.latest):
                        costs[i, j] = penalty(order, time) + inbound[order.id, cid]
        rows, columns = linear_sum_assignment(costs)
        bound = max(bound, int(costs[rows, columns].sum()))
    return bound + dedicated
