#!/usr/bin/env python3
"""checker.py — исполнительная спецификация задания PDPTW (q-commerce dispatch).

Универсальный чекер по TASK.md: принимает решение любого солвера, канонически
пересчитывает расписание, проверяет все ограничения и считает целевую функцию.

Каноническая политика времени (TASK.md, раздел «Политика времени»):
    * курьер выезжает со склада как можно раньше: первый выезд = available_from,
      между поездками — сразу после возврата;
    * arrival_j = departure_i + duration[i][j], сервисное время уже в duration;
    * прибыл раньше срока — ждёт на месте: пикап до pickup_tw_from (сборка),
      доставка до tw_from (открытие окна); ожидание входит в span;
    * опоздание клиента = max(0, arrival - tw_to), измеряется в момент прибытия;
    * прибытие на пикап позже pickup_tw_to (агент) — жёсткое, решение невалидно;
    * конец поездки — возврат на склад; возврат строго <= shift_end;
    * загрузка растёт на пикапе и падает на доставке; после каждой погрузки
      вес <= capacity_weight_g и объём <= capacity_volume.

Формат решения:
    {"instance_id": ...,
     "trips": [{"courier_id": int, "actions": ["P{id}" | "D{id}", ...]}, ...],
     "oversize": [{"order_id": int, "couriers": [a, b]}, ...]}

    * каждый не-oversize заказ: P и D по одному разу, один курьер, P раньше D;
    * oversize-заказ: ровно 2 разных курьера, у каждого строго одна поездка
      [P{id}, D{id}] без других заказов; доставлено в момент прибытия
      последнего из пары; либо дроп;
    * заказ с area=REGION везёт только CAR;
    * consequent: D идёт сразу за P в одной поездке.

Целевая функция (минимизируется, TASK.md):
    1e6 * дропы + 5e4 * критичные заказы (> 600 с) + 100 * критичные секунды
    (сверх 600 с) + 5e3 * опоздавшие заказы + 10 * секунды опозданий
    + 0.5 * span (сек) + 0.001 * метры пробега.

Example:
    python checker.py instances/inst_0049.json solutions/inst_0049_sol.json
"""

from __future__ import annotations

# ИМПОРТЫ
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Sequence, TypedDict, cast

# ШТРАФЫ И ТИПЫ ДАННЫХ
DROP_PENALTY: Final[int] = 1_000_000
CRITICAL_ORDER_PENALTY: Final[int] = 50_000
CRITICAL_SEC_PENALTY: Final[int] = 100
LATE_ORDER_PENALTY: Final[int] = 5_000
LATE_SEC_PENALTY: Final[int] = 10
SPAN_PENALTY: Final[float] = 0.5
DIST_PENALTY_PER_M: Final[float] = 0.001
CRITICAL_THRESHOLD_S: Final[int] = 600

NodeInfo = dict[str, Any]
CourierInfo = dict[str, Any]
OrderInfo = dict[str, Any]
MatrixTable = dict[str, list[list[int]]]
ParsedAction = tuple[str, int]
OversizeMap = dict[int, list[int]]


# МОДЕЛИ ДАННЫХ
class TripPlan(TypedDict):
    """Расписание одной поездки курьера (канонический пересчёт)."""

    actions: list[str]
    arrivals: list[int]
    departures: list[int]
    late: dict[int, int]
    return_time: int
    dist: int


class SchedulePlan(TypedDict):
    """Полный пересчёт расписания одного курьера по всем его поездкам."""

    trips: list[TripPlan]
    total_dist: int
    end_time: int | None
    span: int
    valid: bool
    errors: list[str]


class SolutionMetrics(TypedDict):
    """Метрики валидации решения, включая итоговую целевую функцию."""

    dropped: int
    dropped_ids: list[int]
    late_seconds: int
    late_orders: int
    critical_seconds: int
    critical_orders: int
    span_seconds: int
    distance_m: int
    served: int
    objective: float


class ValidationResult(TypedDict):
    """Итог валидации: валидность, нарушения, метрики и расписания курьеров."""

    valid: bool
    errors: list[str]
    metrics: SolutionMetrics
    detail: dict[int, SchedulePlan]


class Instance:
    """Инстанс задачи: узлы, курьеры, заказы и матрицы времени/расстояний."""

    def __init__(self, raw_data: dict[str, Any]) -> None:
        """Разбирает JSON-словарь инстанса и строит индексы по идентификаторам.

        Args:
            raw_data: Словарь с ключами instance_id, nodes, couriers, orders,
                matrices.
        """
        self.raw_data = raw_data
        self.instance_id: str = raw_data.get("instance_id", "?")
        self.nodes: dict[int, NodeInfo] = {
            node_entry["id"]: node_entry for node_entry in raw_data["nodes"]
        }
        self.couriers: dict[int, CourierInfo] = {
            courier_entry["id"]: courier_entry for courier_entry in raw_data["couriers"]
        }
        self.orders: dict[int, OrderInfo] = {
            order_entry["id"]: order_entry for order_entry in raw_data["orders"]
        }
        self.matrices: dict[str, MatrixTable] = raw_data["matrices"]

    def travel_duration(self, vehicle_type: str, node_from: int, node_to: int) -> int:
        """Возвращает время движения (с) между узлами для типа ТС.

        Сервисное время уже включено в duration каждого ребра.

        Args:
            vehicle_type: Тип транспорта курьера (BICYCLE, CAR, ...).
            node_from: Идентификатор узла отправления.
            node_to: Идентификатор узла назначения.

        Returns:
            Время движения в секундах.
        """
        return self.matrices[vehicle_type]["durations"][node_from][node_to]

    def travel_distance(self, vehicle_type: str, node_from: int, node_to: int) -> int:
        """Возвращает расстояние (м) между узлами для типа ТС.

        Args:
            vehicle_type: Тип транспорта курьера (BICYCLE, CAR, ...).
            node_from: Идентификатор узла отправления.
            node_to: Идентификатор узла назначения.

        Returns:
            Расстояние в метрах.
        """
        return self.matrices[vehicle_type]["distances"][node_from][node_to]

    def max_capacity(self) -> tuple[int, int]:
        """Возвращает максимальные грузоподъёмность и вместимость среди курьеров.

        Returns:
            Кортеж (вес_г, объём) по самому вместительному курьеру.
        """
        return (
            max(courier["capacity_weight_g"] for courier in self.couriers.values()),
            max(courier["capacity_volume"] for courier in self.couriers.values()),
        )

    def is_oversize(self, order: OrderInfo) -> bool:
        """Проверяет, превышает ли заказ максимальную ёмкость одного курьера.

        Args:
            order: Запись заказа с полями weight_g и volume.

        Returns:
            True, если заказу требуется совместка или дроп.
        """
        capacity_weight, capacity_volume = self.max_capacity()
        return bool(
            order["weight_g"] > capacity_weight or order["volume"] > capacity_volume
        )


# РАЗБОР ДЕЙСТВИЙ И ВРЕМЕННЫХ ОКОН
def parse_actions(tokens: Sequence[str]) -> list[ParsedAction]:
    """Разбирает токены поездки в пары (тип действия, идентификатор заказа).

    Args:
        tokens: Токены вида 'P12'/'D7' (P — пикап, D — доставка).

    Returns:
        Список кортежей ('P' | 'D', order_id) в исходном порядке.

    Raises:
        ValueError: Если токен не начинается с 'P'/'D' либо идентификатор
            заказа не является числом.
    """
    parsed: list[ParsedAction] = []
    for token in tokens:
        action_type = token[0]
        if action_type not in ("P", "D"):
            raise ValueError(f"плохой токен {token!r}: ожидается 'P{{id}}'/'D{{id}}'")
        try:
            order_id = int(token[1:])
        except ValueError as exc:
            raise ValueError(f"плохой токен {token!r}: id заказа не число") from exc
        parsed.append((action_type, order_id))
    return parsed


def resolve_service_window(
    order: OrderInfo,
    node_info: NodeInfo,
    action_type: str,
) -> tuple[int, int | None]:
    """Возвращает окно обслуживания точки для действия P/D.

    По TASK.md окна задаются на уровне заказа: tw_from/tw_to — окно доставки,
    pickup_tw_from/pickup_tw_to — окно пикапа (жёсткое закрытие pickup_tw_to
    только у агентов; у склада оно null).

    Args:
        order: Запись заказа.
        node_info: Запись узла (не используется, оставлен для совместимости).
        action_type: Тип действия: 'P' (пикап) или 'D' (доставка).

    Returns:
        Кортеж (tw_from, tw_to): нижняя граница окна для ожидания до открытия,
        верхняя граница для жёсткого закрытия/опоздания; tw_to = None, если
        верхней границы нет.
    """
    if action_type == "D":
        return int(order["tw_from"]), cast("int | None", order.get("tw_to"))
    pickup_window_from = order.get("pickup_tw_from") or 0
    return int(pickup_window_from), cast("int | None", order.get("pickup_tw_to"))


def oversize_halves(order: OrderInfo) -> tuple[tuple[int, int], tuple[int, int]]:
    """Делит вес и объём oversize-заказа между двумя курьерами пары.

    Args:
        order: Запись заказа с полями weight_g и volume.

    Returns:
        Пары ((вес_первого, вес_второго), (объём_первого, объём_второго));
        первый курьер пары везёт ceiling-половину.
    """
    order_weight = cast(int, order["weight_g"])
    order_volume = cast(int, order["volume"])
    return (
        (order_weight - order_weight // 2, order_weight // 2),
        (order_volume - order_volume // 2, order_volume // 2),
    )


def _normalize_actions(
    trip_tokens: Sequence[str] | Sequence[ParsedAction],
) -> list[ParsedAction]:
    """Приводит поездку к списку пар (тип действия, идентификатор заказа).

    Args:
        trip_tokens: Токены 'P{oid}'/'D{oid}' либо уже разобранные пары.

    Returns:
        Список кортежей (тип, order_id); для пустой поездки — пустой список.
    """
    if not trip_tokens:
        return []
    if isinstance(trip_tokens[0], str):
        return parse_actions(cast("Sequence[str]", trip_tokens))
    return list(cast("Sequence[ParsedAction]", trip_tokens))


def _oversize_portion(
    order: OrderInfo, courier_id: int, oversize_map: OversizeMap
) -> tuple[int, int] | None:
    """Определяет долю oversize-заказа, назначенную конкретному курьеру.

    Args:
        order: Запись oversize-заказа.
        courier_id: Идентификатор курьера.
        oversize_map: Отображение order_id в пару курьеров [a, b].

    Returns:
        Кортеж (вес, объём) доли этого курьера либо None, если курьер
        не входит в пару назначения.
    """
    (first_weight, second_weight), (first_volume,
        second_volume) = oversize_halves(order)
    courier_pair = oversize_map.get(order["id"])
    if courier_pair and courier_pair[0] == courier_id:
        return first_weight, first_volume
    if courier_pair and courier_pair[1] == courier_id:
        return second_weight, second_volume
    return None


@dataclass
# ПРОВЕРКА СТРУКТУРЫ ПОЕЗДОК
class _TripScan:
    """Структурная информация, собранная первым проходом по поездкам решения.

    Позиции записываются как (индекс поездки в solution.trips, индекс действия)
    — порядок поездок курьера в списке равен порядку исполнения по TASK.md.
    """

    pickup_pos: dict[int, tuple[int, int]] = field(default_factory=dict)
    delivery_pos: dict[int, tuple[int, int]] = field(default_factory=dict)
    courier_by_order: dict[int, int] = field(default_factory=dict)
    oversize_strict: dict[int, list[int]] = field(default_factory=dict)
    oversize_token_couriers: dict[int, set[int]] = field(default_factory=dict)
    consequent_errors: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _scan_trip_structure(
    instance: Instance, trips: list[Any], oversize_orders: set[int]
) -> _TripScan:
    """Первый проход по поездкам: дубли, порядок P/D, смена курьера, oversize.

    Args:
        instance: Инстанс задачи.
        trips: Поездки решения (сырые записи JSON).
        oversize_orders: Множество идентификаторов oversize-заказов.

    Returns:
        Объект _TripScan с позициями P/D, привязкой заказов к курьерам,
        строгими поездками oversize-заказов и накопленными ошибками.
    """
    trip_scan = _TripScan()
    for trip_index, trip_entry in enumerate(trips):
        if (
            not isinstance(trip_entry, dict)
            or "courier_id" not in trip_entry
            or "actions" not in trip_entry
            or not isinstance(trip_entry["actions"], list)
        ):
            trip_scan.errors.append(f"поездка #{trip_index}: плохой формат записи")
            continue
        courier_id = trip_entry["courier_id"]
        if not isinstance(courier_id, int) or courier_id not in instance.couriers:
            trip_scan.errors.append(
                f"поездка #{trip_index}: неизвестный курьер {courier_id}"
            )
            continue
        try:
            actions = parse_actions(trip_entry["actions"])
        except ValueError as exc:
            trip_scan.errors.append(f"поездка курьера {courier_id}: {exc}")
            continue
        oversize_ids_in_trip = {oid for _, oid in actions if oid in oversize_orders}
        if oversize_ids_in_trip:
            if (
                len(actions) == 2
                and actions[0] == ("P", actions[1][1])
                and actions[1][0] == "D"
                and actions[0][1] in oversize_ids_in_trip
            ):
                order_id = actions[0][1]
                trip_scan.oversize_strict.setdefault(order_id, []).append(courier_id)
            else:
                trip_scan.errors.append(
                    f"поездка курьера {courier_id}: oversize-заказ(ы) "
                    f"{sorted(oversize_ids_in_trip)} возятся не строгой "
                    f"поездкой [P,D] или с другими заказами"
                )
            for _, order_id in actions:
                if order_id in oversize_orders:
                    trip_scan.oversize_token_couriers.setdefault(order_id, set()).add(
                        courier_id
                    )
            continue
        for action_index, (action_type, order_id) in enumerate(actions):
            if order_id not in instance.orders:
                trip_scan.errors.append(f"неизвестный заказ {order_id}")
                continue
            order = instance.orders[order_id]
            if order.get("consequent") and action_type == "P":
                next_position = action_index + 1
                if next_position >= len(actions) or actions[next_position] != (
                    "D",
                    order_id,
                ):
                    trip_scan.consequent_errors.append(
                        f"заказ {order_id}: consequent — D не следует сразу за P"
                    )
            if action_type == "P":
                if order_id in trip_scan.pickup_pos:
                    trip_scan.errors.append(f"заказ {order_id}: два пикапа")
                else:
                    trip_scan.pickup_pos[order_id] = (trip_index, action_index)
                    trip_scan.courier_by_order[order_id] = courier_id
            else:
                if order_id in trip_scan.delivery_pos:
                    trip_scan.errors.append(f"заказ {order_id}: две доставки")
                else:
                    trip_scan.delivery_pos[order_id] = (trip_index, action_index)
                    pickup_courier = trip_scan.courier_by_order.get(order_id)
                    if pickup_courier is not None and pickup_courier != courier_id:
                        trip_scan.errors.append(
                            f"заказ {order_id}: пикап и доставка у разных курьеров"
                        )
    trip_scan.errors.extend(trip_scan.consequent_errors)
    return trip_scan


def _check_coverage(
    instance: Instance, oversize_orders: set[int], trip_scan: _TripScan
) -> list[str]:
    """Проверяет парность P/D, порядок P раньше D и REGION-правило.

    Args:
        instance: Инстанс задачи.
        oversize_orders: Множество идентификаторов oversize-заказов.
        trip_scan: Результат структурного сканирования поездок.

    Returns:
        Список нарушений покрытия.
    """
    errors: list[str] = []
    for order_id, order in instance.orders.items():
        if order_id in oversize_orders:
            continue
        has_pickup = order_id in trip_scan.pickup_pos
        has_delivery = order_id in trip_scan.delivery_pos
        if has_pickup != has_delivery:
            errors.append(f"заказ {order_id}: пикап без доставки или наоборот")
            continue
        if not has_pickup:
            continue
        if trip_scan.pickup_pos[order_id] > trip_scan.delivery_pos[order_id]:
            errors.append(f"заказ {order_id}: доставка раньше пикапа")
        if order.get("area") == "REGION":
            courier_id = trip_scan.courier_by_order.get(order_id)
            if courier_id is not None and instance.couriers[courier_id][
                "vehicle_type"
            ] != "CAR":
                errors.append(f"заказ {order_id}: REGION везёт не CAR ({courier_id})")
    return errors


def _check_oversize_pairs(
    instance: Instance,
    oversize_entries: list[Any],
    oversize_orders: set[int],
    trip_scan: _TripScan,
) -> tuple[OversizeMap, list[str]]:
    """Проверяет записи совместки и строгие поездки oversize-заказов.

    Args:
        instance: Инстанс задачи.
        oversize_entries: Сырой список solution["oversize"].
        oversize_orders: Множество идентификаторов oversize-заказов.
        trip_scan: Результат структурного сканирования поездок.

    Returns:
        Кортеж (карта order_id -> пара курьеров, список нарушений).
    """
    errors: list[str] = []
    oversize_pairs: OversizeMap = {}
    if not isinstance(oversize_entries, list):
        errors.append("oversize: ожидается список записей")
        return oversize_pairs, errors
    for entry_index, entry in enumerate(oversize_entries):
        if not isinstance(entry,
            dict) or "order_id" not in entry or "couriers" not in entry:
            errors.append(f"oversize #{entry_index}: плохой формат записи")
            continue
        order_id = entry["order_id"]
        courier_pair = entry["couriers"]
        if order_id not in instance.orders:
            errors.append(f"oversize: неизвестный заказ {order_id}")
            continue
        if order_id not in oversize_orders:
            errors.append(f"заказ {order_id} не oversize, но указан в oversize")
            continue
        if order_id in oversize_pairs:
            errors.append(f"oversize-заказ {order_id}: повторная запись в oversize")
            continue
        if (
            not isinstance(courier_pair, list)
            or len(courier_pair) != 2
            or courier_pair[0] == courier_pair[1]
            or any(entry_id not in instance.couriers for entry_id in courier_pair)
        ):
            errors.append(
                f"oversize-заказ {order_id}: некорректная пара курьеров {courier_pair}"
            )
            continue
        oversize_pairs[order_id] = list(courier_pair)
        strict_couriers = trip_scan.oversize_strict.get(order_id, [])
        if sorted(strict_couriers) != sorted(courier_pair):
            errors.append(
                f"oversize-заказ {order_id}: у курьеров {sorted(courier_pair)} нет "
                f"строгих поездок ['P{order_id}', 'D{order_id}']"
            )
        extra_couriers = (
            trip_scan.oversize_token_couriers.get(order_id, set()) - set(courier_pair)
        )
        if extra_couriers:
            errors.append(
                f"oversize-заказ {order_id}: лишние курьеры с токенами "
                f"{sorted(extra_couriers)}"
            )
        if instance.orders[order_id].get("area") == "REGION" and any(
            instance.couriers[entry_id]["vehicle_type"] != "CAR"
            for entry_id in courier_pair
        ):
            errors.append(f"oversize-заказ {order_id}: REGION везут не два CAR")
    for order_id, token_couriers in trip_scan.oversize_token_couriers.items():
        if order_id not in oversize_pairs:
            errors.append(
                f"oversize-заказ {order_id} в поездках курьеров "
                f"{sorted(token_couriers)} без записи в oversize"
            )
    return oversize_pairs, errors


# ПОСТРОЕНИЕ И ПРОВЕРКА РАСПИСАНИЯ
def plan_schedule(
    instance: Instance,
    courier_id: int,
    courier_trips: Sequence[Sequence[str] | Sequence[ParsedAction]],
    oversize_map: OversizeMap,
) -> SchedulePlan:
    """Канонический пересчёт расписания курьера по его поездкам.

    Поездки исполняются последовательно: старт первой в available_from,
    каждая следующая — сразу после возврата предыдущей. Валидность и ошибки
    считаются только по этому расписанию.

    Args:
        instance: Инстанс задачи.
        courier_id: Идентификатор курьера.
        courier_trips: Поездки курьера; каждая — список токенов 'P{oid}'/'D{oid}'
            либо уже разобранные пары (тип, order_id).
        oversize_map: Отображение oversize-заказа в пару курьеров [a, b].

    Returns:
        Словарь с ключами trips, total_dist, end_time, span, valid, errors;
        каждая поездка описывается словарём actions, arrivals, departures,
        late, return_time, dist (dist — плечо возврата на склад).
    """
    courier = instance.couriers[courier_id]
    vehicle_type = courier["vehicle_type"]
    capacity_weight: int = courier["capacity_weight_g"]
    capacity_volume: int = courier["capacity_volume"]
    current_time: int = courier["available_from"]
    current_node = 0
    load_weight = 0
    load_volume = 0
    total_distance = 0
    errors: list[str] = []
    trips_out: list[TripPlan] = []
    for trip_tokens in courier_trips:
        try:
            actions = _normalize_actions(trip_tokens)
        except ValueError as exc:
            errors.append(f"курьер {courier_id}: {exc}")
            actions = []
        arrivals: list[int] = []
        departures: list[int] = []
        late_by_order: dict[int, int] = {}
        for action_type, order_id in actions:
            if order_id not in instance.orders:
                errors.append(f"неизвестный заказ {order_id}")
                continue
            order = instance.orders[order_id]
            node_id = (
                order["pickup_node"] if action_type == "P" else order["delivery_node"]
            )
            node_info = instance.nodes[node_id]
            window_from, window_to = resolve_service_window(order, node_info,
                action_type)
            arrival_time = current_time + instance.travel_duration(
                vehicle_type, current_node, node_id
            )
            total_distance += instance.travel_distance(vehicle_type, current_node,
                node_id)
            departure_time = max(arrival_time, window_from)
            if (
                action_type == "P"
                and window_to is not None
                and arrival_time > window_to
            ):
                errors.append(
                    f"курьер {courier_id}: жёсткое окно пикапа (узел {node_id}) "
                    f"нарушено: {arrival_time} > {window_to}"
                )
            if action_type == "P" and order.get("area") == "REGION" and (
                vehicle_type != "CAR"
            ):
                errors.append(
                    f"курьер {courier_id}: REGION-заказ {order_id} не на CAR"
                )
            if instance.is_oversize(order):
                portion = _oversize_portion(order, courier_id, oversize_map)
                if portion is None:
                    portion_weight, portion_volume = 0, 0
                    if action_type == "P":
                        errors.append(
                            f"курьер {courier_id}: oversize-заказ {order_id} "
                            f"без назначения"
                        )
                else:
                    portion_weight, portion_volume = portion
            else:
                portion_weight, portion_volume = order["weight_g"], order["volume"]
            if action_type == "P":
                load_weight += portion_weight
                load_volume += portion_volume
                if load_weight > capacity_weight or load_volume > capacity_volume:
                    errors.append(
                        f"курьер {courier_id}: перегруз после P{order_id}: "
                        f"вес {load_weight}/{capacity_weight}, "
                        f"объём {load_volume}/{capacity_volume}"
                    )
            else:
                load_weight -= portion_weight
                load_volume -= portion_volume
                late_by_order[order_id] = (
                    max(0, arrival_time - window_to)
                    if window_to is not None
                    else 0
                )
            arrivals.append(arrival_time)
            departures.append(departure_time)
            current_time = departure_time
            current_node = node_id
        return_leg = instance.travel_distance(vehicle_type, current_node, 0)
        total_distance += return_leg
        return_time = current_time + instance.travel_duration(vehicle_type,
            current_node, 0)
        if return_time > courier["shift_end"]:
            errors.append(
                f"курьер {courier_id}: возврат {return_time} > конца смены "
                f"{courier['shift_end']}"
            )
        current_time = return_time
        current_node = 0
        trips_out.append(
            TripPlan(
                actions=[f"{action_type}{order_id}" for action_type,
                    order_id in actions],
                arrivals=arrivals,
                departures=departures,
                late=late_by_order,
                return_time=return_time,
                dist=return_leg,
            )
        )
    is_used = len(courier_trips) > 0
    return SchedulePlan(
        trips=trips_out,
        total_dist=total_distance,
        end_time=current_time if is_used else None,
        span=(current_time - courier["available_from"]) if is_used else 0,
        valid=not errors,
        errors=errors,
    )


def _plan_courier_schedules(
    instance: Instance,
    trips: list[Any],
    oversize_pairs: OversizeMap,
    errors_sink: list[str],
) -> tuple[dict[int, SchedulePlan], int, int, dict[int, list[int]]]:
    """Строит канонические расписания всех задействованных курьеров.

    Args:
        instance: Инстанс задачи.
        trips: Поездки решения (сырые записи JSON).
        oversize_pairs: Назначения oversize-заказов парам курьеров.
        errors_sink: Список, в который дописываются ошибки расписаний.

    Returns:
        Кортеж (расписания по курьерам, суммарная дистанция, суммарный span,
        моменты доставок по заказам).
    """
    detail: dict[int, SchedulePlan] = {}
    trips_by_courier: dict[int, list[Any]] = {}
    for trip_entry in trips:
        if not isinstance(trip_entry, dict) or "courier_id" not in trip_entry:
            continue
        trips_by_courier.setdefault(trip_entry["courier_id"], []).append(trip_entry)
    total_distance = 0
    total_span = 0
    arrival_by_order: dict[int, list[int]] = {}
    for courier_id in sorted(trips_by_courier):
        if courier_id not in instance.couriers:
            continue
        courier_trip_list = [
            trip_entry["actions"] for trip_entry in trips_by_courier[courier_id]
        ]
        schedule = plan_schedule(instance, courier_id, courier_trip_list,
            oversize_pairs)
        detail[courier_id] = schedule
        errors_sink.extend(schedule["errors"])
        total_distance += schedule["total_dist"]
        total_span += schedule["span"]
        for trip_plan in schedule["trips"]:
            paired = zip(
                parse_actions(trip_plan["actions"]), trip_plan["arrivals"]
            )
            for (action_type, order_id), arrival_time in paired:
                if action_type == "D":
                    arrival_by_order.setdefault(order_id, []).append(arrival_time)
    return detail, total_distance, total_span, arrival_by_order


def _collect_lateness(
    instance: Instance,
    oversize_orders: set[int],
    oversize_pairs: OversizeMap,
    arrival_by_order: dict[int, list[int]],
) -> dict[int, int]:
    """Считает опоздание в секундах по каждому доставленному заказу.

    Для oversize-заказа опоздание считается от прибытия последнего
    из двух курьеров пары.

    Args:
        instance: Инстанс задачи.
        oversize_orders: Множество идентификаторов oversize-заказов.
        oversize_pairs: Назначения oversize-заказов парам курьеров.
        arrival_by_order: Моменты доставок по заказам.

    Returns:
        Опоздания в секундах по заказам.
    """
    late_by_order: dict[int, int] = {}
    for order_id, order in instance.orders.items():
        if order_id in oversize_orders:
            courier_pair = oversize_pairs.get(order_id)
            pair_arrivals = arrival_by_order.get(order_id, [])
            if courier_pair is None or len(pair_arrivals) != 2:
                continue
            arrival_time = max(pair_arrivals)
        else:
            if order_id not in arrival_by_order:
                continue
            arrival_time = arrival_by_order[order_id][0]
        late_bound = order.get("tw_to")
        if late_bound is not None:
            late_by_order[order_id] = max(0, arrival_time - int(late_bound))
    return late_by_order


@dataclass
# ПОДСЧЁТ МЕТРИК И ЦЕЛЕВОЙ ФУНКЦИИ
class _SolutionTotals:
    """Накопленные итоги валидации: дистанция и span."""

    distance_meters: int = 0
    span_seconds: int = 0


def _build_metrics(
    instance: Instance,
    dropped_orders: list[int],
    late_by_order: dict[int, int],
    totals: _SolutionTotals,
) -> SolutionMetrics:
    """Собирает словарь метрик и итоговую целевую функцию решения.

    Args:
        instance: Инстанс задачи.
        dropped_orders: Список недоставленных (дропнутых) заказов.
        late_by_order: Опоздание в секундах по каждому доставленному заказу.
        totals: Накопленные дистанция и span.

    Returns:
        Метрики решения, включая objective.
    """
    late_seconds = sum(late_by_order.values())
    late_orders = sum(1 for late_value in late_by_order.values() if late_value > 0)
    critical_seconds = sum(
        max(0,
            late_value - CRITICAL_THRESHOLD_S) for late_value in late_by_order.values()
    )
    critical_orders = sum(
        1 for late_value in late_by_order.values() if late_value > CRITICAL_THRESHOLD_S
    )
    return SolutionMetrics(
        dropped=len(dropped_orders),
        dropped_ids=sorted(dropped_orders),
        late_seconds=int(late_seconds),
        late_orders=int(late_orders),
        critical_seconds=int(critical_seconds),
        critical_orders=int(critical_orders),
        span_seconds=int(totals.span_seconds),
        distance_m=int(totals.distance_meters),
        served=len(instance.orders) - len(dropped_orders),
        objective=(
            DROP_PENALTY * len(dropped_orders)
            + CRITICAL_ORDER_PENALTY * critical_orders
            + CRITICAL_SEC_PENALTY * critical_seconds
            + LATE_ORDER_PENALTY * late_orders
            + LATE_SEC_PENALTY * late_seconds
            + SPAN_PENALTY * totals.span_seconds
            + DIST_PENALTY_PER_M * totals.distance_meters
        ),
    )


def validate_solution(instance: Instance, solution: dict[str, Any]) -> ValidationResult:
    """Валидирует решение и считает метрики и целевую функцию.

    Args:
        instance: Инстанс задачи.
        solution: Словарь вида::

            {"instance_id": ...,
             "trips": [{"courier_id": int, "actions": [токены]}],
             "oversize": [{"order_id": int, "couriers": [a, b]}]}

    Returns:
        Словарь valid/errors/metrics/detail: валидность, список нарушений,
        метрики (включая objective) и канонические расписания по курьерам.
    """
    errors: list[str] = []
    if not isinstance(solution, dict):
        errors.append("решение должно быть JSON-объектом с ключами trips/oversize")
        trips: list[Any] = []
        oversize_entries: list[Any] = []
        solution_instance_id = None
    else:
        trips = solution.get("trips", [])
        oversize_entries = solution.get("oversize", [])
        if not isinstance(trips, list):
            errors.append("trips: ожидается список поездок")
            trips = []
        if not isinstance(oversize_entries, list):
            errors.append("oversize: ожидается список записей")
            oversize_entries = []
        solution_instance_id = solution.get("instance_id")
    if (
        solution_instance_id is not None
        and solution_instance_id != instance.instance_id
    ):
        errors.append(
            f"instance_id решения {solution_instance_id!r} не совпадает "
            f"с инстансом {instance.instance_id!r}"
        )
    oversize_orders = {
        order_id
        for order_id, order in instance.orders.items()
        if instance.is_oversize(order)
    }
    trip_scan = _scan_trip_structure(instance, trips, oversize_orders)
    errors.extend(trip_scan.errors)
    errors.extend(_check_coverage(instance, oversize_orders, trip_scan))
    oversize_pairs, oversize_errors = _check_oversize_pairs(
        instance, oversize_entries, oversize_orders, trip_scan
    )
    errors.extend(oversize_errors)
    detail, distance_meters, span_seconds, arrival_by_order = _plan_courier_schedules(
        instance, trips, oversize_pairs, errors
    )
    late_by_order = _collect_lateness(
        instance, oversize_orders, oversize_pairs, arrival_by_order
    )
    served_orders = set(arrival_by_order) | set(oversize_pairs)
    dropped_orders = [
        order_id for order_id in instance.orders if order_id not in served_orders
    ]
    totals = _SolutionTotals(
        distance_meters=distance_meters, span_seconds=span_seconds
    )
    return ValidationResult(
        valid=not errors,
        errors=errors,
        metrics=_build_metrics(instance, dropped_orders, late_by_order, totals),
        detail=detail,
    )


# ЗАГРУЗКА ИНСТАНСА
def load_instance(instance_path: str | Path) -> Instance:
    """Загружает инстанс задачи из JSON-файла.

    Args:
        instance_path: Путь к JSON-файлу инстанса.

    Returns:
        Разобранный объект Instance.
    """
    return Instance(json.loads(Path(instance_path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python checker.py <instance.json> <solution.json>")
    try:
        loaded_instance = load_instance(sys.argv[1])
        loaded_solution = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    except Exception as load_error:
        sys.exit(f"не удалось загрузить входные файлы: {load_error}")
    try:
        validation_result = validate_solution(loaded_instance, loaded_solution)
    except Exception as validation_error:
        print("valid: False")
        print(f"  ERR: внутренняя ошибка чекера: {validation_error!r}")
        sys.exit(0)
    print(f"valid: {validation_result['valid']}")
    for error_message in validation_result["errors"][:10]:
        print(f"  ERR: {error_message}")
    metric_values = validation_result["metrics"]
    short_metrics = {
        metric_name: value
        for metric_name, value in metric_values.items()
        if metric_name != "dropped_ids"
    }
    print("metrics:", short_metrics)
