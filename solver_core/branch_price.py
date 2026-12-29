"""Branch-and-Price для маршрутов курьеров."""

from __future__ import annotations

# ИМПОРТЫ

import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, count
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp
from scipy.sparse import coo_matrix

from .problem import DROP, Problem, RoutePlan, greedy


# НАСТРОЙКИ МАСТЕР-МОДЕЛИ

ARTIFICIAL_COST = 1_000_000


# ГЕНЕРАЦИЯ МАРШРУТОВ И СТОЛБЦОВ МАСТЕР-МОДЕЛИ

class Column(NamedTuple):
    """Один допустимый набор поездок одного курьера — столбец мастер-модели."""
    trips: tuple
    ordinary: tuple
    portions: tuple
    cost: int

    def key(self):
        """Вернуть ключ покрытия столбца для удаления дубликатов."""
        return self.ordinary, self.portions

    def coverage(self):
        """Вернуть список заказов и ролей, покрываемых столбцом."""
        return tuple((oid, 0) for oid in self.ordinary) + tuple(
            (oid, role) for oid, role, _ in self.portions
        )

    def relaxed_cost(self):
        """Посчитать стоимость столбца с учётом половинных штрафов за oversize."""
        return self.cost + sum(value // 2 for _, _, value in self.portions)

    def reduced_cost(self, prices):
        """Вычислить приведённую стоимость столбца по двойственным ценам."""
        return self.relaxed_cost() - sum(prices[key] for key in self.coverage())

def order_keys(problem):
    """Создать строки покрытия: одну для обычного заказа и две для oversize."""
    return {oid: tuple((oid, role) for role in range(2 if order.split else 1))
            for oid, order in problem.orders.items()}


def make_column(problem, cid, route, roles, *, evaluation=None):
    """Преобразовать маршрут курьера в столбец с его стоимостью и покрытием."""
    own_cost, own_portions = problem.evaluate(cid,
        route) if evaluation is None else evaluation
    schedule = problem.serialize({cid: route}, {})
    trips = tuple(tuple(trip["actions"]) for trip in schedule["trips"])
    ordinary = tuple(sorted(oid for trip in route for oid in trip if oid not in roles))
    portions = tuple(sorted((oid, roles[oid], value) for oid,
        value in own_portions.items()))
    return Column(trips, ordinary, portions, own_cost)


def to_solution(problem, selected):
    """Собрать итоговый формат решения из выбранных столбцов."""
    trips, portions = [], {}
    for cid, route in selected.items():
        trips.extend(dict(courier_id=cid, actions=list(trip)) for trip in route.trips)
        for oid, role, _ in route.portions:
            portions.setdefault(oid, [None, None])[role] = cid
    return dict(instance_id=problem.id, trips=trips, oversize=[
        dict(order_id=oid, couriers=couriers) for oid,
            couriers in sorted(portions.items())
    ])


def neighboring_columns(problem, cid, column):
    """Создать соседние столбцы для обмена курьера или одного обычного заказа."""
    routes = [
        [int(action[1:]) for action in trip if action.startswith("D")]
        for trip in column.trips
    ]
    roles = {oid: role for oid, role, _ in column.portions}
    coverage = set(column.coverage())
    for other in problem.couriers:
        if other == cid or any(
            other not in problem.options[oid]
            or role not in problem.options[oid][other].roles
            for oid, role in coverage
        ):
            continue
        evaluation = problem.evaluate(other, routes)
        if evaluation is not None:
            yield other, make_column(problem, other, routes, roles,
                evaluation=evaluation)
    spare = [oid for oid, order in problem.orders.items() if not order.split
             and (oid, 0) not in coverage and cid in problem.options[oid]]
    for i, trip in enumerate(routes):
        for j, oid in enumerate(trip):
            if oid in roles:
                continue
            for other in (None, *spare):
                changed = trip[:j] + ([] if other is None else [other]) + trip[j + 1:]
                candidate = routes[:i] + ([changed] if changed else []) + routes[i + 1:]
                evaluation = problem.evaluate(cid, candidate)
                if evaluation is not None:
                    yield cid, make_column(problem, cid, candidate, roles,
                        evaluation=evaluation)


class RouteMaster:
    """Хранить допустимые маршруты курьеров и ограничения покрытия заказов."""
    def __init__(self, problem, cuts=()):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        self.problem = problem
        self.keys = order_keys(problem)
        self.cover = {key: i for i,
            key in enumerate(key for keys in self.keys.values() for key in keys)}
        self.courier_rows = {cid: len(self.cover) + i for i,
            cid in enumerate(problem.couriers)}
        self.split = {key: i for i, key in enumerate(key for keys in self.keys.values()
                                                    if len(keys) == 2 for key in keys)}
        self.cuts = tuple(frozenset(group) for group in cuts)
        self.required_orders = frozenset()
        self.pool = {cid: {} for cid in problem.couriers}
        self.seed_solution = None
        self.seed_cost = None

    def add(self, cid, column):
        """Сохранить столбец, только если он дешевле старого с тем же покрытием."""
        pool = self.pool[cid]
        old = pool.get(column.key())
        if old is not None and old.cost <= column.cost:
            return False
        pool[column.key()] = column
        return True

    def seed(self, trials=40):
        """Добавить пустые, одиночные и жадно построенные маршруты для старта LP."""
        problem = self.problem
        for cid in self.pool:
            self.add(cid, make_column(problem, cid, [], {}))
            for oid, choices in problem.options.items():
                option = choices.get(cid)
                if option is None:
                    continue
                if problem.evaluate(cid, [[oid]]) is None:
                    continue
                for role in option.roles:
                    roles = {oid: role} if problem.orders[oid].split else {}
                    self.add(cid, make_column(problem, cid, [[oid]], roles))

        generator = random.Random(0)
        for trial in range(trials):
            scores = {oid: generator.random() for oid in problem.orders}
            order_key = None if trial == 0 else lambda order: scores[order.id]
            routes, pairs, cost = greedy(problem, process_time() + .25, order_key)
            if self.seed_cost is None or cost < self.seed_cost:
                self.seed_solution = problem.serialize(routes, pairs)
                self.seed_cost = cost
            for cid in routes:
                roles = {oid: pair.index(cid) for oid,
                    pair in pairs.items() if cid in pair}
                self.add(cid, make_column(problem, cid, routes[cid], roles))

def reduced(column, scale, rewards, late, cuts=(), *, feasibility=False,
    penalty_rewards=None):
    """Посчитать приведённую стоимость столбца с учётом двойственных цен и cuts."""
    cost = 0 if feasibility else column.cost * scale + sum(
        value * late[oid, role] for oid, role, value in column.portions
    )
    if penalty_rewards:
        cost -= sum(bonus for oid, role, value in column.portions
                    for threshold, bonus in penalty_rewards.get((oid, role),
                        ()) if value <= threshold)
    return cost - sum(rewards[key] for key in column.coverage()) + sum(
        (len(group.intersection(column.ordinary)) // 2) * value for group, value in cuts
    )


# ПЕРЕДАЧА ДВОЙСТВЕННЫХ ЦЕН В НАТИВНЫЙ PRICING

def price_courier(oracle, master, cid, prices, seconds, label_limit, *,
    feasibility=False,
                  penalty_rewards=None, forbidden=frozenset(), required=()):
    """Найти маршруты курьера с минимальной приведённой стоимостью."""
    problem = master.problem
    courier = problem.couriers[cid]
    scale, rewards, late, assign, cuts = prices
    # Учитываем запреты и обязательные назначения из текущего узла дерева
    options = {
        order.id: tuple(role for role in problem.options[order.id][cid].roles
                        if (order.id, role) not in forbidden)
        for order in problem.orders.values() if cid in problem.options[order.id]
    }
    orders = [order for order in problem.orders.values() if options.get(order.id)]
    if not orders:
        return cid, 0, 0, 0, 0, []
    nodes = [0, *(order.delivery for order in orders)]
    nodes.extend(sorted({order.pickup for order in orders} - set(nodes)))
    node_index = {node: i for i, node in enumerate(nodes)}
    required = frozenset(required)
    # Уже известные столбцы дают верхнюю границу для задачи pricing
    seed = min(reduced(column, scale, rewards, late, cuts, feasibility=feasibility,
                       penalty_rewards=penalty_rewards)
               for column in master.pool[cid].values()
               if (
                   forbidden.isdisjoint(column.coverage())
                   and required.issubset(column.coverage())
               ))
    lines = [[len(orders), courier.start, courier.end, courier.weight, courier.volume,
              scale, seed, assign[cid], max(1, round(1000 * seconds)), label_limit,
                  len(nodes)]]
    for matrix in (courier.duration, courier.distance, courier.shortest):
        lines.extend([matrix[i][j] for j in nodes] for i in nodes)
    for order in orders:
        roles = options[order.id]
        lines.append([order.ready, order.opens, order.due, order.weight, order.volume,
                      sum(1 << role for role in roles) if order.split else 0,
                      rewards.get((order.id, 0), 0), rewards.get((order.id, 1), 0),
                      late.get((order.id, 0), 0), late.get((order.id, 1), 0),
                          node_index[order.pickup],
                      min(courier.end, order.closes) if order.pickup else 0,
                          problem.options[order.id][cid].latest])
        for role in (0, 1):
            terms = (penalty_rewards or {}).get((order.id, role), ())
            lines.append([len(terms), *(value for term in terms for value in term)])
    lines.append([len(cuts)])
    for group, price in cuts:
        lines.append([sum(1 << i for i,
            order in enumerate(orders) if order.id in group), price])
    lines.append([int(not feasibility), sum(1 << i for i, order in enumerate(orders)
                                            if any((order.id,
                                                role) in required
                         for role in options[order.id]))])
    # Нативный код получает компактную матрицу параметров и возвращает лучшие маршруты
    payload = "\n".join(" ".join(map(str, row)) for row in lines)
    # Проверяем, что стоимости помещаются в 64-битное число
    max_leg = max(max(row) for row in courier.distance)
    max_delay = max(0, courier.end - min(order.due for order in orders))
    penalty_cap = 55_000_000 + 110_000 * max_delay
    n = len(orders)
    # Сначала проверяем допустимость, затем считаем штраф
    magnitude = (abs(seed) + abs(assign[cid]) + sum(map(abs, rewards.values()))
                 + sum(abs(v) for terms in (penalty_rewards or {}).values() for _,
                     v in terms)
                 + n * sum(abs(v) for _, v in cuts)
                 + scale * (
                     n * penalty_cap
                     + 4 * n * (
                         max_leg + 500 * max(max(row) for row in courier.duration)
                     )
                     + 500 * (courier.end - courier.start)
                 ))
    if 8 * magnitude >= 2**127:
        raise ArithmeticError("pricing exceeds signed 64-bit range")
    response = oracle(payload.encode("ascii"))
    if response is None:
        raise RuntimeError("native pricing failed")
    header, *paths = response.decode("ascii").splitlines()
    best, lower, expanded, labels, count = map(int, header.split())
    if not lower <= best <= seed or len(paths) != count:
        raise ValueError(f"Invalid pricing result for courier {cid}")
    columns = []
    for path in paths:
        length, *tokens = map(int, path.split())
        if len(tokens) != 2 * length:
            raise ValueError(f"Invalid pricing path for courier {cid}")
        trips, current, roles = [], [], {}
        for node, role in zip(tokens[::2], tokens[1::2]):
            if node == 0:
                trips.append(current)
                current = []
            elif role >= 0:
                oid = orders[node - 1].id
                trips.append([oid])
                roles[oid] = role
            else:
                current.append(orders[node - 1].id)
        if current:
            raise ValueError(f"Pricing path did not return to the warehouse: {cid}")
        columns.append(make_column(problem, cid, trips, roles))
    if min([seed, *(reduced(column, scale, rewards, late, cuts, feasibility=feasibility,
                            penalty_rewards=penalty_rewards)
                    for column in columns)]) > best:
        raise ValueError(f"Pricing did not return its best shift for courier {cid}")
    return cid, best, lower, expanded, labels, columns



# ПЕРЕМЕННЫЕ ВЕТВЛЕНИЯ И СОСТОЯНИЕ УЗЛА

@dataclass(frozen=True)
class Assignment:
    """Фиксация назначения заказа курьеру в одной ветви дерева."""
    courier: int
    order: int
    value: int
    role: int = 0
    threshold: int | None = None

    def key(self):
        """Вернуть ключ покрытия столбца для удаления дубликатов."""
        return self.courier, self.order, self.role, self.threshold

    def record(self):
        """Преобразовать фиксацию ветвления в компактную запись для журнала."""
        if self.role == 0 and self.threshold is None:
            return self.courier, self.order, self.value
        return self.courier, self.order, self.value, self.role, self.threshold


@dataclass(frozen=True)
class Node:
    """Узел дерева с родителем, решениями ветвления и наследуемой границей."""
    number: int
    parent: int | None
    path: tuple[Assignment, ...]
    inherited: Fraction


@dataclass(frozen=True)
class Variable:
    """Переменная LP-мастера: стоимость, покрытие и исходный маршрут."""
    cost: int
    coverage: tuple[tuple[int, int], ...]
    cuts: tuple[tuple[int, int | Fraction], ...] = ()
    courier: int | None = None
    route: Column | None = None


@dataclass(frozen=True)
class NodeResult:
    """Результат LP-решения узла и сертификат полученной границы."""
    status: str
    bound: Fraction
    rounds: int
    branch: tuple[tuple[int, int, int, int | None], Fraction] | None = None
    primal: Fraction | None = None
    phase_one_lb: Fraction | None = None
    certificate: dict | None = None


# LP-РЕЛАКСАЦИЯ ОТДЕЛЬНОГО УЗЛА

class NodeMaster:
    """Построить и решить LP-мастер для текущего пути ветвления."""
    def __init__(self, master, path, *, include_cuts=True, hard_assignments=False):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        self.master = master
        self.path = path
        self.cuts = master.cuts if include_cuts else ()
        rows = len(master.cover) + len(master.courier_rows)
        self.assignment_rows = {pin.key(): rows + i for i, pin in enumerate(path)}
        # Первые строки задают покрытие заказов и ограничение на одну смену курьера
        self.demand = (1,) * rows + tuple(pin.value for pin in path)
        self.cut_rhs = (0,
            ) * len(master.split) + tuple(len(group) // 2 for group in self.cuts)
        self.forbidden = {cid: set() for cid in master.pool}
        self.required = {cid: set() for cid in master.pool}
        if hard_assignments:
            for pin in path:
                if pin.threshold is not None:
                    continue
                if pin.value:
                    self.required[pin.courier].add((pin.order, pin.role))
                    if master.problem.orders[pin.order].split:
                        self.forbidden[pin.courier].add((pin.order, 1 - pin.role))
                for cid, forbidden in self.forbidden.items():
                    if (pin.courier == cid) != bool(pin.value):
                        forbidden.add((pin.order, pin.role))

    def variables(self, feasibility):
        """Собрать LP-переменные текущего пула столбцов.

        Добавить искусственные переменные для фазы поиска допустимого решения.
        """
        master = self.master
        variables = [
            Variable(
                (
                    ARTIFICIAL_COST if oid in master.required_orders else 0
                ) if feasibility else DROP,
                tuple((master.cover[key], 1) for key in keys),
            )
            for oid, keys in master.keys.items()
            if feasibility or oid not in master.required_orders
        ]
        for cid, pool in master.pool.items():
            for route in pool.values():
                covered = route.coverage()
                if not self.forbidden[cid].isdisjoint(covered):
                    continue
                if not feasibility and not self.required[cid].issubset(covered):
                    continue
                rows = [(master.courier_rows[cid], 1)]
                rows.extend((master.cover[key], 1) for key in covered)
                rows.extend((self.assignment_rows[cid, oid, role, None], 1) for oid,
                    role in covered
                            if (cid, oid, role, None) in self.assignment_rows)
                for pin in self.path:
                    if pin.courier == cid and pin.threshold is not None and any(
                        oid == pin.order and role == pin.role and value <= pin.threshold
                        for oid, role, value in route.portions
                    ):
                        rows.append((self.assignment_rows[pin.key()], 1))
                cuts = tuple((master.split[oid, role], Fraction(value, 1000))
                             for oid, role, value in route.portions)
                cuts += tuple(
                    (len(master.split) + index, coefficient)
                    for index, group in enumerate(self.cuts)
                    if (
                        coefficient := len(
                            group.intersection(route.ordinary)
                        ) // 2
                    )
                )
                variables.append(Variable(0 if feasibility else route.cost,
                    tuple(rows), cuts, cid, route))
        variables.extend(Variable(0 if feasibility else 1000, (),
                                  tuple((master.split[key], -1) for key in keys))
                         for keys in master.keys.values() if len(keys) == 2)
        if feasibility:
            # Искусственные переменные помогают получить начальное допустимое решение
            variables.extend(Variable(ARTIFICIAL_COST,
                ((self.assignment_rows[pin.key()], 1),))
                             for pin in self.path if pin.value)
        return variables

    @staticmethod
    def matrix(variables, attribute, row_count):
        """Собрать разреженную матрицу коэффициентов выбранного типа ограничений."""
        rows, columns, coefficients = [], [], []
        for index, var in enumerate(variables):
            for row, coefficient in getattr(var, attribute):
                rows.append(row)
                columns.append(index)
                coefficients.append(coefficient)
        return coo_matrix((np.array(coefficients, dtype=float), (rows, columns)),
                          shape=(row_count, len(variables))).tocsc()

    def integer_solution(self, deadline):
        """Найти целочисленное решение текущего LP-мастера.

        Использовать только оставшееся время вычислений.
        """
        variables = self.variables(False)
        costs = np.array([var.cost for var in variables], dtype=float) / 1000
        eq = self.matrix(variables, 'coverage', len(self.demand))
        constraints = [LinearConstraint(eq, self.demand, self.demand)]
        if self.cut_rhs:
            le = self.matrix(variables, 'cuts', len(self.cut_rhs))
            constraints.append(LinearConstraint(le, -np.inf, self.cut_rhs))
        remaining = deadline - process_time()
        if remaining <= .02:
            return None, None
        integral = np.array([bool(var.coverage) for var in variables])
        with catch_warnings():
            filterwarnings('ignore', category=RuntimeWarning,
                message='Unrecognized options detected')
            result = milp(costs, integrality=integral, bounds=Bounds(0., np.inf),
                          constraints=constraints, options={'threads': 1,
                              'time_limit': remaining})
        if result.x is None:
            return result.status, None
        values = np.rint(result.x[integral])
        if (np.any(np.abs(result.x[integral] - values) > 1e-5)
                or np.any(values < 0) or not np.array_equal(eq[:,
                    integral] @ values, self.demand)):
            return result.status, None
        selected = {var.courier: var.route for var, value in zip(variables, result.x)
                    if var.route is not None and value > .5}
        return result.status, selected

    def solve(self, feasibility, deadline=math.inf):
        """Решить LP-мастер и восстановить двойственные цены для pricing."""
        variables = self.variables(feasibility)
        remaining = deadline - process_time()
        if remaining <= 0:
            raise TimeoutError('Master exhausted the case budget')
        with catch_warnings():
            filterwarnings('ignore', category=OptimizeWarning,
                message='Unrecognized options detected')
            lp = linprog(np.array([var.cost for var in variables]) / 1000,
                         A_eq=self.matrix(variables, 'coverage', len(self.demand)),
                             b_eq=self.demand,
                         A_ub=self.matrix(variables, 'cuts',
                             len(self.cut_rhs)) if self.cut_rhs else None,
                         b_ub=self.cut_rhs if self.cut_rhs else None,
                         method='highs-ds', options={'threads': 1,
                             'time_limit': remaining})
        if lp.status == 1:
            raise TimeoutError(lp.message)
        if lp.status == 2 and not feasibility:
            return None
        if not lp.success:
            raise RuntimeError(lp.message)
        epigraphs = [var for var in variables if not var.coverage]
        for denominator in (256, 4096, 1_000_000):
            support = [
                (var, weight)
                for var, value in zip(variables, lp.x)
                if var.coverage
                if (
                    weight := Fraction(float(value)).limit_denominator(
                        denominator
                    )
                )
            ]
            coverage = [Fraction() for _ in self.demand]
            cuts = [Fraction() for _ in self.cut_rhs]
            for var, weight in support:
                for row, coefficient in var.coverage:
                    coverage[row] += weight * coefficient
                for row, coefficient in var.cuts:
                    cuts[row] += weight * coefficient
            for var in epigraphs:
                weight = max(cuts[row] for row, _ in var.cuts)
                if weight > 0:
                    support.append((var, weight))
                    for row, coefficient in var.cuts:
                        cuts[row] += weight * coefficient
            if self.feasible(support, coverage, cuts):
                return lp, support, sum((var.cost * weight for var,
                    weight in support), Fraction())
        support = self.restore_basis(lp, variables)
        if support is not None:
            return lp, support, sum((var.cost * weight for var, weight in support),
                Fraction())
        raise RuntimeError('No rational feasible master solution recovered')

    def feasible(self, support, coverage, cuts):
        """Проверить точное выполнение равенств, неравенств и положительности весов."""
        return (tuple(coverage) == self.demand and all(value <= rhs for value,
            rhs in zip(cuts, self.cut_rhs))
                and all(weight > 0 for _, weight in support))

    def restore_basis(self, lp, variables):
        # Восстанавливаем точные веса и проверяем ограничения
        """Восстановить рациональные веса базисного решения и проверить ограничения."""
        for tolerance in (1e-9, 1e-7, 1e-5):
            active = [index for index, value in enumerate(lp.x) if value > tolerance]
            equalities = [dict() for _ in self.demand]
            inequalities = [dict() for _ in self.cut_rhs]
            for col, index in enumerate(active):
                for row, coefficient in variables[index].coverage:
                    equalities[row][col] = Fraction(coefficient)
                for row, coefficient in variables[index].cuts:
                    inequalities[row][col] = Fraction(coefficient)
            basis = {}

            def insert(row, rhs):
                """Добавить строку в базис.

                Исключить ведущие коэффициенты, которые уже были обработаны.
                """
                right = Fraction(rhs)
                while row:
                    pivot = min(row)
                    coefficient = row[pivot]
                    if pivot not in basis:
                        basis[pivot] = ({col: value / coefficient for col,
                            value in row.items()},
                                        right / coefficient)
                        return True
                    stored, value = basis[pivot]
                    right -= coefficient * value
                    for col, entry in stored.items():
                        remainder = row.get(col, 0) - coefficient * entry
                        if remainder:
                            row[col] = remainder
                        else:
                            row.pop(col, None)
                return right == 0

            if not all(insert(row, rhs) for row, rhs in zip(equalities, self.demand)):
                continue
            tight = sorted(range(len(self.cut_rhs)),
                key=lambda row: abs(lp.ineqlin.residual[row]))
            for index in tight:
                if len(basis) == len(active) or abs(lp.ineqlin.residual[index]) > 1e-3:
                    break
                insert(inequalities[index], self.cut_rhs[index])

            values = [
                Fraction(float(lp.x[index])).limit_denominator(1_000_000)
                for index in active
            ]
            for pivot in sorted(basis, reverse=True):
                row, rhs = basis[pivot]
                values[pivot] = rhs - sum(coefficient * values[col] for col,
                    coefficient in row.items()
                                           if col != pivot)
            support = [(variables[index], value) for index, value in zip(active,
                values) if value]
            coverage = [Fraction() for _ in self.demand]
            cuts = [Fraction() for _ in self.cut_rhs]
            for var, weight in support:
                for row, coefficient in var.coverage:
                    coverage[row] += weight * coefficient
                for row, coefficient in var.cuts:
                    cuts[row] += weight * coefficient
            if self.feasible(support, coverage, cuts):
                return support
        return None

    def prices(self, eq_dual, inequality_dual, feasibility, precision):
        """Преобразовать двойственные оценки LP в целые цены для C++ pricing."""
        eq = [float(value) * 1000 for value in eq_dual]
        inequalities = -inequality_dual
        weights = [max(0.,
            float(inequalities[index])) for index in range(len(self.master.split))]
        cuts = [max(0.,
            float(value) * 1000) for value in inequalities[len(self.master.split):]]
        scale = precision
        rounded = [round(value * scale) for value in eq]
        drop_cost = 0 if feasibility else DROP * scale
        cover = {key: rounded[index] for key, index in self.master.cover.items()}
        late = {key: round(weights[index] * scale) for key,
            index in self.master.split.items()}
        for oid, keys in self.master.keys.items():
            if oid not in self.master.required_orders:
                cover[keys[-1]] -= max(0, sum(cover[key] for key in keys) - drop_cost)
            elif feasibility:
                cover[keys[-1]] -= max(0,
                    sum(cover[key] for key in keys) - ARTIFICIAL_COST * scale)
            if len(keys) == 2:
                cap = 0 if feasibility else scale
                late[keys[0]] = min(cap, late[keys[0]])
                late[keys[1]] = min(cap - late[keys[0]], late[keys[1]])
        assign = {key: rounded[index] for key, index in self.assignment_rows.items()}
        if feasibility:
            for pin in self.path:
                if pin.value:
                    key = pin.key()
                    assign[key] = min(assign[key], ARTIFICIAL_COST * scale)
        courier_prices = {cid: rounded[index] for cid,
            index in self.master.courier_rows.items()}
        cut_prices = tuple(zip(self.master.cuts,
            (round(value * scale) for value in cuts)))
        constant = sum(cover.values()) + sum(
            assign[pin.key()] * pin.value for pin in self.path
        )
        constant -= sum((len(group) // 2) * value for group, value in cut_prices)
        vectors = {
            cid: (scale, {key: value + assign.get((cid, *key, None), 0) for key,
                value in cover.items()},
                  late, courier_prices, cut_prices)
            for cid in self.master.pool
        }
        penalty_rewards = {cid: defaultdict(list) for cid in self.master.pool}
        for pin in self.path:
            if pin.threshold is not None:
                penalty_rewards[pin.courier][pin.order,
                    pin.role].append((pin.threshold, assign[pin.key()]))
        certificate = dict(scale=scale, phase_one=feasibility, constant=constant,
                           order_prices=[(*key, price) for key, price in cover.items()],
                           assignment_prices=[(*key, price) for key,
                               price in assign.items()],
                           oversize_weights=[(*key, price) for key,
                               price in late.items()],
                           cut_prices=[(sorted(group), price) for group,
                               price in cut_prices])
        if self.master.required_orders:
            certificate['required_orders'] = sorted(self.master.required_orders)
        return scale, constant, vectors, penalty_rewards, certificate


# ОСНОВНОЙ АЛГОРИТМ BRANCH-AND-PRICE

class BranchPrice:
    """Чередовать генерацию столбцов, LP-оценки и ветвление до закрытия дерева."""
    def __init__(self, problem, oracle, proof, started, seconds, trace_path, *,
        trace, publish,
                 cut_limit=0, pricing_workers=None, seed_trials=40, verbose=True,
                 balance_pricing=False, refine_precision=False, recombine_pool=False,
                 hard_assignments=False, root_cut_rounds=1,
                     pricing_label_limit=2_000_000,
                 early_branch_after=8, stagnation_rounds=3, early_cut_after=3):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        self.problem = problem
        self.oracle = oracle
        self.started = started
        self.deadline = started + seconds
        self.trace_path = trace_path
        self.verbose = verbose
        self.cut_limit = cut_limit
        self.balance_pricing = balance_pricing
        self.refine_precision = refine_precision
        self.recombine_pool = recombine_pool
        self.hard_assignments = hard_assignments
        self.root_cut_rounds = root_cut_rounds
        self.early_branch_after = max(1, int(early_branch_after))
        self.stagnation_rounds = max(1, int(stagnation_rounds))
        self.early_cut_after = max(1, int(early_cut_after))
        self.pricing_label_limit = pricing_label_limit
        self.last_recombination = -math.inf
        self.pricing_workers = pricing_workers or len(problem.couriers)
        cuts = [group for group, _ in proof['cut_prices']]
        self.master = RouteMaster(problem, cuts)
        self.master.seed(trials=seed_trials)
        self.trace = trace
        self.publish = publish
        self.lp_cpu = self.pricing_cpu = 0.
        self.labels_generated = 0
        self.other_open = []
        incumbent = proof['integer_pool']
        if self.trace.solution(incumbent['solution'],
            'initial incumbent') != round(incumbent['ub'] * 1000):
            raise ValueError('Saved incumbent disagrees with checker')
        plan = RoutePlan.from_schedule(problem, self.trace.schedule, self.trace.ub)
        for cid, route in plan.routes.items():
            roles = {oid: pair.index(cid) for oid,
                pair in plan.pairs.items() if cid in pair}
            self.master.add(cid, make_column(problem, cid, route, roles))
        self.root_bound = Fraction(proof['certified_lb_scaled'])
        if self.root_bound > self.trace.ub:
            raise ValueError(
                f"{problem.id}: starting lower bound exceeds the checker UB"
            )
        self.incumbent_initial = self.trace.ub
        self.lp_solves = self.pricing_calls = self.labels_expanded = 0
        self.processed = self.created = 0
        self.statuses = defaultdict(int)
        self.max_depth = 0
        self.root_after_pricing = self.root_bound
        self.root_dual = None
        self.pricing_priority_courier = None

    def price(self, master, lp, feasibility, precision, executor, *, quick=False,
        smooth=False, intensive=False):
        """Запустить pricing для курьеров и объединить их столбцы и lower bounds."""
        started = process_time()
        eq_dual, inequality_dual = lp.eqlin.marginals, lp.ineqlin.marginals
        if smooth and self.root_dual is not None:
            stable_eq, stable_inequality = self.root_dual
            if (
                stable_eq.shape == eq_dual.shape
                and stable_inequality.shape == inequality_dual.shape
            ):
                eq_dual = .65 * eq_dual + .35 * stable_eq
                inequality_dual = .65 * inequality_dual + .35 * stable_inequality
        (
            scale,
            constant,
            vectors,
            penalty_rewards,
            certificate,
        ) = master.prices(
            eq_dual,
            inequality_dual,
            feasibility,
            precision,
        )
        call_limit = .35 if quick else 15.
        label_limit = min(90_000,
            self.pricing_label_limit) if quick else self.pricing_label_limit
        courier_budgets = {cid: math.inf for cid in vectors}
        if self.balance_pricing:
            remaining = self.deadline - process_time()
            if remaining < .15:
                raise TimeoutError('No CPU time left for a complete pricing round')
            # Оставляем часть времени на LP и сохранение решения
            if (
                not quick
                and not intensive
                and self.pricing_priority_courier in vectors
                and len(vectors) > 1
            ):
                target_budget = .50 * remaining
                other_budget = .40 * remaining / (len(vectors) - 1)
                courier_budgets = {
                    cid: (
                        target_budget
                        if cid == self.pricing_priority_courier
                        else other_budget
                    )
                    for cid in vectors
                }
            else:
                share = .90 * remaining / max(1, len(vectors))
                courier_budgets = {cid: share for cid in vectors}

        def verify_courier(cid, vector):
            """Проверить маршрут курьера и корректность его стоимости."""
            targeted = (
                not quick and not intensive
                and cid == self.pricing_priority_courier
            )
            seconds_limit = (60. if targeted else 30. if intensive else call_limit)
            seconds_limit = min(seconds_limit, courier_budgets[cid])
            local_label_limit = label_limit * (
                16 if targeted else 4 if intensive else 1
            )
            seconds = min(seconds_limit, self.deadline - process_time())
            if seconds <= 0:
                raise TimeoutError('Pricing exceeded the case budget')
            return price_courier(self.oracle, self.master, cid, vector, seconds,
                local_label_limit,
                                 feasibility=feasibility,
                                     penalty_rewards=penalty_rewards[cid],
                                 forbidden=master.forbidden[cid],
                                     required=(
                                         () if feasibility else master.required[cid]
                                     ))

        tasks = [executor.submit(verify_courier, cid, vector) for cid,
            vector in vectors.items()]
        results = []
        for task in tasks:
            result = task.result()
            self.pricing_calls += 1
            self.labels_expanded += result[3]
            self.labels_generated += result[4]
            results.append(result)
        added = 0
        for cid, _, _, _, _, columns in results:
            _, rewards, late, targets, cuts = vectors[cid]
            for column in columns:
                if reduced(column, scale, rewards, late, cuts, feasibility=feasibility,
                           penalty_rewards=penalty_rewards[cid]) < targets[cid]:
                    added += self.master.add(cid, column)
            if (
                not master.path
                and not feasibility
                and 18 <= len(self.problem.orders) <= 38
            ):
                ranked = sorted(columns, key=lambda route: reduced(route, scale,
                    rewards, late, cuts))
                enrich_until = min(self.deadline - .1, process_time() + .2)
                for column in ranked[:5]:
                    for other, candidate in neighboring_columns(self.problem, cid,
                        column):
                        if process_time() >= enrich_until:
                            break
                        _, other_rewards, _, _, _ = vectors[other]
                        if reduced(candidate, scale, other_rewards, late,
                            cuts) < targets[other]:
                            added += self.master.add(other, candidate)
        bound = Fraction(constant + sum(result[2] for result in results), scale)
        certificate['couriers'] = [dict(courier=cid, best=best, lower=lower)
                                   for cid, best, lower, *_ in results]
        if any(master.forbidden.values()):
            certificate['forbidden'] = {cid: sorted(keys) for cid,
                keys in master.forbidden.items() if keys}
        if not feasibility and any(master.required.values()):
            certificate['required'] = {cid: sorted(keys) for cid,
                keys in master.required.items() if keys}
        complete = all(best == lower for _, best, lower, *_ in results)
        if not complete:
            # Сначала обрабатываем курьера с самым сложным поиском маршрута
            gaps = [(best - lower, cid) for cid, best, lower, *_ in results]
            self.pricing_priority_courier = max(gaps)[1]
            certificate['next_pricing_priority'] = self.pricing_priority_courier
        else:
            self.pricing_priority_courier = None
        elapsed = process_time() - started
        if (
            self.recombine_pool
            and process_time() - self.last_recombination >= 5
            and not feasibility
            and elapsed >= .35
            and (not complete or added / elapsed <= 30)
            and math.ceil(bound) < self.trace.ub
            and self.deadline - process_time() >= 1.65
        ):
            self.recombine_current_pool(elapsed, added)
        self.priced_dual = (eq_dual, inequality_dual)
        return bound, added, complete, certificate

    def recombine_current_pool(self, pricing_cpu, new_columns):
        """Пересобрать пул столбцов из совместимых частей уже найденных маршрутов."""
        started = process_time()
        self.last_recombination = started
        previous = self.trace.ub
        # Любое допустимое расписание даёт верхнюю оценку
        pool = NodeMaster(self.master, (), include_cuts=False)
        status, routes = pool.integer_solution(min(started + .4, self.deadline - .35))
        if routes is not None:
            self.trace.solution(to_solution(self.problem, routes), 'integer pool')
        self.trace.info['pool_recombination'] = dict(
            trigger_cpu=pricing_cpu, new_columns=new_columns,
                cpu=process_time()-started,
            status=status, ub_before_scaled=previous, ub_after_scaled=self.trace.ub)
        self.trace.flush()

    @staticmethod
    def fractional_assignment(support):
        """Выбрать дробное назначение, подходящее для следующего ветвления."""
        assignment = defaultdict(Fraction)
        penalty_distribution = defaultdict(lambda: defaultdict(Fraction))
        for var, weight in support:
            if var.route is not None:
                for oid, role in var.route.coverage():
                    assignment[var.courier, oid, role, None] += weight
                for oid, role, penalty in var.route.portions:
                    penalty_distribution[var.courier, oid, role][penalty] += weight
        fractional = [(key, value) for key,
            value in assignment.items() if 0 < value < 1]
        if not fractional:
            for key, distribution in penalty_distribution.items():
                total = Fraction()
                for threshold, weight in sorted(distribution.items()):
                    total += weight
                    if total < 1:
                        fractional.append(((*key, threshold), total))
        return min(fractional, key=lambda pair: (abs(pair[1] - Fraction(1, 2)),
            pair[0])) if fractional else None

    def separate(self, support):
        """Найти дополнительные ограничения покрытия для усиления LP-релаксации."""
        ordinary = [oid for oid,
            order in self.problem.orders.items() if not order.split]
        bits = {oid: 1 << i for i, oid in enumerate(ordinary)}
        routes = [(sum(bits[oid] for oid in var.route.ordinary), weight)
                  for var, weight in support if var.route is not None]
        denominator = math.lcm(*(weight.denominator for _, weight in routes))
        scaled = [(mask, int(weight * denominator)) for mask, weight in routes]
        violated = []
        for group in combinations(ordinary, 3):
            if process_time() >= self.deadline:
                break
            if frozenset(group) in self.master.cuts:
                continue
            mask = sum(bits[oid] for oid in group)
            lhs = sum(weight for route,
                weight in scaled if bin(mask & route).count("1") >= 2)
            if lhs > denominator:
                violated.append((denominator - lhs, group))
        return tuple(frozenset(group) for _, group in sorted(violated)[:self.cut_limit])

    def incumbent(self, support):
        """Собрать целочисленный incumbent из текущего support и проверить его."""
        routes = {}
        for var, _ in support:
            if var.route is not None and (
                var.courier not in routes
                or var.cost < routes[var.courier].cost
            ):
                routes[var.courier] = var.route
        self.trace.solution(to_solution(self.problem, routes),
            'integer assignment at node')

    def solve_node(self, node, executor):
        """Решить один узел дерева и получить его LP-границу или ветвление."""
        master = NodeMaster(self.master, node.path,
            hard_assignments=self.hard_assignments)
        feasibility = False
        bound = node.inherited
        bound_certificate = None
        precision = 1000
        rounds = 0
        cut_rounds = 0
        stagnant_rounds = 0
        large = len(self.problem.orders) >= 18
        medium = large and len(self.problem.orders) <= 38
        while process_time() < self.deadline:
            phase_start = process_time()
            try:
                solved = master.solve(feasibility, self.deadline)
            except TimeoutError:
                break
            finally:
                self.lp_cpu += process_time() - phase_start
            self.lp_solves += 1
            if solved is None:
                feasibility = True
                continue
            lp, support, recovered_primal = solved
            # Ветвимся по решению LP и отдельно проверяем точные значения
            primal = Fraction(str(lp.fun)) * 1000
            if feasibility and recovered_primal == 0:
                feasibility = False
                continue

            phase_start = process_time()
            try:
                quick = large and rounds % 6 != 5
                smooth = (
                    quick and node.number == 0
                    and not feasibility and rounds % 2 == 1
                )
                lower, added, complete, certificate = self.price(master, lp,
                    feasibility, precision, executor,
                                                                  quick=quick,
                                                                      smooth=smooth)
                if quick and not added and (smooth or not complete):
                    lower, added, complete, certificate = self.price(master, lp,
                        feasibility, precision, executor)
            except ArithmeticError as error:
                self.trace.info["pricing_fallback"] = str(error)
                break
            except TimeoutError:
                break
            finally:
                self.pricing_cpu += process_time() - phase_start
            rounds += 1
            if float(lower) > float(primal) + 1e-4:
                raise ValueError(
                    f"Node {node.number}: pricing bound exceeds the LP primal"
                )
            previous_bound = bound
            if feasibility:
                if lower > 0:
                    return NodeResult('infeasible', bound, rounds, primal=primal,
                                      phase_one_lb=lower, certificate=certificate)
            else:
                if lower >= bound:
                    bound, bound_certificate = lower, certificate
                if bound > previous_bound:
                    stagnant_rounds = 0
                else:
                    stagnant_rounds += 1
                    if node.number == 0:
                        self.root_dual = self.priced_dual
                        self.trace.info["root_pricing"] = dict(
                            lb_scaled=str(bound),
                            round=rounds,
                            complete=complete,
                            certificate=certificate,
                        )
                if math.ceil(bound) >= self.trace.ub:
                    return NodeResult('bound', bound, rounds, primal=primal,
                        certificate=bound_certificate)

                self.save_bound(bound)
                # Для ветвления смотрим на дробные переменные исходной мастер-модели
                raw_variables = master.variables(False)
                raw_support = [
                    (var, Fraction(str(float(value))).limit_denominator(1_000_000))
                    for var, value in zip(raw_variables, lp.x)
                    if 1e-8 < float(value) < 1 - 1e-8
                ]
                # Добавляем ограничения в корне, чтобы усилить LP-релаксацию
                if (not node.path and node.number == 0 and self.cut_limit
                        and cut_rounds < self.root_cut_rounds
                        and rounds >= self.early_cut_after):
                    new_cuts = self.separate(support)
                    if new_cuts:
                        self.master.cuts += new_cuts
                        cut_rounds += 1
                        self.trace.info.setdefault('early_cuts', []).append(dict(
                            round=rounds, added=len(new_cuts),
                                groups=[sorted(g) for g in new_cuts],
                            pricing_complete=complete, lb_scaled=str(bound)))
                        master = NodeMaster(self.master, node.path,
                            hard_assignments=self.hard_assignments)
                        continue

                branch = self.fractional_assignment(raw_support)
                if branch is None:
                    branch = self.fractional_assignment(support)
                if branch is None:
                    self.incumbent(support)
                    if math.ceil(bound) >= self.trace.ub:
                        return NodeResult('integer', bound, rounds, primal=primal,
                            certificate=bound_certificate)
                else:
                    pricing_closed = complete
                    early_stagnated = (rounds >= self.early_branch_after
                                       and stagnant_rounds >= self.stagnation_rounds
                                       and len(node.path) < 8)
                    legacy_small_case = (
                        medium
                        and len(self.problem.couriers) <= 3
                        and rounds >= 4
                        and 100 * bound >= 95 * self.trace.ub
                    )
                    if pricing_closed or early_stagnated or legacy_small_case:
                        self.trace.info.setdefault('branching_policy', []).append(dict(
                            round=rounds, lb_scaled=str(bound),
                                pricing_complete=complete,
                            stagnant_rounds=stagnant_rounds, added_columns=added,
                            reason='pricing_closed' if pricing_closed else
                                   (
                                       "lb_stagnation"
                                       if early_stagnated else "legacy_small_case"
                                   )))
                        return NodeResult('branched', bound, rounds, branch, primal,
                                          certificate=bound_certificate)

            if not added:
                # Уточняем двойственные цены, если после поиска остался разрыв
                refine = self.refine_precision and complete and lower < primal
                precision_limit = 1_000_000_000_000 if refine else 10_000
                if precision >= precision_limit:
                    break
                precision = min(precision * 10, 1_000_000_000_000)
        return NodeResult('unresolved', bound, rounds, certificate=bound_certificate)

    def save_bound(self, current):
        """Сохранить новую нижнюю оценку и связанный с ней сертификат."""
        lower = min([self.trace.ub, math.ceil(current), *self.other_open])
        self.publish(self.trace.schedule, lower, dict(nodes=self.processed,
            lp_calls=self.lp_solves,
                     lp_cpu=self.lp_cpu, pricing_cpu=self.pricing_cpu,
                         pricing_calls=self.pricing_calls,
                     labels=self.labels_generated, expanded=self.labels_expanded,
                     columns=sum(map(len, self.master.pool.values())),
                         cuts=len(self.master.cuts)))

    def run(self, initial_path=()):
        """Обойти дерево Branch-and-Price и вернуть итоговые границы поиска."""
        next_node = count()
        root = Node(next(next_node), None, initial_path, self.root_bound)
        queue = [(root.inherited, root.number, root)]
        self.created = 1
        unresolved = []
        with (
            self.trace_path.open('w', encoding='utf-8') as journal,
            ThreadPoolExecutor(max_workers=self.pricing_workers) as executor,
        ):
            while queue and process_time() < self.deadline:
                _, _, node = heappop(queue)
                self.other_open = [math.ceil(x) for x in unresolved]
                if queue:
                    self.other_open.append(math.ceil(queue[0][0]))
                if math.ceil(node.inherited) >= self.trace.ub:
                    result = NodeResult('inherited_bound', node.inherited, 0)
                else:
                    self.processed += 1
                    result = self.solve_node(node, executor)
                status, bound, branch = result.status, result.bound, result.branch
                if node.number == 0:
                    self.root_after_pricing = bound
                self.statuses[status] += 1
                depth = len(node.path)
                self.max_depth = max(self.max_depth, depth)
                children = []
                if status == 'branched':
                    (cid, oid, role, threshold), value = branch
                    for fix in (int(value >= Fraction(1, 2)),
                        int(value < Fraction(1, 2))):
                        child = Node(next(next_node), node.number,
                                     (*node.path, Assignment(cid, oid, fix, role,
                                         threshold)), bound)
                        heappush(queue, (bound, child.number, child))
                        children.append(child.number)
                    self.created += 2
                elif status == 'unresolved':
                    unresolved.append(bound)
                frontier = [*unresolved, *(entry[0] for entry in queue)]
                self.other_open = []
                self.save_bound(min(frontier, default=self.trace.ub))
                event = dict(
                    node=node.number,
                    parent=node.parent,
                    depth=depth,
                    status=status,
                    path=[pin.record() for pin in node.path],
                    lb_scaled=str(bound),
                    rmp_scaled=(
                        None if result.primal is None else str(result.primal)
                    ),
                    phase_one_lb_scaled=(
                        None if result.phase_one_lb is None
                        else str(result.phase_one_lb)
                    ),
                    ub_scaled=self.trace.ub,
                    children=children,
                    pricing_rounds=result.rounds,
                    branch=(
                        None if branch is None
                        else (branch[0], str(branch[1]))
                    ),
                    certificate=result.certificate,
                    elapsed_cpu=process_time() - self.started,
                )
                journal.write(json.dumps(event) + '\n')
                journal.flush()
                if self.verbose:
                    print(
                        f"node {node.number} {status} "
                        f"depth={depth} LB={float(bound / 1000):.6f} "
                        f"UB={self.trace.ub / 1000:.3f} "
                        f"rounds={result.rounds} "
                        f"CPU={event['elapsed_cpu']:.3f}s",
                        flush=True,
                    )

        # Открытые и неразрешённые узлы определяют оставшуюся глобальную нижнюю оценку
        remaining = [lb for lb in [*unresolved,
            *(entry[0] for entry in queue)] if math.ceil(lb) < self.trace.ub]
        return dict(instance=self.problem.id, certified_optimal=not remaining,
                    initial_ub=self.incumbent_initial / 1000,
                    initial_lb=float(self.root_bound / 1000),
                    root_lp_lb=float(self.root_after_pricing / 1000),
                    final_lb=float(min(remaining,
                        default=Fraction(self.trace.ub)) / 1000),
                    final_ub=self.trace.ub / 1000, nodes_created=self.created,
                    nodes_processed=self.processed, nodes_by_status=dict(self.statuses),
                    unresolved_nodes=len(remaining), maximum_depth=self.max_depth,
                    lp_solves=self.lp_solves, pricing_calls=self.pricing_calls,
                    pricing_labels_expanded=self.labels_expanded,
                        cut_count=len(self.master.cuts),
                    cpu_seconds=process_time()-self.started,
                        solution=self.trace.schedule)

