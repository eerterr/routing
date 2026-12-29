"""Точная маршрутизация курьеров с ограничением времени поиска."""

# ИМПОРТЫ

import math
from dataclasses import dataclass
from itertools import permutations
from threading import Event, Thread
from time import process_time
from typing import Optional

from ortools.sat.python import cp_model

from .problem import DROP, Problem, RoutePlan, cost_of, greedy, slot_bound


# МОДЕЛИ ДАННЫХ

@dataclass
class Visit:
    """Переменные времени и загрузки, связанные с посещением одного заказа."""
    present: cp_model.IntVar
    entry: cp_model.IntVar
    depart: cp_model.IntVar
    trip_start: Optional[cp_model.IntVar]
    load: tuple
    first_node: int
    last_node: int
    entry_max: int
    depart_min: int


class BuildTimeout(Exception):
    """Сигнал, что CPU-бюджет на построение модели исчерпан."""
    pass



# ПЕРЕМЕННЫЕ И ОГРАНИЧЕНИЯ ПОСЕЩЕНИЯ
def new_visit(model, courier, order, option, present, late):
    """Создать переменные посещения и временные ограничения для одного заказа."""
    # present = 0 означает, что заказ назначен другому курьеру или дропнут
    duration = courier.duration
    delivery = model.new_int_var(option.earliest, option.latest, "delivery")
    model.add(late >= delivery - order.due).only_enforce_if(present)
    # Oversize-заказ состоит из отдельной поездки каждого из двух курьеров
    if order.split:
        entry = model.new_int_var(courier.start, option.latest, "warehouse")
        outbound, back = duration[0][order.delivery], duration[order.delivery][0]
        model.add(delivery >= entry + outbound)
        depart = model.new_int_var(max(option.earliest, order.opens) + back,
            courier.end, "return")
        model.add_max_equality(depart, [delivery + back, order.opens + back])
        return Visit(present, entry, depart, None, (0, 0), 0, 0,
                     option.latest - outbound, max(option.earliest, order.opens) + back)

    entry, latest = delivery, option.latest
    if order.pickup:
        internal = duration[order.pickup][order.delivery]
        latest = min(order.closes, option.latest - internal)
        entry = model.new_int_var(courier.start + courier.shortest[0][order.pickup],
                                  latest, "agent")
        model.add(delivery >= entry + internal)
    earliest_depart = max(option.earliest, order.opens)
    depart = model.new_int_var(earliest_depart, option.latest, "departure")
    model.add_max_equality(depart, [delivery, order.opens])
    start = model.new_int_var(courier.start, option.latest, "trip_start")
    if not order.pickup:
        model.add(start >= order.ready)
    load = (model.new_int_var(0, courier.weight - order.weight, "weight_left"),
            model.new_int_var(0, courier.volume - order.volume, "volume_left"))
    return Visit(present, entry, depart, start, load, order.pickup or order.delivery,
                 order.delivery, latest, earliest_depart)


# СВЯЗЫВАНИЕ ЗАКАЗОВ В МАРШРУТ КУРЬЕРА

# ПОСТРОЕНИЕ МАРШРУТНОГО ГРАФА
def add_circuit(model, courier, visits, orders, route, deadline):
    """Добавить circuit-ограничение и выбрать прямые переезды или возврат на склад."""
    depot = model.new_bool_var("idle")
    finish = model.new_int_var(courier.start, courier.end, "finish")
    nodes = {oid: i for i, oid in enumerate(visits, 1)}
    nodes[None] = 0
    arcs = {}
    circuit = [(0, 0, depot)] + [(nodes[oid], nodes[oid], ~v.present) for oid,
        v in visits.items()]
    terms = [500 * (finish - courier.start)]
    duration, distance = courier.duration, courier.distance
    travel = []
    for oid, visit in visits.items():
        order = orders[oid]
        if order.pickup or order.split:
            travel.append(duration[order.pickup][order.delivery] * visit.present)
        if order.split:
            travel.append(duration[order.delivery][0] * visit.present)
    # Пара узлов связывается напрямую, если поездка укладывается во временные границы
    for index, (i, j) in enumerate(permutations(nodes, 2)):
        if index % 64 == 0 and process_time() >= deadline:
            raise BuildTimeout
        source, target = visits.get(i), visits.get(j)
        left, right = (
            source.last_node if source else 0,
            target.first_node if target else 0,
        )
        depart = source.depart if source else courier.start
        depart_min = source.depart_min if source else courier.start
        entry_max = target.entry_max if target else courier.end
        if (
            source and target
            and source.trip_start is not None
            and target.trip_start is not None
            and depart_min + duration[left][right] <= entry_max
        ):
            literal = model.new_bool_var("direct")
            arcs[i, j, False] = literal
            model.add(
                target.entry >= depart + duration[left][right]
            ).only_enforce_if(literal)
            model.add(target.trip_start == source.trip_start).only_enforce_if(literal)
            order = orders[j]
            weight, volume = (0, 0) if order.pickup else (order.weight, order.volume)
            for before, after, delivered in zip(source.load, target.load, (weight,
                volume)):
                model.add(before == after + delivered).only_enforce_if(literal)
            terms.append(distance[left][right] * literal)
            travel.append(duration[left][right] * literal)

        back, outbound = duration[left][0], duration[0][right]
        # Иначе проверяем вариант с возвратом на склад между двумя поездками
        if depart_min + back + outbound > entry_max:
            continue
        literal = model.new_bool_var("via_warehouse")
        arcs[i, j, True] = literal
        if source and source.trip_start is not None:
            for load in source.load:
                model.add(load == 0).only_enforce_if(literal)
        if target is None:
            model.add(finish >= depart + back).only_enforce_if(literal)
        elif target.trip_start is None:
            model.add(target.entry >= depart + back).only_enforce_if(literal)
        else:
            model.add(target.trip_start >= depart + back).only_enforce_if(literal)
            model.add(
                target.entry >= target.trip_start + outbound
            ).only_enforce_if(literal)
        terms.append((distance[left][0] + distance[0][right]) * literal)
        travel.append((back + outbound) * literal)

    circuit.extend((nodes[i], nodes[j], literal) for (i, j, _), literal in arcs.items())
    model.add_circuit(circuit)
    model.add(finish - courier.start >= cp_model.LinearExpr.sum(travel))
    if visits:
        model.add(
            sum(visit.present for visit in visits.values()) == 0
        ).only_enforce_if(depot)
    path = set()
    previous = None
    for trip in route:
        for index, oid in enumerate(trip):
            path.add((previous, oid, index == 0))
            previous = oid
    if previous is not None:
        path.add((previous, None, True))
    if not path <= arcs.keys():
        raise ValueError(f"Missing incumbent arcs for courier {courier.id}")
    model.add_hint(depot, not route)
    for arc, literal in arcs.items():
        model.add_hint(literal, arc in path)
    return arcs, terms


# ЦЕЛЕВАЯ ФУНКЦИЯ И СБОРКА CP-SAT

# ШТРАФЫ И ЦЕЛЕВАЯ ФУНКЦИЯ
def late_terms(model, late, served, minimum, maximum):
    """Добавить точные штрафы за опоздания в целевую функцию."""
    if maximum == 0:
        return []
    model.add(late <= maximum * served)
    if minimum:
        model.add(late >= minimum * served)
    if minimum > 600:
        return [110_000 * late - 5_000_000 * served]
    late_flag = served if minimum else model.new_bool_var("late_flag")
    model.add(late <= maximum * late_flag)
    terms = [5_000_000 * late_flag, 10_000 * late]
    if maximum > 600:
        critical = model.new_bool_var("critical")
        excess = model.new_int_var(0, maximum - 600, "excess")
        model.add(excess >= late - 600 * late_flag)
        model.add(excess <= (maximum - 600) * critical)
        terms.extend((50_000_000 * critical, 100_000 * excess))
    return terms


def build_model(problem, plans, pairs, lower, upper, deadline, *, circuit_builder=None):
    """Собрать CP-SAT-модель с ограничениями времени, вместимости и покрытия."""
    model = cp_model.CpModel()
    build_circuit = add_circuit if circuit_builder is None else circuit_builder
    fleet = {cid: {} for cid in problem.couriers}
    roles, terms = {}, []
    active = {cid: {oid for trip in route for oid in trip} for cid,
        route in plans.items()}
    # Для каждого заказа выбираем обслуживание или дроп и задаём штраф опоздания
    for oid, order in problem.orders.items():
        if process_time() >= deadline:
            raise BuildTimeout
        choices = problem.options[oid]
        worst = max((max(0, v.latest - order.due) for v in choices.values()), default=0)
        best = min((max(0, v.earliest - order.due) for v in choices.values()),
            default=0)
        late = model.new_int_var(0, worst, "lateness")
        served = model.new_bool_var("served")
        model.add_hint(served, any(oid in orders for orders in active.values()))
        terms.append(DROP * (1 - served))
        terms.extend(late_terms(model, late, served, best, worst))
        cover = [[], []] if order.split else [[]]
        for cid, option in choices.items():
            present = model.new_bool_var("visit")
            model.add_hint(present, oid in active[cid])
            courier = problem.couriers[cid]
            fleet[cid][oid] = new_visit(model, courier, order, option, present, late)
            if order.pickup or order.split:
                terms.append(courier.distance[order.pickup][order.delivery] * present)
            if order.split:
                terms.append(courier.distance[order.delivery][0] * present)
            if not order.split:
                cover[0].append(present)
                continue
            portion = {}
            for role in option.roles:
                literal = model.new_bool_var("portion")
                cover[role].append(literal)
                portion[role] = literal
                roles[oid, cid, role] = literal
                model.add_hint(literal, pairs.get(oid, (None, None))[role] == cid)
            model.add(sum(portion.values()) == present)
        # Обычный заказ покрывается ровно одним курьером, oversize — двумя ролями
        for row in cover:
            model.add(sum(row) == served)

    arcs = {}
    for cid, visits in fleet.items():
        arcs[cid], costs = build_circuit(model, problem.couriers[cid], visits,
            problem.orders,
                                         plans[cid], deadline)
        terms.extend(costs)
    objective = cp_model.LinearExpr.sum(terms)
    model.add_linear_constraint(objective, lower, upper)
    model.minimize(objective)
    return model, arcs, roles



# ВОССТАНОВЛЕНИЕ РЕШЕНИЯ
def decode(solver, fleet_arcs, roles):
    """Восстановить поездки и распределение частей oversize-заказов."""
    plans = {}
    # Дуги через склад разделяют поездки, прямые дуги объединяют их в одну смену
    for cid, arcs in fleet_arcs.items():
        path = {i: (j, via) for (i, j, via),
            literal in arcs.items() if solver.boolean_value(literal)}
        trips, oid = [], None
        while oid in path:
            oid, via = path[oid]
            if oid is None:
                break
            if via:
                trips.append([])
            trips[-1].append(oid)
        plans[cid] = trips
    pairs = {}
    for (oid, cid, role), literal in roles.items():
        if solver.boolean_value(literal):
            pairs.setdefault(oid, [None, None])[role] = cid
    return plans, pairs


def solve_until(solver, model, cpu_deadline, callback=None):
    """Остановить поиск по общему CPU-дедлайну, а не только по wall time."""
    finished = Event()

    def watch_budget():
        """Следить за общим CPU-лимитом и останавливать поиск при его исчерпании."""
        while not finished.wait(0.1):
            if process_time() >= cpu_deadline:
                solver.stop_search()
                return

    timer = Thread(target=watch_budget, daemon=True)
    timer.start()
    try:
        return solver.solve(model, callback)
    finally:
        finished.set()
        timer.join()


# СОХРАНЕНИЕ НАЙДЕННЫХ РЕШЕНИЙ

class IncumbentCallback(cp_model.CpSolverSolutionCallback):
    """Передавать каждое найденное решение в общий журнал решателя."""
    def __init__(self, problem, trace, arcs, roles):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        super().__init__()
        self.problem = problem
        self.trace = trace
        self.arcs = arcs
        self.roles = roles

    def on_solution_callback(self):
        """Передать найденное решение в общий журнал и проверить его."""
        plans, pairs = decode(self, self.arcs, self.roles)
        self.trace.solution(self.problem.serialize(plans, pairs), "CP-SAT")


# УПРАВЛЕНИЕ CP-SAT

class CpSatSolver:
    """Решить один инстанс через CP-SAT."""

    def __init__(self, problem, *, started, trace=None, model_builder=None):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        self.problem = problem
        self.started = started
        self.trace = trace
        self.model_builder = model_builder

    def _record(self, plan, source):
        """Проверить и сохранить расписание с указанием источника решения."""
        schedule = self.problem.serialize(plan.routes, plan.pairs)
        if self.trace is not None and self.trace.solution(schedule,
            source) != plan.cost:
            raise ValueError(f"{self.problem.id}: {source} cost disagrees with checker")
        return schedule

    def _build(self, plan, lower, deadline):
        """Построить CP-SAT-модель и учесть время, затраченное на построение."""
        started = process_time()
        try:
            builder = build_model if self.model_builder is None else self.model_builder
            built = builder(self.problem, plan.routes, plan.pairs, lower, plan.cost,
                deadline)
            if self.trace is not None:
                self.trace.model(built[0])
            return built
        except BuildTimeout:
            if self.trace is not None:
                self.trace.metrics["cp_status"] = "BUILD_BUDGET_EXHAUSTED"
            return None
        finally:
            if self.trace is not None:
                used = process_time() - started
                self.trace.metrics["build_cpu"] += used
                self.trace.metrics["cp_build_cpu"] = used

    def _search(self, model, arcs, roles, deadline, portfolio):
        """Запустить поиск CP-SAT с заданным лимитом.

        Собрать диагностические метрики после завершения поиска.
        """
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 2 if portfolio else 1
        solver.parameters.random_seed = 0
        callback = None
        if self.trace is not None:
            callback = IncumbentCallback(self.problem, self.trace, arcs, roles)
            solver.best_bound_callback = (
                lambda value: self.trace.bound(math.floor(value), "CP-SAT")
            )
            if self.trace.metrics["cp_build_cpu"] > 10.:
                solver.parameters.max_time_in_seconds = max(.001,
                    2 * (deadline - process_time()))
        started = process_time()
        try:
            status = solve_until(solver, model, deadline, callback)
        finally:
            if self.trace is not None:
                used = process_time() - started
                self.trace.metrics["solver_cpu"] += used
                self.trace.metrics["cp_search_cpu"] = used
        if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
            raise ValueError(
                f"{self.problem.id}: {solver.status_name(status)}: {model.validate()}"
            )
        # Статус и число ветвлений нужны для диагностики и отчёта
        if self.trace is not None:
            self.trace.metrics.update(cp_status=solver.status_name(status),
                                      cp_branches=solver.response_proto.num_branches)
        return status, solver

    def _decode(self, solver, status, arcs, roles):
        """Преобразовать значения переменных CP-SAT в маршруты и проверить стоимость."""
        plans, pairs = decode(solver, arcs, roles)
        evaluations = [self.problem.evaluate(cid, route) for cid,
            route in plans.items()]
        if any(value is None for value in evaluations):
            raise ValueError(f"{self.problem.id}: infeasible decoded schedule")
        served = {oid for route in plans.values() for trip in route for oid in trip}
        upper = cost_of(evaluations) + DROP * (len(self.problem.orders) - len(served))
        model_cost = round(solver.objective_value)
        if upper > model_cost or (status == cp_model.OPTIMAL and upper != model_cost):
            raise ValueError(f"{self.problem.id}: model and schedule costs disagree")
        return RoutePlan(plans, pairs, upper)

    def solve(self, seconds, *, hint=None, initial_bound=None, portfolio=False):
        """Улучшать incumbent и уточнять нижнюю оценку в пределах CPU-бюджета."""
        problem = self.problem
        search_end = self.started + seconds - min(1.0, seconds * 0.05)
        lower = slot_bound(problem) if initial_bound is None else initial_bound
        if self.trace is not None and initial_bound is None:
            self.trace.bound(lower, "slots")

        if hint is None:
            greedy_end = min(search_end, process_time() + min(8, seconds * 0.25))
            plan = RoutePlan(*greedy(problem, greedy_end))
            if portfolio:
                order_key = lambda order: (-order.volume, -order.weight, order.due,
                    order.id)
                heavy = RoutePlan(*greedy(problem, greedy_end, order_key))
                plan = min((plan, heavy), key=lambda candidate: candidate.cost)
            self._record(plan, "greedy")
        else:
            plan = hint
            self._record(plan, "graph hint")

        searched = False
        # Не строим модель, если текущая нижняя оценка уже доказывает оптимум
        if lower < plan.cost and search_end - process_time() > 0.2:
            built = self._build(plan, lower, search_end)
            # Оставляем время на восстановление и проверку решения
            if self.trace is not None:
                reserve = min(2., self.trace.metrics["cp_build_cpu"] / 10)
                search_end = min(search_end, self.started + seconds - reserve)
            if built is not None and process_time() < search_end:
                model, arcs, roles = built
                status, solver = self._search(model, arcs, roles, search_end, portfolio)
                searched = True
                lower = max(lower, math.floor(solver.best_objective_bound))
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    plan = self._decode(solver, status, arcs, roles)
                    if status == cp_model.OPTIMAL:
                        lower = plan.cost

        if lower > plan.cost:
            raise ValueError(f"{problem.id}: inconsistent bounds {lower} > {plan.cost}")
        schedule = self._record(plan, "final")
        if self.trace is not None:
            self.trace.bound(lower, "final")
            self.trace.metrics["proof"] = (
                (
                    "optimal"
                    if self.trace.lb == self.trace.ub
                    else "CP-SAT + slots" if searched else "slots"
                )
            )
        return schedule, plan.cost, lower, process_time() - self.started

