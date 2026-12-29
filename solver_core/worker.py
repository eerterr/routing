"""Запуск одного решателя и его pricing."""
from __future__ import annotations

# ИМПОРТЫ

import ctypes
import json
import os
import random
import sys
from itertools import permutations, product
from pathlib import Path
from threading import Event, Thread
from time import process_time, sleep

from checker import load_instance, validate_solution


CPU_SAMPLE = "worker_cpu.json"
CPU_LIMIT_EXIT = 124


# ЦЕЛЕВАЯ ФУНКЦИЯ И РАБОТА С CHECKPOINT

def objective(result):
    """Пересчитать официальный objective по метрикам checker.py."""
    # Целевая функция умножена на 1000, чтобы все коэффициенты стали целыми
    m = result["metrics"]
    return (1_000_000_000 * m["dropped"] + 50_000_000 * m["critical_orders"]
            + 100_000 * m["critical_seconds"] + 5_000_000 * m["late_orders"]
            + 10_000 * m["late_seconds"] + 500 * m["span_seconds"] + m["distance_m"])


def atomic(path, value):
    """Записать checkpoint через временный файл, не оставляя частичный JSON."""
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    for attempt in range(7):
        try:
            os.replace(pending, path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 6:
                raise
            sleep(.01 * (attempt + 1))


# СОХРАНЕНИЕ ЛУЧШЕГО РЕШЕНИЯ И ГРАНИЦ

class Record:
    """Хранить лучшее допустимое решение, нижнюю оценку и историю поиска."""
    def __init__(self, instance, checkpoint):
        """Инициализировать объект и сохранить данные, необходимые для работы."""
        self.instance = instance
        self.checkpoint = checkpoint
        self.ub = None
        self.lb = 0
        self.schedule = None
        self.events = []
        self.info = {}
        self.metrics = dict(build_cpu=0., solver_cpu=0., cp_build_cpu=0.,
            cp_search_cpu=0.)

    def model(self, model):
        """Сохранить размер построенной модели для диагностики."""
        self.metrics.update(variables=len(model.proto.variables),
            constraints=len(model.proto.constraints))

    def bound(self, value, source):
        """Обновить нижнюю оценку, если новая оценка сильнее текущей."""
        if self.lb < value:
            self.publish(self.schedule, value, {"lb_source": source})

    def solution(self, schedule, source):
        """Проверить расписание и сохранить его, если objective улучшился."""
        result = validate_solution(self.instance, schedule)
        if not result["valid"]:
            raise ValueError(result["errors"])
        cost = objective(result)
        if self.ub is None or cost < self.ub:
            self.ub, self.schedule = cost, schedule
            self.events.append([process_time(), source, cost, self.lb])
            self.flush()
        return cost

    def publish(self, schedule, lb, info):
        """Опубликовать новую нижнюю оценку вместе с текущим incumbent."""
        if schedule is not self.schedule:
            self.solution(schedule, "master")
        if lb > self.ub:
            raise ValueError("LB exceeds validated UB")
        if lb > self.lb:
            self.lb = lb
            self.events.append([process_time(), "LB", self.ub, self.lb])
        self.info.update(info)
        self.flush()

    def flush(self):
        """Атомарно записать текущее решение, границы и историю поиска."""
        atomic(self.checkpoint, dict(schedule=self.schedule, upper=self.ub,
            lower=self.lb,
                                    events=self.events, info=self.info))


# ЗАПУСК ТОЧНЫХ МЕТОДОВ

# ЗАПУСК CP-SAT
def solve_cp(problem, record, deadline, *, portfolio=False):
    """Передать текущий incumbent в CP-SAT и сохранить улучшение или доказательство."""
    from .cp_sat import CpSatSolver
    from .problem import RoutePlan
    started = process_time()
    plan = RoutePlan.from_schedule(problem, record.schedule, record.ub)
    schedule, _, lower, _ = CpSatSolver(problem, started=started, trace=record).solve(
        max(0., deadline-started), hint=plan, initial_bound=record.lb,
            portfolio=portfolio)
    record.solution(schedule, "CP-SAT")
    record.publish(record.schedule, lower, {"cp_sat": record.metrics})


# ПРОВЕРКА ОБЛАСТИ ПРИМЕНИМОСТИ НАТИВНОГО PRICING

# ПРОВЕРКА ОГРАНИЧЕНИЙ НАТИВНОГО PRICING
def domain(instance):
    """Проверить ограничения формата, на которых основан сжатый pricing."""
    orders = list(instance.orders.values())
    dest = {o["delivery_node"] for o in orders}
    if (
        len(orders) > 63
        or len(dest) != len(orders)
        or dest & ({0} | {o["pickup_node"] for o in orders})
    ):
        return (
            "compressed oracle needs at most 63 orders and "
            "disjoint, unique destinations"
        )
    # Нативный pricing кодирует множество заказов битовой маской uint64
    for o in orders:
        if o["weight_g"] < 0 or o["volume"] < 0:
            return "negative load prevents the depot normalization"
        if (
            bool(o["pickup_node"]) != bool(o["consequent"])
            or (o["pickup_node"] and instance.is_oversize(o))
        ):
            return "pickup cannot be represented by a delivery block"
        if not o["pickup_node"] and o.get("pickup_tw_to") is not None:
            return "depot has closing time"
        if o.get("tw_to") is None:
            return "unbounded customer due time"
        for k in ("weight_g", "volume", "pickup_tw_from", "pickup_tw_to", "tw_to",
            "tw_from"):
            if o.get(k) is not None and (type(o[k]) is not int or abs(o[k]) > 10**7):
                return "integer field outside native range"
    for c in instance.couriers.values():
        for k in ("shift_end", "available_from", "capacity_weight_g",
            "capacity_volume"):
            if type(c[k]) is not int or not 0 <= c[k] <= 10**7:
                return "courier field outside native range"
    for matrix in instance.matrices.values():
        for table in (matrix["durations"], matrix["distances"]):
            if table[0][0] or any(
                type(v) is not int or not 0 <= v <= 10**7
                for row in table
                for v in row
            ):
                return "matrix outside native range"
    return None




# ПОЛНЫЙ ПЕРЕБОР МАЛЫХ ИНСТАНСОВ
def courier_plans(cid, ordinary, dedicated):
    """Перебрать порядок посещения заказов и разбиение действий на поездки."""
    actions = [kind + str(oid) for oid in ordinary for kind in ("P", "D")]
    # Совместка выполняется отдельной поездкой
    actions.extend(("split", oid) for oid in dedicated)
    for sequence in permutations(actions):
        positions = {a: i for i, a in enumerate(sequence)}
        if any(positions[f"D{o}"] < positions[f"P{o}"] for o in ordinary):
            continue
        gaps = [i for i in range(1, len(sequence))
                if isinstance(sequence[i-1], str) and isinstance(sequence[i], str)]
        for bits in range(1 << len(gaps)):
            breaks = {i for k, i in enumerate(gaps) if bits & (1 << k)}
            trips, current = [], []
            for i, token in enumerate(sequence):
                if current and (i in breaks or isinstance(token, tuple)):
                    trips.append(current)
                    current = []
                if isinstance(token, tuple):
                    trips.append([f"P{token[1]}", f"D{token[1]}"])
                else:
                    current.append(token)
            if current:
                trips.append(current)
            yield [dict(courier_id=cid, actions=t) for t in trips]


def schedules(instance):
    """Перебрать назначения заказов курьерам, включая варианты дропа."""
    ids = list(instance.couriers)
    orders = list(instance.orders)
    # Перебираем для каждого заказа доступный тип назначения и возможный дроп
    choices = [[None, *(permutations(ids, 2) if instance.is_oversize(instance.orders[o])
                        else ((cid,) for cid in ids))] for o in orders]
    # Для каждого заказа выбираем дроп, одного курьера или пару для oversize
    for assignment in product(*choices):
        ordinary = {cid: [] for cid in ids}
        dedicated = {cid: [] for cid in ids}
        pairs = []
        for o, selected in zip(orders, assignment):
            if selected is None:
                continue
            if len(selected) == 1:
                ordinary[selected[0]].append(o)
            else:
                pairs.append(dict(order_id=o, couriers=list(selected)))
                for cid in selected:
                    dedicated[cid].append(o)

        def combine(k, trips):
            """Объединить результаты независимых частей поиска."""
            if k == len(ids):
                yield dict(instance_id=instance.instance_id, trips=trips,
                    oversize=pairs)
                return
            cid = ids[k]
            for plan in courier_plans(cid, ordinary[cid], dedicated[cid]):
                yield from combine(k+1, trips + plan)

        yield from combine(0, [])


def generic(record, deadline):
    """Проверить все расписания и тем самым доказать оптимум малого инстанса."""
    for schedule in schedules(record.instance):
        if process_time() >= deadline:
            return
        result = validate_solution(record.instance, schedule)
        if result["valid"] and objective(result) < record.ub:
            record.solution(schedule, "enumeration")
    record.publish(record.schedule, record.ub,
        {"certificate": "exhaustive enumeration"})



# ЛОКАЛЬНЫЙ ПОИСК С УДАЛЕНИЕМ И ПОВТОРНОЙ ВСТАВКОЙ ЗАКАЗОВ

# УЛУЧШЕНИЕ НАЙДЕННОГО РАСПИСАНИЯ
def improve_schedule(
    instance_path: Path,
    initial_schedule: dict,
    seconds: float = 6.0,
    seed: int = 42,
    min_destroy: int = 2,
    max_destroy: int = 6,
    strategy: str = "random",
) -> tuple[dict, dict]:
    """Улучшить готовое расписание методом Large Neighborhood Search."""
    from .problem import Problem, RoutePlan, greedy

    instance = load_instance(instance_path)
    problem = Problem(instance_path)
    checked = validate_solution(instance, initial_schedule)
    if not checked["valid"]:
        raise ValueError(f"Initial schedule is invalid: {checked['errors']}")

    best_schedule = initial_schedule
    best_cost = objective(checked)
    best_plan = RoutePlan.from_schedule(problem, best_schedule, best_cost)
    rng = random.Random(seed)
    started = process_time()
    iterations = 0
    accepted = 0

    # На каждой итерации временно освобождаем часть заказов и вставляем их заново
    while process_time() - started < seconds:
        iterations += 1
        routes = {
            cid: [trip[:] for trip in trips]
            for cid, trips in best_plan.routes.items()
        }
        pairs = dict(best_plan.pairs)
        present = {oid for trips in routes.values() for trip in trips for oid in trip}
        if not present:
            break

        split_ids = [oid for oid in present if problem.orders[oid].split]
        ordinary_ids = [oid for oid in present if not problem.orders[oid].split]
        destroy_count = rng.randint(min_destroy, min(max_destroy, max(min_destroy,
            len(present))))
        destroyed = set()
        active_strategy = (rng.choice(("random", "shaw"))
                          if strategy == "mixed" else strategy)
        if active_strategy == "random":
            if split_ids and rng.random() < 0.35:
                destroyed.add(rng.choice(split_ids))
            remaining = [oid for oid in ordinary_ids if oid not in destroyed]
            rng.shuffle(remaining)
            destroyed.update(remaining[: max(0, destroy_count - len(destroyed))])
        elif active_strategy == "shaw":
            # Вместе удаляем заказы, близкие по времени и расстоянию
            courier_matrices = [c.shortest for c in problem.couriers.values()]
            def nodes(oid):
                """Вернуть узлы, которые ещё требуют обработки."""
                order = problem.orders[oid]
                return (order.pickup if order.pickup else 0, order.delivery)
            def relatedness(a, b):
                """Оценить близость двух заказов для совместного построения маршрута."""
                oa, ob = problem.orders[a], problem.orders[b]
                na, nb = nodes(a), nodes(b)
                spatial = min(matrix[x][y] for matrix in courier_matrices
                              for x in na for y in nb)
                temporal = abs(oa.due - ob.due) + 0.5 * abs(oa.ready - ob.ready)
                split_penalty = 900 if oa.split != ob.split else 0
                return spatial + 0.35 * temporal + split_penalty
            seed_oid = rng.choice(sorted(present))
            destroyed.add(seed_oid)
            while len(destroyed) < destroy_count:
                candidates = [oid for oid in present if oid not in destroyed]
                if not candidates:
                    break
                anchor = rng.choice(tuple(destroyed))
                candidates.sort(key=lambda oid: relatedness(anchor, oid))
                rank = min(len(candidates) - 1,
                    int((rng.random() ** 3) * len(candidates)))
                destroyed.add(candidates[rank])
        else:
            raise ValueError("strategy must be 'random', 'shaw', or 'mixed'")

        # Удаляем выбранные заказы из маршрутов и очищаем пары совместки
        for cid in routes:
            routes[cid] = [
                [oid for oid in trip if oid not in destroyed]
                for trip in routes[cid]
            ]
            routes[cid] = [trip for trip in routes[cid] if trip]
        for oid in destroyed:
            pairs.pop(oid, None)

        # Немного меняем порядок восстановления заказов
        jitter = {order.id: rng.randrange(0, 3600) for order in problem.orders.values()}
        order_key = lambda order: (order.due + jitter[order.id], order.ready, order.id)
        remaining_cpu = max(0.0, seconds - (process_time() - started))
        deadline = process_time() + remaining_cpu
        candidate_routes, candidate_pairs, _ = greedy(
            problem, deadline, order_key=order_key, routes=routes, pairs=pairs
        )
        candidate = problem.serialize(candidate_routes, candidate_pairs)
        result = validate_solution(instance, candidate)
        if not result["valid"]:
            raise ValueError(f"LNS produced an invalid schedule: {result['errors']}")
        cost = objective(result)

        if cost < best_cost:
            best_cost = cost
            best_schedule = candidate
            best_plan = RoutePlan.from_schedule(problem, candidate, cost)
            accepted += 1

    final_check = validate_solution(instance, best_schedule)
    if not final_check["valid"] or objective(final_check) != best_cost:
        raise ValueError("Final LNS schedule failed the official checker")

    return best_schedule, {
        "initial_ub": objective(checked) / 1000,
        "new_ub": best_cost / 1000,
        "improvement_pct": 100 * (objective(checked) - best_cost)
        / max(1, objective(checked)),
        "iterations": iterations,
        "accepted": accepted,
        "cpu_seconds": process_time() - started,
        "valid": True,
        "strategy": strategy,
    }


# РЕШЕНИЕ ОДНОГО ИНСТАНСА

# ТОЧКА ВХОДА WORKER
def run(path, case, deadline, method):
    """Выбрать подходящий метод, обновлять checkpoint и сохранить границы."""
    instance = load_instance(path)
    rec = Record(instance, case / "checkpoint.json")
    rec.solution(dict(instance_id=instance.instance_id, trips=[], oversize=[]),
        "drop all")
    reason = domain(instance)
    # Если инстанс не подходит для нативного oracle, используем полный перебор
    if reason:
        rec.info.update(method="enumeration", reason=reason,
            certificate="nonnegative costs")
        generic(rec, deadline)
        rec.flush()
        return
    from .problem import Problem, greedy, slot_bound
    started = process_time()
    problem = Problem(path)
    lb = slot_bound(problem)
    rec.publish(rec.schedule, lb, dict(prep_cpu=process_time()-started,
        certificate="slots"))
    routes, pairs, _ = greedy(problem, min(deadline, process_time() + .4))
    rec.solution(problem.serialize(routes, pairs), "greedy")
    order_count = len(problem.orders)
    if (
        16 <= order_count <= 38
        and deadline - process_time() > 90
        and 100 * rec.lb < 98 * rec.ub
    ):
        schedule, _ = improve_schedule(path, rec.schedule, 8, strategy="mixed")
        rec.solution(schedule, "local search")
    if rec.lb == rec.ub or process_time() >= deadline:
        return
    # Нативная библиотека собирается главным solver.py в папке native
    library = (
        Path(__file__).resolve().parents[1]
        / "native"
        / ("pricing.dll" if os.name == "nt" else "pricing.so")
    )
    # Без C++-библиотеки переключаемся на CP-SAT, не теряя greedy incumbent
    if method in ("cp_sat", "cp_sat_portfolio") or not library.exists():
        rec.info.update(method="CP-SAT",
            reason=(
                "selected"
                if method.startswith("cp_sat")
                else "native library unavailable"
            ))
        rec.info["certificate"] = "slots / CP-SAT"
        solve_cp(problem, rec, deadline, portfolio=method == "cp_sat_portfolio")
        return
    from .branch_price import BranchPrice
    oracle = ctypes.CDLL(str(library)).price_shift
    oracle.argtypes = [ctypes.c_char_p]
    oracle.restype = ctypes.c_char_p
    proof = dict(certified_lb_scaled=lb, cut_prices=[],
                 integer_pool=dict(ub=rec.ub / 1000, solution=rec.schedule))
    begin = process_time()
    seed_trials = (
        0 if order_count > 50
        else 8 if order_count > 35
        else 16 if order_count > 25
        else 40
    )
    tree = BranchPrice(problem, oracle, proof, begin, deadline-begin,
        case / "nodes.jsonl",
                       trace=rec, publish=rec.publish, pricing_workers=1,
                           seed_trials=seed_trials,
                       cut_limit=9, verbose=False, balance_pricing=False,
                       refine_precision=True, recombine_pool=True,
                       hard_assignments=True, root_cut_rounds=2,
                       early_branch_after=5, stagnation_rounds=2, early_cut_after=3)
    if tree.master.seed_solution is not None:
        rec.solution(tree.master.seed_solution, "greedy seeds")
    rec.info.update(build_cpu=process_time()-begin, certificate="full pricing / slots")
    result = tree.run()
    rec.info.update(statuses=result["nodes_by_status"],
        open_nodes=result["unresolved_nodes"])
    rec.flush()
    if (
        method == "branch_price_then_cp"
        and rec.lb < rec.ub
        and deadline - process_time() > .5
    ):
        rec.info.update(certificate="full pricing / slots / CP-SAT",
            cp_handoff_cpu=process_time())
        solve_cp(problem, rec, deadline)


def run_worker(path, case, deadline, method, hard_deadline):
    if os.name != "nt":
        run(path, case, deadline, method)
        return

    # Windows может занижать CPU при чтении счётчика из родительского процесса.
    # У рабочего процесса есть собственный контроль и замер на выходе.
    finished = Event()
    sample = case / CPU_SAMPLE

    def watch_cpu():
        while not finished.wait(.025):
            elapsed = process_time()
            if elapsed >= hard_deadline:
                atomic(sample, elapsed)
                os._exit(CPU_LIMIT_EXIT)

    watchdog = Thread(target=watch_cpu, daemon=True)
    watchdog.start()
    try:
        run(path, case, deadline, method)
    finally:
        finished.set()
        watchdog.join()
        atomic(sample, process_time())


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4],
        float(sys.argv[5]))

