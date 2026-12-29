// ПОИСК МАРШРУТОВ С ТОЧНЫМ РАСЧЁТОМ СТОИМОСТИ

// ПОДКЛЮЧЕНИЕ БИБЛИОТЕК

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

using Cost = __int128_t;
using Mask = std::uint64_t;
using Clock = std::chrono::steady_clock;

static bool read_cost(std::istream& input, Cost& value) {
    std::string token;
    if (!(input >> token) || token.empty()) return false;
    bool negative = token[0] == '-';
    std::size_t pos = (token[0] == '-' || token[0] == '+') ? 1 : 0;
    if (pos == token.size()) return false;
    unsigned __int128 parsed = 0;
    for (; pos < token.size(); ++pos) {
        if (token[pos] < '0' || token[pos] > '9') return false;
        parsed = parsed * 10 + static_cast<unsigned>(token[pos] - '0');
    }
    value = negative ? -static_cast<Cost>(parsed) : static_cast<Cost>(parsed);
    return true;
}

static std::string cost_string(Cost value) {
    if (value == 0) return "0";
    bool negative = value < 0;
    unsigned __int128 magnitude = negative ? static_cast<unsigned __int128>(-value)
                                           : static_cast<unsigned __int128>(value);
    std::string result;
    while (magnitude) {
        result.push_back(static_cast<char>('0' + magnitude % 10));
        magnitude /= 10;
    }
    if (negative) result.push_back('-');
    std::reverse(result.begin(), result.end());
    return result;
}

// ДАННЫЕ ЗАКАЗА, МЕТКИ ПОИСКА И ОГРАНИЧЕНИЯ

struct Order {
    int ready, opens, due, weight, volume, roles, pickup, closes;
    int latest;
    Cost price[2], penalty_weight[2];
    std::vector<std::pair<Cost, Cost>> penalty_rewards[2];
    int inbound_time;
    Cost inbound_cost;
    int removal_penalty;
};

struct Label {
    Mask served;
    int node, time, weight, volume, departure;
    Cost cost;
    int parent, role;
    int weight_limit, volume_limit;
    bool must_pick;
    bool active = true;
    bool expanded = false;
};

struct Reward {
    Cost value;
    int time;
    int arrival;
    int order;
};

struct Cut {
    Mask mask;
    Cost price;
};

// ДИНАМИЧЕСКОЕ ПРОГРАММИРОВАНИЕ ПО МЕТКАМ

class Pricing {
    std::istream& input;
    std::ostream& output;
    int n, matrix_size, start, end, cap_weight, cap_volume, label_limit, timeout_ms;
    Cost scale, best, target;
    bool use_route_cost = true;
    bool time_sensitive = false;
    bool metric_time = false;
    Mask required = 0;
    std::vector<Order> orders;
    std::vector<Cut> cuts;
    std::vector<std::vector<int>> duration, distance, shortest;
    std::vector<Label> labels;
    std::vector<std::unordered_map<Mask, std::vector<int>>> fronts;
    using Entry = std::pair<Cost, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    std::vector<int> candidates;
    int best_index = -1, min_return, latest_ready = 0;
    int min_delivery_gap = 0;
    Cost min_return_cost;
    std::uint64_t expanded = 0;

    // Стоимость перемещения складывается из времени смены и расстояния
    Cost travel_cost(int from, int to) const {
        return use_route_cost ? (500LL * duration[from][to] + distance[from][to]) * scale : 0;
    }

    Cost span_cost(int time) const {
        return use_route_cost ? 500LL * (time - start) * scale : 0;
    }

    Cost distance_cost(int from, int to) const {
        return use_route_cost ? distance[from][to] * scale : 0;
    }

    // Штраф совпадает с формулой официального checker.py
    static Cost lateness(const Order& order, int arrival) {
        const Cost late = std::max(0, arrival - order.due);
        return (late > 0) * 5000000LL + 10000LL * late +
               (late > 600) * 50000000LL + 100000LL * std::max<Cost>(0, late - 600);
    }

    Cost priced_lateness(const Order& order, int arrival) const {
        return use_route_cost ? lateness(order, arrival) : 0;
    }

    // Проверяем вместимость без пересоздания состояния метки
    static bool fits(const Label& label, int weight, int volume) {
        return weight <= label.weight_limit && volume <= label.volume_limit;
    }

    static Cost role_reward(const Order& order, int role, Cost penalty, bool optimistic) {
        Cost reward = order.price[role];
        for (const auto& term : order.penalty_rewards[role]) {
            if (penalty <= term.first && (!optimistic || term.second > 0)) reward += term.second;
        }
        return reward;
    }

    // Дополнительная цена возникает, когда маршрут нарушает активное cut-ограничение
    Cost cut_increment(Mask served, Mask added) const {
        Cost cost = 0;
        for (const auto& cut : cuts) {
            if (!(cut.mask & added)) continue;
            Mask members = served & cut.mask;
            int parity = 0;
            while (members) {
                parity ^= 1;
                members &= members - 1;
            }
            if (parity) cost += cut.price;
        }
        return cost;
    }

    Cost available_reward(const Order& order, int arrival) const {
        const Cost penalty = priced_lateness(order, arrival);
        if (order.roles == 0) return order.price[0] - penalty * scale - order.inbound_cost;
        Cost reward = std::numeric_limits<Cost>::min();
        for (int role = 0; role < 2; ++role) {
            if (order.roles & (1 << role)) {
                reward = std::max(reward, role_reward(order, role, lateness(order, arrival), true) -
                                  order.penalty_weight[role] * penalty - order.inbound_cost);
            }
        }
        return reward;
    }

    Cost bound(const Label& label) const {
        // Для обычной поездки учитываем возврат на склад
        Cost lower = label.cost + span_cost(label.time);
        int remaining = end - label.time;
        if (label.node != 0) {
            lower += min_return_cost;
            remaining -= min_return;
        }
        Reward rewards[63];
        int count = 0;
        for (int i = 0; i < n; ++i) {
            const Mask bit = Mask{1} << i;
            if (label.served & bit) continue;
            const bool mandatory = required & bit;
            const auto& order = orders[i];
            const int node = i + 1;
            int arrival;
            if (order.pickup) {
                const int pickup_time = label.time + shortest[label.node][order.pickup];
                if (pickup_time > order.closes) {
                    if (mandatory) return best;
                    continue;
                }
                arrival = std::max(pickup_time, order.ready) + duration[order.pickup][node];
            } else {
                const int outbound = order.roles == 0 ? shortest[0][node] : duration[0][node];
                arrival = std::max(label.time + shortest[label.node][0], order.ready) + outbound;
                if (order.roles == 0 && label.node != 0 && order.ready <= label.departure &&
                    fits(label, label.weight + order.weight, label.volume + order.volume)) {
                    arrival = std::min(arrival, label.time + shortest[label.node][node]);
                }
            }
            const int back = order.roles == 0 ? shortest[node][0] : duration[node][0];
            if (arrival > order.latest || std::max(arrival, order.opens) + back > end) {
                if (mandatory) return best;
                continue;
            }
            const Cost reward = available_reward(order, arrival);
            if (mandatory) {
                lower -= reward;
                remaining -= order.inbound_time;
                if (remaining < 0) return best;
            } else if (reward > 0) {
                if (order.inbound_time == 0) lower -= reward;
                else rewards[count++] = {reward, order.inbound_time, arrival, i};
            }
        }
        std::sort(rewards, rewards + count, [](const Reward& a, const Reward& b) {
            return (__int128)a.value * b.time > (__int128)b.value * a.time;
        });
        const Cost base = lower;
        const int room = remaining;
        Cost marginal = 0;
        int divisor = 1;
        for (int k = 0; k < count && remaining >= 0; ++k) {
            const auto& reward = rewards[k];
            if (remaining >= reward.time) {
                lower -= reward.value;
                remaining -= reward.time;
            } else {
                lower -= static_cast<Cost>(((__int128)reward.value * remaining + reward.time - 1) / reward.time);
                marginal = reward.value;
                divisor = reward.time;
                break;
            }
        }
        if (n >= 18 && use_route_cost && lower < best && count >= 6 && min_delivery_gap > 0) {
            // Оцениваем оставшиеся доставки по времени и их ценам
            const int early_slots = std::min(6, count / 3);
            const int cutoff = label.time + early_slots * min_delivery_gap;
            Cost total = marginal * room;
            Cost deltas[63];
            int delta_count = 0;
            for (int k = 0; k < count; ++k) {
                const auto& reward = rewards[k];
                const Cost time_price = marginal * reward.time;
                const Cost early = std::max<Cost>(0, reward.value * divisor - time_price);
                if (!early || reward.arrival >= cutoff) {
                    total += early;
                    continue;
                }
                const Cost late = std::max<Cost>(0, available_reward(orders[reward.order], cutoff) * divisor - time_price);
                total += late;
                if (early > late) deltas[delta_count++] = early - late;
            }
            if (delta_count > early_slots) {
                std::nth_element(deltas, deltas + early_slots, deltas + delta_count, std::greater<Cost>{});
            }
            for (int k = 0; k < std::min(early_slots, delta_count); ++k) total += deltas[k];
            lower = std::max(lower, base - (total + divisor - 1) / divisor);
        }
        return lower;
    }

    bool dominates(const Label& a, const Label& b) const {
        return (time_sensitive ? a.time == b.time : a.time <= b.time) && a.cost <= b.cost &&
               a.must_pick == b.must_pick && (a.must_pick ? a.departure == b.departure : a.departure >= b.departure) &&
               a.weight <= b.weight && a.volume <= b.volume &&
               a.weight_limit - a.weight >= b.weight_limit - b.weight &&
               a.volume_limit - a.volume >= b.volume_limit - b.volume;
    }

    void push(const Label& label) {
        const Cost value = label.cost + span_cost(label.time);
        const bool valid_end = label.node == 0 && (label.served & required) == required;
        const bool improved = valid_end && value < best;
        if (improved) best = value;
        const Cost lower = bound(label);
        const bool save = improved || (valid_end && value < target && candidates.size() < 20);
        if (lower >= best) {
            if (save) {
                const int index = static_cast<int>(labels.size());
                labels.push_back(label);
                candidates.push_back(index);
                if (improved) best_index = index;
            }
            return;
        }

        auto& peers = fronts[label.node][label.served];
        for (int index : peers) {
            if (dominates(labels[index], label)) return;
        }
        peers.erase(std::remove_if(peers.begin(), peers.end(), [&](int index) {
            if (!dominates(label, labels[index])) return false;
            labels[index].active = false;
            return true;
        }), peers.end());
        const int index = static_cast<int>(labels.size());
        labels.push_back(label);
        peers.push_back(index);
        queue.emplace(lower, index);
        if (save) candidates.push_back(index);
        if (improved) best_index = index;
    }

    void visit(const Label& label, int parent, int i, int departure) {
        const auto& order = orders[i];
        const int node = i + 1;
        int time = label.node == 0 ? departure : label.time;
        int from = label.node, weight = label.weight, volume = label.volume;
        int weight_limit = label.weight_limit, volume_limit = label.volume_limit;
        bool must_pick = label.node == 0 ? departure > label.time : label.must_pick;
        Cost cost = label.cost;
        if (order.pickup) {
            time += duration[from][order.pickup];
            if (time > order.closes) return;
            time = std::max(time, order.ready);
            cost += distance_cost(from, order.pickup);
            from = order.pickup;
            weight_limit = std::min(weight_limit, weight + cap_weight - order.weight);
            volume_limit = std::min(volume_limit, volume + cap_volume - order.volume);
        } else {
            weight += order.weight;
            volume += order.volume;
            if (!fits(label, weight, volume)) return;
            if (order.ready == departure) must_pick = false;
        }
        const int arrival = time + duration[from][node];
        time = std::max(arrival, order.opens);
        if (arrival > order.latest || time + shortest[node][0] > end) return;
        const Cost lateness = priced_lateness(order, arrival) * scale;
        // Более поздний выезд не меняет набор доступных заказов
        const int pickup_limit = std::min(departure, latest_ready);
        const Mask added = Mask{1} << i;
        // Учитываем возможное увеличение расстояния после удаления доставки
        const Cost removal = use_route_cost ? order.removal_penalty * scale : 0;
        if (metric_time && !time_sensitive && !order.pickup && !(required & added)
            && lateness > order.price[0] + removal) {
            return;
        }
        push({label.served | added, node, time, weight, volume, pickup_limit,
              cost + distance_cost(from, node) +
                  lateness - order.price[0] + cut_increment(label.served, added),
              parent, -1, weight_limit, volume_limit, must_pick});
    }

    void expand(int parent) {
        // Копируем метку перед добавлением новых состояний
        const Label label = labels[parent];
        labels[parent].expanded = true;
        if (label.node != 0 && !label.must_pick && label.time + duration[label.node][0] <= end) {
            push({label.served, 0, label.time + duration[label.node][0], 0, 0, 0,
                  label.cost + distance_cost(label.node, 0), parent, -1, cap_weight, cap_volume, false});
        }
        std::vector<int> departures;
        if (label.node == 0) {
            departures.push_back(label.time);
            for (int i = 0; i < n; ++i) {
                if (!(label.served & (Mask{1} << i)) && orders[i].roles == 0 && !orders[i].pickup &&
                    orders[i].ready > label.time) {
                    departures.push_back(orders[i].ready);
                }
            }
            std::sort(departures.begin(), departures.end());
            departures.erase(std::unique(departures.begin(), departures.end()), departures.end());
        }
        for (int i = 0; i < n; ++i) {
            if (label.served & (Mask{1} << i)) continue;
            const auto& order = orders[i];
            const int node = i + 1;
            if (order.roles != 0) {
                if (label.node != 0) continue;
                const int arrival = std::max(label.time, order.ready) + duration[0][node];
                const int time = std::max(arrival, order.opens) + duration[node][0];
                if (arrival > order.latest || time > end) continue;
                const Cost cost = label.cost + distance_cost(0, node) + distance_cost(node, 0);
                for (int role = 0; role < 2; ++role) {
                    if (order.roles & (1 << role)) {
                        push({label.served | (Mask{1} << i), 0, time, 0, 0, 0,
                              cost + order.penalty_weight[role] * priced_lateness(order, arrival) -
                                  role_reward(order, role, lateness(order, arrival), false),
                              parent, role, cap_weight, cap_volume, false});
                    }
                }
            } else if (order.pickup || fits(label, label.weight + order.weight, label.volume + order.volume)) {
                if (label.node != 0) {
                    if (order.pickup || order.ready <= label.departure) visit(label, parent, i, label.departure);
                } else {
                    for (int departure : departures) {
                        if (order.pickup || departure >= order.ready) visit(label, parent, i, departure);
                    }
                }
            }
        }
    }

    void dive(const Clock::time_point deadline) {
        // Сначала ищем короткий допустимый маршрут для верхней оценки
        int next = 0;
        for (int step = 0; next >= 0 && step < 2 * n && Clock::now() < deadline; ++step) {
            if (!labels[next].active || labels[next].expanded ||
                labels.size() >= static_cast<std::size_t>(label_limit)) break;
            const auto first = labels.size();
            ++expanded;
            expand(next);
            next = -1;
            Cost score = std::numeric_limits<Cost>::max();
            for (auto index = first; index < labels.size(); ++index) {
                const auto& label = labels[index];
                if (!label.active) continue;
                const int finish = label.time + duration[label.node][0];
                const Cost estimate = label.cost + span_cost(finish) + distance_cost(label.node, 0);
                if (estimate < score || (estimate == score && label.node > 0)) {
                    next = static_cast<int>(index);
                    score = estimate;
                }
            }
        }
    }

    void print_path(int index) const {
        std::vector<std::pair<int, int>> steps;
        for (int current = index; labels[current].parent >= 0; current = labels[current].parent) {
            const auto& label = labels[current];
            if (label.role >= 0) {
                const Mask added = label.served ^ labels[label.parent].served;
                int order = 0;
                while ((Mask{1} << order) != added) ++order;
                steps.emplace_back(order + 1, label.role);
            } else {
                steps.emplace_back(label.node, -1);
            }
        }
        std::reverse(steps.begin(), steps.end());
        output << steps.size();
        for (const auto& step : steps) output << ' ' << step.first << ' ' << step.second;
        output << '\n';
    }

public:
    Pricing(std::istream& in, std::ostream& out) : input(in), output(out) {}
    int run() {
        if (!(input >> n >> start >> end >> cap_weight >> cap_volume)
            || !read_cost(input, scale) || !read_cost(input, best) || !read_cost(input, target)
            || !(input >> timeout_ms >> label_limit >> matrix_size)
            || n < 1 || n > 63 || scale < 1 || label_limit < 1 || matrix_size <= n) return 2;
        duration.assign(matrix_size, std::vector<int>(matrix_size));
        distance = duration;
        shortest = duration;
        fronts.resize(n + 1);
        for (auto& row : duration) for (int& value : row) input >> value;
        for (auto& row : distance) for (int& value : row) input >> value;
        for (auto& row : shortest) for (int& value : row) input >> value;
        metric_time = duration == shortest;
        if (n > 1) {
            min_delivery_gap = std::numeric_limits<int>::max();
            for (int from = 1; from <= n; ++from) {
                for (int to = 1; to <= n; ++to) {
                    if (from != to) min_delivery_gap = std::min(min_delivery_gap, shortest[from][to]);
                }
            }
        }
        orders.resize(n);
        min_return = std::numeric_limits<int>::max();
        min_return_cost = std::numeric_limits<Cost>::max();
        for (int i = 0; i < n; ++i) {
            auto& order = orders[i];
            if (!(input >> order.ready >> order.opens >> order.due >> order.weight >> order.volume >> order.roles)
                || !read_cost(input, order.price[0]) || !read_cost(input, order.price[1])
                || !read_cost(input, order.penalty_weight[0]) || !read_cost(input, order.penalty_weight[1])
                || !(input >> order.pickup >> order.closes >> order.latest)) return 3;
            for (auto& terms : order.penalty_rewards) {
                int count;
                if (!(input >> count) || count < 0) return 3;
                for (int j = 0; j < count; ++j) {
                    Cost penalty, price;
                    if (!read_cost(input, penalty) || !read_cost(input, price)) return 3;
                    terms.emplace_back(penalty, price);
                    if (price < 0) time_sensitive = true;
                }
            }
            if (order.roles == 0 && !order.pickup) latest_ready = std::max(latest_ready, order.ready);
            const int node = i + 1;
            order.removal_penalty = 0;
            if (metric_time && !order.pickup && order.roles == 0) {
                for (int from = 0; from < matrix_size; ++from) {
                    for (int to = 0; to < matrix_size; ++to) {
                        if (from != node && to != node) {
                            order.removal_penalty = std::max(order.removal_penalty,
                                distance[from][to] - distance[from][node] - distance[node][to]);
                        }
                    }
                }
            }
            min_return = std::min(min_return, duration[node][0]);
            min_return_cost = std::min(min_return_cost, travel_cost(node, 0));
            order.inbound_time = 0;
            order.inbound_cost = 0;
            if (order.roles != 0) {
                order.inbound_time = duration[0][node] + duration[node][0];
                order.inbound_cost = travel_cost(0, node) + travel_cost(node, 0);
            } else if (order.pickup) {
                order.inbound_time = duration[order.pickup][node];
                order.inbound_cost = travel_cost(order.pickup, node);
            } else {
                order.inbound_time = std::numeric_limits<int>::max();
                order.inbound_cost = std::numeric_limits<Cost>::max();
                for (int from = 0; from < matrix_size; ++from) {
                    if (from != node) {
                        order.inbound_time = std::min(order.inbound_time, duration[from][node]);
                        order.inbound_cost = std::min(order.inbound_cost, travel_cost(from, node));
                    }
                }
            }
        }
        int cut_count;
        if (!(input >> cut_count) || cut_count < 0) return 4;
        cuts.resize(cut_count);
        for (auto& cut : cuts) {
            if (!(input >> cut.mask) || !read_cost(input, cut.price) || cut.price < 0) return 4;
        }
        int cost_flag = 1;
        if (input >> cost_flag) use_route_cost = cost_flag != 0;
        input >> required;
        if (!use_route_cost) {
            min_return_cost = 0;
            for (auto& order : orders) order.inbound_cost = 0;
        }

        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        push({0, 0, start, 0, 0, 0, 0, -1, -1, cap_weight, cap_volume, false});
        if (n >= 15 && !queue.empty()) dive(deadline);
        while (!queue.empty() && queue.top().first < best) {
            if (labels.size() >= static_cast<std::size_t>(label_limit) || Clock::now() >= deadline) break;
            const int index = queue.top().second;
            queue.pop();
            if (!labels[index].active || labels[index].expanded) continue;
            ++expanded;
            expand(index);
        }
        while (!queue.empty() && (!labels[queue.top().second].active || labels[queue.top().second].expanded)) queue.pop();
        const Cost lower = queue.empty() ? best : std::min(best, queue.top().first);
        if (best_index >= 0 && std::find(candidates.begin(), candidates.end(), best_index) == candidates.end()) {
            candidates.push_back(best_index);
        }
        output << cost_string(best) << ' ' << cost_string(lower) << ' ' << expanded << ' ' << labels.size() << ' '
                  << candidates.size() << '\n';
        for (int index : candidates) print_path(index);
        return 0;
    }
};

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT const char* price_shift(const char* payload) noexcept {
    static thread_local std::string result;
    try {
        std::istringstream input(payload);
        std::ostringstream output;
        if (Pricing(input, output).run() != 0) return nullptr;
        result = output.str();
        return result.c_str();
    } catch (...) {
        return nullptr;
    }
}
