// Self-checks for the tracking core. Build + run: see build.ps1.
#include <cstdio>
#include <random>

#include "tracker.hpp"

using namespace trk;
static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

static Sensor radar() {
    Sensor s; s.id = 1; s.pos = Vec3(0, 0, 0); s.sr = 50; s.saz = 0.002; s.sel = 0.004; s.max_range = 250e3;
    return s;
}

static Vec3 noisy(const Vec3& p, const Sensor& s, std::mt19937& g) {
    std::normal_distribution<double> n(0, 1);
    Vec6 x; x << p(0), 0, p(1), 0, p(2), 0;
    Vec3 z = measure(x, s);
    return z + Vec3(s.sr * n(g), s.saz * n(g), s.sel * n(g));
}

static void test_hungarian() {
    std::vector<std::vector<double>> c = {{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
    auto a = hungarian(c);
    CHECK(a[0] == 1 && a[1] == 0 && a[2] == 2, "got %d %d %d", a[0], a[1], a[2]);
    std::vector<std::vector<double>> r = {{9, 1, 9, 9}, {1, 9, 9, 9}};  // rectangular
    auto b = hungarian(r);
    CHECK(b[0] == 1 && b[1] == 0, "rect got %d %d", b[0], b[1]);
}

// Straight flight: filtered error must beat raw measurement error by a wide margin.
static void test_straight_accuracy() {
    std::mt19937 g(1);
    Sensor s = radar();
    Tracker tk; tk.add_sensor(s);
    Vec3 p(60e3, 40e3, 9e3), v(-200, 50, 0);
    double se_trk = 0, se_raw = 0; int n = 0;
    for (int k = 0; k < 120; ++k) {
        double t = 4.0 * k;
        Vec3 truth = p + v * t;
        Vec3 z = noisy(truth, s, g);
        tk.process_scan(1, t, {z});
        if (k >= 20 && tk.tracks().size() == 1) {
            Vec6 x = tk.tracks()[0].f.state();
            se_trk += (Vec3(x(0), x(2), x(4)) - truth).squaredNorm();
            se_raw += (to_cartesian(z, s) - truth).squaredNorm();
            ++n;
        }
    }
    CHECK(tk.tracks().size() == 1, "expected 1 track, got %zu", tk.tracks().size());
    CHECK(n > 90, "track not held, n=%d", n);
    double rmse_trk = std::sqrt(se_trk / n), rmse_raw = std::sqrt(se_raw / n);
    std::printf("  straight: raw RMSE %.0f m -> tracked %.0f m\n", rmse_raw, rmse_trk);
    CHECK(rmse_trk < 0.6 * rmse_raw, "tracker %.0f not better than raw %.0f", rmse_trk, rmse_raw);
}

// Coordinated left turn: IMM must shift probability onto the left-turn model.
static void test_turn_detection() {
    std::mt19937 g(2);
    Sensor s = radar();
    Tracker tk; tk.add_sensor(s);
    Vec3 p(50e3, 0, 8e3);
    double hdg = PI / 2, spd = 180, w = 0.05, dt = 1.0, t = 0;
    double max_left = 0;
    for (int k = 0; k < 160; ++k) {
        double omega = (k >= 60 && k < 110) ? w : 0.0;  // turn for 50 s
        for (int sub = 0; sub < 2; ++sub) {               // 2 s scans, 1 s integration
            hdg += omega * dt;
            p += Vec3(spd * std::cos(hdg), spd * std::sin(hdg), 0) * dt;
            t += dt;
        }
        tk.process_scan(1, t, {noisy(p, s, g)});
        if (k >= 75 && k < 110 && !tk.tracks().empty())
            max_left = std::max(max_left, tk.tracks()[0].f.mode_probs()(1));
    }
    std::printf("  turn: peak left-turn model probability %.2f\n", max_left);
    CHECK(max_left > 0.6, "IMM did not detect the turn (%.2f)", max_left);
    CHECK(tk.tracks().size() == 1, "turn broke the track (%zu tracks)", tk.tracks().size());
}

// Pure clutter must not produce confirmed tracks; one real target must survive it.
static void test_clutter() {
    std::mt19937 g(3);
    std::uniform_real_distribution<double> ur(20e3, 200e3), ua(-PI, PI), ue(0.01, 0.1);
    Sensor s = radar();
    Tracker tk; tk.add_sensor(s);
    Vec3 p(80e3, -30e3, 10e3), v(150, 150, 0);
    int false_confirmed_max = 0;
    for (int k = 0; k < 100; ++k) {
        double t = 4.0 * k;
        std::vector<Vec3> dets = {noisy(p + v * t, s, g)};
        for (int c = 0; c < 5; ++c) dets.push_back(Vec3(ur(g), ua(g), ue(g)));
        tk.process_scan(1, t, dets);
        int conf = 0;
        for (auto& tr : tk.tracks()) conf += tr.status == Status::Confirmed;
        if (k > 10) false_confirmed_max = std::max(false_confirmed_max, conf - 1);
    }
    std::printf("  clutter: max false confirmed tracks at once = %d\n", false_confirmed_max);
    CHECK(false_confirmed_max == 0, "clutter produced %d confirmed tracks", false_confirmed_max);
}

int main() {
    test_hungarian();
    test_straight_accuracy();
    test_turn_detection();
    test_clutter();
    std::printf(failures ? "%d FAILURE(S)\n" : "ALL CORE TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
