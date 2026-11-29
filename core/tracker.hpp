#pragma once
// Multi-target, multi-sensor tracker: per-scan Global Nearest Neighbour
// association (Hungarian), IMM-EKF state estimation, M-of-N track management.
#include <algorithm>
#include <map>
#include <vector>

#include "assign.hpp"
#include "imm.hpp"

namespace trk {

enum class Status { Tentative = 0, Confirmed = 1 };

struct Track {
    int id;
    IMM f;
    Status status = Status::Tentative;
    int hits = 1, misses = 0;
};

struct Config {
    double gate = 16.27;         // chi-square, 3 dof, 99.9%
    int confirm_hits = 3;        // hits needed to confirm a tentative track
    int max_misses_tent = 2;     // consecutive in-coverage misses before deletion
    int max_misses_conf = 6;
    double max_pos_sigma = 5e3;  // delete tracks whose position is this uncertain (m)
    double init_vel_sigma_h = 250, init_vel_sigma_v = 30;  // m/s, unknown velocity at birth
};

class Tracker {
public:
    explicit Tracker(Config c = {}) : cfg_(c) {}

    void add_sensor(const Sensor& s) { sensors_[s.id] = s; }
    const std::vector<Track>& tracks() const { return tracks_; }

    // One radar scan: all detections (range, az, el) from `sensor_id` at time t.
    void process_scan(int sensor_id, double t, const std::vector<Vec3>& dets) {
        const Sensor& s = sensors_.at(sensor_id);
        for (auto& tr : tracks_) tr.f.predict(t);

        // Only tracks the radar can see take part (and can be penalised for a miss).
        std::vector<int> vis;
        for (int i = 0; i < (int)tracks_.size(); ++i) {
            Vec6 x = tracks_[i].f.predicted_state();
            if (measure(x, s)(0) < s.max_range) vis.push_back(i);
        }

        // Cost matrix: [tracks x (detections + one "missed" column per track)].
        const int n = (int)vis.size(), m = (int)dets.size();
        const double BIG = 1e12;
        std::vector<std::vector<double>> cost(n, std::vector<double>(m + n, BIG));
        for (int r = 0; r < n; ++r) {
            const IMM& f = tracks_[vis[r]].f;
            double logdet = 0;
            for (int c = 0; c < m; ++c) {
                auto [d2, ld] = f.gate(dets[c], s);
                logdet = ld;
                if (d2 < cfg_.gate) cost[r][c] = d2 + ld;
            }
            if (m == 0) logdet = f.gate(measure(f.predicted_state(), s), s).second;
            cost[r][m + r] = cfg_.gate + logdet;
        }
        std::vector<int> assign = hungarian(cost);

        std::vector<char> det_used(m, false), updated(tracks_.size(), false);
        for (int r = 0; r < n; ++r) {
            Track& tr = tracks_[vis[r]];
            int c = assign[r];
            if (c >= 0 && c < m && cost[r][c] < BIG) {
                tr.f.update(dets[c], s);
                det_used[c] = true;
                tr.hits++;
                tr.misses = 0;
                if (tr.status == Status::Tentative && tr.hits >= cfg_.confirm_hits) tr.status = Status::Confirmed;
            } else {
                tr.f.miss();
                tr.misses++;
            }
            updated[vis[r]] = true;
        }
        for (size_t i = 0; i < tracks_.size(); ++i)
            if (!updated[i]) tracks_[i].f.miss();  // outside coverage: coast, no penalty

        prune();
        for (int c = 0; c < m; ++c)
            if (!det_used[c]) birth(dets[c], s, t);
    }

private:
    void birth(const Vec3& z, const Sensor& s, double t) {
        Vec3 p = to_cartesian(z, s);
        Mat3 J = polar_jacobian(z);
        Mat3 Pp = J * s.R() * J.transpose();
        Vec6 x = Vec6::Zero();
        Mat6 P = Mat6::Zero();
        for (int k = 0; k < 3; ++k) {
            x(2 * k) = p(k);
            for (int l = 0; l < 3; ++l) P(2 * k, 2 * l) = Pp(k, l);
        }
        double vh = cfg_.init_vel_sigma_h, vv = cfg_.init_vel_sigma_v;
        P(1, 1) = P(3, 3) = vh * vh;
        P(5, 5) = vv * vv;
        tracks_.push_back(Track{next_id_++, IMM(x, P, t)});
    }

    void prune() {
        auto dead = [&](const Track& tr) {
            int lim = tr.status == Status::Confirmed ? cfg_.max_misses_conf : cfg_.max_misses_tent;
            Mat6 P = tr.f.cov();
            double pos_var = std::max({P(0, 0), P(2, 2), P(4, 4)});
            return tr.misses > lim || pos_var > cfg_.max_pos_sigma * cfg_.max_pos_sigma;
        };
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), dead), tracks_.end());

        // Two confirmed tracks on one aircraft (e.g. born from two radars): keep the older.
        for (size_t i = 0; i < tracks_.size(); ++i) {
            for (size_t j = i + 1; j < tracks_.size(); ++j) {
                Track &a = tracks_[i], &b = tracks_[j];
                if (a.status != Status::Confirmed || b.status != Status::Confirmed) continue;
                Vec6 xa = a.f.state(), xb = b.f.state();
                Mat6 Ps = a.f.cov() + b.f.cov();
                Vec3 dp(xa(0) - xb(0), xa(2) - xb(2), xa(4) - xb(4));
                Mat3 Sp;
                for (int k = 0; k < 3; ++k)
                    for (int l = 0; l < 3; ++l) Sp(k, l) = Ps(2 * k, 2 * l);
                Vec3 dv(xa(1) - xb(1), xa(3) - xb(3), xa(5) - xb(5));
                if (dp.dot(Sp.ldlt().solve(dp)) < 9.0 && dv.norm() < 30.0)
                    (a.id < b.id ? b : a).misses = 1 << 20;  // mark the younger for deletion
            }
        }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                     [](const Track& t) { return t.misses >= (1 << 20); }),
                      tracks_.end());
    }

    Config cfg_;
    std::map<int, Sensor> sensors_;
    std::vector<Track> tracks_;
    int next_id_ = 1;
};

}  // namespace trk
