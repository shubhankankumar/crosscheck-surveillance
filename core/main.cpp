// Tracker process. Line protocol on stdin:
//   S id x y z sigma_r sigma_az sigma_el max_range   define a radar (ENU m, rad)
//   D range az el                                   one detection in the current scan
//   E sensor_id t                                   end of scan -> process + emit tracks
// Output per scan on stdout:
//   T t id status x y z vx vy vz pxx pxy pxz pyy pyz pzz mu_cv mu_left mu_right mu_speed
//   F t n_tracks processing_microseconds
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#include "tracker.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    trk::Tracker tracker;
    std::vector<trk::Vec3> dets;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream in(line.substr(1));
        switch (line[0]) {
        case 'S': {
            trk::Sensor s;
            in >> s.id >> s.pos(0) >> s.pos(1) >> s.pos(2) >> s.sr >> s.saz >> s.sel >> s.max_range;
            if (!in) { std::cerr << "bad sensor line: " << line << "\n"; return 1; }
            tracker.add_sensor(s);
            break;
        }
        case 'D': {
            trk::Vec3 z;
            in >> z(0) >> z(1) >> z(2);
            if (!in) { std::cerr << "bad detection line: " << line << "\n"; return 1; }
            dets.push_back(z);
            break;
        }
        case 'E': {
            int sid; double t;
            in >> sid >> t;
            if (!in) { std::cerr << "bad scan line: " << line << "\n"; return 1; }
            auto t0 = std::chrono::steady_clock::now();
            try {
                tracker.process_scan(sid, t, dets);
            } catch (const std::out_of_range&) {
                std::cerr << "unknown sensor " << sid << "\n"; return 1;
            }
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t0).count();
            dets.clear();
            for (const auto& tr : tracker.tracks()) {
                trk::Vec6 x = tr.f.state();
                trk::Mat6 P = tr.f.cov();
                const auto& mu = tr.f.mode_probs();
                std::printf("T %.3f %d %d %.2f %.2f %.2f %.3f %.3f %.3f %.1f %.1f %.1f %.1f %.1f %.1f %.4f %.4f %.4f %.4f\n",
                            t, tr.id, (int)tr.status, x(0), x(2), x(4), x(1), x(3), x(5),
                            P(0, 0), P(0, 2), P(0, 4), P(2, 2), P(2, 4), P(4, 4), mu(0), mu(1), mu(2), mu(3));
            }
            std::printf("F %.3f %zu %lld\n", t, tracker.tracks().size(), (long long)us);
            std::fflush(stdout);
            break;
        }
        case 'Q': return 0;
        default: std::cerr << "unknown line: " << line << "\n"; return 1;
        }
    }
    return 0;
}
