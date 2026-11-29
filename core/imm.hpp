#pragma once
// IMM-EKF: Interacting Multiple Model filter with three motion models
// (constant velocity, coordinated turn left, coordinated turn right) and an
// extended Kalman update for radar measurements (range, azimuth, elevation).
#include <Eigen/Dense>
#include <array>
#include <cmath>

namespace trk {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat36 = Eigen::Matrix<double, 3, 6>;
constexpr double PI = 3.14159265358979323846;

// State layout everywhere: [px, vx, py, vy, pz, vz] in local ENU metres.
struct Sensor {
    int id = 0;
    Vec3 pos = Vec3::Zero();
    double sr = 50, saz = 0.002, sel = 0.004;  // 1-sigma noise: metres, radians, radians
    double max_range = 200e3;
    Mat3 R() const { return Vec3(sr * sr, saz * saz, sel * sel).asDiagonal(); }
};

inline double wrap(double a) { return std::remainder(a, 2 * PI); }

// Radar measurement model. Azimuth is the math angle atan2(north, east).
inline Vec3 measure(const Vec6& x, const Sensor& s) {
    double dx = x(0) - s.pos(0), dy = x(2) - s.pos(1), dz = x(4) - s.pos(2);
    double rho = std::hypot(dx, dy);
    return Vec3(std::sqrt(rho * rho + dz * dz), std::atan2(dy, dx), std::atan2(dz, rho));
}

inline Mat36 jacobian(const Vec6& x, const Sensor& s) {
    double dx = x(0) - s.pos(0), dy = x(2) - s.pos(1), dz = x(4) - s.pos(2);
    double rho2 = std::max(dx * dx + dy * dy, 1.0), rho = std::sqrt(rho2);
    double r2 = rho2 + dz * dz, r = std::sqrt(r2);
    Mat36 H = Mat36::Zero();
    H(0, 0) = dx / r;               H(0, 2) = dy / r;               H(0, 4) = dz / r;
    H(1, 0) = -dy / rho2;           H(1, 2) = dx / rho2;
    H(2, 0) = -dx * dz / (r2 * rho); H(2, 2) = -dy * dz / (r2 * rho); H(2, 4) = rho / r2;
    return H;
}

// Inverse of measure(): polar measurement -> ENU position.
inline Vec3 to_cartesian(const Vec3& z, const Sensor& s) {
    double ce = std::cos(z(2));
    return s.pos + z(0) * Vec3(ce * std::cos(z(1)), ce * std::sin(z(1)), std::sin(z(2)));
}

inline Mat3 polar_jacobian(const Vec3& z) {
    double r = z(0), ca = std::cos(z(1)), sa = std::sin(z(1)), ce = std::cos(z(2)), se = std::sin(z(2));
    Mat3 J;
    J << ce * ca, -r * ce * sa, -r * se * ca,
         ce * sa,  r * ce * ca, -r * se * sa,
         se,       0,            r * ce;
    return J;
}

struct Model {
    double omega;  // turn rate rad/s (0 = constant velocity)
    double q;      // white-noise acceleration spectral density, m^2/s^3
};

inline Mat6 transition(const Model& m, double T) {
    Mat6 F = Mat6::Identity();
    F(0, 1) = F(2, 3) = F(4, 5) = T;
    if (std::abs(m.omega) > 1e-9) {
        double w = m.omega, s = std::sin(w * T), c = std::cos(w * T);
        F(0, 1) = s / w;       F(0, 3) = -(1 - c) / w;
        F(1, 1) = c;           F(1, 3) = -s;
        F(2, 1) = (1 - c) / w; F(2, 3) = s / w;
        F(3, 1) = s;           F(3, 3) = c;
    }
    return F;
}

inline Mat6 process_noise(const Model& m, double T) {
    Mat6 Q = Mat6::Zero();
    double a = m.q * T * T * T / 3, b = m.q * T * T / 2, c = m.q * T;
    for (int k = 0; k < 6; k += 2) {
        double vert = (k == 4) ? 0.5 : 1.0;  // aircraft manoeuvre less vertically
        Q(k, k) = a * vert; Q(k, k + 1) = Q(k + 1, k) = b * vert; Q(k + 1, k + 1) = c * vert;
    }
    return Q;
}

class IMM {
public:
    static constexpr int M = 4;
    using VecM = Eigen::Matrix<double, M, 1>;
    using MatM = Eigen::Matrix<double, M, M>;
    // Straight, standard-rate turns (0.05 rad/s ~ 2.9 deg/s), and straight with a changing speed: real airliners
    // speed up after take-off and slow down for landing. Without that model the track lags them by hundreds of
    // metres far from the radars, and the trust engine reads the steady lag as a dragged broadcast.
    // q = 20 measured on 15 min of live London traffic: false alarms 2.9% without this model, 2.4% at q = 8, 1.35% at 20.
    inline static const std::array<Model, M> models{{{0.0, 0.5}, {0.05, 1.0}, {-0.05, 1.0}, {0.0, 20.0}}};
    inline static const MatM Pi = (MatM() << 0.95, 0.02, 0.02, 0.01,
                                             0.05, 0.90, 0.03, 0.02,
                                             0.05, 0.03, 0.90, 0.02,
                                             0.05, 0.02, 0.02, 0.91).finished();

    IMM() = default;
    IMM(const Vec6& x0, const Mat6& P0, double t0) : t_(t0) {
        x_.fill(x0); P_.fill(P0); mu_ = VecM(0.75, 0.1, 0.1, 0.05);
        xp_ = x_; Pp_ = P_; cbar_ = mu_;
    }

    // Mixing + prediction to time tn. Must be followed by update() or miss().
    void predict(double tn) {
        double T = tn - t_;
        cbar_ = Pi.transpose() * mu_;
        for (int j = 0; j < M; ++j) {
            Vec6 x0 = Vec6::Zero();
            for (int i = 0; i < M; ++i) x0 += Pi(i, j) * mu_(i) / cbar_(j) * x_[i];
            Mat6 P0 = Mat6::Zero();
            for (int i = 0; i < M; ++i) {
                Vec6 d = x_[i] - x0;
                P0 += Pi(i, j) * mu_(i) / cbar_(j) * (P_[i] + d * d.transpose());
            }
            Mat6 F = transition(models[j], T);
            xp_[j] = F * x0;
            Pp_[j] = F * P0 * F.transpose() + process_noise(models[j], T);
        }
        t_ = tn;
    }

    // Combined posterior; valid after update() or miss().
    Vec6 state() const { return combine(x_, P_, mu_).first; }
    double time() const { return t_; }
    Mat6 cov() const { return combine(x_, P_, mu_).second; }
    const VecM& mode_probs() const { return mu_; }

    // The prediction as one radar sees it: expected measurement, factored innovation covariance S, log|S|.
    // Depends only on the track, so it is built once per scan and reused for every detection.
    struct Gate {
        Vec3 z;
        Eigen::LDLT<Mat3> S;
        double logdet;
        double range() const { return z(0); }
        double d2(const Vec3& meas) const {  // squared Mahalanobis distance of a measurement
            Vec3 nu = meas - z;
            nu(1) = wrap(nu(1));
            return nu.dot(S.solve(nu));
        }
    };
    Gate gate(const Sensor& s) const {
        auto [x, P] = combine(xp_, Pp_, cbar_);
        Mat36 H = jacobian(x, s);
        Mat3 S = H * P * H.transpose() + s.R();
        return {measure(x, s), S.ldlt(), std::log(S.determinant())};
    }

    void update(const Vec3& z, const Sensor& s) {
        VecM ll;
        for (int j = 0; j < M; ++j) {
            Mat36 H = jacobian(xp_[j], s);
            Mat3 S = H * Pp_[j] * H.transpose() + s.R();
            Vec3 nu = z - measure(xp_[j], s);
            nu(1) = wrap(nu(1));
            Eigen::Matrix<double, 6, 3> K = Pp_[j] * H.transpose() * S.inverse();
            x_[j] = xp_[j] + K * nu;
            Mat6 IKH = Mat6::Identity() - K * H;  // Joseph form keeps P symmetric positive
            P_[j] = IKH * Pp_[j] * IKH.transpose() + K * s.R() * K.transpose();
            ll(j) = -0.5 * (nu.dot(S.ldlt().solve(nu)) + std::log(S.determinant()));
        }
        VecM w = (ll.array() - ll.maxCoeff()).exp().matrix().cwiseProduct(cbar_);
        mu_ = w / w.sum();
        mu_ = (mu_.array().max(1e-6)).matrix() / mu_.sum();  // never let a model die
    }

    void miss() { x_ = xp_; P_ = Pp_; mu_ = cbar_; }

private:
    static std::pair<Vec6, Mat6> combine(const std::array<Vec6, M>& xs, const std::array<Mat6, M>& Ps,
                                         const VecM& w) {
        Vec6 x = Vec6::Zero();
        for (int j = 0; j < M; ++j) x += w(j) * xs[j];
        Mat6 P = Mat6::Zero();
        for (int j = 0; j < M; ++j) {
            Vec6 d = xs[j] - x;
            P += w(j) * (Ps[j] + d * d.transpose());
        }
        return {x, P};
    }

    double t_ = 0;
    std::array<Vec6, M> x_, xp_;
    std::array<Mat6, M> P_, Pp_;
    VecM mu_, cbar_;
};

}  // namespace trk
