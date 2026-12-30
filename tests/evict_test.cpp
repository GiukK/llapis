// Which expert leaves the RAM: the net in `data` loads and is verified, and the victims are those
// that a plain search over the whole RAM finds, in windows that route at random. There is no GPU:
// random logits take the place of the net's.
#include "evict.hpp"

#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

using namespace llapis;

namespace {

constexpr int64_t kL = 40, kE = 256, kPairs = kL * kE, kSlots = 1924, kInVram = 640, kRows = 2,
                  kTop = 8;

std::mt19937 g_random(1);

int32_t below(int64_t n) { return (int32_t) (g_random() % (uint64_t) n); }
float chance() { return (float) (g_random() % 100000) / 100000.0f; }

/// Random logits in place of the net's, with probabilities made of them as the GPU does.
class NoGpu final : public EvGpu {
public:
    explicit NoGpu(const EvGpuNet& net) : net_(net) {}
    bool launch(uint64_t, const float*, int, const int32_t*, const double*, const double*,
                const double*, const double*, const int64_t*, double, double, int64_t,
                std::string&) override {
        return true;
    }
    bool wait(uint64_t, EvGpuOut& out, double) override {
        for (size_t p = 0; p < (size_t) kPairs; ++p) {
            const float z = 10 * chance() - 7;
            prob_[2 * p] = calibrated(z);
            prob_[2 * p + 1] = calibrated(z - net_.delta);
        }
        out = {prob_.data(), mid_.data()};
        return true;
    }
    double vram_mib() const override { return 0; }

private:
    float calibrated(float logit) const {
        const float v = 1 / (1 + std::exp(-logit));
        int i = 1;
        while (i < net_.ncal - 1 && net_.kx[i] <= v) ++i;
        return std::lerp(net_.ky[i - 1], net_.ky[i],
                         (v - net_.kx[i - 1]) / (net_.kx[i] - net_.kx[i - 1]));
    }

    const EvGpuNet net_;
    std::vector<float> prob_ = std::vector<float>(2 * kPairs), mid_ = std::vector<float>(512);
};

/// Random experts in RAM and in VRAM.
struct Pool {
    Residency r;
    std::vector<uint16_t> pins = std::vector<uint16_t>(kSlots);
    std::vector<int32_t> vram;

    Pool() {
        r.L = kL;
        r.E = kE;
        r.h_slot.assign(kPairs, -1);
        r.ram_off.assign(kPairs, -1);
        r.rslot_pair.assign(kSlots, -1);
        for (int32_t s = 0; s < kSlots; ++s) put(s, absent());
        for (int32_t s = 0; s < kInVram; ++s) {
            vram.push_back(absent());
            r.h_slot[(size_t) vram.back()] = s;
        }
    }
    bool held(int32_t p) const { return r.ram_off[(size_t) p] >= 0 || r.h_slot[(size_t) p] >= 0; }
    int32_t absent() const {
        for (;;)
            if (const int32_t p = below(kPairs); !held(p)) return p;
    }
    /// A slot with an expert in it that is not pinned.
    int32_t full() const {
        for (;;)
            if (const int32_t s = below(kSlots); r.rslot_pair[(size_t) s] >= 0 && !pins[(size_t) s])
                return s;
    }
    void put(int32_t s, int32_t p) {
        int32_t& q = r.rslot_pair[(size_t) s];
        if (q >= 0) r.ram_off[(size_t) q] = -1;
        q = p;
        if (p >= 0) r.ram_off[(size_t) p] = s;
    }
    /// The expert in slot s goes up to the VRAM. Returns the one that comes down in its place.
    int32_t up(int32_t s) {
        const int32_t p = r.rslot_pair[(size_t) s];
        const int32_t v = below(kInVram), down = vram[(size_t) v];
        put(s, -1);
        r.h_slot[(size_t) down] = -1;
        r.h_slot[(size_t) p] = v;
        vram[(size_t) v] = p;
        return down;
    }
};

void check_net(const std::string& data) {
    Residency r;
    r.L = kL;
    r.E = kE;
    std::string err;
    must(EvNet().load(data + "/evnet.bin", r, err), "the net gives the logits it was saved with");

    std::ifstream in(data + "/evnet.bin", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    const std::string file =
        (std::filesystem::temp_directory_path() / "llapis_evict_test.bin").string();
    const auto refused = [&](const std::string& content) {
        std::ofstream(file, std::ios::binary) << content;
        err.clear();
        return !EvNet().load(file, r, err) && !err.empty();
    };
    must(refused(bytes.substr(0, bytes.size() / 2)), "half a net is refused");
    std::fill_n(bytes.begin() + 32, bytes.size() / 2, '\0');
    must(refused(bytes), "a net with other weights is refused");
    std::filesystem::remove(file);
    must(!EvNet().load(file, r, err) && !err.empty(), "a net that is not there is refused");
}

void check_forecast() {
    Forecast f;
    f.init(kL, kE);
    std::vector<float> p((size_t) kE, 0.25f);
    p[7] = 0.75f;
    f.begin_window(1);
    f.publish(11, 1, p.data());
    f.publish(12, 0, p.data());
    f.look(10);
    must(f.p(11 * kE + 7) == 0.75f && f.p(11 * kE) == 0.25f, "the next layer's forecast");
    must(f.p(12 * kE + 7) == 0, "a forecast of the window before does not count");
    must(f.p(10 * kE + 7) == 0 && f.p(20 * kE + 7) == 0, "nor does one for other layers");
    f.look(11);
    must(f.p(11 * kE + 7) == 0, "a layer that is being served is not ahead");
}

/// Windows of random routes: at every layer the missing experts are read into the victims' slots.
void check_victims(const std::string& data) {
    Pool pool;
    Residency& r = pool.r;
    EvNet net;
    Forecast forecast;
    Victims victims;
    std::string err;
    if (!net.load(data + "/evnet.bin", r, err) || !net.gpu_start(err)) {
        must(false, err);
        return;
    }
    forecast.init(kL, kE);
    victims.init(r, pool.pins, net, forecast);

    int wrong = 0, chosen = 0, empty = 0, refused = 0;
    const auto pick = [&](float limit) {
        float low = 2;
        bool room = false;
        for (size_t s = 0; s < (size_t) kSlots; ++s) {
            const int32_t q = r.rslot_pair[s];
            if (q < 0)
                room = true;
            else if (!net.routed_now(q) && pool.pins[s] == 0)
                low = std::min(low, victims.p_use(q));
        }
        const int32_t s = victims.pick(limit);
        const int32_t q = s < 0 ? -1 : r.rslot_pair[(size_t) s];
        if (room) {
            wrong += s < 0 || q >= 0;
            ++empty;
        } else if (s >= 0) {
            wrong += net.routed_now(q) || pool.pins[(size_t) s] != 0 || victims.p_use(q) != low;
            ++chosen;
        } else {
            wrong += s != Victims::kWorthMore || low < limit;
            ++refused;
        }
        return s;
    };
    const auto replace = [&](int32_t s, int32_t p) {
        pool.put(s, p);
        victims.changed(s);
    };

    std::vector<int32_t> ids((size_t) (kRows * kTop));
    std::vector<float> p((size_t) kE);
    for (int64_t w = 1; w <= 12; ++w) {
        forecast.begin_window(w);
        for (int64_t l = 0; l < kL; ++l) {
            for (int32_t& e : ids) e = below(kE);
            net.route(l, ids.data(), kRows, kTop);
            if (l + 2 < kL) {
                for (float& v : p) v = chance() < 0.9f ? 0 : chance();
                forecast.publish(l + 2, w, p.data());
            }
            forecast.look(l);
            if (l == 0) victims.rebuild();
            const int32_t pinned = pool.full();
            ++pool.pins[(size_t) pinned];
            for (const int32_t e : ids) {
                const int32_t q = (int32_t) (l * kE) + e;
                if (pool.held(q)) continue;
                if (const int32_t s = pick(2); s >= 0) replace(s, q);
            }
            // an expert goes up to the VRAM, and another comes down
            const int32_t from = pool.full(), down = pool.up(from);
            victims.changed(from);
            if (const int32_t s = pick(2); s >= 0) replace(s, down);
            // a read ahead, only where it is worth more
            const int32_t ahead = pool.absent();
            if (l < kL - 1)
                if (const int32_t s = pick(net.score_now(ahead) * 0.2f); s >= 0) replace(s, ahead);
            --pool.pins[(size_t) pinned];
        }
    }
    must(wrong == 0, std::to_string(wrong) + " victims are not the least likely ones");
    must(chosen > 1000 && empty > 100 && refused > 10,
         "every answer was seen: " + std::to_string(chosen) + " chosen, " + std::to_string(empty) +
             " empty, " + std::to_string(refused) + " refused");
}

}  // namespace

EvGpu* EvGpu::create(const EvGpuNet& net, std::string&) { return new NoGpu(net); }
void strata::core::VmmRange::release() {}

int main() {
    check_net(LLAPIS_DATA);
    check_forecast();
    check_victims(LLAPIS_DATA);
    return done();
}
