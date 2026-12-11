#include "route.h"
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <stdexcept>

namespace mx = mlx::core;
using Arrays = std::vector<mx::array>;

class ResolveSlots final : public mx::UnaryPrimitive {
    std::shared_ptr<Route> state;
public:
    explicit ResolveSlots(std::shared_ptr<Route> r)
        : UnaryPrimitive(mx::default_stream(mx::Device::cpu)), state(std::move(r)) {}
    DEFINE_NAME(ResolveSlots)
    void eval_gpu(const Arrays&, mx::array&) override {
        throw std::logic_error("ResolveSlots requires CPU stream");
    }
    void eval_cpu(const Arrays& in, mx::array& out) override {
        out.set_data(mx::allocator::malloc(out.nbytes()));
        auto& encoder = mx::cpu::get_command_encoder(stream());
        for (auto& a : in) {
            if (!a.flags().row_contiguous) throw std::invalid_argument("noncontiguous route input");
            encoder.set_input_array(a);
        }
        encoder.set_output_array(out);
        // Retain storage only, never graph nodes or Python objects, on the worker.
        auto ids = in[0].data<uint32_t>();
        auto pred = in.size() == 2 ? in[1].data<float>() : nullptr;
        auto slots = out.data<uint32_t>();
        encoder.dispatch([r=state, ids, pred, slots, count=int(out.size()),
                          x=in[0].data_shared_ptr(), y=in.back().data_shared_ptr(),
                          z=out.data_shared_ptr()] {
            r->error = r->resolve(ids, count, pred, slots);
            // A scheduler thread cannot throw into Python. Supply valid indices
            // until the caller checks the error before accepting any tokens.
            if (r->error) std::fill_n(slots, count, 0);
        });
    }
};

mx::array route_slots(std::shared_ptr<Route> r, const Arrays& inputs) {
    if (inputs.empty() || inputs.size() > 2 || inputs[0].dtype() != mx::uint32 ||
        inputs[0].size() > Route::n || (inputs.size() == 2 &&
        (inputs[1].dtype() != mx::float32 || inputs[1].size() != Route::n)))
        throw std::invalid_argument("invalid route inputs");
    return mx::array(inputs[0].shape(), mx::uint32,
                     std::make_shared<ResolveSlots>(std::move(r)), inputs);
}
