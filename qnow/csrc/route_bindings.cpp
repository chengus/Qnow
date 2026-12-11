#include "route.h"
#include <mlx/array.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace mx = mlx::core;
mx::array route_slots(std::shared_ptr<Route>, const std::vector<mx::array>&);

NB_MODULE(_route, m) {
    nb::class_<Route>(m, "Route")

#define FIELD(f) .def_rw(#f, &Route::f)
        FIELD(pool) FIELD(fd) FIELD(bytes) FIELD(bases) FIELD(sizes)
        FIELD(slots) FIELD(free_slots) FIELD(scores) FIELD(context) FIELD(last)
        FIELD(clock) FIELD(decay) FIELD(weight) FIELD(since) FIELD(interval)
#undef FIELD
        .def_ro("error", &Route::error)
        .def_ro("hits", &Route::hits)
        .def_ro("misses", &Route::misses)
        .def_ro("seconds", &Route::seconds);
    // Native ownership keeps the scheduler independent of the Python GIL.
    m.def("create", [] { return std::make_shared<Route>(); });
    m.def("resolve", [](Route& state, const std::vector<mx::array>& inputs) {
        return route_slots(state.shared_from_this(), inputs);
    });
}
