#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "hnsw.hpp"

namespace py = pybind11;
using bugtwin::HnswIndex;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_engine, m) {
    m.doc() = "BugTwin's C++ nearest-neighbour search engine";

    py::class_<HnswIndex>(m, "HnswIndex")
        .def(py::init<std::size_t, std::size_t, std::size_t>(), py::arg("dim"), py::arg("m") = 16,
             py::arg("ef_construction") = 200)
        .def("__len__", &HnswIndex::size)
        .def_property_readonly("dim", &HnswIndex::dim)
        .def(
            "add",
            [](HnswIndex& self, const Array& vectors) {
                if (vectors.ndim() != 2 || std::size_t(vectors.shape(1)) != self.dim())
                    throw std::invalid_argument("expected an array of shape (n, dim)");
                for (py::ssize_t i = 0; i < vectors.shape(0); ++i) self.add(vectors.data(i, 0));
            },
            py::arg("vectors"), "Add the rows of an (n, dim) array. Ids count up from 0.")
        .def(
            "search",
            [](const HnswIndex& self, const Array& query, std::size_t k, std::size_t ef) {
                if (query.ndim() != 1 || std::size_t(query.shape(0)) != self.dim())
                    throw std::invalid_argument("expected an array of shape (dim,)");
                auto result = self.search(query.data(), k, ef);
                std::vector<std::pair<bugtwin::Id, float>> hits;
                for (const auto& [score, id] : result.hits) hits.emplace_back(id, score);
                return py::make_tuple(hits, result.compared);
            },
            py::arg("query"), py::arg("k") = 5, py::arg("ef") = 100,
            "Return ([(id, similarity), ...] best first, number of vectors compared).")
        .def("save", &HnswIndex::save, py::arg("path"))
        .def_static("load", &HnswIndex::load, py::arg("path"));
}
