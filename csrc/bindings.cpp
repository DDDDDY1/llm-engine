// bindings.cpp — exposes the C++ control plane to Python as minivllm._lt_core (pybind11).
//
// The boundary is deliberately narrow and data-only: Python passes sequence ids, lengths and sampled
// token ids in; C++ returns ids, block tables and slot numbers out. No tensors cross it — the K/V cache
// and the model stay in PyTorch, and the engine turns block tables / slots into device tensors itself.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "block_manager.hpp"
#include "serving_scheduler.hpp"

namespace py = pybind11;
using namespace lt;

PYBIND11_MODULE(_lt_core, m) {
    m.doc() = "llm-engine C++ control plane: paged KV block manager and continuous-batching scheduler";

    py::class_<BlockManager>(m, "BlockManager")
        .def(py::init<int, int>(), py::arg("num_blocks"), py::arg("block_size"))
        .def_property_readonly("num_blocks", &BlockManager::num_blocks)
        .def_property_readonly("block_size", &BlockManager::block_size)
        .def_property_readonly("num_free_blocks", &BlockManager::num_free_blocks)
        .def("blocks_needed", &BlockManager::blocks_needed)
        .def("can_allocate", &BlockManager::can_allocate)
        .def("allocate", &BlockManager::allocate)
        .def("needs_new_block", &BlockManager::needs_new_block)
        .def("can_append", &BlockManager::can_append)
        .def("append_slot", &BlockManager::append_slot)
        .def("free", &BlockManager::free)
        .def("has", &BlockManager::has)
        .def("table", &BlockManager::table)              // copied to a Python list
        .def("slot", &BlockManager::slot)
        .def("slots", &BlockManager::slots, py::arg("seq_id"), py::arg("begin"), py::arg("end"));

    py::enum_<SeqStatus>(m, "SeqStatus")
        .value("WAITING", SeqStatus::Waiting)
        .value("RUNNING", SeqStatus::Running)
        .value("FINISHED", SeqStatus::Finished);

    py::class_<SeqState>(m, "SeqState")
        .def_readonly("id", &SeqState::id)
        .def_readonly("len", &SeqState::len)
        .def_readonly("prompt_len", &SeqState::prompt_len)
        .def_readonly("num_cached", &SeqState::num_cached)
        .def_readonly("num_preemptions", &SeqState::num_preemptions)
        .def_readonly("status", &SeqState::status);

    py::class_<ServingScheduler>(m, "ServingScheduler")
        .def(py::init([](int num_blocks, int block_size, int max_num_seqs, int max_num_batched_tokens, int eos) {
                 return new ServingScheduler(num_blocks, block_size, SchedulerConfig{max_num_seqs, max_num_batched_tokens}, eos);
             }),
             py::arg("num_blocks"), py::arg("block_size"), py::arg("max_num_seqs"),
             py::arg("max_num_batched_tokens"), py::arg("eos_token_id"))
        // The block manager lives inside the scheduler; keep the scheduler alive while Python holds it.
        .def("block_manager", py::overload_cast<>(&ServingScheduler::block_manager), py::return_value_policy::reference_internal)
        .def("add", &ServingScheduler::add, py::arg("id"), py::arg("prompt_len"), py::arg("max_tokens"), py::arg("ignore_eos"))
        .def("has_work", &ServingScheduler::has_work)
        .def("schedule", &ServingScheduler::schedule)
        .def("postprocess", &ServingScheduler::postprocess)
        .def("state", &ServingScheduler::state, py::return_value_policy::copy)
        .def("release", &ServingScheduler::release)
        .def("waiting", &ServingScheduler::waiting)
        .def("running", &ServingScheduler::running)
        .def_property_readonly("num_preemptions", &ServingScheduler::num_preemptions);
}
