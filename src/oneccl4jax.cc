// oneccl4jax: oneCCL device-side collectives callable from JAX via the XLA FFI.
//
// Design:
//   * One communicator per process, created lazily on first collective call.
//   * Ranks/size come from Intel MPI (the launcher used for the multi-node runs).
//     MPI is initialized with MPI_THREAD_MULTIPLE on first use; the KVS address
//     is broadcast rank0 -> all ranks, then oneCCL wires the communicator up.
//   * Other collectives pass XLA buffers directly (verified on 2 nodes).
//   * allgather staging is selectable via ONECCL4JAX_AG_MODE (default 1):
//       0 = direct: pass XLA buffers straight to ccl::allgather (no staging)
//       1 = device: stage through private device-USM temporaries with
//           cross-context copies (no host bounce)
//       2 = legacy: host bounce buffer via malloc_host + std::malloc
//     Uses a private oneCCL context/queue; the XLA queue handed to the handler
//     is used only to stage XLA memory.
//
// Exported handlers (registered from Python via jax.ffi.register_ffi_target):
//   oneccl_allreduce, oneccl_allgather,
//   oneccl_reduce_scatter, oneccl_broadcast
// dtype-generic: dtype comes from the XLA buffer's element type
// (f32/f64/s32/s64/u8/bf16/f16 depending on handler).

#include <sycl/sycl.hpp>
#include <oneapi/ccl.hpp>

#include <mpi.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct GlobalState {
  bool mpi_ready = false;
  bool owns_mpi = false;
  int rank = -1;
  int size = 1;
  int local_rank = 0;
  ccl::shared_ptr_class<ccl::kvs> kvs;
  std::unique_ptr<ccl::communicator> comm;  // Device communicator, bound to the XLA queue's context
  std::mutex mu;
};

GlobalState& state() {
  static GlobalState* s = new GlobalState();  // leaked: avoid teardown-order segfault
  return *s;
}

void ensure_mpi();

// oneCCL cannot create multiple communicators for multiple local devices in a
// single process (it hangs with 2+ local devices per rank on PVC). The shim
// therefore runs one MPI rank per GPU: rank N's private queue must be bound to
// node-local GPU N rather than the default device selected by gpu_selector_v.
sycl::device private_device() {
  sycl::platform platform(sycl::gpu_selector_v);
  std::vector<sycl::device> devices =
      platform.get_devices(sycl::info::device_type::gpu);
  if (devices.empty()) {
    throw std::runtime_error("oneccl4jax: no SYCL GPU devices found");
  }
  const int local_rank = state().local_rank;
  // ZE_AFFINITY_MASK may expose only the rank's assigned GPU, so index modulo
  // the visible device list.
  sycl::device selected =
      devices.at(static_cast<size_t>(local_rank) % devices.size());
  if (const char* v = std::getenv("ONECCL4JAX_DEBUG"); v && v[0] != '\0' && v[0] != '0') {
    std::fprintf(stderr,
                 "[oneccl4jax] rank=%d local_rank=%d/%d visible_gpus=%zu "
                 "device=%s\n",
                 state().rank, local_rank, state().size,
                 devices.size(),
                 selected.get_info<sycl::info::device::name>().c_str());
  }
  return selected;
}

struct PrivateEnv {
  sycl::queue q;
  PrivateEnv() : q(private_device()) {}
};

PrivateEnv& private_env() {
  // All handlers reach this through get_comm() (which calls ensure_mpi()), but
  // keep direct callers such as make_stream() safe as well.
  ensure_mpi();
  static PrivateEnv* env = new PrivateEnv();
  return *env;
}

void ensure_mpi() {
  GlobalState& s = state();
  if (s.mpi_ready) return;
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    int provided = 0;
    MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &provided);
    s.owns_mpi = true;
    // The shim leaks its oneCCL communicator/KVS by design; what the process
    // still owes MPI is a matching MPI_Finalize, otherwise Intel MPI never
    // reaches a clean exit and mpiexec SIGKILLs the ranks after the timeout.
    // Registered only when we did the init, so an embedding application that
    // already owns MPI (e.g. mpi4py) is never double-finalized.
    static std::once_flag finalize_once;
    std::call_once(finalize_once, [] {
      std::atexit([] {
        GlobalState& g = state();
        if (!g.owns_mpi) return;
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
          int rc = MPI_Finalize();
          if (rc != MPI_SUCCESS) {
            std::fprintf(stderr, "[oneccl4jax] MPI_Finalize rc=%d\n", rc);
          }
        }
      });
    });
  }
  MPI_Comm_rank(MPI_COMM_WORLD, &s.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &s.size);

  // Node-local rank: ranks on the same node share an MPI shared-memory
  // communicator. Bind rank N to local GPU N in private_device().
  MPI_Comm local_comm = MPI_COMM_NULL;
#if defined(MPI_VERSION) && MPI_VERSION >= 3
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, /*key=*/0,
                      MPI_INFO_NULL, &local_comm);
#else
  // MPI < 3 has no MPI_Comm_split_type.
  MPI_Comm_split(MPI_COMM_WORLD, /*color=*/0, /*key=*/0, &local_comm);
#endif
  MPI_Comm_rank(local_comm, &s.local_rank);
  MPI_Comm_free(&local_comm);

  // Test/launcher override when the MPI split does not reflect the intended
  // device mapping.
  if (const char* v = std::getenv("ONECCL4JAX_LOCAL_RANK")) {
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end != v && *end == '\0' && parsed >= 0) {
      s.local_rank = static_cast<int>(parsed);
    }
  }
  s.mpi_ready = true;
}

// Create (once) the KVS + communicator for this process on the private context.
ccl::communicator& get_comm(sycl::queue* q) {
  GlobalState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.comm) return *s.comm;
  ensure_mpi();

  PrivateEnv& env = private_env();
  sycl::device device = env.q.get_device();
  sycl::context context = env.q.get_context();
  ccl::context ccl_ctx = ccl::create_context(context);
  ccl::device ccl_dev = ccl::create_device(device);

  ccl::kvs::address_type addr{};
  if (s.rank == 0) {
    auto main_kvs = ccl::create_main_kvs();
    addr = main_kvs->get_address();
    MPI_Bcast((void*)addr.data(), (int)addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    s.kvs = std::move(main_kvs);
  } else {
    MPI_Bcast((void*)addr.data(), (int)addr.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    s.kvs = ccl::create_kvs(addr);
  }

  s.comm = std::make_unique<ccl::communicator>(
      ccl::create_communicator(s.size, s.rank, ccl_dev, ccl_ctx, s.kvs));
  return *s.comm;
}

ccl::stream make_stream(sycl::queue*) { return ccl::create_stream(private_env().q); }

ccl::datatype dtype_of(ffi::DataType t) {
  switch (t) {
    case ffi::DataType::F32: return ccl::datatype::float32;
    case ffi::DataType::F64: return ccl::datatype::float64;
    case ffi::DataType::S32: return ccl::datatype::int32;
    case ffi::DataType::S64: return ccl::datatype::int64;
    case ffi::DataType::U8:  return ccl::datatype::uint8;
    case ffi::DataType::BF16: return ccl::datatype::bfloat16;
    case ffi::DataType::F16: return ccl::datatype::float16;
    default: return ccl::datatype::float32;
  }
}

xla::ffi::Error allreduce_impl(sycl::queue* q,
                               ffi::AnyBuffer send,
                               ffi::Result<ffi::AnyBuffer> recv) {
  try {
    ccl::communicator& comm = get_comm(q);
    ccl::stream stream = make_stream(q);
    ccl::event ev = ccl::allreduce(send.untyped_data(), recv->untyped_data(),
                                   send.element_count(), dtype_of(send.element_type()),
                                   ccl::reduction::sum, comm, stream);
    ev.wait();
    return xla::ffi::Error::Success();
  } catch (const std::exception& e) {
    return xla::ffi::Error::Internal(std::string("oneccl allreduce: ") + e.what());
  }
}

int allgather_mode() {
  static int mode = []() {
    const char* v = std::getenv("ONECCL4JAX_AG_MODE");
    return v ? std::atoi(v) : 1;
  }();
  return mode;
}

xla::ffi::Error allgather_impl(sycl::queue* q,
                               ffi::AnyBuffer send,
                               ffi::Result<ffi::AnyBuffer> recv) {
  try {
    ccl::communicator& comm = get_comm(q);
    ccl::stream stream = make_stream(q);
    const int mode = allgather_mode();
    const size_t send_count = send.element_count();
    if (mode == 0) {
      // Direct: hand XLA buffers to oneCCL with no staging at all.
      ccl::event ev = ccl::allgather(send.untyped_data(), recv->untyped_data(),
                                     send_count, dtype_of(send.element_type()),
                                     comm, stream);
      ev.wait();
      return xla::ffi::Error::Success();
    }
    sycl::queue& cq = private_env().q;
    if (mode == 1) {
      // Device USM staging, no host bounce. Cross-context copies use both queues.
      void* tmp_send = sycl::malloc_device(send.size_bytes(), cq);
      void* tmp_recv = sycl::malloc_device(recv->size_bytes(), cq);
      cq.memcpy(tmp_send, send.untyped_data(), send.size_bytes()).wait();
      std::vector<size_t> recv_counts((size_t)comm.size(), send_count);
      ccl::event ev = ccl::allgatherv(tmp_send, send_count, tmp_recv, recv_counts,
                                      dtype_of(send.element_type()), comm, stream);
      ev.wait();
      q->memcpy(recv->untyped_data(), tmp_recv, recv->size_bytes()).wait();
      sycl::free(tmp_send, cq);
      sycl::free(tmp_recv, cq);
      return xla::ffi::Error::Success();
    }
    // Legacy host bounce.
    void* tmp_send = sycl::malloc_device(send.size_bytes(), cq);
    void* tmp_recv = sycl::malloc_device(recv->size_bytes(), cq);
    {
      void* bounce = sycl::malloc_host(send.size_bytes(), *q);
      q->memcpy(bounce, send.untyped_data(), send.size_bytes()).wait();
      cq.memcpy(tmp_send, bounce, send.size_bytes()).wait();
      sycl::free(bounce, *q);
    }
    cq.memset(tmp_recv, 0, recv->size_bytes()).wait();
    std::vector<size_t> recv_counts((size_t)comm.size(), send_count);
    ccl::event ev = ccl::allgatherv(tmp_send, send_count, tmp_recv, recv_counts,
                                    dtype_of(send.element_type()), comm, stream);
    ev.wait();
    {
      void* bounce = std::malloc(recv->size_bytes());
      cq.memcpy(bounce, tmp_recv, recv->size_bytes()).wait();
      q->memcpy(recv->untyped_data(), bounce, recv->size_bytes()).wait();
      std::free(bounce);
    }
    sycl::free(tmp_send, cq);
    sycl::free(tmp_recv, cq);
    return xla::ffi::Error::Success();
  } catch (const std::exception& e) {
    return xla::ffi::Error::Internal(std::string("oneccl allgather: ") + e.what());
  }
}

xla::ffi::Error reduce_scatter_impl(sycl::queue* q,
                                    ffi::AnyBuffer send,
                                    ffi::Result<ffi::AnyBuffer> recv) {
  try {
    ccl::communicator& comm = get_comm(q);
    ccl::stream stream = make_stream(q);
    ccl::event ev = ccl::reduce_scatter(send.untyped_data(), recv->untyped_data(),
                                        recv->element_count(), dtype_of(send.element_type()),
                                        ccl::reduction::sum, comm, stream);
    ev.wait();
    return xla::ffi::Error::Success();
  } catch (const std::exception& e) {
    return xla::ffi::Error::Internal(std::string("oneccl reduce_scatter: ") + e.what());
  }
}

xla::ffi::Error broadcast_impl(sycl::queue* q,
                               ffi::AnyBuffer buf,
                               ffi::Result<ffi::AnyBuffer> out) {
  try {
    ccl::communicator& comm = get_comm(q);
    ccl::stream stream = make_stream(q);
    ccl::event ev = ccl::broadcast(buf.untyped_data(), out->untyped_data(),
                                   out->element_count(), dtype_of(buf.element_type()),
                                   /*root=*/0, comm, stream);
    ev.wait();
    return xla::ffi::Error::Success();
  } catch (const std::exception& e) {
    return xla::ffi::Error::Internal(std::string("oneccl broadcast: ") + e.what());
  }
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    oneccl_allreduce, allreduce_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<sycl::queue*>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    oneccl_allgather, allgather_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<sycl::queue*>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    oneccl_reduce_scatter, reduce_scatter_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<sycl::queue*>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    oneccl_broadcast, broadcast_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<sycl::queue*>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());
