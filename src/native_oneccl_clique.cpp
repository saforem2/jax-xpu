// Native oneCCL control for the XLA multi-local-device communicator shape.
//
// One MPI rank per node; each rank creates one communicator per local GPU,
// sequentially, for a clique spanning all nodes and all selected GPUs. This
// mirrors the communicator shape XLA's oneAPI backend builds, without JAX,
// XLA, or the PJRT plugin.
//
// Build/run on Sunspot (see scripts/native_oneccl_clique.pbs):
//   1 device/rank  -> communicators created, allreduce PASS
//   2+ devices/rank-> hangs in the communicator-creation loop (oneCCL 2021.15.2)
#include <sycl/sycl.hpp>
#include <oneapi/ccl.hpp>
#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nodes = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nodes);

    const int ndev = argc > 1 ? std::atoi(argv[1]) : 1;
    const int nglobal = nodes * ndev;
    const int base = rank * ndev;
    const size_t count = 64;

    auto platform = sycl::platform(sycl::gpu_selector_v);
    auto devices = platform.get_devices(sycl::info::device_type::gpu);
    if (static_cast<int>(devices.size()) < ndev) {
        std::printf("only %zu devices visible, need %d\n", devices.size(), ndev);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    ccl::kvs::address_type addr{};
    std::shared_ptr<ccl::kvs> kvs;
    if (rank == 0) {
        auto main_kvs = ccl::create_main_kvs();
        addr = main_kvs->get_address();
        MPI_Bcast(addr.data(), static_cast<int>(addr.size()), MPI_BYTE, 0,
                  MPI_COMM_WORLD);
        kvs = main_kvs;
    } else {
        MPI_Bcast(addr.data(), static_cast<int>(addr.size()), MPI_BYTE, 0,
                  MPI_COMM_WORLD);
        kvs = ccl::create_kvs(addr);
    }

    std::vector<sycl::context> contexts;
    std::vector<sycl::queue> queues;
    std::vector<ccl::device> ccl_devices;
    std::vector<ccl::context> ccl_contexts;
    std::vector<ccl::communicator> comms;
    std::vector<ccl::stream> streams;
    contexts.reserve(ndev);
    queues.reserve(ndev);
    ccl_devices.reserve(ndev);
    ccl_contexts.reserve(ndev);
    comms.reserve(ndev);
    streams.reserve(ndev);

    // Deliberately sequential: this is not the concurrent-creation race in
    // uxlfoundation/oneCCL#225. With ndev >= 2 this loop does not finish.
    for (int i = 0; i < ndev; ++i) {
        std::printf("[%d] creating communicator %d/%d for global rank %d\n",
                    rank, i + 1, ndev, base + i);
        std::fflush(stdout);
        contexts.emplace_back(devices[i]);
        queues.emplace_back(contexts.back(), devices[i]);
        ccl_contexts.emplace_back(ccl::create_context(contexts.back()));
        ccl_devices.emplace_back(ccl::create_device(devices[i]));
        comms.emplace_back(ccl::create_communicator(
            nglobal, base + i, ccl_devices.back(), ccl_contexts.back(), kvs));
        streams.emplace_back(ccl::create_stream(queues.back()));
        std::printf("[%d] created communicator %d/%d\n", rank, i + 1, ndev);
        std::fflush(stdout);
    }
    std::printf("[%d] all %d communicators created (global %d)\n", rank, ndev,
                nglobal);
    std::fflush(stdout);

    std::vector<int> ok(ndev, 0);
    std::vector<std::thread> threads;
    for (int i = 0; i < ndev; ++i) {
        threads.emplace_back([&, i]() {
            float* send = sycl::malloc_device<float>(count, queues[i]);
            float* recv = sycl::malloc_device<float>(count, queues[i]);
            queues[i]
                .parallel_for(count,
                              [=](sycl::id<1> j) {
                                  send[j] = static_cast<float>(base + i + 1);
                              })
                .wait();
            auto event = ccl::allreduce(send, recv, count, ccl::datatype::float32,
                                        ccl::reduction::sum, comms[i], streams[i]);
            event.wait();
            std::vector<float> host(count);
            queues[i].memcpy(host.data(), recv, count * sizeof(float)).wait();
            const float expected = static_cast<float>(nglobal * (nglobal + 1) / 2);
            ok[i] = (host[0] == expected && host[63] == expected);
            sycl::free(send, queues[i]);
            sycl::free(recv, queues[i]);
        });
    }
    for (auto& thread : threads) thread.join();

    int all = 1;
    for (int i = 0; i < ndev; ++i) {
        std::printf("[%d] comm[%d] %s\n", rank, i, ok[i] ? "OK" : "BAD");
        all &= ok[i];
    }
    std::printf("[%d] RESULT %s\n", rank, all ? "PASS" : "FAIL");
    std::fflush(stdout);

    MPI_Finalize();
    return all ? 0 : 1;
}
