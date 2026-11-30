#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static bool is_image_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp");
}

static uint64_t hash_file_fnv1a(const std::string& path, bool& ok) {
    ok = false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return 0;
    }
    constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
    constexpr uint64_t FNV_PRIME  = 1099511628211ULL;
    uint64_t h = FNV_OFFSET;

    char buf[65536];
    while (ifs.good()) {
        ifs.read(buf, sizeof(buf));
        std::streamsize n = ifs.gcount();
        for (std::streamsize i = 0; i < n; ++i) {
            h ^= static_cast<uint8_t>(buf[i]);
            h *= FNV_PRIME;
        }
    }
    ok = true;
    return h;
}

static std::vector<std::string> collect_files(const std::vector<std::string>& dirs) {
    std::vector<std::string> files;
    for (const auto& d : dirs) {
        if (!fs::exists(d)) continue;
        for (const auto& entry : fs::recursive_directory_iterator(
                 d, fs::directory_options::skip_permission_denied)) {
            if (entry.is_regular_file() && is_image_ext(entry.path())) {
                files.push_back(entry.path().string());
            }
        }
    }
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    return files;
}

static size_t count_unique_hashes(const std::vector<uint64_t>& hashes) {
    std::unordered_set<uint64_t> seen;
    seen.reserve(hashes.size() * 2 + 1);
    for (uint64_t h : hashes) {
        seen.insert(h);
    }
    return seen.size();
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    std::vector<std::string> target_dirs;
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            target_dirs.emplace_back(argv[i]);
        }
    } else {
        target_dirs = {"extracted_frames_clean", "dataset_split"};
    }

    std::vector<std::string> files;
    if (rank == 0) {
        files = collect_files(target_dirs);
    }

    int total_files = static_cast<int>(files.size());
    MPI_Bcast(&total_files, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (total_files == 0) {
        if (rank == 0) {
            std::cerr << "No image files found in target directories.\n";
        }
        MPI_Finalize();
        return 1;
    }

    std::vector<int> lengths(total_files, 0);
    std::string flat_paths;
    if (rank == 0) {
        size_t total_chars = 0;
        for (int i = 0; i < total_files; ++i) {
            lengths[i] = static_cast<int>(files[i].size());
            total_chars += files[i].size();
        }
        flat_paths.reserve(total_chars);
        for (const auto& s : files) {
            flat_paths += s;
        }
    }

    MPI_Bcast(lengths.data(), total_files, MPI_INT, 0, MPI_COMM_WORLD);
    int flat_len = static_cast<int>(flat_paths.size());
    MPI_Bcast(&flat_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        flat_paths.resize(flat_len);
    }
    MPI_Bcast(flat_paths.data(), flat_len, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        files.resize(total_files);
        size_t offset = 0;
        for (int i = 0; i < total_files; ++i) {
            files[i] = flat_paths.substr(offset, lengths[i]);
            offset += lengths[i];
        }
    }

    // 1. Sequential baseline (rank 0)
    double seq_sec = 0.0;
    if (rank == 0) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t> hashes(total_files, 0);
        for (int i = 0; i < total_files; ++i) {
            bool ok = false;
            hashes[i] = hash_file_fnv1a(files[i], ok);
        }
        size_t u_seq = count_unique_hashes(hashes);
        auto t1 = std::chrono::steady_clock::now();
        seq_sec = std::chrono::duration<double>(t1 - t0).count();
        (void)u_seq;
    }

    // 2. OpenMP only (rank 0)
    double omp_sec = 0.0;
    if (rank == 0) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t> hashes(total_files, 0);
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < total_files; ++i) {
            bool ok = false;
            hashes[i] = hash_file_fnv1a(files[i], ok);
        }
        size_t u_omp = count_unique_hashes(hashes);
        auto t1 = std::chrono::steady_clock::now();
        omp_sec = std::chrono::duration<double>(t1 - t0).count();
        (void)u_omp;
    }

    // 3. Hybrid MPI + OpenMP
    MPI_Barrier(MPI_COMM_WORLD);
    auto h_t0 = std::chrono::steady_clock::now();

    int base_chunk = total_files / world_size;
    int rem = total_files % world_size;
    int start_idx = rank * base_chunk + std::min(rank, rem);
    int end_idx = start_idx + base_chunk + (rank < rem ? 1 : 0);
    int local_n = std::max(0, end_idx - start_idx);

    std::vector<uint64_t> local_hashes(local_n, 0);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < local_n; ++j) {
        bool ok = false;
        local_hashes[j] = hash_file_fnv1a(files[start_idx + j], ok);
    }

    std::vector<int> recvcounts(world_size, 0);
    std::vector<int> displs(world_size, 0);
    if (rank == 0) {
        int running_disp = 0;
        for (int r = 0; r < world_size; ++r) {
            int r_start = r * base_chunk + std::min(r, rem);
            int r_end = r_start + base_chunk + (r < rem ? 1 : 0);
            recvcounts[r] = std::max(0, r_end - r_start);
            displs[r] = running_disp;
            running_disp += recvcounts[r];
        }
    }

    std::vector<uint64_t> all_hashes;
    if (rank == 0) {
        all_hashes.resize(total_files, 0);
    }

    MPI_Gatherv(local_hashes.data(), local_n, MPI_UINT64_T,
                all_hashes.data(), recvcounts.data(), displs.data(), MPI_UINT64_T,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto h_t1 = std::chrono::steady_clock::now();
    double hybrid_sec = std::chrono::duration<double>(h_t1 - h_t0).count();

    if (rank == 0) {
        size_t final_unique = count_unique_hashes(all_hashes);
        size_t dup_count = static_cast<size_t>(total_files) - final_unique;
        int omp_threads = omp_get_max_threads();

        std::cout << "\n=== Pothik Frame Deduplication Benchmark (MPI + OpenMP) ===\n";
        std::cout << "Total frames scanned : " << total_files << "\n";
        std::cout << "Unique frames        : " << final_unique << "\n";
        std::cout << "Duplicate frames     : " << dup_count << "\n";
        std::cout << "MPI ranks            : " << world_size << "\n";
        std::cout << "OpenMP max threads   : " << omp_threads << "\n\n";

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Sequential Time      : " << seq_sec << " s (" << (total_files / seq_sec) << " frames/s)\n";
        std::cout << "OpenMP Only Time     : " << omp_sec << " s (" << (total_files / omp_sec)
                  << " frames/s, Speedup: " << (seq_sec / omp_sec) << "x)\n";
        std::cout << "MPI+OpenMP Time      : " << hybrid_sec << " s (" << (total_files / hybrid_sec)
                  << " frames/s, Speedup: " << (seq_sec / hybrid_sec) << "x)\n";
    }

    MPI_Finalize();
    return 0;
}
