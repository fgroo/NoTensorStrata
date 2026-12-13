// include/strata/inkling2/filemap.hpp - windows-prep: the inkling2 host loaders (dflash2, dspark,
// weights) were written against POSIX open/fstat/mmap directly, which MSVC cannot compile. This
// header carries the platform split: on POSIX it only pulls the loader's original headers (the
// guarded sites in the loaders compile the pre-existing code verbatim); on Windows it provides the
// CreateFileMapping/MapViewOfFile twins the guarded sites call.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::inkling2 {

#ifdef _WIN32

// Read a whole file. false + reason in err on any failure.
inline bool read_whole_file(const std::string& path, std::string& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); err = "cannot seek " + path; return false; }
    const long n = std::ftell(f);
    if (n < 0) { std::fclose(f); err = "cannot size " + path; return false; }
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t) n);
    const size_t got = n ? std::fread(out.data(), 1, (size_t) n, f) : 0;
    std::fclose(f);
    if ((long) got != n) { err = "cannot read " + path; return false; }
    return true;
}

// Map a file read-only. expect_bytes != 0 requires the file to be exactly that large; actual (when
// non-null) receives the mapped size. *section holds the mapping's handle and must be passed back
// to unmap_file_readonly.
inline void* map_file_readonly(const std::string& path, uint64_t expect_bytes, uint64_t* actual,
                               std::string& err, void** section) {
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { err = "cannot open " + path; return nullptr; }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(fh, &size) || size.QuadPart <= 0) {
        CloseHandle(fh);
        err = "cannot size " + path;
        return nullptr;
    }
    if (expect_bytes && (uint64_t) size.QuadPart != expect_bytes) {
        CloseHandle(fh);
        err = "size " + std::to_string(size.QuadPart) + " != " + std::to_string(expect_bytes) +
              " (" + path + ")";
        return nullptr;
    }
    HANDLE sec = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(fh);  // the section keeps the file's pages alive
    if (!sec) { err = "CreateFileMapping failed for " + path; return nullptr; }
    void* m = MapViewOfFile(sec, FILE_MAP_READ, 0, 0, 0);
    if (!m) { CloseHandle(sec); err = "MapViewOfFile failed for " + path; return nullptr; }
    if (actual) *actual = (uint64_t) size.QuadPart;
    *section = sec;
    return m;
}

// Unmap a view from map_file_readonly and close its section.
inline void unmap_file_readonly(void* view, void*& section) {
    if (view) UnmapViewOfFile(view);
    if (section) { CloseHandle((HANDLE) section); section = nullptr; }
}

#endif  // _WIN32

}  // namespace strata::inkling2
