// include/strata/artifact/rad_reader.hpp -- Stage 1 of the .rad container reader: header-only,
// CPU-only, zero-copy. The format is opengfx1030/radiance's abi/rad_format.h (Apache-2.0, see
// notices/RADIANCE-APACHE-2.0.txt); this file re-expresses the donor's open-time validation
// (core/format/radfile.cpp RadFile::validate :210-536, index_experts :543-706) in the style of
// strata/artifact/gguf_reader.hpp: a constructor that mmaps (or reads) and throws
// std::runtime_error("rad: ...") naming the offending field and offset, then plain accessors with
// no further checks. Everything the header claims is untrusted until validate() has run.
//
// What is refused, by name: any version but RAD_FORMAT_VER, any encoding that fails
// rad_enc_valid, every scheme but "plain" and "affine" (trellis, IQR-V2..V4 are quantiser-private
// and out of scope), and -- at dequant time, see rad_dequant.hpp -- the "perm"/"givens" transforms.
#pragma once

#include "strata/artifact/rad/rad_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <memory>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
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

namespace strata::rad {

// The one error type this reader throws; `what()` always starts with "rad: ".
struct Error : std::runtime_error {
    explicit Error(const std::string& what) : std::runtime_error("rad: " + what) {}
};

/* ================================================================== view types
 * Zero-copy: every struct below points into the mapped (or caller-owned) bytes and is valid for
 * the RadFile's lifetime. Field names follow RadFileEntry so a reader of the donor's radfile.h is
 * at home. */

struct PlaneView {
    uint64_t offset = 0;        // from file start, RAD_ALIGN_SUB-aligned
    uint64_t bytes = 0;
    const uint8_t* data = nullptr;
    const RadEncPlane* desc = nullptr;   // the encoding's plane k, its dtype/block/extents
};

struct EntryView {
    std::string_view name;
    std::string_view quantizer;
    std::string_view options;
    uint32_t enc = 0;
    uint32_t rank = 0;
    const int64_t* shape = nullptr;      // rank entries
    int32_t layer = -1, expert = -1, slot = -1;
    uint32_t n_planes = 0;
    uint64_t plane_first = 0;
    uint64_t offset = 0;                 // first byte, RAD_ALIGN_UNIT-aligned
    uint64_t bytes = 0;
    uint64_t dir_index = 0;
    const RadFileEntry* raw = nullptr;
    // Plane k in encoding order (k < n_planes, checked at open; no bound check here).
    PlaneView plane(uint32_t k) const {
        PlaneView p;
        p.offset = planes_[k].offset;
        p.bytes = planes_[k].bytes;
        p.data = base_ + p.offset;
        p.desc = &enc_->plane[k];
        return p;
    }
    const RadEncoding& encoding() const { return *enc_; }
    // The [rows, cols] a TILED plane's element covers are derived from shape the way the donor's
    // rad_enc_view does (rad_encoding.h:261-272).
    void view(int64_t* rows, int64_t* cols) const { rad_enc_view(rank, shape, rows, cols); }

private:
    friend class RadFile;
    const RadFilePlane* planes_ = nullptr;
    const RadEncoding* enc_ = nullptr;
    const uint8_t* base_ = nullptr;
};

struct MetaView {
    std::string_view key;
    uint32_t type = 0;         // RAD_P_INT | RAD_P_STR | RAD_KV_F64
    int64_t i = 0;
    double f = 0.0;
    std::string_view s;
};

// One layer's expert run, re-walked and verified at open the way the donor's index_experts does
// (radfile.cpp:543-706): experts 0..n-1 in directory order, each one's slots 0..n-1, no expert
// overlapping the one before it. Sizes and encodings may differ expert to expert (a mixed-rate
// table); a layer gets a stride only when every expert is one layout.
struct ExpertGroup {
    int32_t layer = -1;
    int32_t n_expert = 0;
    int32_t n_slot = 0;
    int64_t first_index = 0;          // directory index of (expert 0, slot 0)
    uint64_t base = 0;                // file offset of expert 0's first byte
    uint64_t stride = 0;              // bytes between consecutive experts; 0 when they differ
    uint64_t unit_bytes = 0;          // expert 0's payload: every slot's every plane
    uint64_t slot_off[8] = {0};
    uint64_t slot_bytes[8] = {0};
    std::vector<uint64_t> expert_off;
    std::vector<uint64_t> expert_unit;
    bool uniform() const { return stride != 0; }
};

/* ================================================================== the file */
class RadFile {
public:
    // Open from a path: read-only mmap on Linux, a file mapping on Windows. Throws Error.
    static std::unique_ptr<RadFile> open(const std::string& path) { return std::unique_ptr<RadFile>(new RadFile(path)); }
    // Open over bytes the caller owns (a span, a socket buffer, a test fixture). The bytes must
    // outlive the RadFile. Throws Error on the same terms as open().
    static std::unique_ptr<RadFile> from_buffer(const uint8_t* data, size_t size) {
        return std::unique_ptr<RadFile>(new RadFile(data, size));
    }
    static std::unique_ptr<RadFile> from_buffer(std::span<const uint8_t> b) { return from_buffer(b.data(), b.size()); }
    static std::unique_ptr<RadFile> from_buffer(std::span<const std::byte> b) {
        return from_buffer(reinterpret_cast<const uint8_t*>(b.data()), b.size());
    }

    // Not copyable or movable: every EntryView holds pointers into this object's vectors.
    RadFile(const RadFile&) = delete;
    RadFile& operator=(const RadFile&) = delete;
    RadFile(RadFile&&) = delete;
    RadFile& operator=(RadFile&&) = delete;
    ~RadFile() { close(); }

    // ---- header
    const RadFileHeader& header() const { return *hdr_; }
    uint32_t version() const { return hdr_->version; }
    uint64_t file_bytes() const { return hdr_->file_bytes; }      // may be < size() after an in-place append
    uint64_t size() const { return size_; }                        // the bytes actually mapped
    const std::string& path() const { return path_; }
    bool is_mapped() const { return owns_; }
    std::string_view arch_id() const { return str(hdr_->arch_id); }
    std::string_view model_name() const { return str(hdr_->model_name); }
    std::string_view quant() const { return str(hdr_->quant); }
    std::string_view recipe() const { return str(hdr_->recipe); }
    std::string_view created_by() const { return str(hdr_->created_by); }

    // ---- strings: offset into the blob; every offset the file names was checked at open, and the
    // blob's last byte is NUL, so a NUL is always found before the blob ends.
    std::string_view str(rad_stroff off) const {
        const char* p = strbase_ + off;
        return std::string_view(p, std::strlen(p));
    }
    uint64_t string_blob_offset() const { return hdr_->str_off; }
    uint64_t string_blob_bytes() const { return hdr_->str_bytes; }

    // ---- metadata (RadFileKV rows, in file order)
    uint64_t meta_count() const { return hdr_->meta_count; }
    MetaView meta(uint64_t i) const {
        const RadFileKV& k = meta_[i];
        MetaView m;
        m.key = str(k.key);
        m.type = k.type;
        if (k.type == RAD_KV_F64) m.f = k.v.f;
        else if (k.type == RAD_P_STR) m.s = str(k.v.s);
        else m.i = k.v.i;
        return m;
    }
    bool meta_get(std::string_view key, MetaView* out = nullptr) const {
        for (uint64_t i = 0; i < hdr_->meta_count; ++i)
            if (str(meta_[i].key) == key) {
                if (out) *out = meta(i);
                return true;
            }
        return false;
    }
    bool get_i(const char* key, int64_t* out) const {
        MetaView m;
        if (!meta_get(key, &m) || m.type != RAD_P_INT) return false;
        if (out) *out = m.i;
        return true;
    }
    bool get_f(const char* key, double* out) const {
        MetaView m;
        if (!meta_get(key, &m)) return false;
        if (m.type == RAD_KV_F64) { if (out) *out = m.f; return true; }
        if (m.type == RAD_P_INT) { if (out) *out = (double)m.i; return true; }
        return false;
    }
    // The string under `key`, or nullptr -- the donor's get_s(key, nullptr).
    const char* get_s(const char* key) const {
        MetaView m;
        if (!meta_get(key, &m) || m.type != RAD_P_STR) return nullptr;
        return m.s.data();
    }

    // ---- encodings
    uint64_t encoding_count() const { return hdr_->enc_count; }
    const RadEncoding& encoding(uint64_t i) const { return encs_[i]; }
    // Canonical spelling, the donor's rad_enc_format (rad_encoding.h:446-484): e.g.
    // "i8*u8[1x256]*bf16[1x*]/fwht128". Always terminated; truncated to fit.
    std::string encoding_name(uint64_t i) const { return enc_name(encs_[i]); }
    static std::string enc_name(const RadEncoding& e) {
        char buf[512];
        rad_enc_format(&e, buf, sizeof buf);
        return buf;
    }
    // True when the reference decoder handles this scheme: "plain" or "affine" (rad_encoding.h:38-56).
    // False for a quantiser's own scheme ("trellis", ...): those entries open and list, and
    // decode_rows refuses them by name.
    static bool scheme_is_decodable(const RadEncoding& e) {
        return rad_enc_is(&e, "plain") || rad_enc_is(&e, "affine");
    }

    // ---- directory
    uint64_t entry_count() const { return hdr_->dir_count; }
    // Encodings whose scheme this reader cannot decode (listed; refused per entry by decode_rows).
    uint64_t undecodable_encodings() const { return undecodable_; }
    EntryView entry(uint64_t i) const { return make_entry(i); }
    // Directory row by name; the directory was checked for duplicates at open, so this is unique.
    const EntryView* find_entry(std::string_view name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second];
    }
    // Expert slot (expert, slot) of a layer's run; nullptr when there is no such group.
    const EntryView* expert_entry(int32_t layer, int32_t expert, int32_t slot) const {
        const ExpertGroup* g = group_for_layer(layer);
        if (!g || expert < 0 || expert >= g->n_expert || slot < 0 || slot >= g->n_slot) return nullptr;
        return &entries_[(size_t)g->first_index + (size_t)expert * g->n_slot + slot];
    }
    uint64_t plane_count() const { return hdr_->plane_count; }
    const RadFilePlane& plane_raw(uint64_t i) const { return planes_[i]; }
    const uint8_t* data() const { return base_ + hdr_->data_off; }
    uint64_t data_offset() const { return hdr_->data_off; }
    uint64_t data_bytes() const { return hdr_->data_bytes; }

    // ---- expert runs
    size_t group_count() const { return groups_.size(); }
    const ExpertGroup& group(size_t i) const { return groups_[i]; }
    const ExpertGroup* group_for_layer(int32_t layer) const {
        for (const auto& g : groups_) if (g.layer == layer) return &g;
        return nullptr;
    }

    // ---- vocab
    bool has_vocab() const { return vocab_ != nullptr; }
    const RadVocabHeader& vocab() const { return *vocab_; }
    // The second (aux) vocab section, or nullptr when the file has none.
    const RadVocabHeader* aux_vocab() const { return aux_vocab_; }
    std::string_view chat_template() const {
        return vocab_ ? str(vocab_->chat_template) : std::string_view();
    }
    // Token text by id; the offset of every token was checked at open.
    std::string_view token_text(uint32_t id) const { return str(tok_text_[id]); }
    uint32_t n_tokens() const { return vocab_ ? vocab_->n_tokens : 0; }

private:
    explicit RadFile(const std::string& path) : path_(path), owns_(true) {
        try { open_path(); }
        catch (...) { close(); throw; }
    }
    RadFile(const uint8_t* data, size_t size) : base_(data), size_(size), owns_(false) {
        validate();
        build_index();
    }

    void open_path() {
#ifdef _WIN32
        HANDLE h = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw Error("cannot open " + path_);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li)) { CloseHandle(h); throw Error("cannot size " + path_); }
        size_ = (uint64_t)li.QuadPart;
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) { CloseHandle(h); throw Error("CreateFileMapping failed for " + path_); }
        void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!p) { CloseHandle(m); CloseHandle(h); throw Error("MapViewOfFile failed for " + path_); }
        file_ = h; map_ = m; base_ = (const uint8_t*)p;
#else
        // mmap of a zero-length file fails with EINVAL; a header cannot fit anyway, so let the
        // size check below produce the precise message rather than a mapping error.
        int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw Error("cannot open " + path_ + ": " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); throw Error("fstat failed for " + path_); }
        if (!S_ISREG(st.st_mode)) { ::close(fd); throw Error(path_ + " is not a regular file"); }
        size_ = (uint64_t)st.st_size;
        if (size_ < sizeof(RadFileHeader)) {
            ::close(fd);
            throw Error(path_ + ": " + std::to_string(size_) + " bytes is shorter than a .rad header ("
                        + std::to_string(sizeof(RadFileHeader)) + ")");
        }
        void* p = ::mmap(nullptr, (size_t)size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); throw Error("mmap failed for " + path_ + ": " + std::strerror(errno)); }
        base_ = (const uint8_t*)p;
        fd_ = fd;
#endif
        try {
            validate();
            build_index();
        } catch (...) { close(); throw; }
    }

    void close() {
#ifdef _WIN32
        if (base_ && owns_) UnmapViewOfFile(base_);
        if (map_) CloseHandle(map_);
        if (file_) CloseHandle(file_);
        map_ = nullptr; file_ = nullptr;
#else
        if (base_ && owns_) ::munmap((void*)base_, (size_t)size_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        base_ = nullptr; size_ = 0; hdr_ = nullptr;
        meta_ = nullptr; dir_ = nullptr; planes_ = nullptr; encs_ = nullptr; prof_ = nullptr;
        strbase_ = nullptr; str_bytes_ = 0; vocab_ = aux_vocab_ = nullptr; tok_text_ = nullptr;
        entries_.clear(); by_name_.clear(); groups_.clear();
    }
    EntryView make_entry(uint64_t i) const {
        const RadFileEntry& e = dir_[i];
        EntryView v;
        v.name = str(e.name);
        v.quantizer = str(e.quantizer);
        v.options = str(e.options);
        v.enc = e.enc; v.rank = e.rank; v.shape = e.shape;
        v.layer = e.layer; v.expert = e.expert; v.slot = e.slot;
        v.n_planes = e.n_planes; v.plane_first = e.plane_first;
        v.offset = e.offset; v.bytes = e.bytes; v.dir_index = i; v.raw = &e;
        v.planes_ = planes_ + e.plane_first;
        v.enc_ = &encs_[e.enc];
        v.base_ = base_;
        return v;
    }

    /* Every header offset and count is untrusted until this has run; nothing later re-checks.
     * Mirrors radfile.cpp:210-536 in the donor's order, with the same messages' content. */
    void validate() {
        if (size_ < sizeof(RadFileHeader))
            throw Error(path_name() + ": " + std::to_string(size_) + " bytes is shorter than a .rad header ("
                        + std::to_string(sizeof(RadFileHeader)) + ")");
        hdr_ = reinterpret_cast<const RadFileHeader*>(base_);
        if (hdr_->magic != RAD_MAGIC)
            throw Error(path_name() + ": not a .rad container (magic " + hex(hdr_->magic) + ", expected "
                        + hex(RAD_MAGIC) + ")");
        if (hdr_->version != RAD_FORMAT_VER)
            throw Error(path_name() + ": .rad version " + std::to_string(hdr_->version)
                        + ", and this reader reads only " + std::to_string(RAD_FORMAT_VER)
                        + ", which holds encodings rather than kernel layouts -- convert it again with rad-convert");
        if (hdr_->file_bytes > size_)
            throw Error(path_name() + ": header claims " + std::to_string(hdr_->file_bytes) + " bytes, the file is "
                        + std::to_string(size_) + " -- truncated");

        const uint64_t n = size_;
        auto span_ok = [&](uint64_t off, uint64_t bytes) {
            return bytes == 0 ? off <= n : (off <= n && bytes <= n - off);
        };
        // Check tables by count, never by count * sizeof: an untrusted uint64 count can wrap the
        // product while the loops iterate the count. Divide into the remaining space instead
        // (radfile.cpp:234-240).
        auto span_n = [&](uint64_t off, uint64_t count, uint64_t elem) {
            if (count == 0) return off <= n;
            return off <= n && count <= (n - off) / elem;
        };
        auto need = [&](bool ok, const char* what) {
            if (!ok) throw Error(path_name() + ": " + what + " lies outside the " + std::to_string(size_) + "-byte file");
        };
        auto aligned = [&](uint64_t off, uint64_t count, size_t align, const char* what) {
            if (count != 0 && off % align != 0)
                throw Error(path_name() + ": " + what + " starts at " + std::to_string(off) + ", which is not "
                            + std::to_string(align) + "-aligned");
        };

        if (!span_ok(hdr_->str_off, hdr_->str_bytes)) throw Error(path_name() + ": the string blob lies outside the " + std::to_string(size_) + "-byte file");
        if (hdr_->str_bytes == 0 || base_[hdr_->str_off + hdr_->str_bytes - 1] != 0)
            throw Error(path_name() + ": the string blob is empty or its last byte is not NUL, so a string offset "
                        "near its end would read off the end of the mapping");
        str_bytes_ = hdr_->str_bytes;

        need(span_n(hdr_->meta_off, hdr_->meta_count, sizeof(RadFileKV)), "the metadata table");
        need(span_n(hdr_->dir_off, hdr_->dir_count, sizeof(RadFileEntry)), "the weight directory");
        need(span_n(hdr_->plane_off, hdr_->plane_count, sizeof(RadFilePlane)), "the plane table");
        need(span_n(hdr_->enc_off, hdr_->enc_count, sizeof(RadEncoding)), "the encoding table");
        need(span_n(hdr_->prof_off, hdr_->prof_count, sizeof(RadFileProfile)), "the expert profile");
        need(span_ok(hdr_->vocab_off, hdr_->vocab_bytes), "the vocab section");
        need(span_ok(hdr_->aux_vocab_off, hdr_->aux_vocab_bytes), "the second vocab section");
        need(span_ok(hdr_->data_off, hdr_->data_bytes), "the data blob");

        if (hdr_->data_bytes && (hdr_->data_off % RAD_ALIGN_POOL) != 0)
            throw Error(path_name() + ": the data blob starts at " + std::to_string(hdr_->data_off) + ", which is not "
                        + std::to_string(RAD_ALIGN_POOL) + "-aligned -- it could not be mapped with huge pages");

        aligned(hdr_->meta_off, hdr_->meta_count, alignof(RadFileKV), "the metadata table");
        aligned(hdr_->dir_off, hdr_->dir_count, alignof(RadFileEntry), "the weight directory");
        aligned(hdr_->plane_off, hdr_->plane_count, alignof(RadFilePlane), "the plane table");
        aligned(hdr_->enc_off, hdr_->enc_count, alignof(RadEncoding), "the encoding table");
        aligned(hdr_->prof_off, hdr_->prof_count, alignof(RadFileProfile), "the expert profile");

        strbase_ = reinterpret_cast<const char*>(base_ + hdr_->str_off);
        meta_ = reinterpret_cast<const RadFileKV*>(base_ + hdr_->meta_off);
        dir_ = reinterpret_cast<const RadFileEntry*>(base_ + hdr_->dir_off);
        planes_ = reinterpret_cast<const RadFilePlane*>(base_ + hdr_->plane_off);
        encs_ = reinterpret_cast<const RadEncoding*>(base_ + hdr_->enc_off);
        prof_ = reinterpret_cast<const RadFileProfile*>(base_ + hdr_->prof_off);

        for (uint64_t i = 0; i < hdr_->prof_count; ++i) {
            const RadFileProfile& p = prof_[i];
            if (!std::isfinite(p.share) || p.share < 0.0f)
                throw Error(path_name() + ": profile entry #" + std::to_string(i) + " has an invalid share");
            if (p.layer < 0 || p.layer >= (1 << 20) || p.expert < 0 || p.expert >= (1 << 20))
                throw Error(path_name() + ": profile entry #" + std::to_string(i) + " has out-of-range layer/expert ("
                            + std::to_string(p.layer) + ", " + std::to_string(p.expert) + ")");
        }

        auto str_ok = [&](rad_stroff o) { return o < str_bytes_; };
        if (!str_ok(hdr_->arch_id) || !str_ok(hdr_->model_name) || !str_ok(hdr_->quant) ||
            !str_ok(hdr_->recipe) || !str_ok(hdr_->created_by))
            throw Error(path_name() + ": a header string offset points outside the string blob");
        for (uint64_t i = 0; i < hdr_->meta_count; ++i)
            if (!str_ok(meta_[i].key) || (meta_[i].type == RAD_P_STR && !str_ok(meta_[i].v.s)))
                throw Error(path_name() + ": metadata row " + std::to_string(i)
                            + " has a string offset outside the string blob");

        // Refuse an encoding the core cannot read here, by index (radfile.cpp:330-352): NUL
        // termination on every fixed string, then the donor's own rad_enc_valid. Then refuse every
        // scheme but plain/affine by NAME: the core decodes nothing else, and we will not guess.
        for (uint64_t i = 0; i < hdr_->enc_count; ++i) {
            const RadEncoding& e = encs_[i];
            if (e.n_planes < 1 || e.n_planes > RAD_ENC_MAX_PLANES || e.scheme[RAD_ENC_STR - 1] ||
                e.transform[RAD_ENC_STR - 1])
                throw Error(path_name() + ": encoding " + std::to_string(i) + " is not one the core can read");
            for (int k = 0; k < e.n_planes; ++k)
                if (e.plane[k].role[RAD_ENC_STR - 1])
                    throw Error(path_name() + ": encoding " + std::to_string(i) + "'s plane " + std::to_string(k)
                                + " has an unterminated role");
            if (!rad_enc_valid(&e))
                throw Error(path_name() + ": encoding " + std::to_string(i) + " ('"
                            + std::string(e.scheme, strnlen(e.scheme, RAD_ENC_STR)) + "') is not well formed");
            // A quantiser's own scheme ("trellis", IQR-V2..V4) is NOT an open error: real packs mix it with
            // plain/affine weights. Such entries are listed and refused per entry by decode_rows (Stage 2 adds
            // the trellis decoder); undecodable_encodings() counts them.
            if (!scheme_is_decodable(e)) ++undecodable_;
        }

        for (uint64_t i = 0; i < hdr_->dir_count; ++i) {
            const RadFileEntry& e = dir_[i];
            std::string name(str(e.name));
            if (!str_ok(e.name) || !str_ok(e.quantizer) || !str_ok(e.options))
                throw Error(path_name() + ": directory row " + std::to_string(i)
                            + " has a string offset outside the string blob");
            if (e.rank == 0 || e.rank > RAD_MAX_RANK)
                throw Error(path_name() + ": '" + name + "' has rank " + std::to_string(e.rank) + "; the ABI allows 1.."
                            + std::to_string(RAD_MAX_RANK));
            for (uint32_t d = 0; d < e.rank; ++d)
                if (e.shape[d] <= 0)
                    throw Error(path_name() + ": '" + name + "' has extent " + std::to_string(e.shape[d])
                                + " in dim " + std::to_string(d));
            if (!span_ok(e.offset, e.bytes))
                throw Error(path_name() + ": '" + name + "' spans [" + std::to_string(e.offset) + ", "
                            + std::to_string(e.offset + e.bytes) + ") which is outside the " + std::to_string(size_)
                            + "-byte file -- truncated");
            if (e.bytes && (e.offset % RAD_ALIGN_UNIT) != 0)
                throw Error(path_name() + ": '" + name + "' starts at " + std::to_string(e.offset) + ", not "
                            + std::to_string(RAD_ALIGN_UNIT) + "-aligned -- a transfer of it would straddle a page boundary needlessly");
            if (e.enc >= hdr_->enc_count)
                throw Error(path_name() + ": '" + name + "' names encoding " + std::to_string(e.enc) + " of "
                            + std::to_string(hdr_->enc_count));
            const RadEncoding& enc = encs_[e.enc];
            if (e.n_planes != (uint32_t)enc.n_planes || e.plane_first > hdr_->plane_count ||
                e.n_planes > hdr_->plane_count - e.plane_first)
                throw Error(path_name() + ": '" + name + "' names " + std::to_string(e.n_planes) + " planes from "
                            + std::to_string(e.plane_first) + " of " + std::to_string(hdr_->plane_count)
                            + " for an encoding of " + std::to_string(enc.n_planes));
            // Every plane is exactly its encoding's size and inside its entry, so readers slice
            // planes by arithmetic and the mover treats the entry as one span.
            int64_t rows = 1, cols = e.shape[e.rank - 1];
            for (uint32_t d = 0; d + 1 < e.rank; ++d)
                if (mul_overflow(rows, e.shape[d], &rows))
                    throw Error(path_name() + ": '" + name + "' shape overflows int64");
            if (rows <= 0 || cols <= 0)
                throw Error(path_name() + ": '" + name + "' has non-positive view [" + std::to_string(rows) + ", "
                            + std::to_string(cols) + "]");
            for (uint32_t k = 0; k < e.n_planes; ++k) {
                const RadFilePlane& p = planes_[e.plane_first + k];
                const RadEncPlane& ep = enc.plane[k];
                int64_t pr = 0, pc = 0;
                if (ep.kind == RAD_PLANE_TABLE) {
                    pr = ep.extent[0];
                    pc = ep.extent[1];
                } else {
                    const int64_t b0 = ep.block[0], b1 = ep.block[1];
                    if (b0 < 0 || b1 < 0)
                        throw Error(path_name() + ": '" + name + "' plane " + std::to_string(k) + " has negative block size");
                    int64_t n0 = 0, n1 = 0;
                    if (b0 == 0) pr = 1;
                    else if (add_overflow(rows, b0 - 1, &n0))
                        throw Error(path_name() + ": '" + name + "' plane " + std::to_string(k) + " row count overflows");
                    else pr = n0 / b0;
                    if (b1 == 0) pc = 1;
                    else if (add_overflow(cols, b1 - 1, &n1))
                        throw Error(path_name() + ": '" + name + "' plane " + std::to_string(k) + " col count overflows");
                    else pc = n1 / b1;
                }
                const int64_t bits = rad_dtype_bits(ep.dtype);
                int64_t rbits = 0, rbits7 = 0, want = 0;
                if (pr < 0 || pc < 0 || bits <= 0 || mul_overflow(bits, pc, &rbits) ||
                    add_overflow(rbits, 7, &rbits7) || mul_overflow(pr, rbits7 / 8, &want) ||
                    (int64_t)p.bytes != want || p.offset % RAD_ALIGN_SUB != 0 || p.offset < e.offset ||
                    p.offset - e.offset > e.bytes || p.bytes > e.bytes - (p.offset - e.offset))
                    throw Error(path_name() + ": '" + name + "' plane " + std::to_string(k) + " ('"
                                + std::string(ep.role, strnlen(ep.role, RAD_ENC_STR)) + "') is " + std::to_string(p.bytes)
                                + " bytes at " + std::to_string(p.offset) + "; its encoding over [" + std::to_string(rows)
                                + ", " + std::to_string(cols) + "] makes it " + std::to_string(want) + ", "
                                + std::to_string(RAD_ALIGN_SUB) + "-aligned inside [" + std::to_string(e.offset) + ", "
                                + std::to_string(e.offset + e.bytes) + ")");
            }
        }

        read_vocab(hdr_->vocab_off, hdr_->vocab_bytes, "vocab", &vocab_);
        read_vocab(hdr_->aux_vocab_off, hdr_->aux_vocab_bytes, "second vocab", &aux_vocab_);
    }

    void read_vocab(uint64_t voff, uint64_t vbytes, const char* what, const RadVocabHeader** out) {
        *out = nullptr;
        if (vbytes == 0) return;
        if (vbytes < sizeof(RadVocabHeader))
            throw Error(path_name() + ": the " + what + " section is " + std::to_string(vbytes) + " bytes, shorter than its own header ("
                        + std::to_string(sizeof(RadVocabHeader)) + ")");
        if (voff % alignof(RadVocabHeader) != 0)
            throw Error(path_name() + ": the " + what + " section starts at " + std::to_string(voff) + ", which is not "
                        + std::to_string(alignof(RadVocabHeader)) + "-aligned");
        const RadVocabHeader* v = reinterpret_cast<const RadVocabHeader*>(base_ + voff);
        // Offset 0 means an optional array is absent. Token texts, merges and steps are not optional.
        auto arr_ok = [&](uint64_t off, uint64_t bytes, size_t align, bool optional) {
            if (bytes == 0) return true;
            if (off == 0) return optional;
            return off >= voff && off - voff <= vbytes && bytes <= vbytes - (off - voff) && off % align == 0;
        };
        const uint64_t nt = v->n_tokens, nm = v->n_merges, ns = v->n_steps;
        if (!arr_ok(v->tok_text_off, nt * sizeof(rad_stroff), alignof(rad_stroff), false) ||
            !arr_ok(v->tok_score_off, nt * sizeof(float), alignof(float), true) ||
            !arr_ok(v->tok_type_off, nt, 1, true) ||
            !arr_ok(v->merge_off, nm * 2 * sizeof(uint32_t), alignof(uint32_t), false) ||
            !arr_ok(v->step_off, ns * sizeof(RadVocabStep), alignof(RadVocabStep), false))
            throw Error(path_name() + ": the " + what + " section's arrays do not fit inside it, or one is not aligned to its element");
        if (nt && v->tok_text_off) {
            tok_text_ = reinterpret_cast<const rad_stroff*>(base_ + v->tok_text_off);
            for (uint64_t i = 0; i < nt; ++i)
                if (!(tok_text_[i] < str_bytes_))
                    throw Error(path_name() + ": " + what + " token " + std::to_string(i) + " points outside the string blob");
        }
        if (ns && v->step_off) {
            const RadVocabStep* steps = reinterpret_cast<const RadVocabStep*>(base_ + v->step_off);
            for (uint64_t i = 0; i < ns; ++i)
                if (!(steps[i].arg0 < str_bytes_) || !(steps[i].arg1 < str_bytes_))
                    throw Error(path_name() + ": " + what + " step " + std::to_string(i) + " points outside the string blob");
        }
        if (nm && v->merge_off) {
            const uint32_t* merges = reinterpret_cast<const uint32_t*>(base_ + v->merge_off);
            for (uint64_t i = 0; i < nm * 2; ++i)
                if (merges[i] >= nt)
                    throw Error(path_name() + ": " + what + " merge " + std::to_string(i / 2) + " names token "
                                + std::to_string(merges[i]) + " of " + std::to_string(nt));
        }
        if (!(v->chat_template < str_bytes_))
            throw Error(path_name() + ": the " + what + " section's chat template offset is outside the string blob");
        *out = v;
    }

    /* Re-walk each layer's expert run and index it (radfile.cpp:543-706). The walk order is the
     * invariant; everything else it learns is a convenience for the Stage-1b wiring. */
    void index_experts() {
        const int64_t n = (int64_t)hdr_->dir_count;
        int64_t i = 0;
        std::vector<int32_t> seen_layers;
        while (i < n) {
            if (dir_[i].expert < 0) { ++i; continue; }
            const int32_t layer = dir_[i].layer;
            if (std::find(seen_layers.begin(), seen_layers.end(), layer) != seen_layers.end())
                throw Error(path_name() + ": layer " + std::to_string(layer) + "'s experts are not contiguous in the directory");
            seen_layers.push_back(layer);

            ExpertGroup g;
            g.layer = layer;
            g.first_index = i;
            int64_t j = i;
            while (j < n && dir_[j].layer == layer && dir_[j].expert == 0) ++j;
            g.n_slot = (int32_t)(j - i);
            if (g.n_slot <= 0 || g.n_slot > 8)
                throw Error(path_name() + ": layer " + std::to_string(layer) + " expert 0 has " + std::to_string(g.n_slot)
                            + " slots; the directory supports 1..8");
            g.base = dir_[i].offset;
            uint64_t unit_end = g.base;
            for (int32_t s = 0; s < g.n_slot; ++s) {
                const RadFileEntry& e = dir_[i + s];
                if (e.slot != s)
                    throw Error(path_name() + ": layer " + std::to_string(layer) + " expert 0's slots are " + std::to_string(e.slot)
                                + " at position " + std::to_string(s) + " -- the directory must list them 0..n-1 in order");
                if (e.offset < g.base)
                    throw Error(path_name() + ": layer " + std::to_string(layer) + " expert 0 slot " + std::to_string(s)
                                + " is before the expert's base");
                g.slot_off[s] = e.offset - g.base;
                g.slot_bytes[s] = e.bytes;
                unit_end = std::max(unit_end, e.offset + e.bytes);
            }
            g.unit_bytes = unit_end - g.base;
            g.expert_off.push_back(g.base);
            g.expert_unit.push_back(g.unit_bytes);

            int32_t e_id = 1;
            bool one_layout = true;
            uint64_t prev_end = unit_end;
            while (j < n && dir_[j].layer == layer && dir_[j].expert >= 0) {
                if (dir_[j].expert != e_id)
                    throw Error(path_name() + ": layer " + std::to_string(layer) + "'s experts are listed out of order (expected "
                                + std::to_string(e_id) + ", found " + std::to_string(dir_[j].expert) + ")");
                const uint64_t ebase = dir_[j].offset;
                if (ebase < prev_end)
                    throw Error(path_name() + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) + " starts at "
                                + std::to_string(ebase) + ", inside or before the " + std::to_string(prev_end - g.expert_off.back())
                                + " bytes of the expert before it, which run to " + std::to_string(prev_end));
                uint64_t e_end = ebase;
                auto same_shape = [](const RadFileEntry& a, const RadFileEntry& b) {
                    if (a.rank != b.rank) return false;
                    for (uint32_t d = 0; d < a.rank && d < RAD_MAX_RANK; ++d)
                        if (a.shape[d] != b.shape[d]) return false;
                    return true;
                };
                bool same_run = e_id > 0 && j + (int64_t)g.n_slot <= n;
                if (same_run)
                    for (int32_t s = 0; s < g.n_slot && same_run; ++s)
                        same_run = dir_[j + s].enc == dir_[j - g.n_slot + s].enc &&
                                   same_shape(dir_[j + s], dir_[j - g.n_slot + s]);
                for (int32_t s = 0; s < g.n_slot; ++s) {
                    if (j + s >= n || dir_[j + s].layer != layer || dir_[j + s].expert != e_id || dir_[j + s].slot != s)
                        throw Error(path_name() + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id)
                                    + " does not have the same " + std::to_string(g.n_slot) + " slots expert 0 has");
                    const RadFileEntry& e = dir_[j + s];
                    if (e.offset < ebase)
                        throw Error(path_name() + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) + " slot "
                                    + std::to_string(s) + " is before the expert's base");
                    // Uniformity across a run of equal encodings (radfile.cpp:643-674).
                    if (e_id > 0) {
                        const RadFileEntry& pe = dir_[j - g.n_slot + s];
                        const uint64_t pbase = dir_[j - g.n_slot].offset;
                        if (e.enc == pe.enc && same_shape(e, pe)) {
                            bool layout_ok = e.bytes == pe.bytes && e.rank == pe.rank && e.n_planes == pe.n_planes;
                            if (layout_ok && same_run) layout_ok = e.offset - ebase == pe.offset - pbase;
                            for (uint32_t d = 0; layout_ok && d < pe.rank && d < RAD_MAX_RANK; ++d)
                                if (e.shape[d] != pe.shape[d]) layout_ok = false;
                            for (uint32_t p = 0; layout_ok && p < pe.n_planes; ++p) {
                                const RadFilePlane& ep = planes_[e.plane_first + p];
                                const RadFilePlane& rp = planes_[pe.plane_first + p];
                                if (ep.bytes != rp.bytes || ep.offset - e.offset != rp.offset - pe.offset) layout_ok = false;
                            }
                            if (!layout_ok)
                                throw Error(path_name() + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) + " slot "
                                            + std::to_string(s) + " shares expert " + std::to_string(e_id - 1)
                                            + "'s encoding but not its layout, shape, or planes -- experts of one encoding must share a shape and format");
                        }
                    }
                    if (e.offset - ebase != g.slot_off[s] || e.bytes != g.slot_bytes[s] ||
                        e.enc != dir_[g.first_index + s].enc)
                        one_layout = false;
                    e_end = std::max(e_end, e.offset + e.bytes);
                }
                g.expert_off.push_back(ebase);
                g.expert_unit.push_back(e_end - ebase);
                prev_end = e_end;
                j += g.n_slot;
                ++e_id;
            }
            g.n_expert = e_id;
            if (one_layout && g.n_expert > 1) {
                const uint64_t st = g.expert_off[1] - g.base;
                for (int32_t e = 2; e < g.n_expert && one_layout; ++e)
                    if (g.expert_off[(size_t)e] != g.base + (uint64_t)e * st) one_layout = false;
            }
            if (one_layout)
                g.stride = g.n_expert > 1 ? g.expert_off[1] - g.base : align_up((int64_t)g.unit_bytes, RAD_ALIGN_UNIT);
            groups_.push_back(std::move(g));
            i = j;
        }
    }

    // A container that names a weight twice is refused, since find() could return only one of them
    // (radfile.cpp:196-204).
    void build_index() {
        entries_.clear(); by_name_.clear(); groups_.clear();
        entries_.reserve((size_t)hdr_->dir_count);
        for (uint64_t i = 0; i < hdr_->dir_count; ++i) entries_.push_back(make_entry(i));
        index_experts();
        for (uint64_t i = 0; i < hdr_->dir_count; ++i) {
            auto it = by_name_.find(entries_[i].name);
            if (it != by_name_.end())
                throw Error(path_name() + ": '" + std::string(entries_[i].name) + "' is in the directory twice (rows "
                            + std::to_string(it->second) + " and " + std::to_string(i) + "); a lookup by name would serve only the first");
            by_name_.emplace(entries_[i].name, i);
        }
    }

    std::string path_name() const { return path_.empty() ? "buffer" : path_; }
    static std::string hex(uint32_t v) {
        char b[16];
        std::snprintf(b, sizeof b, "%08x", v);
        return b;
    }
    // Checked arithmetic, portable (no __builtin_*_overflow: the engine also builds with MSVC), in
    // the shape of the donor's checked_mul_i64 (encoding.cpp:50-56). Every call site has
    // non-negative operands -- shape extents, dtype bits, element counts -- so a negative one is
    // treated as overflow, which refuses rather than wraps.
    static bool mul_overflow(int64_t a, int64_t b, int64_t* out) {
        if (a < 0 || b < 0) return true;
        if (a == 0 || b == 0) { *out = 0; return false; }
        if (a > std::numeric_limits<int64_t>::max() / b) return true;
        *out = a * b;
        return false;
    }
    static bool add_overflow(int64_t a, int64_t b, int64_t* out) {
        if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) return true;
        *out = a + b;
        return false;
    }
    static uint64_t align_up(int64_t v, uint64_t a) { return ((uint64_t)v + a - 1) / a * a; }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    bool owns_ = false;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const RadFileHeader* hdr_ = nullptr;
    const RadFileKV* meta_ = nullptr;
    const RadFileEntry* dir_ = nullptr;
    const RadFilePlane* planes_ = nullptr;
    const RadEncoding* encs_ = nullptr;
    const RadFileProfile* prof_ = nullptr;
    const char* strbase_ = nullptr;
    uint64_t str_bytes_ = 0;
    const RadVocabHeader* vocab_ = nullptr;
    const RadVocabHeader* aux_vocab_ = nullptr;
    const rad_stroff* tok_text_ = nullptr;
    std::vector<EntryView> entries_;
    uint64_t undecodable_ = 0;   // encodings with a scheme decode_rows refuses
    std::unordered_map<std::string_view, uint64_t> by_name_;
    std::vector<ExpertGroup> groups_;
};

// ifstream fallback: for a platform without mmap, or a path the caller wants read rather than
// mapped. The returned vector owns the bytes; keep it alive for the RadFile's lifetime (open it
// with RadFile::from_buffer).
inline std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw Error("cannot open " + path);
    const std::streamoff n = f.tellg();
    if (n < 0) throw Error("cannot size " + path);
    std::vector<uint8_t> bytes((size_t)n);
    f.seekg(0);
    if (n > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), n)) throw Error("short read on " + path);
    return bytes;
}

}  // namespace strata::rad
