#pragma once
// Spec-compliant GGUF v3 Binary Model Writer & Reader (zero-dependency, C++20)
// Supports:
//   - Header: magic 0x46554747 ("GGUF"), version = 3, tensor_count, metadata_kv_count
//   - Metadata KV types: UINT32, INT32, UINT64, FLOAT32, BOOL, STRING, ARRAY(STRING/UINT32/FLOAT32)
//   - 32-byte aligned tensor data section (both file offset and in-memory buffer)
//   - Tensor types: F32 (0), Q4_0 (2, 20B/32 weights), Q8_0 (8, 36B/32 weights)
//   - Byte-level tokenizer vocab table (256 entries via tokenizer.ggml.tokens)

#include "../oracle/oracle_ref.hpp"
#include "../oracle/oracle_q4.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace northstar::gguf {

constexpr uint32_t GGUF_MAGIC             = 0x46554747u; // "GGUF" little-endian
constexpr uint32_t GGUF_VERSION           = 3u;
constexpr uint64_t GGUF_DEFAULT_ALIGNMENT = 32ull;

enum class GGUFType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12
};

enum class GGMLType : uint32_t {
    F32  = 0,
    Q4_0 = 2,
    Q8_0 = 8
};

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return "F32";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q8_0: return "Q8_0";
        default:             return "UNKNOWN";
    }
}

inline uint64_t align_up(uint64_t offset, uint64_t alignment) {
    return (offset + alignment - 1ull) / alignment * alignment;
}

inline uint64_t tensor_num_elements(const std::vector<uint64_t>& dims) {
    if (dims.empty()) return 0;
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

inline uint64_t ggml_tensor_bytes(GGMLType type, const std::vector<uint64_t>& dims) {
    const uint64_t n = tensor_num_elements(dims);
    switch (type) {
        case GGMLType::F32:
            return n * sizeof(float);
        case GGMLType::Q8_0:
            if (n % northstar::oracle::Q8_BLOCK_SIZE != 0) {
                throw std::runtime_error("Q8_0 tensor element count must be divisible by 32");
            }
            return (n / northstar::oracle::Q8_BLOCK_SIZE) * sizeof(northstar::oracle::Q8Block);
        case GGMLType::Q4_0:
            if (n % northstar::oracle::Q4_BLOCK_SIZE != 0) {
                throw std::runtime_error("Q4_0 tensor element count must be divisible by 32");
            }
            return (n / northstar::oracle::Q4_BLOCK_SIZE) * sizeof(northstar::oracle::Q4Block);
        default:
            throw std::runtime_error("Unsupported GGMLType");
    }
}

struct GGUFValue {
    GGUFType type = GGUFType::UINT32;
    uint32_t u32 = 0;
    int32_t  i32 = 0;
    uint64_t u64 = 0;
    float    f32 = 0.0f;
    bool     b   = false;
    std::string str;
    GGUFType array_elem_type = GGUFType::STRING;
    std::vector<std::string> str_array;
    std::vector<uint32_t>    u32_array;
    std::vector<float>       f32_array;
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0; // relative to tensor_data_offset (32-byte aligned)
    uint64_t nbytes = 0;
};

// 32-byte aligned owning buffer for AVX2-safe zero-copy tensor access
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void allocate(size_t nbytes, size_t alignment = 32) {
        reset();
        if (nbytes == 0) return;
        size_t alloc_size = static_cast<size_t>(align_up(nbytes, alignment));
        void* p = nullptr;
        if (posix_memalign(&p, alignment, alloc_size) != 0 || !p) {
            throw std::bad_alloc();
        }
        std::memset(p, 0, alloc_size);
        ptr_ = static_cast<uint8_t*>(p);
        size_ = nbytes;
    }

    void reset() noexcept {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

// Byte-level tokenizer helpers (256-entry vocab: byte 0x00..0xFF)
inline std::vector<std::string> make_byte_vocab() {
    std::vector<std::string> vocab(256);
    for (int i = 0; i < 256; ++i) {
        vocab[i] = std::string(1, static_cast<char>(i));
    }
    return vocab;
}

inline std::vector<int> encode_bytes(const std::string& text) {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) {
        ids.push_back(static_cast<int>(c));
    }
    return ids;
}

inline std::string decode_bytes(const std::vector<int>& ids, const std::vector<std::string>& vocab) {
    std::string out;
    out.reserve(ids.size());
    for (int id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            out += vocab[static_cast<size_t>(id)];
        }
    }
    return out;
}

// ============================================================================
// GGUF v3 Binary Writer
// ============================================================================
class GGUFWriter {
public:
    explicit GGUFWriter(uint64_t alignment = GGUF_DEFAULT_ALIGNMENT)
        : alignment_(alignment) {}

    void add_uint32(const std::string& key, uint32_t val) {
        GGUFValue v;
        v.type = GGUFType::UINT32;
        v.u32 = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_int32(const std::string& key, int32_t val) {
        GGUFValue v;
        v.type = GGUFType::INT32;
        v.i32 = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_uint64(const std::string& key, uint64_t val) {
        GGUFValue v;
        v.type = GGUFType::UINT64;
        v.u64 = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_float32(const std::string& key, float val) {
        GGUFValue v;
        v.type = GGUFType::FLOAT32;
        v.f32 = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_bool(const std::string& key, bool val) {
        GGUFValue v;
        v.type = GGUFType::BOOL;
        v.b = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_string(const std::string& key, const std::string& val) {
        GGUFValue v;
        v.type = GGUFType::STRING;
        v.str = val;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_string_array(const std::string& key, const std::vector<std::string>& arr) {
        GGUFValue v;
        v.type = GGUFType::ARRAY;
        v.array_elem_type = GGUFType::STRING;
        v.str_array = arr;
        kvs_.emplace_back(key, std::move(v));
    }

    void add_tensor(
        const std::string& name,
        const std::vector<uint64_t>& dims,
        GGMLType type,
        const void* data,
        uint64_t nbytes
    ) {
        const uint64_t expected = ggml_tensor_bytes(type, dims);
        if (nbytes != expected) {
            throw std::runtime_error(
                "GGUFWriter::add_tensor byte size mismatch for " + name +
                ": got " + std::to_string(nbytes) + ", expected " + std::to_string(expected)
            );
        }
        PendingTensor pt;
        pt.info.name = name;
        pt.info.dims = dims;
        pt.info.type = type;
        pt.info.nbytes = nbytes;
        pt.info.offset = next_tensor_offset_;
        pt.data = data;
        next_tensor_offset_ = align_up(next_tensor_offset_ + nbytes, alignment_);
        tensors_.push_back(std::move(pt));
    }

    uint64_t write_to_file(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("GGUFWriter: failed to open for writing: " + path);
        }

        auto write_pod = [&](const auto& x) {
            ofs.write(reinterpret_cast<const char*>(&x), sizeof(x));
        };
        auto write_str = [&](const std::string& s) {
            uint64_t len = static_cast<uint64_t>(s.size());
            write_pod(len);
            if (len > 0) ofs.write(s.data(), static_cast<std::streamsize>(len));
        };

        // 1. GGUF v3 Header
        write_pod(GGUF_MAGIC);
        write_pod(GGUF_VERSION);
        const uint64_t tensor_count = static_cast<uint64_t>(tensors_.size());
        const uint64_t kv_count     = static_cast<uint64_t>(kvs_.size());
        write_pod(tensor_count);
        write_pod(kv_count);

        // 2. Metadata KV entries
        for (const auto& [key, val] : kvs_) {
            write_str(key);
            uint32_t t_raw = static_cast<uint32_t>(val.type);
            write_pod(t_raw);
            switch (val.type) {
                case GGUFType::UINT32:  write_pod(val.u32); break;
                case GGUFType::INT32:   write_pod(val.i32); break;
                case GGUFType::UINT64:  write_pod(val.u64); break;
                case GGUFType::FLOAT32: write_pod(val.f32); break;
                case GGUFType::BOOL: {
                    uint8_t b = val.b ? 1u : 0u;
                    write_pod(b);
                    break;
                }
                case GGUFType::STRING:  write_str(val.str); break;
                case GGUFType::ARRAY: {
                    uint32_t et_raw = static_cast<uint32_t>(val.array_elem_type);
                    write_pod(et_raw);
                    if (val.array_elem_type == GGUFType::STRING) {
                        uint64_t len = static_cast<uint64_t>(val.str_array.size());
                        write_pod(len);
                        for (const auto& s : val.str_array) write_str(s);
                    } else if (val.array_elem_type == GGUFType::UINT32) {
                        uint64_t len = static_cast<uint64_t>(val.u32_array.size());
                        write_pod(len);
                        if (len > 0) {
                            ofs.write(reinterpret_cast<const char*>(val.u32_array.data()),
                                      static_cast<std::streamsize>(len * sizeof(uint32_t)));
                        }
                    } else if (val.array_elem_type == GGUFType::FLOAT32) {
                        uint64_t len = static_cast<uint64_t>(val.f32_array.size());
                        write_pod(len);
                        if (len > 0) {
                            ofs.write(reinterpret_cast<const char*>(val.f32_array.data()),
                                      static_cast<std::streamsize>(len * sizeof(float)));
                        }
                    } else {
                        throw std::runtime_error("GGUFWriter: unsupported array element type");
                    }
                    break;
                }
                default:
                    throw std::runtime_error("GGUFWriter: unsupported metadata value type");
            }
        }

        // 3. Tensor Info entries
        for (const auto& pt : tensors_) {
            write_str(pt.info.name);
            uint32_t ndims = static_cast<uint32_t>(pt.info.dims.size());
            write_pod(ndims);
            for (uint64_t d : pt.info.dims) write_pod(d);
            uint32_t t_raw = static_cast<uint32_t>(pt.info.type);
            write_pod(t_raw);
            write_pod(pt.info.offset);
        }

        // 4. Pad header+metadata+tensor_info to 32-byte alignment
        const uint64_t cur_pos = static_cast<uint64_t>(ofs.tellp());
        const uint64_t data_start = align_up(cur_pos, alignment_);
        write_zeros(ofs, data_start - cur_pos);

        // 5. Write 32-byte aligned tensor payloads
        uint64_t rel_written = 0;
        for (const auto& pt : tensors_) {
            if (pt.info.offset > rel_written) {
                write_zeros(ofs, pt.info.offset - rel_written);
                rel_written = pt.info.offset;
            }
            if (pt.info.nbytes > 0) {
                ofs.write(reinterpret_cast<const char*>(pt.data),
                          static_cast<std::streamsize>(pt.info.nbytes));
                rel_written += pt.info.nbytes;
            }
        }
        // Pad final block to alignment boundary
        const uint64_t final_rel = align_up(rel_written, alignment_);
        if (final_rel > rel_written) {
            write_zeros(ofs, final_rel - rel_written);
        }

        ofs.flush();
        if (!ofs) {
            throw std::runtime_error("GGUFWriter: I/O error while writing: " + path);
        }
        return static_cast<uint64_t>(ofs.tellp());
    }

private:
    struct PendingTensor {
        GGUFTensorInfo info;
        const void* data = nullptr;
    };

    static void write_zeros(std::ofstream& ofs, uint64_t count) {
        if (count == 0) return;
        static const char zeros[64] = {0};
        while (count > 0) {
            uint64_t chunk = (count < sizeof(zeros)) ? count : sizeof(zeros);
            ofs.write(zeros, static_cast<std::streamsize>(chunk));
            count -= chunk;
        }
    }

    uint64_t alignment_;
    uint64_t next_tensor_offset_ = 0;
    std::vector<std::pair<std::string, GGUFValue>> kvs_;
    std::vector<PendingTensor> tensors_;
};

// ============================================================================
// GGUF v3 Binary Reader
// ============================================================================
class GGUFReader {
public:
    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("GGUFReader: failed to open file: " + path);
        }
        file_size_ = static_cast<uint64_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);

        kvs_.clear();
        tensors_.clear();
        tensor_order_.clear();
        tensor_data_.reset();

        auto read_pod = [&](auto& x) {
            ifs.read(reinterpret_cast<char*>(&x), sizeof(x));
            if (!ifs) throw std::runtime_error("GGUFReader: unexpected EOF reading POD");
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = 0;
            read_pod(len);
            if (len > file_size_) throw std::runtime_error("GGUFReader: invalid string length");
            std::string s(static_cast<size_t>(len), '\0');
            if (len > 0) {
                ifs.read(s.data(), static_cast<std::streamsize>(len));
                if (!ifs) throw std::runtime_error("GGUFReader: unexpected EOF reading string");
            }
            return s;
        };

        // 1. Validate Header
        read_pod(magic_);
        if (magic_ != GGUF_MAGIC) {
            throw std::runtime_error("GGUFReader: invalid GGUF magic");
        }
        read_pod(version_);
        if (version_ != GGUF_VERSION) {
            throw std::runtime_error("GGUFReader: unsupported GGUF version (expected 3)");
        }
        uint64_t tensor_count = 0;
        uint64_t kv_count = 0;
        read_pod(tensor_count);
        read_pod(kv_count);

        // 2. Parse Metadata KV entries
        alignment_ = GGUF_DEFAULT_ALIGNMENT;
        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key = read_str();
            uint32_t t_raw = 0;
            read_pod(t_raw);
            GGUFValue val;
            val.type = static_cast<GGUFType>(t_raw);
            switch (val.type) {
                case GGUFType::UINT32:  read_pod(val.u32); break;
                case GGUFType::INT32:   read_pod(val.i32); break;
                case GGUFType::UINT64:  read_pod(val.u64); break;
                case GGUFType::FLOAT32: read_pod(val.f32); break;
                case GGUFType::BOOL: {
                    uint8_t b = 0;
                    read_pod(b);
                    val.b = (b != 0);
                    break;
                }
                case GGUFType::STRING:  val.str = read_str(); break;
                case GGUFType::ARRAY: {
                    uint32_t et_raw = 0;
                    uint64_t len = 0;
                    read_pod(et_raw);
                    read_pod(len);
                    val.array_elem_type = static_cast<GGUFType>(et_raw);
                    if (val.array_elem_type == GGUFType::STRING) {
                        val.str_array.reserve(static_cast<size_t>(len));
                        for (uint64_t k = 0; k < len; ++k) {
                            val.str_array.push_back(read_str());
                        }
                    } else if (val.array_elem_type == GGUFType::UINT32) {
                        val.u32_array.resize(static_cast<size_t>(len));
                        if (len > 0) {
                            ifs.read(reinterpret_cast<char*>(val.u32_array.data()),
                                     static_cast<std::streamsize>(len * sizeof(uint32_t)));
                        }
                    } else if (val.array_elem_type == GGUFType::FLOAT32) {
                        val.f32_array.resize(static_cast<size_t>(len));
                        if (len > 0) {
                            ifs.read(reinterpret_cast<char*>(val.f32_array.data()),
                                     static_cast<std::streamsize>(len * sizeof(float)));
                        }
                    } else {
                        throw std::runtime_error("GGUFReader: unsupported array element type");
                    }
                    break;
                }
                default:
                    throw std::runtime_error("GGUFReader: unsupported metadata value type");
            }
            if (key == "general.alignment" && val.type == GGUFType::UINT32 && val.u32 > 0) {
                alignment_ = val.u32;
            }
            kvs_[std::move(key)] = std::move(val);
        }

        // 3. Parse Tensor Info entries
        for (uint64_t i = 0; i < tensor_count; ++i) {
            GGUFTensorInfo info;
            info.name = read_str();
            uint32_t ndims = 0;
            read_pod(ndims);
            info.dims.resize(ndims);
            for (uint32_t d = 0; d < ndims; ++d) read_pod(info.dims[d]);
            uint32_t t_raw = 0;
            read_pod(t_raw);
            info.type = static_cast<GGMLType>(t_raw);
            read_pod(info.offset);
            info.nbytes = ggml_tensor_bytes(info.type, info.dims);
            if (info.offset % alignment_ != 0) {
                throw std::runtime_error("GGUFReader: unaligned tensor offset for " + info.name);
            }
            tensor_order_.push_back(info.name);
            tensors_[info.name] = std::move(info);
        }

        // 4. Locate 32-byte aligned tensor data section
        const uint64_t cur_pos = static_cast<uint64_t>(ifs.tellg());
        tensor_data_offset_ = align_up(cur_pos, alignment_);
        if (tensor_data_offset_ > file_size_) {
            throw std::runtime_error("GGUFReader: tensor_data_offset exceeds file size");
        }
        const uint64_t data_bytes = file_size_ - tensor_data_offset_;

        // Verify every tensor fits inside tensor data section
        for (const auto& name : tensor_order_) {
            const auto& info = tensors_.at(name);
            if (info.offset + info.nbytes > data_bytes) {
                throw std::runtime_error("GGUFReader: tensor out of bounds: " + name);
            }
        }

        // 5. Read tensor data into 32-byte aligned buffer
        tensor_data_.allocate(static_cast<size_t>(data_bytes), static_cast<size_t>(alignment_));
        ifs.seekg(static_cast<std::streamoff>(tensor_data_offset_), std::ios::beg);
        if (data_bytes > 0) {
            ifs.read(reinterpret_cast<char*>(tensor_data_.data()),
                     static_cast<std::streamsize>(data_bytes));
            if (!ifs) {
                throw std::runtime_error("GGUFReader: failed to read tensor data section");
            }
        }
    }

    uint32_t magic() const noexcept { return magic_; }
    uint32_t version() const noexcept { return version_; }
    uint64_t alignment() const noexcept { return alignment_; }
    uint64_t tensor_data_offset() const noexcept { return tensor_data_offset_; }
    uint64_t file_size_bytes() const noexcept { return file_size_; }
    size_t   kv_count() const noexcept { return kvs_.size(); }
    size_t   tensor_count() const noexcept { return tensors_.size(); }
    const std::vector<std::string>& tensor_names() const noexcept { return tensor_order_; }

    bool has_kv(const std::string& key) const { return kvs_.find(key) != kvs_.end(); }

    uint32_t get_uint32(const std::string& key) const {
        const auto& v = kvs_.at(key);
        if (v.type != GGUFType::UINT32) throw std::runtime_error("KV not UINT32: " + key);
        return v.u32;
    }

    float get_float32(const std::string& key) const {
        const auto& v = kvs_.at(key);
        if (v.type != GGUFType::FLOAT32) throw std::runtime_error("KV not FLOAT32: " + key);
        return v.f32;
    }

    const std::string& get_string(const std::string& key) const {
        const auto& v = kvs_.at(key);
        if (v.type != GGUFType::STRING) throw std::runtime_error("KV not STRING: " + key);
        return v.str;
    }

    const std::vector<std::string>& get_string_array(const std::string& key) const {
        const auto& v = kvs_.at(key);
        if (v.type != GGUFType::ARRAY || v.array_elem_type != GGUFType::STRING) {
            throw std::runtime_error("KV not STRING ARRAY: " + key);
        }
        return v.str_array;
    }

    bool has_tensor(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const GGUFTensorInfo& get_tensor_info(const std::string& name) const {
        return tensors_.at(name);
    }

    uint64_t tensor_nbytes(const std::string& name) const {
        return tensors_.at(name).nbytes;
    }

    template <typename T>
    const T* tensor_data(const std::string& name) const {
        const auto& info = tensors_.at(name);
        return reinterpret_cast<const T*>(tensor_data_.data() + info.offset);
    }

private:
    uint32_t magic_ = 0;
    uint32_t version_ = 0;
    uint64_t alignment_ = GGUF_DEFAULT_ALIGNMENT;
    uint64_t tensor_data_offset_ = 0;
    uint64_t file_size_ = 0;
    std::unordered_map<std::string, GGUFValue> kvs_;
    std::unordered_map<std::string, GGUFTensorInfo> tensors_;
    std::vector<std::string> tensor_order_;
    AlignedBuffer tensor_data_;
};

} // namespace northstar::gguf
