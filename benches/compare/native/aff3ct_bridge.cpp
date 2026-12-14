// C-ABI bridge to upstream AFF3CT `Sparse_matrix` and `LDPC_syndrome::check_hard`.

#include <cstddef>
#include <cstdint>

#include "Tools/Algo/Matrix/Sparse_matrix/Sparse_matrix.hpp"
#include "Tools/Code/LDPC/Syndrome/LDPC_syndrome.hpp"

extern "C" {

// AFF3CT convention (`LDPC_syndrome::check_hard`):
//   n_rows = number of variable nodes (N)
//   n_cols = number of check nodes    (M)
//   H[c]   = col_to_rows[c] = variable indices connected to check c.
void* aff3ct_sparse_build(size_t n_vars,
                          size_t n_checks,
                          const size_t* check_offsets,
                          const uint32_t* check_vars)
{
    auto* mat = new aff3ct::tools::Sparse_matrix(n_vars, n_checks);
    for (size_t c = 0; c < n_checks; ++c)
    {
        const size_t start = check_offsets[c];
        const size_t end = check_offsets[c + 1];
        for (size_t idx = start; idx < end; ++idx)
        {
            mat->add_connection(static_cast<size_t>(check_vars[idx]), c);
        }
    }
    return static_cast<void*>(mat);
}

void aff3ct_sparse_free(void* ptr)
{
    delete static_cast<aff3ct::tools::Sparse_matrix*>(ptr);
}

uint8_t aff3ct_check_hard(const void* ptr, const uint8_t* bits)
{
    const auto* mat = static_cast<const aff3ct::tools::Sparse_matrix*>(ptr);
    return aff3ct::tools::LDPC_syndrome::check_hard<uint8_t>(bits, *mat) ? 1 : 0;
}

void aff3ct_syndrome_hard(const void* ptr, const uint8_t* bits, uint8_t* out)
{
    const auto* mat = static_cast<const aff3ct::tools::Sparse_matrix*>(ptr);
    const size_t n_checks = mat->get_n_cols();
    for (size_t c = 0; c < n_checks; ++c)
    {
        uint8_t parity = 0;
        const auto& vars = (*mat)[c];
        for (size_t i = 0; i < vars.size(); ++i)
        {
            parity ^= (bits[vars[i]] & 1u);
        }
        out[c] = parity;
    }
}

} // extern "C"
