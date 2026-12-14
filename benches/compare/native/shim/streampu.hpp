// Minimal exception shim so upstream AFF3CT Matrix/Sparse_matrix sources compile
// standalone with `cc::Build` without requiring a full StreamPU/CMake build.
#ifndef FGRAPH_COMPARE_STREAMPU_SHIM_HPP_
#define FGRAPH_COMPARE_STREAMPU_SHIM_HPP_

#include <stdexcept>
#include <string>

namespace spu
{
namespace tools
{
class invalid_argument : public std::invalid_argument
{
  public:
    invalid_argument(const std::string& /*file*/,
                     const int /*line*/,
                     const std::string& /*func*/,
                     const std::string& message = "")
      : std::invalid_argument(message)
    {
    }
};

class runtime_error : public std::runtime_error
{
  public:
    runtime_error(const std::string& /*file*/,
                  const int /*line*/,
                  const std::string& /*func*/,
                  const std::string& message = "")
      : std::runtime_error(message)
    {
    }
};
} // namespace tools
} // namespace spu

#endif /* FGRAPH_COMPARE_STREAMPU_SHIM_HPP_ */
