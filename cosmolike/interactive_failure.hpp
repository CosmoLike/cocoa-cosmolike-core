#ifndef COSMOLIKE_INTERACTIVE_FAILURE_HPP
#define COSMOLIKE_INTERACTIVE_FAILURE_HPP

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <spdlog/spdlog.h>

namespace cosmolike_interface {

[[noreturn]] inline void fail_interactive(const std::string_view message)
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  throw std::invalid_argument(std::string(message));
#else
  spdlog::critical("{}", message);
  std::exit(1);
#endif
}

template <typename Arg, typename... Args>
[[noreturn]] inline void fail_interactive(
    spdlog::format_string_t<Arg, Args...> format,
    Arg&& arg, Args&&... args)
{
#ifdef COSMOLIKE_STANDALONE_EXCEPTIONS
  throw std::invalid_argument(spdlog::fmt_lib::format(
      format, std::forward<Arg>(arg), std::forward<Args>(args)...));
#else
  spdlog::critical(format, std::forward<Arg>(arg),
                   std::forward<Args>(args)...);
  std::exit(1);
#endif
}

} // namespace cosmolike_interface
#endif
