#pragma once

#include "linalg.h"
#include "solvers.h"
#include "function.h"
#include "sparse.h"

#include <cmath>
#include <iostream>

#ifndef SLAP_NO_BANNER
namespace slap
{
    namespace detail
    {
        struct SlapBanner
        {
            SlapBanner()
            {
                std::cout << R"(
  ____  _        _    ____
 / ___|| |      / \  |  _ \
 \___ \| |     / _ \ | |_) |
  ___) | |___ / ___ \|  __/
 |____/|_____/_/   \_\_|

  Simple Linear Algebra Programme
  Version  : 1.0.0
  Author   : Kaushik Kalita, Research Scholar, CPP-IPR
  GitHub   : https://github.com/koushik9988/slap
)";

#ifdef _OPENMP
std::cout << "  OpenMP   : Enabled (" << omp_get_max_threads() << " threads)\n";
#else
std::cout << "  OpenMP   : Disabled (Serial)\n";
#endif

#if defined(__clang__)
std::cout << "  Compiler : Clang " << __clang_version__ << "\n";
#elif defined(__GNUC__)
std::cout << "  Compiler : GCC " << __VERSION__ << "\n";
#elif defined(_MSC_VER)
std::cout << "  Compiler : MSVC " << _MSC_VER << "\n";
#else
std::cout << "  Compiler : Unknown\n";
#endif

std::cout << "  C++ Std  : " << __cplusplus << "\n"
          << "  Build    : " << __DATE__ << " " << __TIME__ << "\n"
          << "-----------------------------------------------------\n"
          << std::flush;          
            }
        };

        inline SlapBanner _slap_banner_instance;
    }
}
#endif