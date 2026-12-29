#pragma once
#include <Eigen/Core>

#include "npy.hpp"

// Appends matrices in row-major order and writes them as one array of shape (n, dims...).
struct Stack {
  std::vector<double> data;
  size_t n = 0;

  template <typename Derived>
  void push(const Eigen::MatrixBase<Derived>& m) {
    for (int r = 0; r < m.rows(); r++) {
      for (int c = 0; c < m.cols(); c++) {
        data.push_back(static_cast<double>(m(r, c)));
      }
    }
    n++;
  }
  void push(double v) {
    data.push_back(v);
    n++;
  }
  void save(const std::string& path, std::vector<size_t> dims = {}) const {
    dims.insert(dims.begin(), n);
    save_npy(path, dims, data);
  }
};
