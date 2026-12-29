// Minimal .npy (v1.0) writer, little endian, C order.
#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
const char* npy_descr();
template <>
inline const char* npy_descr<double>() { return "<f8"; }
template <>
inline const char* npy_descr<float>() { return "<f4"; }
template <>
inline const char* npy_descr<int64_t>() { return "<i8"; }

template <typename T>
void save_npy(const std::string& path, const std::vector<size_t>& shape, const std::vector<T>& data) {
  size_t count = 1;
  std::string dims;
  for (size_t d : shape) {
    count *= d;
    dims += std::to_string(d) + ",";
  }
  if (count != data.size()) {
    throw std::runtime_error("shape does not match the data size: " + path);
  }

  std::string header = std::string("{'descr': '") + npy_descr<T>() + "', 'fortran_order': False, 'shape': (" + dims + "), }";
  while ((10 + header.size() + 1) % 64 != 0) {
    header += ' ';
  }
  header += '\n';

  std::ofstream ofs(path, std::ios::binary);
  const uint16_t len = header.size();
  ofs.write("\x93NUMPY\x01\x00", 8);
  ofs.write(reinterpret_cast<const char*>(&len), 2);
  ofs.write(header.data(), header.size());
  ofs.write(reinterpret_cast<const char*>(data.data()), sizeof(T) * data.size());
  if (!ofs) {
    throw std::runtime_error("failed to write " + path);
  }
}
