#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace L2Perception::detail
{

/**
 * @brief IEEE-754 float32 -> float16（round-to-nearest-even）
 */
inline std::uint16_t floatToHalf(float value) noexcept
{
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
  const std::uint32_t exponent = (bits >> 23U) & 0xffU;
  std::uint32_t mantissa = bits & 0x7fffffU;

  if (exponent == 0xffU) {
    return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00U : 0x7e00U));
  }

  int half_exponent = static_cast<int>(exponent) - 127 + 15;
  if (half_exponent >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7c00U);
  }
  if (half_exponent <= 0) {
    if (half_exponent < -10) {
      return sign;
    }

    mantissa |= 0x800000U;
    const int shift = 14 - half_exponent;
    std::uint32_t half_mantissa = mantissa >> shift;
    const std::uint32_t remainder = mantissa & ((1U << shift) - 1U);
    const std::uint32_t halfway = 1U << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half_mantissa & 1U) != 0U)) {
      ++half_mantissa;
    }
    return static_cast<std::uint16_t>(sign | half_mantissa);
  }

  std::uint32_t half_mantissa = mantissa >> 13U;
  const std::uint32_t remainder = mantissa & 0x1fffU;
  if (remainder > 0x1000U || (remainder == 0x1000U && (half_mantissa & 1U) != 0U)) {
    ++half_mantissa;
  }
  if (half_mantissa == 0x400U) {
    half_mantissa = 0;
    ++half_exponent;
    if (half_exponent >= 31) {
      return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
  }
  return static_cast<std::uint16_t>(
    sign | (static_cast<std::uint32_t>(half_exponent) << 10U) | half_mantissa);
}

/**
 * @brief IEEE-754 float16 -> float32
 */
inline float halfToFloat(std::uint16_t value) noexcept
{
  const std::uint32_t sign = (value >> 15U) & 1U;
  const std::uint32_t exponent = (value >> 10U) & 0x1fU;
  const std::uint32_t mantissa = value & 0x3ffU;

  float result = 0.0F;
  if (exponent == 0) {
    if (mantissa != 0) {
      result = std::ldexp(static_cast<float>(mantissa), -24);
    }
  } else if (exponent == 0x1fU) {
    result = mantissa == 0 ? std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::quiet_NaN();
  } else {
    result = std::ldexp(1.0F + static_cast<float>(mantissa) / 1024.0F,
                        static_cast<int>(exponent) - 15);
  }

  return sign == 0 ? result : -result;
}

/**
 * @brief 预计算 256 项 uint8 -> float32 归一化查找表（与逐像素除法逐位一致）
 */
inline std::array<float, 256> makeU8ToFloatLut(float normalization_divisor) noexcept
{
  std::array<float, 256> table{};
  for (std::size_t v = 0; v < 256; ++v) {
    table[v] = static_cast<float>(v) / normalization_divisor;
  }
  return table;
}

/**
 * @brief 预计算 256 项 uint8 -> float16 归一化查找表（驻留 L1 缓存，消除热循环浮点除法与位运算）
 */
inline std::array<std::uint16_t, 256> makeU8ToHalfLut(float normalization_divisor) noexcept
{
  std::array<std::uint16_t, 256> table{};
  for (std::size_t v = 0; v < 256; ++v) {
    table[v] = floatToHalf(static_cast<float>(v) / normalization_divisor);
  }
  return table;
}

/**
 * @brief 65536 项 float16 -> float32 查找表（进程生命周期内初始化一次，约 256 KiB）
 */
inline const std::array<float, 65536>& halfToFloatTable() noexcept
{
  static const std::array<float, 65536> table = [] {
    std::array<float, 65536> values{};
    for (std::size_t bits = 0; bits < 65536; ++bits) {
      values[bits] = halfToFloat(static_cast<std::uint16_t>(bits));
    }
    return values;
  }();
  return table;
}

/**
 * @brief 将连续 U8 NHWC BGR 图像经查找表拆分为连续 NCHW 平面（FP16 或 FP32）
 *
 * 相比逐像素浮点除法 + 软件 floatToHalf，查表把 Jetson/ARM 上的预处理耗时压低一个数量级，
 * 同时保持与原标量公式逐位一致。
 */
template<typename OutT>
inline void convertU8NhwcToPlanar(
  const std::uint8_t* src, std::size_t pixel_count, bool swap_red_blue,
  const std::array<OutT, 256>& lut, OutT* dst) noexcept
{
  OutT* dst0 = dst;
  OutT* dst1 = dst + pixel_count;
  OutT* dst2 = dst + pixel_count * 2U;
  if (swap_red_blue) {
    for (std::size_t p = 0; p < pixel_count; ++p, src += 3) {
      dst0[p] = lut[src[2]];
      dst1[p] = lut[src[1]];
      dst2[p] = lut[src[0]];
    }
  } else {
    for (std::size_t p = 0; p < pixel_count; ++p, src += 3) {
      dst0[p] = lut[src[0]];
      dst1[p] = lut[src[1]];
      dst2[p] = lut[src[2]];
    }
  }
}

/**
 * @brief 通过预计算查找表把 FP16 输出张量批量转为 float32
 */
inline void convertHalfBufferToFloat(
  const std::uint16_t* src, float* dst, std::size_t count) noexcept
{
  const auto& table = halfToFloatTable();
  for (std::size_t i = 0; i < count; ++i) {
    dst[i] = table[src[i]];
  }
}

}  // namespace L2Perception::detail
