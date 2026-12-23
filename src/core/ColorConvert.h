#pragma once

#include "core/Types.h"

namespace fic::detail {

// Converts the top-left w x h pixels (both even) of planar RGB in [0, 255] into
// BT.601 Y (w x h) and 4:2:0 subsampled Cb, Cr (w/2 x h/2) planes.
void rgbToYCbCr420(const Image& rgb, int w, int h, GrayImage& outY, GrayImage& outCb, GrayImage& outCr);

// Upsamples chroma bilinearly and converts to RGB. Writes into `rgb`, reusing its
// buffers when the size already matches. threads <= 0 uses one per hardware thread.
void yCbCr420ToRgb(
    const GrayImage& yPlane, const GrayImage& cbPlane, const GrayImage& crPlane, int threads, Image& rgb);

} // namespace fic::detail
