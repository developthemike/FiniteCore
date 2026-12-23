#include "chart.h"

#include <algorithm>
#include <cmath>

#include "font.h"

namespace fc {

Canvas::Canvas(int width, int height, const Color background) : w_(width), h_(height), px_(4u * width * height) {
    for (size_t i = 0; i < px_.size(); i += 4) {
        px_[i] = background[0];
        px_[i + 1] = background[1];
        px_[i + 2] = background[2];
        px_[i + 3] = 255;
    }
}

void Canvas::blend(int x, int y, const Color c, double a) {
    if (x < 0 || y < 0 || x >= w_ || y >= h_ || !(a > 0)) return;
    a = std::min(a, 1.0);
    uint8_t* p = &px_[4u * (static_cast<size_t>(y) * w_ + x)];
    for (int k = 0; k < 3; ++k) p[k] = static_cast<uint8_t>(std::lround(p[k] * (1.0 - a) + c[k] * a));
}

// Coverage of every pixel near the segment from its distance to it.
void Canvas::line(double x0, double y0, double x1, double y1, double width, const Color c, double alpha, double dash) {
    const double half = 0.5 * width;
    const double dx = x1 - x0, dy = y1 - y0, len2 = dx * dx + dy * dy, len = std::sqrt(len2);
    const int xa = static_cast<int>(std::floor(std::min(x0, x1) - half - 1));
    const int xb = static_cast<int>(std::ceil(std::max(x0, x1) + half + 1));
    const int ya = static_cast<int>(std::floor(std::min(y0, y1) - half - 1));
    const int yb = static_cast<int>(std::ceil(std::max(y0, y1) + half + 1));
    for (int y = std::max(ya, 0); y <= std::min(yb, h_ - 1); ++y)
        for (int x = std::max(xa, 0); x <= std::min(xb, w_ - 1); ++x) {
            const double px = x + 0.5, py = y + 0.5;
            double t = len2 > 0 ? ((px - x0) * dx + (py - y0) * dy) / len2 : 0.0;
            t = std::clamp(t, 0.0, 1.0);
            if (dash > 0 && std::fmod(t * len, 2.0 * dash) > dash) continue;
            const double d = std::hypot(px - (x0 + t * dx), py - (y0 + t * dy));
            blend(x, y, c, alpha * std::clamp(half + 0.5 - d, 0.0, 1.0));
        }
}

void Canvas::curve(const std::vector<std::array<double, 2>>& points, double width, const Color c, double alpha,
                   double dash) {
    const double half = 0.5 * width;
    std::vector<float> cover(static_cast<size_t>(w_) * h_, 0.0f);  // of every pixel, by the segment nearest to it
    double before = 0.0;                                           // length of the curve up to the segment
    for (size_t i = 1; i < points.size(); ++i) {
        const double x0 = points[i - 1][0], y0 = points[i - 1][1], x1 = points[i][0], y1 = points[i][1];
        const double dx = x1 - x0, dy = y1 - y0, len2 = dx * dx + dy * dy, len = std::sqrt(len2);
        const int xa = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - half - 1)));
        const int xb = std::min(w_ - 1, static_cast<int>(std::ceil(std::max(x0, x1) + half + 1)));
        const int ya = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - half - 1)));
        const int yb = std::min(h_ - 1, static_cast<int>(std::ceil(std::max(y0, y1) + half + 1)));
        for (int y = ya; y <= yb; ++y)
            for (int x = xa; x <= xb; ++x) {
                const double px = x + 0.5, py = y + 0.5;
                const double t = len2 > 0 ? std::clamp(((px - x0) * dx + (py - y0) * dy) / len2, 0.0, 1.0) : 0.0;
                if (dash > 0 && std::fmod(before + t * len, 2.0 * dash) > dash) continue;
                const double d = std::hypot(px - (x0 + t * dx), py - (y0 + t * dy));
                float& cv = cover[static_cast<size_t>(y) * w_ + x];
                cv = std::max(cv, static_cast<float>(std::clamp(half + 0.5 - d, 0.0, 1.0)));
            }
        before += len;
    }
    for (int y = 0; y < h_; ++y)
        for (int x = 0; x < w_; ++x) blend(x, y, c, alpha * cover[static_cast<size_t>(y) * w_ + x]);
}

void Canvas::fill(double x0, double y0, double x1, double y1, const Color c, double alpha) {
    const int xa = std::max(0, static_cast<int>(std::lround(x0))), xb = std::min(w_, static_cast<int>(std::lround(x1)));
    const int ya = std::max(0, static_cast<int>(std::lround(y0))), yb = std::min(h_, static_cast<int>(std::lround(y1)));
    for (int y = ya; y < yb; ++y)
        for (int x = xa; x < xb; ++x) blend(x, y, c, alpha);
}

int Canvas::textWidth(const std::string& s, int scale) {
    int n = 0;
    for (char ch : s)
        if ((static_cast<unsigned char>(ch) & 0xC0) != 0x80) ++n;  // code points
    return n * 6 * scale;
}

void Canvas::text(double x, double y, const std::string& s, int scale, const Color c) {
    int cx = static_cast<int>(std::lround(x));
    const int cy = static_cast<int>(std::lround(y));
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        int glyph;
        if (ch == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0xB0) {
            glyph = kGlyphDegree;
            ++i;
        } else if (ch >= 32 && ch < 127) {
            glyph = ch - 32;
        } else {
            if ((ch & 0xC0) == 0x80) continue;
            glyph = '?' - 32;
        }
        for (int r = 0; r < kGlyphRows; ++r)
            for (int b = 0; b < 5; ++b)
                if (kFont5x9[glyph][r] & (0x10 >> b))
                    for (int sy = 0; sy < scale; ++sy)
                        for (int sx = 0; sx < scale; ++sx) blend(cx + b * scale + sx, cy + r * scale + sy, c, 1.0);
        cx += 6 * scale;
    }
}

}  // namespace fc
