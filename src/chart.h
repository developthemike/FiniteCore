#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fc {

// A small RGBA canvas for charts drawn on the CPU and written as PNG:
// antialiased lines of any width (optionally dashed), filled rectangles and
// text in the renderer's bitmap font, so charts match the rendered frames.
class Canvas {
public:
    using Color = uint8_t[3];

    Canvas(int width, int height, const Color background);

    // Line from (x0, y0) to (x1, y1) in pixels; dash > 0 draws dashes and gaps of that length.
    void line(double x0, double y0, double x1, double y1, double width, const Color c, double alpha = 1.0,
              double dash = 0.0);
    // Line through all the points as one stroke: every pixel is blended once,
    // so many short segments make a smooth curve. Dashes run on from one to the next.
    void curve(const std::vector<std::array<double, 2>>& points, double width, const Color c, double alpha = 1.0,
               double dash = 0.0);
    void fill(double x0, double y0, double x1, double y1, const Color c, double alpha = 1.0);
    // Text with its top-left corner at (x, y), each font pixel scale x scale.
    void text(double x, double y, const std::string& s, int scale, const Color c);
    static int textWidth(const std::string& s, int scale);
    static int textHeight(int scale) { return 9 * scale; }

    int width() const { return w_; }
    int height() const { return h_; }
    const std::vector<uint8_t>& rgba() const { return px_; }

private:
    void blend(int x, int y, const Color c, double a);
    int w_, h_;
    std::vector<uint8_t> px_;
};

}  // namespace fc
